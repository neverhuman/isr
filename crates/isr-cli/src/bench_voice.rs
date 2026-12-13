//! Observe both policies on one stream without cancelling playback. This
//! command has no ASR, agent, transcript, network or recording path.
use std::sync::Arc;
use std::time::{Duration, Instant};

use isr_audio::{
    capture::CapturePoll, AudioSink, BargeInDetector, RefEnergyRing, RefPcmRing, PACKET_SAMPLES,
};
use isr_core::{BargeInMode, IsrConfig};
use isr_floor::{DuplexFrame, DuplexGate};
use serde::Serialize;

#[derive(Default, Serialize)]
struct Report {
    source: &'static str,
    rendered_ms: Option<u64>,
    eligible_ms: u64,
    reference_gap_packets: u64,
    capture_drops: u64,
    peak: f32,
    fresh_scores: u64,
    first_auto_ms: Option<u64>,
    first_learned_only_ms: Option<u64>,
    first_strict_ms: Option<u64>,
    processing_us: f64,
}

struct Probe {
    detector: BargeInDetector,
    gate: DuplexGate,
    report: Report,
}

impl Probe {
    fn new(source: &'static str) -> Self {
        let mut detector = BargeInDetector::new(BargeInMode::Auto, 60, 120);
        detector.enable_voice_processing();
        Self {
            detector,
            gate: DuplexGate::default(),
            report: Report {
                source,
                ..Default::default()
            },
        }
    }

    fn observe(&mut self, pcm: &[i16], frame: DuplexFrame, generation: Option<u64>) {
        let started = Instant::now();
        let (_, tel, verdict) = crate::orchestrator::processed_packet(
            &mut self.detector,
            &mut self.gate,
            frame,
            pcm,
            0.0,
            generation,
        );
        let r = &mut self.report;
        r.processing_us += started.elapsed().as_secs_f64() * 1e6;
        if generation.is_none() {
            return;
        }
        if !frame.reference_ok {
            r.reference_gap_packets += 1;
            return;
        }
        r.eligible_ms += 20;
        r.peak = r.peak.max(isr_audio::measure_pcm_levels(pcm).1);
        if let Some(score) = tel.voice_score {
            r.fresh_scores += 1;
            let end_ms = (frame.sample + PACKET_SAMPLES as u64) / 16;
            if score.learned() {
                r.first_learned_only_ms.get_or_insert(end_ms);
            }
            if verdict.can_interrupt {
                r.first_auto_ms.get_or_insert(end_ms);
                if score.confirms(BargeInMode::Strict) {
                    r.first_strict_ms.get_or_insert(end_ms);
                }
            }
        }
    }
}

pub fn run(cfg: &IsrConfig, live: bool) -> Result<(), String> {
    let report = match (live, cfg.wav_input.as_deref()) {
        (true, None) if !cfg.no_audio && cfg.mic_device.is_none() => check_device(cfg)?,
        (false, Some(path)) => {
            let samples = ultra_frontend::read_audio_16k_mono(path).map_err(|e| e.to_string())?;
            let mut probe = Probe::new("processed_wav");
            for (i, packet) in samples.as_chunks::<PACKET_SAMPLES>().0.iter().enumerate() {
                probe.observe(
                    packet,
                    DuplexFrame {
                        sample: (i * PACKET_SAMPLES) as u64,
                        rendering: true,
                        reference_ok: true,
                        ..Default::default()
                    },
                    Some(1),
                );
            }
            probe.report
        }
        _ => {
            return Err(
                "bench-voice needs either --wav FILE or --live with default audio enabled".into(),
            )
        }
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    if report.fresh_scores == 0 || report.capture_drops != 0 {
        return Err("incomplete voice check, no eligible scores or capture dropped audio".into());
    }
    if let Some(ms) = report.rendered_ms {
        if report.peak == 0.0 || ms < 1000 || report.eligible_ms * 10 < ms * 9 {
            return Err(
                "inconclusive device check, silent input or insufficient render coverage".into(),
            );
        }
    }
    Ok(())
}

fn check_device(cfg: &IsrConfig) -> Result<Report, String> {
    if !cfg!(target_os = "macos") {
        return Err("the live voice check requires macOS".into());
    }
    eprintln!("Checking the default mic and playing up to five seconds of XSR. No recording. This check cannot verify speaker audibility.");
    let (mut pcm, rate, _) = crate::bench_interrupt::synthesize_reference(cfg)?;
    pcm.truncate(rate as usize * 5);
    let mut probe = Probe::new("voice_processing_io");
    let reference = Arc::new(RefPcmRing::new());
    let (mut capture, sink) =
        AudioSink::open_voice_processed(rate, Arc::new(RefEnergyRing::new()), reference.clone())?;
    let mut far = Vec::with_capacity(PACKET_SAMPLES);
    let started = Instant::now();
    let generation = sink.begin_turn();
    sink.set_gain(0.16);
    sink.push_pcm(generation, pcm);
    // No calibration of room level or source onset. Times below are elapsed
    // capture time, never interpreted as acoustic reaction latency.
    while started.elapsed() < Duration::from_secs(7) {
        match capture.poll()? {
            CapturePoll::Wait(delay) => std::thread::sleep(delay),
            CapturePoll::Eof => return Err("voice input ended".into()),
            CapturePoll::Packet(packet) => {
                let stats = reference.pop_aligned_with_stats(packet.pcm.len(), &mut far);
                let render = sink.render_snapshot();
                let active = sink.voice_render_active(packet.voice_render);
                let frame = DuplexFrame {
                    sample: packet.sample_offset,
                    rendering: sink.is_playing(),
                    reference_ok: stats.zero_padded == 0
                        && stats.dropped_overflow == 0
                        && !render.reference_lost,
                    ..Default::default()
                };
                probe.observe(&packet.pcm, frame, packet.voice_render.filter(|_| active));
                if !frame.rendering && render.rendered_frames > 0 {
                    break;
                }
            }
        }
    }
    probe.report.rendered_ms = Some(sink.turn_played_ms());
    probe.report.capture_drops = capture.dropped_chunks();
    sink.stop();
    Ok(probe.report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use isr_audio::BargeInSignal;

    // Synthetic threshold crossing, independent of external WAVs/devices.
    fn tone() -> Vec<i16> {
        (0..3200)
            .map(|i| {
                if i < 512 {
                    0
                } else {
                    ((i % 38) as i16 - 19) * if (i / 820) % 2 == 1 { 45 } else { 202 }
                }
            })
            .collect()
    }

    #[test]
    fn two_fresh_scores_pass_the_real_floor_with_clean_preroll() {
        let tone = tone();
        for mode in [
            BargeInMode::Auto,
            BargeInMode::Strict,
            BargeInMode::PushToTalk,
        ] {
            let mut p = Probe::new("test");
            p.detector.set_mode(mode);
            for (i, packet) in tone.as_chunks::<320>().0.iter().enumerate() {
                let (signal, _, verdict) = crate::orchestrator::processed_packet(
                    &mut p.detector,
                    &mut p.gate,
                    DuplexFrame {
                        sample: i as u64 * 320,
                        rendering: true,
                        reference_ok: true,
                        ..Default::default()
                    },
                    packet,
                    0.4,
                    Some(5),
                );
                assert!(!verdict.can_commit);
                if i == 9 && mode != BargeInMode::PushToTalk {
                    assert!(verdict.can_interrupt);
                    assert_eq!(
                        signal,
                        BargeInSignal::HardInterrupt {
                            preroll_pcm: tone.clone()
                        }
                    );
                } else {
                    assert!(!verdict.can_interrupt);
                    assert_eq!(signal, BargeInSignal::None);
                }
            }
        }
    }

    #[test]
    fn invalid_reference_chime_or_new_turn_never_reuses_votes() {
        let tone = tone();
        for event in 0..4 {
            let mut p = Probe::new("test");
            for (i, packet) in tone.as_chunks::<320>().0.iter().enumerate() {
                let frame = DuplexFrame {
                    sample: i as u64 * 320,
                    rendering: i != 8 || event != 0,
                    reference_ok: i != 8 || event != 1,
                    tail: true,
                    ..Default::default()
                };
                let generation = match (i, event) {
                    (8, 2) => None,
                    (8.., 3) => Some(2),
                    _ => Some(1),
                };
                p.observe(packet, frame, generation);
            }
            assert!(p.report.first_auto_ms.is_none());
            assert!(p.report.first_strict_ms.is_none());
        }
    }
}
