//! Deterministic open-speaker barge-in & NLMS AEC benchmark (`isr bench-interrupt`).
//!
//! 1. Synthesizes an assistant utterance using XSR INT8 while recording chunk alignment.
//! 2. Simulates a 32 ms delayed 3-tap room echo of the assistant's speaker output for 1.0 s
//!    (verifying zero false barge-in triggers and measuring NLMS AEC ERLE in dB).
//! 3. Mixes a real user interruption WAV onto the active room echo at t = 1.0 s, measuring
//!    SoftDuck latency, HardInterrupt latency, exact `spoken_prefix`, and JSR INT8 transcription
//!    of the interrupting utterance (including preserved pre-roll PCM).

use std::path::Path;

use isr_asr::{AsrModelDir, AsrStreamer};
use isr_audio::{measure_pcm_levels, BargeInDetector, BargeInSignal, NlmsAec, PACKET_SAMPLES};
use isr_core::{BargeInMode, IsrConfig};
use isr_tts::{AlignmentTracker, LeadingSilenceTrimmer};
use ultra_frontend::read_audio_16k_mono;
use uuid::Uuid;
use xsr_audio::{PolyphaseSincResampler, SAMPLE_RATE};
use xsr_engine::{ChunkSchedule, Isa, Precision, XsrEngine};

const ASSISTANT_SCRIPT: &str = "Sure, let me walk you through the entire architecture step by step so we do not miss any important details along the way while speaking.";
const ECHO_DELAY_SAMPLES: usize = 512; // 32 ms laptop speaker-to-mic delay
const ECHO_ONLY_MS: usize = 1_000;

pub(crate) fn synthesize_reference(
    cfg: &IsrConfig,
) -> Result<(Vec<i16>, u32, AlignmentTracker), String> {
    let xsr_dir = cfg
        .xsr_model_dir
        .as_deref()
        .ok_or("XSR model directory not found (pass --xsr-model DIR)")?;

    // 1. Synthesize assistant audio via XSR INT8 with chunk-level alignment tracking.
    let xsr = XsrEngine::load(xsr_dir, Isa::detect(), Precision::Int8, true)
        .map_err(|e| format!("failed to load XSR: {e}"))?;
    let tts_sr = xsr.sample_rate();
    let tts_hop = xsr.model.arch.vocos.effective_hop_samples();
    let schedule = ChunkSchedule::parse(&cfg.chunk_schedule)
        .unwrap_or_else(|_| ChunkSchedule::adaptive_default());
    let mut xsr_stream = xsr
        .create_stream_with_speed(
            cfg.speaker_id % xsr.model.arch.acoustic.num_speakers.max(1),
            schedule,
            cfg.tts_speed,
        )
        .map_err(|e| e.to_string())?;
    if cfg.trim_leading_silence {
        xsr_stream.set_max_lead_sil_ms(30);
    }

    let mut alignment = AlignmentTracker::new();
    let mut trimmer = LeadingSilenceTrimmer::new_with_rate(cfg.trim_leading_silence, tts_sr);
    let mut assistant_pcm_native = Vec::new();
    let mut pcm_tmp = Vec::with_capacity(16 * 4 * tts_hop + 256);
    let mut trimmed_tmp = Vec::with_capacity(16 * 4 * tts_hop + 512);
    let mut mel_tmp = Vec::with_capacity(16 * 4 * xsr.model.arch.acoustic.n_mels);
    for word in ASSISTANT_SCRIPT.split_inclusive(' ') {
        alignment.record_text_push(word.len());
        xsr_stream.push_text(word).map_err(|e| e.to_string())?;
        while xsr_stream
            .poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
            .is_some()
        {
            trimmer.process(&pcm_tmp, &mut trimmed_tmp);
            if !trimmed_tmp.is_empty() {
                alignment.record_audio_chunk(trimmed_tmp.len() as u64);
                assistant_pcm_native.extend_from_slice(&trimmed_tmp);
            }
        }
    }
    xsr_stream.finish_text().map_err(|e| e.to_string())?;
    while xsr_stream
        .poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
        .is_some()
    {
        trimmer.process(&pcm_tmp, &mut trimmed_tmp);
        if !trimmed_tmp.is_empty() {
            alignment.record_audio_chunk(trimmed_tmp.len() as u64);
            assistant_pcm_native.extend_from_slice(&trimmed_tmp);
        }
    }
    trimmer.flush(&mut trimmed_tmp);
    if !trimmed_tmp.is_empty() {
        alignment.record_audio_chunk(trimmed_tmp.len() as u64);
        assistant_pcm_native.extend_from_slice(&trimmed_tmp);
    }

    Ok((assistant_pcm_native, tts_sr, alignment))
}

pub fn run_bench_interrupt(cfg: IsrConfig, user_wav: &Path) -> Result<(), String> {
    let jsr_dir = cfg
        .jsr_model_dir
        .as_deref()
        .ok_or("JSR model directory not found (pass --jsr-model DIR)")?;
    let (assistant_pcm_native, tts_sr, alignment) = synthesize_reference(&cfg)?;
    // Resample TTS playback into the 16 kHz room/AEC simulation domain when running 24 kHz v2.
    let assistant_pcm: Vec<i16> = if tts_sr == SAMPLE_RATE {
        assistant_pcm_native
    } else {
        let mut rs = PolyphaseSincResampler::new(tts_sr, SAMPLE_RATE);
        let mut scratch = Vec::with_capacity(assistant_pcm_native.len());
        let mut out_f32 = Vec::with_capacity(
            (assistant_pcm_native.len() * SAMPLE_RATE as usize) / tts_sr as usize + 64,
        );
        rs.resample_i16(&assistant_pcm_native, &mut scratch, &mut out_f32);
        out_f32
            .into_iter()
            .map(|v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect()
    };

    if assistant_pcm.len() < 16_000 * 2 {
        return Err("synthesized assistant utterance too short for interruption bench".into());
    }

    // 2. Load real user interruption speech and trim leading silence so t=0 is actual speech onset.
    let raw_user = read_audio_16k_mono(user_wav)
        .map_err(|e| format!("failed to read {}: {e}", user_wav.display()))?;
    let speech_start = raw_user
        .chunks(PACKET_SAMPLES)
        .position(|c| measure_pcm_levels(c).0 >= 0.04)
        .unwrap_or(0)
        * PACKET_SAMPLES;
    let user_pcm = &raw_user[speech_start..];
    if user_pcm.len() < 16_000 {
        return Err("user interruption WAV has < 1s of active speech".into());
    }

    // 3. Simulate open-speaker 3-tap room echo of assistant PCM.
    let echo_pcm = simulate_room_echo(&assistant_pcm, ECHO_DELAY_SAMPLES);

    let mut aec = NlmsAec::new();
    let mut barge_in =
        BargeInDetector::new(BargeInMode::Auto, cfg.soft_duck_ms, cfg.hard_interrupt_ms);

    let echo_only_packets = ECHO_ONLY_MS / 20;
    let mut false_triggers = 0usize;
    let mut steady_mic_sq = 0.0f64;
    let mut steady_clean_sq = 0.0f64;
    let mut soft_duck_ms: Option<u64> = None;
    let mut hard_interrupt_ms: Option<u64> = None;
    let mut interrupted_sample: Option<u64> = None;
    let mut captured_preroll: Vec<i16> = Vec::new();
    let mut last_aec_delay_ms = 0.0f32;
    let mut gain = 1.0f32;
    let mut user_cursor = 0usize;

    let total_packets = (assistant_pcm.len() / PACKET_SAMPLES).min(echo_only_packets + 40);
    for pkt_idx in 0..total_packets {
        let off = pkt_idx * PACKET_SAMPLES;
        let far_raw = &assistant_pcm[off..off + PACKET_SAMPLES];
        let mut far_scaled = Vec::with_capacity(PACKET_SAMPLES);
        let mut mic = Vec::with_capacity(PACKET_SAMPLES);
        for i in 0..PACKET_SAMPLES {
            let f = (f32::from(far_raw[i]) * gain)
                .round()
                .clamp(-32768.0, 32767.0) as i16;
            far_scaled.push(f);
            let e = (f32::from(echo_pcm[off + i]) * gain)
                .round()
                .clamp(-32768.0, 32767.0) as i16;
            let u = if pkt_idx >= echo_only_packets && user_cursor + i < user_pcm.len() {
                // Boost slightly to represent close-talk user speaking over laptop speakers
                (f32::from(user_pcm[user_cursor + i]) * 1.15)
                    .round()
                    .clamp(-32768.0, 32767.0) as i16
            } else {
                0
            };
            mic.push((i32::from(e) + i32::from(u)).clamp(-32768, 32767) as i16);
        }
        if pkt_idx >= echo_only_packets {
            user_cursor += PACKET_SAMPLES;
        }

        let (clean, aec_st) = aec.process_block(&mic, &far_scaled, true);
        last_aec_delay_ms = aec_st.delay_ms;

        if pkt_idx >= 20 && pkt_idx < echo_only_packets {
            for (&m, &c) in mic.iter().zip(&clean) {
                steady_mic_sq += f64::from(m) * f64::from(m);
                steady_clean_sq += f64::from(c) * f64::from(c);
            }
        }

        let raw_ref_rms = measure_pcm_levels(&far_scaled).0;
        let eff_ref_rms = if aec_st.active && aec_st.erle_db > 0.0 {
            raw_ref_rms * 10.0f32.powf(-aec_st.erle_db.min(24.0) / 20.0)
        } else {
            raw_ref_rms
        };
        let (sig, _btel) = barge_in.process_packet(&clean, eff_ref_rms, true);

        if pkt_idx < echo_only_packets {
            if !matches!(sig, BargeInSignal::None) {
                false_triggers += 1;
            }
        } else {
            let elapsed_ms = ((pkt_idx - echo_only_packets + 1) * 20) as u64;
            match sig {
                BargeInSignal::SoftDuck => {
                    if soft_duck_ms.is_none() {
                        soft_duck_ms = Some(elapsed_ms);
                    }
                    gain = 0.10;
                }
                BargeInSignal::FalseAlarmResume => {
                    gain = 1.0;
                }
                BargeInSignal::HardInterrupt { preroll_pcm } => {
                    hard_interrupt_ms = Some(elapsed_ms);
                    interrupted_sample = Some((off + PACKET_SAMPLES) as u64);
                    captured_preroll = preroll_pcm;
                    break;
                }
                BargeInSignal::None => {}
            }
        }
    }

    let erle_db = 10.0 * ((steady_mic_sq + 1.0) / (steady_clean_sq + 1.0)).log10();
    let intr_samples = interrupted_sample.unwrap_or(0);
    let intr_samples_tts = (intr_samples * u64::from(tts_sr)) / u64::from(SAMPLE_RATE);
    let spoken_prefix = alignment.spoken_prefix(ASSISTANT_SCRIPT, intr_samples_tts);
    let unspoken_tail = ASSISTANT_SCRIPT
        .strip_prefix(&spoken_prefix)
        .unwrap_or("")
        .trim()
        .to_owned();

    // 4. Feed preserved pre-roll + continuation of interrupting user speech into JSR INT8 ASR!
    let md = AsrModelDir::resolve(jsr_dir)?;
    let mut asr = AsrStreamer::load(&md, cfg.asr_threads, cfg.hangover_ms)?;
    let mut interrupt_texts = Vec::new();
    let mut feed_asr = |pcm: &[i16]| -> Result<(), String> {
        for pkt in pcm.chunks(PACKET_SAMPLES) {
            for ev in asr.push_pcm(pkt, || Uuid::new_v4().to_string())? {
                if let isr_asr::AsrEvent::FastEndpoint { live_text, .. } = ev {
                    interrupt_texts.push(live_text);
                }
            }
        }
        Ok(())
    };
    feed_asr(&captured_preroll)?;
    let rem_end = (user_cursor + 16_000 * 3).min(user_pcm.len());
    if user_cursor < rem_end {
        feed_asr(&user_pcm[user_cursor..rem_end])?;
    }
    if let Some(isr_asr::AsrEvent::FastEndpoint { live_text, .. }) =
        asr.flush(|| Uuid::new_v4().to_string())?
    {
        interrupt_texts.push(live_text);
    }
    let interrupt_asr_text = interrupt_texts.join(" ");

    let pass = false_triggers == 0
        && erle_db >= 10.0
        && soft_duck_ms.is_some_and(|ms| ms <= 100)
        && hard_interrupt_ms.is_some_and(|ms| ms <= 340)
        && !interrupt_asr_text.trim().is_empty()
        && !spoken_prefix.is_empty()
        && !unspoken_tail.is_empty();

    let report = serde_json::json!({
        "pass": pass,
        "aec_steady_erle_db": (erle_db * 100.0).round() / 100.0,
        "aec_estimated_delay_ms": last_aec_delay_ms,
        "false_triggers_during_1s_echo": false_triggers,
        "soft_duck_latency_ms": soft_duck_ms,
        "hard_interrupt_latency_ms": hard_interrupt_ms,
        "tts_sample_rate_hz": tts_sr,
        "interrupted_at_audio_ms": (intr_samples * 1000) / u64::from(SAMPLE_RATE),
        "preroll_samples_preserved": captured_preroll.len(),
        "spoken_prefix": spoken_prefix,
        "unspoken_tail": unspoken_tail,
        "interrupt_asr_text": interrupt_asr_text,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report)
            .map_err(|e| format!("cannot encode JSON report: {e}"))?
    );
    if !pass {
        return Err("bench-interrupt gates did not pass".to_owned());
    }
    Ok(())
}

fn simulate_room_echo(far: &[i16], delay: usize) -> Vec<i16> {
    let mut echo = vec![0i16; far.len()];
    for i in 0..far.len() {
        let mut acc = 0.0f32;
        if i >= delay {
            acc += 0.40 * f32::from(far[i - delay]);
        }
        if i >= delay + 12 {
            acc -= 0.12 * f32::from(far[i - delay - 12]);
        }
        if i >= delay + 36 {
            acc += 0.05 * f32::from(far[i - delay - 36]);
        }
        echo[i] = acc.round().clamp(-32768.0, 32767.0) as i16;
    }
    echo
}
