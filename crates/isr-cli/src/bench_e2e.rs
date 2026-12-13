//! Reproducible single-clock M0–M8 End-to-End Speech-to-Speech benchmark (`isr bench-e2e`).
//!
//! Follows the milestone contract from the CPU Real-Time Speech-to-Speech Benchmark Survey:
//! - M0: Reference speech onset in input audio (10 ms RMS > audible_dbfs, -20 ms onset guard)
//! - M1: First nonempty partial lexical word emitted by streaming JSR ASR
//! - M2: Reference last speech-bearing sample in input audio (+20 ms coda guard)
//! - M3: End-of-turn decision (`AsrEvent::FastEndpoint`, includes `hangover_ms`)
//! - M4: Live transcript submitted to LLM after prompt preparation
//! - M5: First LLM token (`M4->M5_any` = TTFT-any; `M4->M5_ans` = TTFT-answer excl. `<think>`)
//! - M6: First speakable text handed to XSR (`M5_ans->M6` = chunking delay, ~0 ms streaming)
//! - M7: First PCM chunk emitted by XSR (`M6->M7` = TTS TTFA; `M5_ans->M7` = Picovoice FTTS)
//! - M8: First above-threshold 10 ms frame on a simulated gap-aware output clock.
//!   No audio device is opened. Driver, physical speaker and room delays are excluded.
//! - Headline: `M2->M8` Voice-to-Voice latency (+ `M2->M8_trimmed` with 20 ms pre-pad ablation)

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use isr_asr::{AsrEvent, AsrModelDir, AsrStreamer};
use isr_audio::{PACKET_SAMPLES, SAMPLE_RATE};
use isr_core::{ChatMessage, ChatRole, IsrConfig, JSR_PIN_REV, XSR_PIN_REV};
use isr_llm::{build_fast_messages, FastLlmClient, FastLlmMetrics, StreamDelta};
use isr_tts::LeadingSilenceTrimmer;
use serde::Serialize;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use ultra_frontend::read_audio_16k_mono;
use uuid::Uuid;
use xsr_engine::{ChunkSchedule, Isa, Precision, XsrEngine};

const FRAME_10MS_SAMPLES: usize = 160; // 10 ms at 16 kHz
const BOUNDARY_GUARD_SAMPLES: usize = 320; // 20 ms guard for unvoiced onset/coda consonants

#[derive(Debug, Clone)]
pub struct BenchE2eOptions {
    pub wav_files: Vec<PathBuf>,
    pub repeats: usize,
    pub paced: bool,
    pub audible_dbfs: f32,
    pub out_jsonl: Option<PathBuf>,
    pub out_md: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnE2eRecord {
    pub run_id: String,
    pub turn_index: usize,
    pub cache_phase: String,
    pub wav_file: String,
    pub paced: bool,
    pub hangover_ms: u32,
    pub tts_speed: f32,
    pub trim_leading_silence: bool,
    pub tts_trimmed_leading_ms: f64,
    pub audible_dbfs: f32,
    pub fast_model: String,
    pub enable_thinking: bool,
    pub max_tokens: u32,
    pub temperature: f32,
    pub speaker_id: usize,
    pub input_rate_hz: u32,
    pub output_rate_hz: u32,
    pub asr_threads: usize,
    pub jsr_rev: String,
    pub xsr_rev: String,
    pub input_audio_s: f64,
    pub speech_duration_s: f64,
    pub endpoint_via_flush: bool,
    pub premature_cutoff: bool,
    pub asr_text: String,
    pub llm_reply: String,
    pub terminal_status: String,

    // M0-M8 milestone intervals (ms)
    pub m0_to_m1_ms: Option<f64>,
    pub m0_to_m8_voice_to_voice_ms: Option<f64>,
    pub m2_to_m3_ms: f64,
    pub m3_to_m4_ms: Option<f64>,
    pub m2_to_m4_ms: Option<f64>,
    pub m4_to_m5_any_ms: Option<f64>,
    pub m4_to_m5_ans_ms: Option<f64>,
    pub m5_to_m6_ms: Option<f64>,
    pub m6_to_m7_ms: Option<f64>,
    pub m5_to_m7_ftts_ms: Option<f64>,
    pub m7_to_m8_leading_silence_ms: Option<f64>,
    pub m2_to_m7_first_pcm_ms: Option<f64>,
    pub m2_to_m8_voice_to_voice_ms: Option<f64>,
    pub m2_to_m8_trimmed_ms: Option<f64>,

    // Throughput, streaming health, and footprint
    pub asr_compute_ms: f64,
    pub asr_compute_rtf: f64,
    pub llm_total_ms: f64,
    pub llm_tokens: usize,
    pub llm_reasoning_tokens: usize,
    pub llm_prompt_tokens: Option<usize>,
    pub llm_decode_tok_s: f64,
    pub tts_compute_ms: f64,
    pub tts_compute_rtf: f64,
    pub tts_chunks: usize,
    pub tts_underrun_count: usize,
    pub tts_min_headroom_ms: Option<f64>,
    pub output_audio_s: f64,
    pub peak_rss_mb: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MetricSummary {
    pub n: usize,
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub mean: f64,
    pub min: f64,
    pub max: f64,
}

pub async fn run_bench_e2e(mut cfg: IsrConfig, opts: BenchE2eOptions) -> Result<(), String> {
    if !opts.audible_dbfs.is_finite() || !(-120.0..0.0).contains(&opts.audible_dbfs) {
        return Err("--audible-dbfs must be finite and in [-120, 0)".into());
    }
    if opts.wav_files.is_empty() {
        return Err("bench-e2e requires --wav FILE or --corpus DIR".into());
    }
    // Report and pad for the effective hangover used by AsrStreamer::load.
    cfg.hangover_ms = cfg.hangover_ms.clamp(160, 1500);
    let jsr_dir = cfg
        .jsr_model_dir
        .as_deref()
        .ok_or("JSR model directory not found (pass --jsr-model DIR)")?;
    let xsr_dir = cfg
        .xsr_model_dir
        .as_deref()
        .ok_or("XSR model directory not found (pass --xsr-model DIR)")?;

    let md = AsrModelDir::resolve(jsr_dir)?;
    let mut asr = AsrStreamer::load(&md, cfg.asr_threads, cfg.hangover_ms)?;
    let xsr = XsrEngine::load(xsr_dir, Isa::detect(), Precision::Int8, true)
        .map_err(|e| format!("failed to load XSR: {e}"))?;
    let fast_client = FastLlmClient::from_config(&cfg);
    let schedule = ChunkSchedule::parse(&cfg.chunk_schedule)
        .unwrap_or_else(|_| ChunkSchedule::adaptive_default());
    let speaker = cfg.speaker_id % xsr.model.arch.acoustic.num_speakers.max(1);
    let run_id = Uuid::new_v4().to_string();

    // Expand file list by repeats
    let mut queue: Vec<PathBuf> = Vec::with_capacity(opts.wav_files.len() * opts.repeats.max(1));
    for _ in 0..opts.repeats.max(1) {
        for p in &opts.wav_files {
            queue.push(p.clone());
        }
    }

    let mut jsonl_writer = match &opts.out_jsonl {
        Some(path) => {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
                }
            }
            let f =
                File::create(path).map_err(|e| format!("create jsonl {}: {e}", path.display()))?;
            Some(BufWriter::new(f))
        }
        None => None,
    };

    let mut records: Vec<TurnE2eRecord> = Vec::with_capacity(queue.len());
    let trail_pad_samples =
        ((cfg.hangover_ms as usize + 500) * SAMPLE_RATE as usize).div_ceil(1000);

    for (turn_idx, wav_path) in queue.iter().enumerate() {
        asr.reset_active();
        let raw_pcm = read_audio_16k_mono(wav_path)
            .map_err(|e| format!("failed to read {}: {e}", wav_path.display()))?;
        let (m0_sample, m2_sample) = detect_speech_bounds(&raw_pcm, opts.audible_dbfs);

        // Ensure enough trailing silence after M2 so the live endpointer triggers naturally.
        let mut padded_pcm = raw_pcm.clone();
        let trailing_have = padded_pcm.len().saturating_sub(m2_sample);
        if trailing_have < trail_pad_samples {
            padded_pcm.resize(m2_sample + trail_pad_samples, 0);
        }

        let input_audio_s = raw_pcm.len() as f64 / f64::from(SAMPLE_RATE);
        let speech_duration_s = m2_sample.saturating_sub(m0_sample) as f64 / f64::from(SAMPLE_RATE);

        let stream_start = Instant::now();
        // A paced file has known sample times. Packet delivery jitter and a
        // slow recognizer must count against latency, never move speech end.
        let sample_time = |n: usize| stream_start + samples_duration(n, SAMPLE_RATE);
        let mut t_m0 = opts.paced.then(|| sample_time(m0_sample));
        let mut t_m1: Option<Instant> = None;
        let mut t_m2 = opts.paced.then(|| sample_time(m2_sample));
        let mut t_m3: Option<Instant> = None;
        let mut asr_compute_ms = 0.0f64;
        let mut asr_text = String::new();
        let mut endpoint_via_flush = false;

        let mut samples_fed = 0usize;
        for pkt in padded_pcm.chunks(PACKET_SAMPLES) {
            let pkt_end = samples_fed + pkt.len();
            if opts.paced {
                let target = sample_time(pkt_end);
                let now = Instant::now();
                if target > now {
                    tokio::time::sleep(target - now).await;
                }
            }
            let now_pkt = Instant::now();
            if t_m0.is_none() && pkt_end >= m0_sample {
                t_m0 = Some(now_pkt);
            }
            if t_m2.is_none() && pkt_end >= m2_sample {
                t_m2 = Some(now_pkt);
            }
            samples_fed = pkt_end;

            let t_asr0 = Instant::now();
            let events = asr.push_pcm(pkt, || format!("e2e-{turn_idx}"))?;
            asr_compute_ms += t_asr0.elapsed().as_secs_f64() * 1000.0;

            for ev in events {
                match ev {
                    AsrEvent::Partial { text, .. } => {
                        if t_m1.is_none() && has_lexical_word(&text) {
                            t_m1 = Some(Instant::now());
                        }
                    }
                    AsrEvent::FastEndpoint { live_text, .. } => {
                        if t_m1.is_none() && has_lexical_word(&live_text) {
                            t_m1 = Some(Instant::now());
                        }
                        t_m3 = Some(Instant::now());
                        asr_text = live_text;
                    }
                }
            }
            if t_m3.is_some() {
                break;
            }
        }

        if t_m3.is_none() {
            endpoint_via_flush = true;
            let t_fl0 = Instant::now();
            if let Some(AsrEvent::FastEndpoint { live_text, .. }) =
                asr.flush(|| format!("e2e-{turn_idx}"))?
            {
                asr_text = live_text;
            }
            asr_compute_ms += t_fl0.elapsed().as_secs_f64() * 1000.0;
            t_m3 = Some(Instant::now());
        }

        let premature_cutoff = samples_fed < m2_sample;
        let t_m2_ref = t_m2.unwrap_or(stream_start);
        let t_m3_ref = t_m3.unwrap_or_else(Instant::now);

        // 2. Fast LLM -> XSR Dual-Streaming TTS on the same monotonic clock
        let tts_sr = xsr.sample_rate();
        let tts_hop = xsr.model.arch.vocos.effective_hop_samples();
        let mut xsr_stream = xsr
            .create_stream_with_speed(speaker, schedule.clone(), cfg.tts_speed)
            .map_err(|e| e.to_string())?;
        if cfg.trim_leading_silence {
            xsr_stream.set_max_lead_sil_ms(30);
        }
        let prompt_msgs =
            build_fast_messages(&[ChatMessage::new(ChatRole::User, &asr_text)], &[], 6);
        let (tx, mut rx) = mpsc::channel(64);
        let cancel = CancellationToken::new();
        let fast_bg = fast_client.clone();
        let t_m4 = Instant::now();
        // Do not synthesize a placeholder question when JSR failed.
        let mut terminal_status = if asr_text.trim().is_empty() {
            drop(tx);
            "empty_asr".to_owned()
        } else {
            tokio::spawn(async move {
                fast_bg.stream_chat(&prompt_msgs, false, cancel, tx).await;
            });
            "ok".to_owned()
        };

        let mut pcm_tmp = Vec::with_capacity(16 * 4 * tts_hop + 256);
        let mut trimmed_tmp = Vec::with_capacity(16 * 4 * tts_hop + 512);
        let mut mel_tmp = Vec::with_capacity(16 * 4 * xsr.model.arch.acoustic.n_mels);
        // Match the production trimmer. The analysis threshold must not
        // change the PCM stream under test.
        let mut trimmer = LeadingSilenceTrimmer::new_with_rate(cfg.trim_leading_silence, tts_sr);
        let mut out_pcm: Vec<i16> = Vec::new();
        let mut llm_reply = String::new();
        let mut llm_metrics = FastLlmMetrics::default();
        let mut received_done = false;

        let mut t_m5_ans: Option<Instant> = None;
        let mut t_m6: Option<Instant> = None;
        let mut tts_compute_ms = 0.0f64;
        let mut chunks = Vec::new();
        let mut emit_chunk = |chunk: &[i16], ready: Instant| {
            chunks.push((out_pcm.len(), ready));
            out_pcm.extend_from_slice(chunk);
        };

        let mut drain_xsr = |stream: &mut xsr_engine::XsrStream, compute_ms: &mut f64| loop {
            let t_c0 = Instant::now();
            let got = stream.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp);
            *compute_ms += t_c0.elapsed().as_secs_f64() * 1000.0;
            let Some(_) = got else {
                break;
            };
            if pcm_tmp.is_empty() {
                continue;
            }
            trimmer.process(&pcm_tmp, &mut trimmed_tmp);
            if !trimmed_tmp.is_empty() {
                emit_chunk(&trimmed_tmp, Instant::now());
            }
        };

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamDelta::Text(delta) => {
                    if t_m5_ans.is_none() && !delta.trim().is_empty() {
                        t_m5_ans = Some(Instant::now());
                    }
                    llm_reply.push_str(&delta);
                    if t_m6.is_none() && !delta.trim().is_empty() {
                        t_m6 = Some(Instant::now());
                    }
                    let t_p0 = Instant::now();
                    if let Err(e) = xsr_stream.push_text(&delta) {
                        terminal_status = format!("tts_push_error: {e}");
                        break;
                    }
                    tts_compute_ms += t_p0.elapsed().as_secs_f64() * 1000.0;
                    drain_xsr(&mut xsr_stream, &mut tts_compute_ms);
                }
                StreamDelta::Route(_) => {}
                StreamDelta::Done { metrics, .. } => {
                    received_done = true;
                    llm_metrics = metrics;
                    break;
                }
                StreamDelta::Error(e) => {
                    terminal_status = format!("llm_error: {e}");
                    break;
                }
            }
        }

        if !received_done && terminal_status == "ok" {
            terminal_status = "incomplete_stream".into();
        }
        if terminal_status == "ok" && t_m5_ans.is_none() {
            terminal_status = "no_spoken_answer".into();
        }
        if terminal_status == "ok" {
            let t_f0 = Instant::now();
            if let Err(e) = xsr_stream.finish_text() {
                terminal_status = format!("tts_finish_error: {e}");
            } else {
                tts_compute_ms += t_f0.elapsed().as_secs_f64() * 1000.0;
                drain_xsr(&mut xsr_stream, &mut tts_compute_ms);
            }
        }
        trimmer.flush(&mut trimmed_tmp);
        if !trimmed_tmp.is_empty() {
            emit_chunk(&trimmed_tmp, Instant::now());
        }
        let tts_trimmed_leading_ms = trimmer.trimmed_ms();

        let audible_sample_idx =
            find_first_audible_sample_at_rate(&out_pcm, opts.audible_dbfs, tts_sr);
        let output = simulate_playout(&chunks, out_pcm.len(), audible_sample_idx, tts_sr, 0);
        let t_m7 = chunks.first().map(|&(_, t)| t);
        let t_m8 = output.onset;
        let tts_chunks = chunks.len();
        if terminal_status == "ok" {
            terminal_status = match () {
                _ if premature_cutoff => "premature_cutoff",
                _ if out_pcm.is_empty() => "empty_audio",
                _ if t_m8.is_none() => "silent_audio",
                _ => "ok",
            }
            .to_owned();
        }

        // Compute exact M0-M8 milestone intervals (ms)
        let m0_to_m1_ms = match (t_m0, t_m1) {
            (Some(m0), Some(m1)) => Some(signed_ms(m1, m0)),
            _ => None,
        };
        let m2_to_m3_ms = signed_ms(t_m3_ref, t_m2_ref);
        let m3_to_m4_ms = (!asr_text.trim().is_empty()).then(|| signed_ms(t_m4, t_m3_ref));
        let m2_to_m4_ms = (!asr_text.trim().is_empty()).then(|| signed_ms(t_m4, t_m2_ref));

        let m4_to_m5_ans_ms = t_m5_ans.map(|t| signed_ms(t, t_m4));
        let m4_to_m5_any_ms = (llm_metrics.ttft_any_ms > 0.0).then_some(llm_metrics.ttft_any_ms);
        let m5_to_m6_ms = t_m5_ans.zip(t_m6).map(|(a, b)| signed_ms(b, a));
        let m6_to_m7_ms = t_m6.zip(t_m7).map(|(a, b)| signed_ms(b, a));
        let m5_to_m7_ftts_ms = t_m5_ans.zip(t_m7).map(|(a, b)| signed_ms(b, a));
        let m2_to_m7_first_pcm_ms = t_m7.map(|t| signed_ms(t, t_m2_ref));
        let m7_to_m8_leading_silence_ms = t_m7.zip(t_m8).map(|(a, b)| signed_ms(b, a));
        let m0_to_m8_voice_to_voice_ms = t_m0.zip(t_m8).map(|(a, b)| signed_ms(b, a));
        let m2_to_m8_voice_to_voice_ms = t_m8.map(|t| signed_ms(t, t_m2_ref));
        // Optional counterfactual. Keep at most 20 ms of silence and respect
        // when the first audible chunk becomes available.
        let m2_to_m8_trimmed_ms = audible_sample_idx.and_then(|idx| {
            let dropped = idx.saturating_sub(tts_sr as usize / 50);
            simulate_playout(&chunks, out_pcm.len(), Some(idx), tts_sr, dropped)
                .onset
                .map(|t| signed_ms(t, t_m2_ref))
        });

        let output_audio_s = out_pcm.len() as f64 / f64::from(tts_sr);
        let asr_compute_rtf = if input_audio_s > 0.0 {
            (asr_compute_ms / 1000.0) / input_audio_s
        } else {
            0.0
        };
        let tts_compute_rtf = if output_audio_s > 0.0 {
            (tts_compute_ms / 1000.0) / output_audio_s
        } else {
            0.0
        };

        let rec = TurnE2eRecord {
            run_id: run_id.clone(),
            turn_index: turn_idx,
            cache_phase: if turn_idx == 0 {
                "cold".to_owned()
            } else {
                "warm".to_owned()
            },
            wav_file: wav_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("audio.wav")
                .to_owned(),
            paced: opts.paced,
            hangover_ms: cfg.hangover_ms,
            tts_speed: cfg.tts_speed,
            trim_leading_silence: cfg.trim_leading_silence,
            tts_trimmed_leading_ms,
            audible_dbfs: opts.audible_dbfs,
            fast_model: fast_client.model_name().to_owned(),
            enable_thinking: cfg.enable_thinking,
            max_tokens: cfg.fast_max_tokens,
            temperature: cfg.fast_temperature,
            speaker_id: speaker,
            input_rate_hz: SAMPLE_RATE,
            output_rate_hz: tts_sr,
            asr_threads: cfg.asr_threads,
            jsr_rev: JSR_PIN_REV[..10].to_owned(),
            xsr_rev: XSR_PIN_REV[..10].to_owned(),
            input_audio_s,
            speech_duration_s,
            endpoint_via_flush,
            premature_cutoff,
            asr_text,
            llm_reply,
            terminal_status,
            m0_to_m1_ms,
            m0_to_m8_voice_to_voice_ms,
            m2_to_m3_ms,
            m3_to_m4_ms,
            m2_to_m4_ms,
            m4_to_m5_any_ms,
            m4_to_m5_ans_ms,
            m5_to_m6_ms,
            m6_to_m7_ms,
            m5_to_m7_ftts_ms,
            m7_to_m8_leading_silence_ms,
            m2_to_m7_first_pcm_ms,
            m2_to_m8_voice_to_voice_ms,
            m2_to_m8_trimmed_ms,
            asr_compute_ms,
            asr_compute_rtf,
            llm_total_ms: llm_metrics.total_ms,
            llm_tokens: llm_metrics.tokens,
            llm_reasoning_tokens: llm_metrics.reasoning_tokens,
            llm_prompt_tokens: llm_metrics.prompt_tokens,
            llm_decode_tok_s: llm_metrics.decode_tok_s,
            tts_compute_ms,
            tts_compute_rtf,
            tts_chunks,
            tts_underrun_count: output.underruns,
            tts_min_headroom_ms: output.min_headroom_ms,
            output_audio_s,
            peak_rss_mb: crate::power::peak_rss_mb(),
        };

        if let Some(w) = jsonl_writer.as_mut() {
            let line = serde_json::to_string(&rec).map_err(|e| e.to_string())?;
            writeln!(w, "{line}").map_err(|e| e.to_string())?;
            w.flush().map_err(|e| e.to_string())?;
        }
        records.push(rec);
    }

    // Keep first-request and failed timings visible in the raw records,
    // without ever presenting them as successful warm observations.
    let successful: Vec<_> = records
        .iter()
        .skip(1)
        .filter(|r| r.terminal_status == "ok")
        .collect();
    let sample_set = successful.as_slice();

    let md_table = format_markdown_report(&cfg, &opts, &records, sample_set);
    if let Some(md_path) = &opts.out_md {
        if let Some(parent) = md_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
            }
        }
        std::fs::write(md_path, &md_table)
            .map_err(|e| format!("write {}: {e}", md_path.display()))?;
    }

    let summary_json = build_summary_json(&cfg, &opts, &records, sample_set);
    println!("{md_table}");
    println!(
        "{}",
        serde_json::to_string_pretty(&summary_json)
            .map_err(|e| format!("cannot encode JSON report: {e}"))?
    );
    if !records.iter().any(|r| r.terminal_status == "ok") {
        return Err("no complete spoken replies, inspect terminal_status in --out-jsonl".into());
    }
    Ok(())
}

fn samples_duration(samples: usize, rate: u32) -> Duration {
    Duration::from_secs_f64(samples as f64 / f64::from(rate))
}

#[derive(Default)]
struct Playout {
    onset: Option<Instant>,
    underruns: usize,
    min_headroom_ms: Option<f64>,
}

/// Simulate a device that starts immediately, in sample order, with no
/// additional buffering. A starved queue resumes at the next chunk arrival.
fn simulate_playout(
    chunks: &[(usize, Instant)],
    total_samples: usize,
    onset: Option<usize>,
    rate: u32,
    dropped: usize,
) -> Playout {
    let mut out = Playout::default();
    let mut tail = None;
    for (i, &(start, ready)) in chunks.iter().enumerate() {
        let end = chunks.get(i + 1).map_or(total_samples, |x| x.0);
        let start = start.max(dropped);
        if start >= end {
            continue;
        }
        let mut playback = ready;
        if let Some(previous_end) = tail {
            let headroom = signed_ms(previous_end, ready);
            out.min_headroom_ms = Some(out.min_headroom_ms.map_or(headroom, |h| h.min(headroom)));
            if headroom < 0.0 {
                out.underruns += 1;
            }
            playback = previous_end.max(ready);
        }
        if let Some(idx) = onset.filter(|idx| (start..end).contains(idx)) {
            out.onset = Some(playback + samples_duration(idx - start, rate));
        }
        tail = Some(playback + samples_duration(end - start, rate));
    }
    out
}

fn signed_ms(later: Instant, earlier: Instant) -> f64 {
    if later >= earlier {
        later.duration_since(earlier).as_secs_f64() * 1000.0
    } else {
        -(earlier.duration_since(later).as_secs_f64() * 1000.0)
    }
}

/// Detect acoustic speech onset (`M0`) and speech end (`M2`) on 16 kHz mono PCM16.
pub fn detect_speech_bounds(pcm: &[i16], threshold_dbfs: f32) -> (usize, usize) {
    if pcm.is_empty() {
        return (0, 0);
    }
    let mut first_frame: Option<usize> = None;
    let mut last_frame: Option<usize> = None;
    for (fi, frame) in pcm.chunks(FRAME_10MS_SAMPLES).enumerate() {
        if frame_rms_dbfs(frame) > threshold_dbfs {
            if first_frame.is_none() {
                first_frame = Some(fi);
            }
            last_frame = Some(fi);
        }
    }
    match (first_frame, last_frame) {
        (Some(f0), Some(f1)) => {
            let m0 = (f0 * FRAME_10MS_SAMPLES).saturating_sub(BOUNDARY_GUARD_SAMPLES);
            let m2 = (((f1 + 1) * FRAME_10MS_SAMPLES) + BOUNDARY_GUARD_SAMPLES).min(pcm.len());
            (m0, m2)
        }
        _ => (0, pcm.len()),
    }
}

/// Find the sample index of the first 10 ms frame whose RMS exceeds `threshold_dbfs` at 16 kHz.
#[allow(dead_code)]
pub fn find_first_audible_sample(pcm: &[i16], threshold_dbfs: f32) -> Option<usize> {
    find_first_audible_sample_at_rate(pcm, threshold_dbfs, SAMPLE_RATE)
}

/// Find the sample index of the first 10 ms frame whose RMS exceeds `threshold_dbfs` at `sample_rate` Hz.
pub fn find_first_audible_sample_at_rate(
    pcm: &[i16],
    threshold_dbfs: f32,
    sample_rate: u32,
) -> Option<usize> {
    let frame_len = ((sample_rate as usize) / 100).max(1);
    for (fi, frame) in pcm.chunks(frame_len).enumerate() {
        if frame_rms_dbfs(frame) > threshold_dbfs {
            return Some(fi * frame_len);
        }
    }
    None
}

fn frame_rms_dbfs(frame: &[i16]) -> f32 {
    if frame.is_empty() {
        return -120.0;
    }
    let sum_sq: f64 = frame
        .iter()
        .map(|&s| {
            let v = f64::from(s) / 32768.0;
            v * v
        })
        .sum();
    let rms = (sum_sq / frame.len() as f64).sqrt() as f32;
    20.0 * rms.max(1e-6).log10()
}

fn has_lexical_word(text: &str) -> bool {
    text.split_whitespace()
        .any(|tok| tok.chars().any(|c| c.is_ascii_alphanumeric()))
}

fn summarize(values: &[f64]) -> Option<MetricSummary> {
    if values.is_empty() {
        return None;
    }
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let mean = s.iter().sum::<f64>() / s.len() as f64;
    Some(MetricSummary {
        n: s.len(),
        p50: percentile(&s, 50.0),
        p90: percentile(&s, 90.0),
        p95: percentile(&s, 95.0),
        p99: percentile(&s, 99.0),
        mean,
        min: s[0],
        max: s[s.len() - 1],
    })
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (p / 100.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn build_summary_json(
    cfg: &IsrConfig,
    opts: &BenchE2eOptions,
    all: &[TurnE2eRecord],
    warm: &[&TurnE2eRecord],
) -> serde_json::Value {
    let m0_m1: Vec<f64> = warm.iter().filter_map(|r| r.m0_to_m1_ms).collect();
    let m2_m3: Vec<f64> = warm.iter().map(|r| r.m2_to_m3_ms).collect();
    let m3_m4: Vec<f64> = warm.iter().filter_map(|r| r.m3_to_m4_ms).collect();
    let m2_m4: Vec<f64> = warm.iter().filter_map(|r| r.m2_to_m4_ms).collect();
    let m4_m5_any: Vec<f64> = warm.iter().filter_map(|r| r.m4_to_m5_any_ms).collect();
    let m4_m5_ans: Vec<f64> = warm.iter().filter_map(|r| r.m4_to_m5_ans_ms).collect();
    let m5_m6: Vec<f64> = warm.iter().filter_map(|r| r.m5_to_m6_ms).collect();
    let m6_m7: Vec<f64> = warm.iter().filter_map(|r| r.m6_to_m7_ms).collect();
    let ftts: Vec<f64> = warm.iter().filter_map(|r| r.m5_to_m7_ftts_ms).collect();
    let m7_m8: Vec<f64> = warm
        .iter()
        .filter_map(|r| r.m7_to_m8_leading_silence_ms)
        .collect();
    let m2_m7: Vec<f64> = warm
        .iter()
        .filter_map(|r| r.m2_to_m7_first_pcm_ms)
        .collect();
    let m0_m8: Vec<f64> = warm
        .iter()
        .filter_map(|r| r.m0_to_m8_voice_to_voice_ms)
        .collect();
    let m2_m8: Vec<f64> = warm
        .iter()
        .filter_map(|r| r.m2_to_m8_voice_to_voice_ms)
        .collect();
    let m2_m8_trim: Vec<f64> = warm.iter().filter_map(|r| r.m2_to_m8_trimmed_ms).collect();
    let asr_rtf: Vec<f64> = warm.iter().map(|r| r.asr_compute_rtf).collect();
    let tts_rtf: Vec<f64> = warm.iter().map(|r| r.tts_compute_rtf).collect();
    let dec_tps: Vec<f64> = warm
        .iter()
        .map(|r| r.llm_decode_tok_s)
        .filter(|&v| v > 0.0)
        .collect();

    let total_underruns: usize = warm.iter().map(|r| r.tts_underrun_count).sum();
    let premature_cutoffs: usize = all.iter().filter(|r| r.premature_cutoff).count();
    let premature_cutoff_rate_pct = if all.is_empty() {
        0.0
    } else {
        (premature_cutoffs as f64 / all.len() as f64) * 100.0
    };
    let failed_turns: usize = all
        .iter()
        .filter(|r| r.terminal_status != "ok" && !r.premature_cutoff)
        .count();
    let peak_rss = all.iter().filter_map(|r| r.peak_rss_mb).reduce(f64::max);

    serde_json::json!({
        "config": {
            "fast_model": cfg.fast_model,
            "enable_thinking": cfg.enable_thinking,
            "max_tokens": cfg.fast_max_tokens,
            "temperature": cfg.fast_temperature,
            "input_rate_hz": SAMPLE_RATE,
            "output_rate_hz": all.first().map(|r| r.output_rate_hz),
            "chunk_schedule": cfg.chunk_schedule,
            "speaker_id": all.first().map(|r| r.speaker_id),
            "fast_backend": format!("{:?}", cfg.fast_backend),
            "tts_speed": cfg.tts_speed,
            "trim_leading_silence": cfg.trim_leading_silence,
            "hangover_ms": cfg.hangover_ms,
            "asr_threads": cfg.asr_threads,
            "paced": opts.paced,
            "audible_dbfs": opts.audible_dbfs,
            "total_turns": all.len(),
            "warm_clean_turns": warm.len(),
            "premature_cutoffs": premature_cutoffs,
            "premature_cutoff_rate_pct": premature_cutoff_rate_pct,
            "failed_turns": failed_turns,
            "warm_without_audible_output": all.iter().skip(1).filter(|r| r.m2_to_m8_voice_to_voice_ms.is_none()).count(),
            "total_tts_underruns": total_underruns,
            "peak_rss_mb": peak_rss,
        },
        "cold_turn_0": all.first(),
        "warm_milestones_ms": {
            "m0_to_m1_first_partial": summarize(&m0_m1),
            "m2_to_m3_endpoint": summarize(&m2_m3),
            "m3_to_m4_asr_final": summarize(&m3_m4),
            "m2_to_m4_ttfs": summarize(&m2_m4),
            "m4_to_m5_ttft_any": summarize(&m4_m5_any),
            "m4_to_m5_ttft_answer": summarize(&m4_m5_ans),
            "m5_to_m6_first_clause": summarize(&m5_m6),
            "m6_to_m7_tts_ttfa": summarize(&m6_m7),
            "m5_to_m7_picovoice_ftts": summarize(&ftts),
            "m7_to_m8_leading_silence": summarize(&m7_m8),
            "m2_to_m7_first_pcm": summarize(&m2_m7),
            "m0_to_m8_voice_to_voice": summarize(&m0_m8),
            "m2_to_m8_voice_to_voice": summarize(&m2_m8),
            "m2_to_m8_trimmed_20ms": summarize(&m2_m8_trim),
        },
        "warm_throughput": {
            "asr_compute_rtf": summarize(&asr_rtf),
            "tts_compute_rtf": summarize(&tts_rtf),
            "llm_decode_tok_s": summarize(&dec_tps),
        }
    })
}

fn format_markdown_report(
    cfg: &IsrConfig,
    opts: &BenchE2eOptions,
    all: &[TurnE2eRecord],
    warm: &[&TurnE2eRecord],
) -> String {
    let row = |name: &str, vals: Vec<f64>, note: &str| -> String {
        let Some(s) = summarize(&vals) else {
            return format!("| {name} | — | — | — | — | {note} |\n");
        };
        format!(
            "| {name} | {:.1} | {:.1} | {:.1} | {:.1} | {note} |\n",
            s.p50, s.p90, s.p95, s.p99
        )
    };
    let premature_cutoffs: usize = all.iter().filter(|r| r.premature_cutoff).count();
    let premature_pct = if all.is_empty() {
        0.0
    } else {
        (premature_cutoffs as f64 / all.len() as f64) * 100.0
    };
    let mut out = String::new();
    if let Some(first) = all.first() {
        let time = first
            .m2_to_m8_voice_to_voice_ms
            .map_or_else(|| "unavailable".to_string(), |ms| format!("{ms:.1} ms"));
        out.push_str(&format!("First request ({}), speech end to simulated reply {time}. The table excludes this request and failed turns.\n\n", first.terminal_status));
    }
    out.push_str(&format!(
        "### ISR E2E M0–M8 Benchmark (`{}` | speed={:.2}× | trim={} | hangover={}ms | paced={} | warm clean n={}/{} | premature cutoffs={}/{} ({:.1}%))\n\n",
        cfg.fast_model,
        cfg.tts_speed,
        if cfg.trim_leading_silence { "20ms" } else { "off" },
        cfg.hangover_ms,
        opts.paced,
        warm.len(),
        all.len().saturating_sub(1),
        premature_cutoffs,
        all.len(),
        premature_pct,
    ));
    let missing = all
        .iter()
        .skip(1)
        .filter(|r| r.m2_to_m8_voice_to_voice_ms.is_none())
        .count();
    out.push_str(&format!(
        "Thinking enabled = {}. Output budget = {} tokens. Warm requests with no audible output = {}. Playback excludes hardware delay.\n\n",
        cfg.enable_thinking, cfg.fast_max_tokens, missing
    ));
    out.push_str("| Milestone Interval | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | Notes |\n");
    out.push_str("|---|---:|---:|---:|---:|---|\n");
    out.push_str(&row(
        "M0 -> M1 (ASR first partial word)",
        warm.iter().filter_map(|r| r.m0_to_m1_ms).collect(),
        &format!("JSR INT8 with {} thread(s)", cfg.asr_threads),
    ));
    out.push_str(&row(
        "M2 -> M3 (End-of-turn decided)",
        warm.iter().map(|r| r.m2_to_m3_ms).collect(),
        &format!("hangover={} ms + chunk boundary", cfg.hangover_ms),
    ));
    out.push_str(&row(
        "M3 -> M4 (Prepare request)",
        warm.iter().filter_map(|r| r.m3_to_m4_ms).collect(),
        "XSR setup and prompt preparation",
    ));
    out.push_str(&row(
        "M2 -> M4 (Submit request)",
        warm.iter().filter_map(|r| r.m2_to_m4_ms).collect(),
        "Speech end to LLM submission",
    ));
    out.push_str(&row(
        "M4 -> M5_any (LLM TTFT-any)",
        warm.iter().filter_map(|r| r.m4_to_m5_any_ms).collect(),
        "First SSE token",
    ));
    out.push_str(&row(
        "M4 -> M5_ans (LLM TTFT-answer)",
        warm.iter().filter_map(|r| r.m4_to_m5_ans_ms).collect(),
        "First visible spoken token",
    ));
    out.push_str(&row(
        "M5 -> M6 (First speakable text -> TTS)",
        warm.iter().filter_map(|r| r.m5_to_m6_ms).collect(),
        "Direct token streaming into XSR",
    ));
    out.push_str(&row(
        "M6 -> M7 (TTS TTFA-ready, first PCM)",
        warm.iter().filter_map(|r| r.m6_to_m7_ms).collect(),
        &format!("XSR INT8 @ {:.2}×", cfg.tts_speed),
    ));
    out.push_str(&row(
        "M5 -> M7 (Picovoice FTTS)",
        warm.iter().filter_map(|r| r.m5_to_m7_ftts_ms).collect(),
        "First LLM answer token -> first PCM",
    ));
    out.push_str(&row(
        "M7 -> M8 (Leading silence and playout gaps)",
        warm.iter()
            .filter_map(|r| r.m7_to_m8_leading_silence_ms)
            .collect(),
        &format!("First 10 ms frame > {:.0} dBFS", opts.audible_dbfs),
    ));
    out.push_str(&row(
        "M2 -> M7 (First PCM ready)",
        warm.iter()
            .filter_map(|r| r.m2_to_m7_first_pcm_ms)
            .collect(),
        "Comparable to PCM-ready benchmarks",
    ));
    out.push_str(&row(
        "**M0 -> M8 (Speech start to reply)**",
        warm.iter()
            .filter_map(|r| r.m0_to_m8_voice_to_voice_ms)
            .collect(),
        "Simulated output, excludes hardware",
    ));
    out.push_str(&row(
        "**M2 -> M8 (Speech end to reply)**",
        warm.iter()
            .filter_map(|r| r.m2_to_m8_voice_to_voice_ms)
            .collect(),
        "Simulated output including endpointing and leading silence",
    ));
    out.push_str(&row(
        "**M2 -> M8_trimmed (20 ms pre-pad)**",
        warm.iter().filter_map(|r| r.m2_to_m8_trimmed_ms).collect(),
        "Counterfactual with up to 20 ms of leading silence",
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_speech_bounds_and_audible_onset_work() {
        // 200 ms silence + 300 ms tone + 200 ms silence at 16 kHz
        let mut pcm = vec![0i16; 3200];
        for i in 0..4800 {
            let v = ((i as f32 * 0.15).sin() * 12_000.0) as i16;
            pcm.push(v);
        }
        pcm.extend(vec![0i16; 3200]);

        let (m0, m2) = detect_speech_bounds(&pcm, -40.0);
        // 3200 - 320 guard = 2880; 8000 + 320 guard = 8320
        assert_eq!(m0, 2880);
        assert_eq!(m2, 8320);

        let aud = find_first_audible_sample(&pcm, -40.0).expect("audible onset");
        assert_eq!(aud, 3200);
    }

    #[test]
    fn sample_clock_distinguishes_input_and_output_rates() {
        assert_eq!(
            samples_duration(1600, SAMPLE_RATE),
            Duration::from_millis(100)
        );
        let mut pcm = vec![0; 480];
        pcm.extend([12_000; 480]);
        assert_eq!(
            find_first_audible_sample_at_rate(&pcm, -40.0, 48_000),
            Some(480)
        );
        // A late second chunk delays the audible frame by another 15 ms.
        let t = Instant::now();
        let chunks = [
            (0, t),
            (480, t + Duration::from_millis(25)),
            (1440, t + Duration::from_millis(35)),
        ];
        let out = simulate_playout(&chunks, 1920, Some(960), 48_000, 0);
        assert_eq!(out.onset, Some(t + Duration::from_millis(35)));
        assert_eq!(out.underruns, 1);
        assert_eq!(out.min_headroom_ms, Some(-15.0));
        let queued = simulate_playout(&chunks, 1920, Some(1440), 48_000, 0);
        assert_eq!(queued.onset, Some(t + Duration::from_millis(45)));
        let trimmed = simulate_playout(&chunks, 1920, Some(960), 48_000, 960);
        assert_eq!(trimmed.onset, Some(t + Duration::from_millis(25)));
    }

    #[test]
    fn no_observations_do_not_create_zero_time_replies() {
        assert!(summarize(&[]).is_none());
        let onset = find_first_audible_sample_at_rate(&[0; 1000], -40.0, 48_000);
        assert!(onset.is_none());
        let out = simulate_playout(&[(0, Instant::now())], 1000, onset, 48_000, 0);
        assert!(out.onset.is_none());
        assert!(out.min_headroom_ms.is_none());
    }

    #[test]
    fn percentile_summary_is_accurate() {
        let vals = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        let s = summarize(&vals).expect("five samples");
        assert_eq!(s.n, 5);
        assert!((s.p50 - 30.0).abs() < 1e-6);
        assert!((s.min - 10.0).abs() < 1e-6);
        assert!((s.max - 50.0).abs() < 1e-6);
        assert!((s.mean - 30.0).abs() < 1e-6);
    }
}
