//! End-to-end automated pipeline benchmark: WAV -> JSR ASR -> Fast LLM -> XSR TTS -> WAV + Teacher QA.

use std::path::Path;
use std::time::Instant;

use isr_asr::{AsrModelDir, AsrStreamer};
use isr_core::{ChatMessage, ChatRole, DatasetEntry, IsrConfig, LatencyStats, TurnRecord};
use isr_llm::{build_fast_messages, FastLlmClient, StreamDelta};
use isr_teacher::{DatasetStore, TeacherClient};
use isr_tts::LeadingSilenceTrimmer;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use ultra_frontend::read_audio_16k_mono;
use uuid::Uuid;
use xsr_audio::{write_wav_pcm16, SAMPLE_RATE};
use xsr_engine::{ChunkSchedule, Isa, Precision, XsrEngine};

pub async fn run_bench(
    cfg: IsrConfig,
    wav_in: &Path,
    out_wav: Option<&Path>,
    export_dir: Option<&Path>,
) -> Result<(), String> {
    let jsr_dir = cfg
        .jsr_model_dir
        .as_deref()
        .ok_or("JSR model directory not found (pass --jsr-model DIR)")?;
    let xsr_dir = cfg
        .xsr_model_dir
        .as_deref()
        .ok_or("XSR model directory not found (pass --xsr-model DIR)")?;

    let pcm = read_audio_16k_mono(wav_in)
        .map_err(|e| format!("failed to read {}: {e}", wav_in.display()))?;
    let audio_s = pcm.len() as f64 / f64::from(SAMPLE_RATE);

    // 1. JSR Streaming ASR
    let md = AsrModelDir::resolve(jsr_dir)?;
    let mut asr = AsrStreamer::load(&md, cfg.asr_threads, cfg.hangover_ms)?;
    let t_asr0 = Instant::now();
    let mut transcripts = Vec::new();
    for pkt in pcm.chunks(isr_audio::PACKET_SAMPLES) {
        for ev in asr.push_pcm(pkt, || Uuid::new_v4().to_string())? {
            if let isr_asr::AsrEvent::FastEndpoint { live_text, .. } = ev {
                transcripts.push(live_text);
            }
        }
    }
    if let Some(isr_asr::AsrEvent::FastEndpoint { live_text, .. }) =
        asr.flush(|| Uuid::new_v4().to_string())?
    {
        transcripts.push(live_text);
    }
    let asr_ms = t_asr0.elapsed().as_secs_f64() * 1000.0;
    let user_text = if transcripts.is_empty() {
        "Hello, can you hear me?".to_owned()
    } else {
        transcripts.join(" ")
    };

    // 2. Fast LLM Streaming -> XSR Dual-Streaming TTS
    let fast_client = FastLlmClient::from_config(&cfg);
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

    let prompt_msgs = build_fast_messages(&[ChatMessage::new(ChatRole::User, &user_text)], &[], 6);
    let (tx, mut rx) = mpsc::channel(64);
    let cancel = CancellationToken::new();
    let t_turn0 = Instant::now();
    let fast_bg = fast_client.clone();
    let msgs_bg = prompt_msgs.clone();
    tokio::spawn(async move {
        fast_bg.stream_chat(&msgs_bg, false, cancel, tx).await;
    });

    let mut out_pcm = Vec::new();
    let mut pcm_tmp = Vec::with_capacity(16 * 4 * tts_hop + 256);
    let mut trimmed_tmp = Vec::with_capacity(16 * 4 * tts_hop + 512);
    let mut mel_tmp = Vec::with_capacity(16 * 4 * xsr.model.arch.acoustic.n_mels);
    let mut trimmer = LeadingSilenceTrimmer::new_with_rate(cfg.trim_leading_silence, tts_sr);
    let mut full_reply = String::new();
    let mut ttfa_ms = 0.0f64;
    let mut e2e_ms = 0.0f64;
    let mut llm_metrics = isr_llm::FastLlmMetrics::default();
    let mut first_text_at: Option<Instant> = None;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamDelta::Text(delta) => {
                if first_text_at.is_none() {
                    first_text_at = Some(Instant::now());
                }
                full_reply.push_str(&delta);
                xsr_stream.push_text(&delta).map_err(|e| e.to_string())?;
                while xsr_stream
                    .poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
                    .is_some()
                {
                    trimmer.process(&pcm_tmp, &mut trimmed_tmp);
                    if !trimmed_tmp.is_empty() {
                        if ttfa_ms == 0.0 {
                            ttfa_ms = first_text_at
                                .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                                .unwrap_or(0.0);
                            e2e_ms = t_turn0.elapsed().as_secs_f64() * 1000.0;
                        }
                        out_pcm.extend_from_slice(&trimmed_tmp);
                    }
                }
            }
            StreamDelta::Route(_) => {}
            StreamDelta::Done { metrics, .. } => {
                llm_metrics = metrics;
                break;
            }
            StreamDelta::Error(e) => return Err(e),
        }
    }
    xsr_stream.finish_text().map_err(|e| e.to_string())?;
    while xsr_stream
        .poll_chunk_into(&mut pcm_tmp, &mut mel_tmp)
        .is_some()
    {
        trimmer.process(&pcm_tmp, &mut trimmed_tmp);
        if !trimmed_tmp.is_empty() {
            if ttfa_ms == 0.0 {
                ttfa_ms = first_text_at
                    .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);
                e2e_ms = t_turn0.elapsed().as_secs_f64() * 1000.0;
            }
            out_pcm.extend_from_slice(&trimmed_tmp);
        }
    }
    trimmer.flush(&mut trimmed_tmp);
    if !trimmed_tmp.is_empty() {
        out_pcm.extend_from_slice(&trimmed_tmp);
    }

    if let Some(wav_path) = out_wav {
        write_wav_pcm16(wav_path, tts_sr, &out_pcm).map_err(|e| e.to_string())?;
    }

    // 3. Teacher Review + Dataset Persistence
    let turn_id = Uuid::new_v4().to_string();
    let record = TurnRecord::new(
        turn_id,
        "bench-session".into(),
        user_text.clone(),
        prompt_msgs,
        vec![],
        fast_client.model_name().to_owned(),
        full_reply.clone(),
        full_reply.clone(),
        false,
        None,
        None,
        LatencyStats {
            asr_live_ms: asr_ms,
            asr_commit_ms: None,
            llm_ttft_ms: llm_metrics.ttft_ms,
            llm_total_ms: llm_metrics.total_ms,
            llm_tokens: llm_metrics.tokens,
            tts_ttfa_ms: ttfa_ms,
            e2e_speech_to_audio_ms: e2e_ms,
        },
    );

    let store = DatasetStore::open(&cfg.data_dir)?;
    store.append(&DatasetEntry::Turn(Box::new(record.clone())))?;
    let teacher = TeacherClient::from_config(&cfg);
    let review = teacher.review_turn(&record).await?;
    if let Some(rev) = &review {
        store.append(&DatasetEntry::TeacherReview(Box::new(rev.clone())))?;
    }
    if let Some(edir) = export_dir {
        let sum = crate::training::export_dataset(
            &isr_tape::TapeStore::open(&cfg.data_dir)?,
            &store,
            edir,
        )?;
        println!(
            "Exported dataset -> {} (SFT train={}, valid={}, DPO={})",
            edir.display(),
            sum.sft_train_rows,
            sum.sft_valid_rows,
            sum.dpo_preference_rows
        );
    }

    let out_audio_s = out_pcm.len() as f64 / f64::from(tts_sr);
    let report = serde_json::json!({
        "input_wav": wav_in.display().to_string(),
        "input_audio_s": audio_s,
        "asr_text": user_text,
        "asr_ms": asr_ms,
        "fast_model": fast_client.model_name(),
        "fast_reply": full_reply,
        "llm_ttft_ms": llm_metrics.ttft_ms,
        "llm_total_ms": llm_metrics.total_ms,
        "tts_speed": cfg.tts_speed,
        "tts_sample_rate_hz": tts_sr,
        "tts_ttfa_ms": ttfa_ms,
        "e2e_turn_to_first_audio_ms": e2e_ms,
        "output_audio_s": out_audio_s,
        "teacher_reviewed": review.is_some(),
        "teacher_ideal": review.as_ref().map(|r| &r.ideal_response),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report)
            .map_err(|e| format!("cannot encode JSON report: {e}"))?
    );
    Ok(())
}
