//! Fast conversational streaming ASR over JSR's `CommitPassSession` + async background commit pass.

use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crossbeam_channel::{bounded, Receiver, Sender};
use isr_core::AsrWordInfo;
use ultra_engine::commit::{
    run_commit_pcm_traced_words, CommitConfig, CommitLmConfig, CommitPassSession, CommitSnapshot,
    DEFAULT_MAX_PCM_SAMPLES, DEFAULT_SAMPLE_RATE,
};
use ultra_engine::{Engine, Isa, LmConfig, Model, NgramLm, Precision, Workspace};

use crate::model::AsrModelDir;

const SAMPLES_PER_ENC_FRAME: u64 = 640;
const PREROLL_MS: usize = 300;
const LIVE_CHUNK: usize = 4;
/// Minimum blank JSR chunk (160 ms) required before sub-chunk 20 ms acoustic hangover can fire.
const MIN_SILENT_CHUNK_SAMPLES: u64 = (LIVE_CHUNK as u64) * SAMPLES_PER_ENC_FRAME;
/// Acoustic silence threshold for sub-chunk 20 ms hangover progression.
const QUIET_PACKET_DBFS: f32 = -42.0;
const LIVE_BEAM: usize = 12;
const LIVE_BEAM_MARGIN: f32 = 4.0;
const LIVE_BLANK_PENALTY: f32 = 0.24;
const LIVE_LM_WEIGHT: f32 = 0.70;
const LIVE_LODR_WEIGHT: f32 = 0.50;
const STREAM_COMMIT_CHUNK: usize = 16;
const COMMIT_BEAM: usize = 16;
const TAIL_PAD_MS: usize = 320;
const LM_SCALE: f32 = 0.80;
const LODR_SCALE: f32 = 0.60;

#[derive(Debug, Clone)]
pub struct CommitRefinement {
    pub turn_id: String,
    pub commit_text: String,
    pub words: Vec<AsrWordInfo>,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct AcousticEvidence {
    pub start: u64,
    pub end: u64,
    pub phones: String,
    pub pcm: Vec<i16>,
}

#[derive(Debug, Clone)]
pub enum AsrEvent {
    /// Provisional live hypothesis updated (~160 ms cadence).
    Partial { text: String, live_ms: f64 },
    /// Conversational endpoint reached — fires immediately with live text (0 ms wait for commit!).
    FastEndpoint {
        evidence: AcousticEvidence,
        turn_id: String,
        live_text: String,
        live_ms: f64,
    },
}

struct CommitJob {
    turn_id: String,
    snapshot: CommitSnapshot,
}

pub struct AsrStreamer {
    sess: CommitPassSession,
    retain_pcm: bool,
    model: Arc<Model>,
    vocabulary: Vec<String>,
    hangover_samples: u64,
    preroll_keep: usize,
    idle_clip_start: Option<u64>,
    last_tokens_len: usize,
    last_enc_frames: usize,
    last_hyp: String,
    speech_armed: bool,
    trailing_blank: u64,
    quiet_since_chunk: u64,
    commit_tx: Option<Sender<CommitJob>>,
    commit_rx: Receiver<CommitRefinement>,
    refiner_handle: Option<JoinHandle<()>>,
}

impl AsrStreamer {
    pub fn load(model_dir: &AsrModelDir, threads: usize, hangover_ms: u32) -> Result<Self, String> {
        let model =
            Arc::new(Model::load(&model_dir.root, true).map_err(|e| {
                format!("failed to load JSR model {}: {e}", model_dir.root.display())
            })?);
        if model.int8_prepared.is_none() {
            return Err(format!(
                "JSR bundle {} has no weights.int8.safetensors (INT8 bundle required)",
                model_dir.root.display()
            ));
        }

        let mut live = Engine::new(Arc::clone(&model), Isa::detect(), Precision::Int8)
            .map_err(|e| e.to_string())?
            .with_gemm_threads(threads.max(1))
            .with_max_chunks(1)
            .with_beam(LIVE_BEAM)
            .with_beam_max_symbols(1)
            .with_beam_margin(LIVE_BEAM_MARGIN)
            .with_kv_int8(false)
            .with_endpoint_reset(0, 0)
            .with_live_only(false)
            .with_tail_pad_samples(0)
            .with_chunk(LIVE_CHUNK)
            .map_err(|e| e.to_string())?;

        if let Some(lm_path) = &model_dir.live_lm {
            let lm = Arc::new(
                NgramLm::load(lm_path)
                    .map_err(|e| format!("failed to load live LM {}: {e}", lm_path.display()))?,
            );
            live = live
                .with_lm(
                    lm,
                    LmConfig {
                        lm_weight: LIVE_LM_WEIGHT,
                        lodr_weight: LIVE_LODR_WEIGHT,
                        blank_penalty: LIVE_BLANK_PENALTY,
                    },
                )
                .map_err(|e| e.to_string())?;
        }

        let cfg = CommitConfig {
            commit_chunk: STREAM_COMMIT_CHUNK,
            tail_pad_samples: TAIL_PAD_MS * DEFAULT_SAMPLE_RATE / 1000,
            max_pcm_samples: DEFAULT_MAX_PCM_SAMPLES,
            beam_size: COMMIT_BEAM,
            ctc_weight: 0.0,
            mbr_enabled: false,
            mbr_temp: 1.0,
            rms_norm: true,
        };

        let mut sess = CommitPassSession::with_stream_id(live, cfg, "isr", "isr-jsr-v6")
            .map_err(|e| e.to_string())?;

        if let Some(final_lm_path) = &model_dir.final_lm {
            let clm =
                CommitLmConfig::from_file(final_lm_path, COMMIT_BEAM, LM_SCALE, LODR_SCALE, 0.0, 1)
                    .map_err(|e| {
                        format!("failed to load commit LM {}: {e}", final_lm_path.display())
                    })?;
            sess = sess.with_commit_lm(Some(clm)).map_err(|e| e.to_string())?;
        }
        // JSR v6.2.0 low-power optimization: live token confidences are unused on the live path
        // (word confidences are computed off-path during the async commit pass).
        sess.set_token_confidence(false);

        // Background commit refiner thread (completely off the real-time voice path).
        let refiner_engine = sess.commit_engine().clone().with_gemm_threads(1);
        let (job_tx, job_rx) = bounded::<CommitJob>(16);
        let (res_tx, res_rx) = bounded::<CommitRefinement>(16);
        let refiner_handle = thread::spawn(move || {
            let mut ws = Workspace::default();
            while let Ok(job) = job_rx.recv() {
                if job.snapshot.pcm_truncated || job.snapshot.pcm.is_empty() {
                    continue;
                }
                let t0 = Instant::now();
                if let Ok((committed, _trace, words)) = run_commit_pcm_traced_words(
                    &refiner_engine,
                    cfg,
                    &job.snapshot.provisional,
                    &job.snapshot.pcm,
                    &mut ws,
                    true,
                ) {
                    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let text = committed.trim().to_owned();
                    if !text.is_empty() {
                        let word_infos = words
                            .into_iter()
                            .map(|w| AsrWordInfo {
                                word: w.word,
                                confidence: w.confidence,
                            })
                            .collect();
                        let _ = res_tx.try_send(CommitRefinement {
                            turn_id: job.turn_id,
                            commit_text: text,
                            words: word_infos,
                            latency_ms,
                        });
                    }
                }
            }
        });

        let preroll = (PREROLL_MS * DEFAULT_SAMPLE_RATE).div_ceil(1000);
        let clamped_ms = u64::from(hangover_ms.clamp(160, 1_500));
        Ok(Self {
            sess,
            model,
            retain_pcm: false,
            vocabulary: Vec::new(),
            hangover_samples: (clamped_ms * DEFAULT_SAMPLE_RATE as u64).div_ceil(1000),
            preroll_keep: (preroll + 8 * SAMPLES_PER_ENC_FRAME as usize).min(cfg.max_pcm_samples),
            idle_clip_start: None,
            last_tokens_len: 0,
            last_enc_frames: 0,
            last_hyp: String::new(),
            speech_armed: false,
            trailing_blank: 0,
            quiet_since_chunk: 0,
            commit_tx: Some(job_tx),
            commit_rx: res_rx,
            refiner_handle: Some(refiner_handle),
        })
    }

    pub fn set_hangover_ms(&mut self, ms: u32) {
        let clamped = u64::from(ms.clamp(160, 1_500));
        self.hangover_samples = (clamped * DEFAULT_SAMPLE_RATE as u64).div_ceil(1000);
    }

    pub fn reset_active(&mut self) {
        self.sess.reset_segment();
        self.reset_tracking();
    }

    fn reset_tracking(&mut self) {
        self.idle_clip_start = None;
        self.last_tokens_len = 0;
        self.last_enc_frames = 0;
        self.speech_armed = false;
        self.trailing_blank = 0;
        self.quiet_since_chunk = 0;
        self.last_hyp.clear();
    }

    pub fn poll_commit_refinement(&self) -> Option<CommitRefinement> {
        self.commit_rx.try_recv().ok()
    }

    /// Feed 16 kHz mono PCM16 packets and emit live partials / fast conversational endpoints.
    pub fn push_pcm<F>(&mut self, pcm: &[i16], mut next_turn_id: F) -> Result<Vec<AsrEvent>, String>
    where
        F: FnMut() -> String,
    {
        let mut out = Vec::new();
        let t0 = Instant::now();
        let steps = self.sess.accept_i16_live(pcm).map_err(|e| e.to_string())?;
        let live_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if steps == 0 {
            if self.speech_armed && self.trailing_blank >= MIN_SILENT_CHUNK_SAMPLES {
                if packet_is_quiet(pcm) {
                    self.quiet_since_chunk =
                        self.quiet_since_chunk.saturating_add(pcm.len() as u64);
                    if should_fire_subchunk_hangover(
                        self.speech_armed,
                        self.trailing_blank,
                        self.quiet_since_chunk,
                        self.hangover_samples,
                    ) {
                        if let Some(ev) = self.fire_endpoint(next_turn_id(), live_ms)? {
                            out.push(ev);
                        }
                    }
                } else {
                    self.quiet_since_chunk = 0;
                }
            }
            return Ok(out);
        }

        self.quiet_since_chunk = 0;

        let (cur_tok, cur_frames, _, _) = self.sess.live_progress();
        let delta_frames = cur_frames.saturating_sub(self.last_enc_frames);
        self.last_enc_frames = cur_frames;
        let prog = self.sess.last_decode_progress();

        if prog.has_activity() || cur_tok != self.last_tokens_len {
            self.last_tokens_len = cur_tok;
            self.speech_armed = true;
            self.trailing_blank = 0;
            let hyp = self.sess.provisional_text();
            if hyp != self.last_hyp {
                self.last_hyp.clone_from(&hyp);
                if !hyp.trim().is_empty() {
                    out.push(AsrEvent::Partial { text: hyp, live_ms });
                }
            }
        } else if self.speech_armed && delta_frames > 0 {
            self.trailing_blank += delta_frames as u64 * SAMPLES_PER_ENC_FRAME;
            if self.trailing_blank >= self.hangover_samples {
                if let Some(ev) = self.fire_endpoint(next_turn_id(), live_ms)? {
                    out.push(ev);
                }
            }
        } else if !self.speech_armed {
            let reset_live = cur_frames >= 100; // >= 4s silence

            // JSR drops the oldest PCM here without moving segment_sample_range().0.
            // Remember the actual trim even across live-stream resets during long pauses.
            let (start, end) = self.sess.segment_sample_range();
            let retained_start = end.saturating_sub(self.preroll_keep as u64);
            if retained_start > start {
                self.idle_clip_start = Some(retained_start);
            }
            self.sess.trim_idle_pcm(self.preroll_keep, reset_live);
            if reset_live {
                self.last_tokens_len = 0;
                self.last_enc_frames = 0;
            }
        }

        Ok(out)
    }

    /// Flush any open speech segment (e.g. at EOF of WAV file or manual end-of-turn).
    pub fn flush<F>(&mut self, mut next_turn_id: F) -> Result<Option<AsrEvent>, String>
    where
        F: FnMut() -> String,
    {
        let (s0, s1) = self.sess.segment_sample_range();
        if s1 > s0 && (self.speech_armed || !self.last_hyp.trim().is_empty()) {
            self.fire_endpoint(next_turn_id(), 0.0)
        } else {
            Ok(None)
        }
    }

    pub fn capture_evidence(&mut self, audio: bool, phones: bool) {
        self.retain_pcm = audio;
        self.sess.set_phonemes_enabled(phones);
    }

    pub fn bias_projects(&mut self, names: Vec<String>) -> Result<(), String> {
        if names != self.vocabulary {
            let phrases: Vec<_> = names.iter().map(|n| (n.clone(), 1.0)).collect();
            let bias = if phrases.is_empty() {
                None
            } else {
                Some(Arc::new(
                    ultra_engine::lm::ContextBiasTrie::from_phrases(&self.model, &phrases)
                        .map_err(|e| e.to_string())?,
                ))
            };
            self.sess.set_context_bias(bias);
            self.vocabulary = names;
        }
        Ok(())
    }

    fn fire_endpoint(&mut self, turn_id: String, live_ms: f64) -> Result<Option<AsrEvent>, String> {
        let phones = self.sess.live_phones();
        let snapshot = self
            .sess
            .take_commit_snapshot()
            .map_err(|e| e.to_string())?;
        let clip_start = snapshot_clip_start(&snapshot, self.idle_clip_start);
        self.reset_tracking();
        let live_text = snapshot.provisional.trim().to_owned();
        if live_text.is_empty() {
            return Ok(None);
        }
        let evidence = AcousticEvidence {
            start: clip_start.unwrap_or(snapshot.start_sample),
            end: snapshot.end_sample,
            phones,
            pcm: if self.retain_pcm && clip_start.is_some() {
                snapshot.pcm.clone()
            } else {
                vec![]
            },
        };
        if let Some(tx) = &self.commit_tx {
            let _ = tx.try_send(CommitJob {
                turn_id: turn_id.clone(),
                snapshot,
            });
        }
        Ok(Some(AsrEvent::FastEndpoint {
            evidence,
            turn_id,
            live_text,
            live_ms,
        }))
    }
}

/// Fresh evidence must match the start observed at the last idle trim. A bounded-buffer
/// truncation is a different event and must never be presented as a complete clip.
fn snapshot_clip_start(snapshot: &CommitSnapshot, idle_start: Option<u64>) -> Option<u64> {
    if snapshot.pcm_truncated || snapshot.pcm.is_empty() {
        return None;
    }
    let start = snapshot.end_sample.checked_sub(snapshot.pcm.len() as u64)?;
    (start >= snapshot.start_sample && start == idle_start.unwrap_or(snapshot.start_sample))
        .then_some(start)
}

/// Validate a stored PCM extent after checking its digest and whole-sample byte length.
/// Older ISR stored JSR's pre-trim start. With 20 ms packets, idle trims ran on
/// 2,560-sample decode boundaries and kept 9,920 samples. Only that specific
/// missing-prefix pattern can be recovered from the old metadata.
pub fn verified_clip_start(start: u64, end: u64, pcm_samples: u64) -> Option<u64> {
    if pcm_samples == 0 || pcm_samples > DEFAULT_MAX_PCM_SAMPLES as u64 {
        return None;
    }
    let retained_start = end.checked_sub(pcm_samples)?;
    let missing = retained_start.checked_sub(start)?;
    if missing == 0 {
        return Some(start);
    }
    // Freeze the old geometry even if future live stream settings change.
    const LEGACY_KEEP: u64 = 9_920; // 300 ms at 16 kHz plus 8 encoder frames
    const LEGACY_CHUNK: u64 = 2_560; // 4 × 640 samples
    let trim_at = missing.checked_add(LEGACY_KEEP)?;
    (pcm_samples >= LEGACY_KEEP && trim_at.is_multiple_of(LEGACY_CHUNK)).then_some(retained_start)
}

impl Drop for AsrStreamer {
    fn drop(&mut self) {
        self.commit_tx.take();
        if let Some(h) = self.refiner_handle.take() {
            let _ = h.join();
        }
    }
}

pub use isr_core::is_echo_overlap;

fn packet_is_quiet(pcm: &[i16]) -> bool {
    if pcm.is_empty() {
        return true;
    }
    let sum_sq: f64 = pcm
        .iter()
        .map(|&s| {
            let v = f64::from(s) / 32768.0;
            v * v
        })
        .sum();
    let rms = (sum_sq / pcm.len() as f64).sqrt() as f32;
    let dbfs = 20.0 * rms.max(1e-6).log10();
    dbfs <= QUIET_PACKET_DBFS
}

#[inline]
fn should_fire_subchunk_hangover(
    speech_armed: bool,
    trailing_blank: u64,
    quiet_since_chunk: u64,
    hangover_samples: u64,
) -> bool {
    speech_armed
        && trailing_blank >= MIN_SILENT_CHUNK_SAMPLES
        && trailing_blank.saturating_add(quiet_since_chunk) >= hangover_samples
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_requires_a_matching_idle_trim_and_rejects_truncation() {
        let mut snapshot = CommitSnapshot {
            provisional: String::new(),
            pcm: vec![0; 16_000],
            pcm_truncated: false,
            start_sample: 37,
            end_sample: 37 + 16_000,
            forced_advances: 0,
        };
        assert_eq!(snapshot_clip_start(&snapshot, None), Some(37));
        snapshot.end_sample += 5_440;
        let trimmed = Some(37 + 5_440);
        assert_eq!(snapshot_clip_start(&snapshot, trimmed), trimmed);
        assert_eq!(snapshot_clip_start(&snapshot, None), None);
        assert_eq!(snapshot_clip_start(&snapshot, Some(38 + 5_440)), None);
        snapshot.pcm_truncated = true;
        assert_eq!(snapshot_clip_start(&snapshot, trimmed), None);
    }

    #[test]
    fn stored_clips_require_exact_length_or_the_jsr_idle_trim_pattern() {
        assert_eq!(verified_clip_start(38, 42, 4), Some(38));
        for missing in [320, 2_880, 5_440, 10_560, 13_120, 64_320] {
            assert_eq!(
                verified_clip_start(37, 37 + missing + 16_000, 16_000),
                Some(37 + missing)
            );
        }
        for (start, end, samples) in [
            (0, 4, 3),
            (37, 37, 0),
            (100, 99, 1),
            (37, 42, 6),
            (0, 16_001, 16_000),
            (0, 16_320, 16_001),
            (0, 5_444, 4),
            (0, 640_321, 640_001),
            (0, u64::MAX, 16_000),
        ] {
            assert_eq!(verified_clip_start(start, end, samples), None);
        }
    }

    #[test]
    fn subchunk_hangover_fires_at_20ms_resolution_after_first_silent_chunk() {
        let hangover_200 = 3_200; // 200 ms at 16 kHz
                                  // Cannot fire before at least one 160 ms silent chunk has decoded.
        assert!(!should_fire_subchunk_hangover(true, 0, 3_200, hangover_200));
        // After 1 silent chunk (2560) + 1 quiet 20ms packet (320) = 2880 < 3200
        assert!(!should_fire_subchunk_hangover(
            true,
            2_560,
            320,
            hangover_200
        ));
        // After 1 silent chunk (2560) + 2 quiet 20ms packets (640) = 3200 >= 3200 -> fires!
        assert!(should_fire_subchunk_hangover(
            true,
            2_560,
            640,
            hangover_200
        ));

        let quiet = vec![0i16; 320];
        let loud = vec![8_000i16; 320];
        assert!(packet_is_quiet(&quiet));
        assert!(!packet_is_quiet(&loud));
    }

    #[test]
    fn echo_overlap_rejects_self_bleed_and_accepts_interruption() {
        let spoken = "The weather in San Francisco today is sunny and around sixty eight degrees.";
        assert!(is_echo_overlap("san francisco today is sunny", spoken));
        assert!(!is_echo_overlap(
            "wait stop tell me about New York instead",
            spoken
        ));
        assert!(!is_echo_overlap("hold on", spoken));
    }
}
