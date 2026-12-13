//! Forensic interruption telemetry logger & analyzer (`isr.interrupt/v1`).
//!
//! Records a zero-blocking append-only JSONL stream of every barge-in transition
//! (`soft_duck`, `false_alarm_resume`, `hard_interrupt_vad`, `hard_interrupt_asr`,
//! `hard_interrupt_manual`, `hard_interrupt_typed`), complete with:
//! - Rolling 1.5 s (75 x 20 ms) frame-by-frame acoustic/AEC/VAD timeline
//! - Pre-computed acoustic coupling ratio (`mic_rms / ref_rms`), AEC ERLE/NCC/delay lock,
//!   and `RefPcmRing` queue-depth / overflow / underrun counters
//! - Post-interrupt next-turn ASR echo-overlap classification (`likely_self_echo` vs user speech)
//! - Optional 2.0 s synchronized 16 kHz mono WAV snapshots (`mic`, `far`, `clean`) on hard interrupts.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use chrono::{DateTime, Utc};
use isr_asr::is_echo_overlap;
use isr_audio::{AecStats, BargeInTelemetry, RefPopStats, SAMPLE_RATE};
use isr_core::{BargeInMode, TurnState};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub const INTERRUPT_SCHEMA_VERSION: &str = "isr.interrupt/v1";
/// Rolling frame trace capacity: 75 x 20 ms = 1.5 seconds preceding each interruption event.
const FRAME_TRACE_CAP: usize = 75;
/// Rolling WAV snapshot capacity: 2.0 seconds @ 16 kHz mono PCM16.
const WAV_RING_SAMPLES: usize = (SAMPLE_RATE as usize) * 2;
/// Maximum number of hard-interrupt WAV sets (3 WAVs per set) kept on disk.
const MAX_WAV_SETS_ON_DISK: usize = 30;
/// Window after a hard interrupt during which the next ASR endpoint is linked for echo analysis.
const POST_INTERRUPT_LINK_WINDOW_MS: u64 = 4_000;

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        -1.0
    }
}

#[inline]
fn round4(v: f32) -> f32 {
    let s = sanitize_f32(v);
    (s * 10_000.0).round() / 10_000.0
}

#[inline]
fn round2(v: f32) -> f32 {
    let s = sanitize_f32(v);
    (s * 100.0).round() / 100.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptEventKind {
    SoftDuck,
    FalseAlarmResume,
    HardInterruptVad,
    HardInterruptAsr,
    HardInterruptManual,
    HardInterruptTyped,
}

impl InterruptEventKind {
    pub fn is_hard(self) -> bool {
        matches!(
            self,
            Self::HardInterruptVad
                | Self::HardInterruptAsr
                | Self::HardInterruptManual
                | Self::HardInterruptTyped
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SoftDuck => "soft_duck",
            Self::FalseAlarmResume => "false_alarm",
            Self::HardInterruptVad => "hard_vad",
            Self::HardInterruptAsr => "hard_asr",
            Self::HardInterruptManual => "hard_manual",
            Self::HardInterruptTyped => "hard_typed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EchoClassification {
    LikelySelfEcho,
    PossibleEchoOrShort,
    LikelyUserSpeech,
}

impl EchoClassification {
    pub fn label(self) -> &'static str {
        match self {
            Self::LikelySelfEcho => "SELF-ECHO",
            Self::PossibleEchoOrShort => "AMBIGUOUS",
            Self::LikelyUserSpeech => "USER",
        }
    }
}

/// One 20 ms capture packet snapshot of the full acoustic + AEC + barge-in pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameTrace {
    pub rel_ms: i64,
    pub turn_played_ms: u64,
    pub assistant_speaking: bool,
    pub sink_playing: bool,
    pub tts_synth_done: bool,
    pub sink_gain: f32,
    pub raw_mic_rms: f32,
    pub raw_mic_peak: f32,
    pub clean_mic_rms: f32,
    pub far_pcm_rms: f32,
    pub raw_ref_rms: f32,
    pub eff_ref_rms: f32,
    pub pred_echo_rms: f32,
    pub aec_active: bool,
    pub aec_erle_db: f32,
    pub aec_inst_erle_db: f32,
    pub aec_delay_ms: f32,
    pub aec_delay_locked: bool,
    pub aec_best_ncc: f32,
    pub aec_adapted_frames: u32,
    pub aec_double_talk: bool,
    pub aec_dtd_trigger: bool,
    pub aec_echo_gain_est: f32,
    pub ref_ring_queued: usize,
    pub ref_ring_dropped: usize,
    pub ref_ring_zero_padded: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_score: Option<isr_audio::second_speaker::SpeechScore>,
    pub vad_prob: f32,
    pub vad_thresh: f32,
    pub required_rms: f32,
    pub speech_active: bool,
    pub soft_ducking: bool,
    pub consec_speech: u32,
    pub consec_silence: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WindowSummary {
    pub frame_count: usize,
    pub speaking_frame_count: usize,
    pub sink_playing_frame_count: usize,
    pub peak_raw_mic_rms: f32,
    pub median_raw_mic_rms: f32,
    pub median_clean_mic_rms: f32,
    pub median_raw_ref_rms: f32,
    pub median_mic_to_ref_ratio: f32,
    pub median_aec_erle_db: f32,
    pub max_aec_ncc: f32,
    pub pct_delay_locked: f32,
    pub total_ref_dropped: usize,
    pub total_ref_zero_padded: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterruptWavPaths {
    pub mic_wav: String,
    pub far_wav: String,
    pub clean_wav: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InterruptLogEntry {
    SessionStart {
        schema: String,
        session_id: String,
        timestamp_utc: DateTime<Utc>,
        barge_in_mode: BargeInMode,
        soft_duck_ms: u32,
        hard_interrupt_ms: u32,
        hangover_ms: u32,
        tts_speed: f32,
        speaker_id: usize,
        trim_leading_silence: bool,
        mic_label: String,
        sink_label: String,
        fast_model: String,
        wav_dump_enabled: bool,
        wav_dir: Option<String>,
    },
    InterruptEvent {
        schema: String,
        interrupt_id: String,
        session_id: String,
        turn_id: Option<String>,
        timestamp_utc: DateTime<Utc>,
        session_elapsed_ms: u64,
        event_kind: InterruptEventKind,
        barge_in_mode: BargeInMode,
        turn_state_before: TurnState,
        assistant_speaking: bool,
        sink_playing: bool,
        tts_synth_done: bool,
        llm_done: bool,
        sink_gain: f32,
        turn_played_ms: u64,
        ms_since_turn_endpoint: Option<u64>,
        ms_since_first_audio: Option<u64>,
        ms_since_soft_duck: Option<u64>,
        preroll_samples: usize,
        asr_confirm_partial: Option<String>,
        asr_confirm_echo_overlap: Option<bool>,
        assistant_spoken_prefix: String,
        assistant_full_response: String,
        trigger_frame: Option<Box<FrameTrace>>,
        window_summary: Box<WindowSummary>,
        wav_paths: Option<Box<InterruptWavPaths>>,
        frames: Vec<FrameTrace>,
    },
    PostInterruptTranscript {
        schema: String,
        interrupt_id: String,
        session_id: String,
        prev_turn_id: Option<String>,
        new_turn_id: String,
        timestamp_utc: DateTime<Utc>,
        ms_after_interrupt: u64,
        next_asr_live: String,
        prev_spoken_prefix: String,
        prev_full_response: String,
        echo_overlap_spoken: bool,
        echo_overlap_full: bool,
        word_overlap_ratio: f32,
        classification: EchoClassification,
    },
    TurnCompleteSummary {
        schema: String,
        session_id: String,
        turn_id: String,
        timestamp_utc: DateTime<Utc>,
        played_ms: u64,
        soft_duck_count: u32,
        false_alarm_resume_count: u32,
        spoken_text: String,
        window_summary: WindowSummary,
    },
}

/// Metadata supplied by `VoiceOrchestrator` when recording an interruption transition.
pub struct InterruptContext<'a> {
    pub turn_id: Option<&'a str>,
    pub event_kind: InterruptEventKind,
    pub barge_in_mode: BargeInMode,
    pub turn_state_before: TurnState,
    pub assistant_speaking: bool,
    pub sink_playing: bool,
    pub tts_synth_done: bool,
    pub llm_done: bool,
    pub sink_gain: f32,
    pub turn_played_ms: u64,
    pub ms_since_turn_endpoint: Option<u64>,
    pub ms_since_first_audio: Option<u64>,
    pub preroll_samples: usize,
    pub asr_confirm_partial: Option<&'a str>,
    pub asr_confirm_echo_overlap: Option<bool>,
    pub assistant_spoken_prefix: &'a str,
    pub assistant_full_response: &'a str,
}

/// Input packet telemetry pushed once per 20 ms audio packet.
pub struct PacketObservation<'a> {
    pub raw_mic_pcm: &'a [i16],
    pub far_end_pcm: &'a [i16],
    pub clean_mic_pcm: &'a [i16],
    pub raw_mic_rms: f32,
    pub raw_mic_peak: f32,
    pub raw_ref_rms: f32,
    pub eff_ref_rms: f32,
    pub aec_stats: AecStats,
    pub ref_pop: RefPopStats,
    pub barge_tel: BargeInTelemetry,
    pub assistant_speaking: bool,
    pub sink_playing: bool,
    pub tts_synth_done: bool,
    pub sink_gain: f32,
    pub turn_played_ms: u64,
}

/// Configuration snapshot logged at session start.
pub struct SessionLogMeta {
    pub session_id: String,
    pub barge_in_mode: BargeInMode,
    pub soft_duck_ms: u32,
    pub hard_interrupt_ms: u32,
    pub hangover_ms: u32,
    pub tts_speed: f32,
    pub speaker_id: usize,
    pub trim_leading_silence: bool,
    pub mic_label: String,
    pub sink_label: String,
    pub fast_model: String,
}

struct PendingHardInterrupt {
    interrupt_id: String,
    prev_turn_id: Option<String>,
    at: Instant,
    prev_spoken_prefix: String,
    prev_full_response: String,
}

enum WriterCmd {
    Entry(Box<InterruptLogEntry>),
    WavDump {
        base_name: String,
        mic: Vec<i16>,
        far: Vec<i16>,
        clean: Vec<i16>,
    },
    Shutdown,
}

/// Non-blocking forensic interruption logger owned by `VoiceOrchestrator`.
pub struct InterruptLogger {
    session_id: String,
    session_started: Instant,
    log_path: PathBuf,
    wav_dir: Option<PathBuf>,
    tx: SyncSender<WriterCmd>,
    worker: Option<JoinHandle<()>>,
    frames: VecDeque<(Instant, FrameTrace)>,
    mic_ring: VecDeque<i16>,
    far_ring: VecDeque<i16>,
    clean_ring: VecDeque<i16>,
    last_soft_duck_at: Option<Instant>,
    turn_soft_ducks: u32,
    turn_false_alarms: u32,
    pending_hard: Option<PendingHardInterrupt>,
    dropped_writes: u64,
}

impl InterruptLogger {
    pub fn open(
        log_path: PathBuf,
        wav_dir: Option<PathBuf>,
        meta: SessionLogMeta,
    ) -> Result<Self, String> {
        if let Some(parent) = log_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create interrupt log dir {}: {e}", parent.display()))?;
        }
        if let Some(wd) = &wav_dir {
            fs::create_dir_all(wd)
                .map_err(|e| format!("create interrupt wav dir {}: {e}", wd.display()))?;
        }

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| format!("open interrupt log {}: {e}", log_path.display()))?;

        let (tx, rx) = sync_channel::<WriterCmd>(256);
        let wav_dir_bg = wav_dir.clone();
        let worker = thread::Builder::new()
            .name("isr-int-log".into())
            .spawn(move || {
                let mut writer = BufWriter::new(file);
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        WriterCmd::Entry(entry) => {
                            if let Ok(line) = serde_json::to_string(&*entry) {
                                let _ = writeln!(writer, "{line}");
                                let _ = writer.flush();
                            }
                        }
                        WriterCmd::WavDump {
                            base_name,
                            mic,
                            far,
                            clean,
                        } => {
                            if let Some(dir) = &wav_dir_bg {
                                let _ = write_pcm16_wav(
                                    &dir.join(format!("{base_name}_mic.wav")),
                                    &mic,
                                    SAMPLE_RATE,
                                );
                                let _ = write_pcm16_wav(
                                    &dir.join(format!("{base_name}_far.wav")),
                                    &far,
                                    SAMPLE_RATE,
                                );
                                let _ = write_pcm16_wav(
                                    &dir.join(format!("{base_name}_clean.wav")),
                                    &clean,
                                    SAMPLE_RATE,
                                );
                                prune_old_wav_sets(dir, MAX_WAV_SETS_ON_DISK);
                            }
                        }
                        WriterCmd::Shutdown => {
                            let _ = writer.flush();
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("spawn interrupt log writer: {e}"))?;

        let session_id = meta.session_id.clone();
        let logger = Self {
            session_id: session_id.clone(),
            session_started: Instant::now(),
            log_path,
            wav_dir: wav_dir.clone(),
            tx,
            worker: Some(worker),
            frames: VecDeque::with_capacity(FRAME_TRACE_CAP + 4),
            mic_ring: VecDeque::with_capacity(WAV_RING_SAMPLES + 512),
            far_ring: VecDeque::with_capacity(WAV_RING_SAMPLES + 512),
            clean_ring: VecDeque::with_capacity(WAV_RING_SAMPLES + 512),
            last_soft_duck_at: None,
            turn_soft_ducks: 0,
            turn_false_alarms: 0,
            pending_hard: None,
            dropped_writes: 0,
        };

        let start_entry = InterruptLogEntry::SessionStart {
            schema: INTERRUPT_SCHEMA_VERSION.to_owned(),
            session_id,
            timestamp_utc: Utc::now(),
            barge_in_mode: meta.barge_in_mode,
            soft_duck_ms: meta.soft_duck_ms,
            hard_interrupt_ms: meta.hard_interrupt_ms,
            hangover_ms: meta.hangover_ms,
            tts_speed: meta.tts_speed,
            speaker_id: meta.speaker_id,
            trim_leading_silence: meta.trim_leading_silence,
            mic_label: meta.mic_label,
            sink_label: meta.sink_label,
            fast_model: meta.fast_model,
            wav_dump_enabled: wav_dir.is_some(),
            wav_dir: wav_dir.map(|p| p.display().to_string()),
        };
        let _ = logger.tx.try_send(WriterCmd::Entry(Box::new(start_entry)));
        Ok(logger)
    }

    pub fn log_path(&self) -> &Path {
        &self.log_path
    }

    pub fn reset_turn_counters(&mut self) {
        self.last_soft_duck_at = None;
        self.turn_soft_ducks = 0;
        self.turn_false_alarms = 0;
    }

    pub fn set_session_id(&mut self, session_id: String) {
        self.session_id = session_id;
        self.session_started = Instant::now();
        self.reset_turn_counters();
        self.pending_hard = None;
    }

    /// Record one 20 ms packet into the in-memory rolling frame trace and PCM ring buffers.
    pub fn record_packet(&mut self, obs: &PacketObservation<'_>) {
        let now = Instant::now();
        let trace = FrameTrace {
            rel_ms: 0,
            turn_played_ms: obs.turn_played_ms,
            assistant_speaking: obs.assistant_speaking,
            sink_playing: obs.sink_playing,
            tts_synth_done: obs.tts_synth_done,
            sink_gain: round4(obs.sink_gain),
            raw_mic_rms: round4(obs.raw_mic_rms),
            raw_mic_peak: round4(obs.raw_mic_peak),
            clean_mic_rms: round4(obs.aec_stats.clean_rms),
            far_pcm_rms: round4(obs.aec_stats.far_rms),
            raw_ref_rms: round4(obs.raw_ref_rms),
            eff_ref_rms: round4(obs.eff_ref_rms),
            pred_echo_rms: round4(obs.aec_stats.pred_echo_rms),
            aec_active: obs.aec_stats.active,
            aec_erle_db: round2(obs.aec_stats.erle_db),
            aec_inst_erle_db: round2(obs.aec_stats.inst_erle_db),
            aec_delay_ms: round2(obs.aec_stats.delay_ms),
            aec_delay_locked: obs.aec_stats.delay_locked,
            aec_best_ncc: round4(obs.aec_stats.best_ncc),
            aec_adapted_frames: obs.aec_stats.adapted_frames,
            aec_double_talk: obs.aec_stats.double_talk,
            aec_dtd_trigger: obs.aec_stats.dtd_trigger,
            aec_echo_gain_est: round4(obs.aec_stats.echo_gain_est),
            ref_ring_queued: obs.ref_pop.queued_before_pop,
            ref_ring_dropped: obs.ref_pop.dropped_overflow,
            ref_ring_zero_padded: obs.ref_pop.zero_padded,
            voice_score: obs.barge_tel.voice_score,
            vad_prob: round4(obs.barge_tel.vad_prob),
            vad_thresh: round4(obs.barge_tel.vad_thresh),
            required_rms: round4(obs.barge_tel.required_rms),
            speech_active: obs.barge_tel.speech_active,
            soft_ducking: obs.barge_tel.soft_ducking,
            consec_speech: obs.barge_tel.consec_speech_frames,
            consec_silence: obs.barge_tel.consec_silence_frames,
        };

        if self.frames.len() >= FRAME_TRACE_CAP {
            self.frames.pop_front();
        }
        self.frames.push_back((now, trace));

        if self.wav_dir.is_some() {
            push_ring(&mut self.mic_ring, obs.raw_mic_pcm, WAV_RING_SAMPLES);
            push_ring(&mut self.far_ring, obs.far_end_pcm, WAV_RING_SAMPLES);
            push_ring(&mut self.clean_ring, obs.clean_mic_pcm, WAV_RING_SAMPLES);
        }
    }

    /// Log a barge-in transition (`SoftDuck`, `FalseAlarmResume`, or any `HardInterrupt*`).
    pub fn record_interrupt(&mut self, ctx: &InterruptContext<'_>) -> String {
        let now = Instant::now();
        let interrupt_id = Uuid::new_v4().to_string();

        let ms_since_soft_duck = match ctx.event_kind {
            InterruptEventKind::SoftDuck => {
                self.last_soft_duck_at = Some(now);
                self.turn_soft_ducks += 1;
                None
            }
            InterruptEventKind::FalseAlarmResume => {
                self.turn_false_alarms += 1;
                let d = self
                    .last_soft_duck_at
                    .map(|t| now.saturating_duration_since(t).as_millis() as u64);
                self.last_soft_duck_at = None;
                d
            }
            _ => {
                let d = self
                    .last_soft_duck_at
                    .map(|t| now.saturating_duration_since(t).as_millis() as u64);
                self.last_soft_duck_at = None;
                d
            }
        };

        let frames: Vec<FrameTrace> = self
            .frames
            .iter()
            .map(|(ts, f)| {
                let mut cloned = f.clone();
                let dt = now.saturating_duration_since(*ts).as_millis() as i64;
                cloned.rel_ms = -dt;
                cloned
            })
            .collect();
        let trigger_frame = frames.last().cloned();
        let window_summary = summarize_window(&frames);

        let wav_paths = if ctx.event_kind.is_hard() {
            self.wav_dir.as_ref().map(|dir| {
                let ts_tag = Utc::now().format("%Y%m%dT%H%M%S%.3fZ");
                let short_id: String = interrupt_id.chars().take(8).collect();
                let base_name = format!("{ts_tag}_{}_{short_id}", ctx.event_kind.label());
                let paths = InterruptWavPaths {
                    mic_wav: dir
                        .join(format!("{base_name}_mic.wav"))
                        .display()
                        .to_string(),
                    far_wav: dir
                        .join(format!("{base_name}_far.wav"))
                        .display()
                        .to_string(),
                    clean_wav: dir
                        .join(format!("{base_name}_clean.wav"))
                        .display()
                        .to_string(),
                };
                let mic: Vec<i16> = self.mic_ring.iter().copied().collect();
                let far: Vec<i16> = self.far_ring.iter().copied().collect();
                let clean: Vec<i16> = self.clean_ring.iter().copied().collect();
                if self
                    .tx
                    .try_send(WriterCmd::WavDump {
                        base_name,
                        mic,
                        far,
                        clean,
                    })
                    .is_err()
                {
                    self.dropped_writes += 1;
                }
                paths
            })
        } else {
            None
        };

        if ctx.event_kind.is_hard() {
            self.pending_hard = Some(PendingHardInterrupt {
                interrupt_id: interrupt_id.clone(),
                prev_turn_id: ctx.turn_id.map(ToOwned::to_owned),
                at: now,
                prev_spoken_prefix: ctx.assistant_spoken_prefix.to_owned(),
                prev_full_response: ctx.assistant_full_response.to_owned(),
            });
        }

        let entry = InterruptLogEntry::InterruptEvent {
            schema: INTERRUPT_SCHEMA_VERSION.to_owned(),
            interrupt_id: interrupt_id.clone(),
            session_id: self.session_id.clone(),
            turn_id: ctx.turn_id.map(ToOwned::to_owned),
            timestamp_utc: Utc::now(),
            session_elapsed_ms: now
                .saturating_duration_since(self.session_started)
                .as_millis() as u64,
            event_kind: ctx.event_kind,
            barge_in_mode: ctx.barge_in_mode,
            turn_state_before: ctx.turn_state_before,
            assistant_speaking: ctx.assistant_speaking,
            sink_playing: ctx.sink_playing,
            tts_synth_done: ctx.tts_synth_done,
            llm_done: ctx.llm_done,
            sink_gain: round4(ctx.sink_gain),
            turn_played_ms: ctx.turn_played_ms,
            ms_since_turn_endpoint: ctx.ms_since_turn_endpoint,
            ms_since_first_audio: ctx.ms_since_first_audio,
            ms_since_soft_duck,
            preroll_samples: ctx.preroll_samples,
            asr_confirm_partial: ctx.asr_confirm_partial.map(ToOwned::to_owned),
            asr_confirm_echo_overlap: ctx.asr_confirm_echo_overlap,
            assistant_spoken_prefix: ctx.assistant_spoken_prefix.to_owned(),
            assistant_full_response: ctx.assistant_full_response.to_owned(),
            trigger_frame: trigger_frame.map(Box::new),
            window_summary: Box::new(window_summary),
            wav_paths: wav_paths.map(Box::new),
            frames,
        };
        if self.tx.try_send(WriterCmd::Entry(Box::new(entry))).is_err() {
            self.dropped_writes += 1;
        }
        interrupt_id
    }

    /// Link the next ASR utterance that lands shortly after a hard interrupt so we can
    /// automatically classify self-echo interrupts vs genuine user speech.
    pub fn record_post_interrupt_transcript(&mut self, new_turn_id: &str, asr_live: &str) {
        let Some(pending) = self.pending_hard.take() else {
            return;
        };
        let elapsed_ms = pending.at.elapsed().as_millis() as u64;
        if elapsed_ms > POST_INTERRUPT_LINK_WINDOW_MS {
            return;
        }
        let echo_spoken = is_echo_overlap(asr_live, &pending.prev_spoken_prefix);
        let echo_full = is_echo_overlap(asr_live, &pending.prev_full_response);
        let ratio = word_overlap_ratio(asr_live, &pending.prev_full_response)
            .max(word_overlap_ratio(asr_live, &pending.prev_spoken_prefix));
        let classification =
            classify_post_interrupt(asr_live, echo_spoken, echo_full, ratio, &pending);

        let entry = InterruptLogEntry::PostInterruptTranscript {
            schema: INTERRUPT_SCHEMA_VERSION.to_owned(),
            interrupt_id: pending.interrupt_id,
            session_id: self.session_id.clone(),
            prev_turn_id: pending.prev_turn_id,
            new_turn_id: new_turn_id.to_owned(),
            timestamp_utc: Utc::now(),
            ms_after_interrupt: elapsed_ms,
            next_asr_live: asr_live.to_owned(),
            prev_spoken_prefix: pending.prev_spoken_prefix,
            prev_full_response: pending.prev_full_response,
            echo_overlap_spoken: echo_spoken,
            echo_overlap_full: echo_full,
            word_overlap_ratio: round4(ratio),
            classification,
        };
        if self.tx.try_send(WriterCmd::Entry(Box::new(entry))).is_err() {
            self.dropped_writes += 1;
        }
    }

    /// Log a clean (non-interrupted) turn completion summary for baseline comparison.
    pub fn record_clean_turn_complete(&mut self, turn_id: &str, played_ms: u64, spoken_text: &str) {
        let frames: Vec<FrameTrace> = self.frames.iter().map(|(_, f)| f.clone()).collect();
        let entry = InterruptLogEntry::TurnCompleteSummary {
            schema: INTERRUPT_SCHEMA_VERSION.to_owned(),
            session_id: self.session_id.clone(),
            turn_id: turn_id.to_owned(),
            timestamp_utc: Utc::now(),
            played_ms,
            soft_duck_count: self.turn_soft_ducks,
            false_alarm_resume_count: self.turn_false_alarms,
            spoken_text: spoken_text.to_owned(),
            window_summary: summarize_window(&frames),
        };
        if self.tx.try_send(WriterCmd::Entry(Box::new(entry))).is_err() {
            self.dropped_writes += 1;
        }
        self.reset_turn_counters();
    }
}

impl Drop for InterruptLogger {
    fn drop(&mut self) {
        let _ = self.tx.send(WriterCmd::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn push_ring(ring: &mut VecDeque<i16>, pcm: &[i16], cap: usize) {
    for &s in pcm {
        if ring.len() >= cap {
            ring.pop_front();
        }
        ring.push_back(s);
    }
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

fn summarize_window(frames: &[FrameTrace]) -> WindowSummary {
    if frames.is_empty() {
        return WindowSummary::default();
    }
    let speaking: Vec<&FrameTrace> = frames.iter().filter(|f| f.assistant_speaking).collect();
    let sample_set: Vec<&FrameTrace> = if speaking.is_empty() {
        frames.iter().collect()
    } else {
        speaking
    };

    let mut raw_mics: Vec<f32> = sample_set.iter().map(|f| f.raw_mic_rms).collect();
    let mut clean_mics: Vec<f32> = sample_set.iter().map(|f| f.clean_mic_rms).collect();
    let mut raw_refs: Vec<f32> = sample_set.iter().map(|f| f.raw_ref_rms).collect();
    let mut ratios: Vec<f32> = sample_set
        .iter()
        .filter(|f| f.raw_ref_rms > 0.005)
        .map(|f| f.raw_mic_rms / f.raw_ref_rms)
        .collect();
    let mut erles: Vec<f32> = sample_set
        .iter()
        .filter(|f| f.aec_active)
        .map(|f| f.aec_erle_db)
        .collect();

    let locked_count = sample_set.iter().filter(|f| f.aec_delay_locked).count();
    let peak_raw_mic_rms = sample_set
        .iter()
        .map(|f| f.raw_mic_rms)
        .fold(0.0f32, f32::max);
    let max_aec_ncc = sample_set
        .iter()
        .map(|f| f.aec_best_ncc)
        .fold(0.0f32, f32::max);

    WindowSummary {
        frame_count: frames.len(),
        speaking_frame_count: frames.iter().filter(|f| f.assistant_speaking).count(),
        sink_playing_frame_count: frames.iter().filter(|f| f.sink_playing).count(),
        peak_raw_mic_rms: round4(peak_raw_mic_rms),
        median_raw_mic_rms: round4(median_f32(&mut raw_mics)),
        median_clean_mic_rms: round4(median_f32(&mut clean_mics)),
        median_raw_ref_rms: round4(median_f32(&mut raw_refs)),
        median_mic_to_ref_ratio: round4(median_f32(&mut ratios)),
        median_aec_erle_db: round2(median_f32(&mut erles)),
        max_aec_ncc: round4(max_aec_ncc),
        pct_delay_locked: round2((locked_count as f32 * 100.0) / sample_set.len().max(1) as f32),
        total_ref_dropped: frames.iter().map(|f| f.ref_ring_dropped).sum(),
        total_ref_zero_padded: frames.iter().map(|f| f.ref_ring_zero_padded).sum(),
    }
}

fn normalize_words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|w| w.trim_matches('\'').to_ascii_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

fn word_overlap_ratio(candidate: &str, reference: &str) -> f32 {
    let cand = normalize_words(candidate);
    if cand.is_empty() {
        return 0.0;
    }
    let ref_words = normalize_words(reference);
    if ref_words.is_empty() {
        return 0.0;
    }
    let ref_set: HashSet<&str> = ref_words.iter().map(String::as_str).collect();
    let matched = cand
        .iter()
        .filter(|w| {
            ref_set.contains(w.as_str())
                || (w.len() >= 3
                    && ref_words
                        .iter()
                        .any(|r| r.starts_with(w.as_str()) || w.starts_with(r.as_str())))
        })
        .count();
    matched as f32 / cand.len() as f32
}

fn classify_post_interrupt(
    asr_live: &str,
    echo_spoken: bool,
    echo_full: bool,
    word_overlap_ratio: f32,
    pending: &PendingHardInterrupt,
) -> EchoClassification {
    if echo_spoken || echo_full || word_overlap_ratio >= 0.5 {
        return EchoClassification::LikelySelfEcho;
    }
    let cand_words = normalize_words(asr_live);
    // Single-word fragment matching a phonetic prefix of the first spoken words (e.g., "I'M", "YOU", "MINE")
    if cand_words.len() <= 2 && !pending.prev_spoken_prefix.is_empty() {
        let first_ref = normalize_words(&pending.prev_spoken_prefix);
        if cand_words.iter().any(|w| {
            first_ref.iter().take(4).any(|r| {
                w == r
                    || (w.len() >= 2 && r.starts_with(w.as_str()))
                    || (r.len() >= 2 && w.starts_with(r.as_str()))
            })
        }) {
            return EchoClassification::LikelySelfEcho;
        }
        return EchoClassification::PossibleEchoOrShort;
    }
    EchoClassification::LikelyUserSpeech
}

/// Write standard 16-bit PCM mono WAV (44-byte RIFF header + little-endian i16 payload).
pub fn write_pcm16_wav(path: &Path, pcm: &[i16], sample_rate: u32) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("create WAV {}: {e}", path.display()))?;
    let data_bytes = (pcm.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 2;
    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&riff_size.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM format
    hdr[22..24].copy_from_slice(&1u16.to_le_bytes()); // Mono
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&2u16.to_le_bytes()); // block align
    hdr[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits per sample
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_bytes.to_le_bytes());

    let mut bw = BufWriter::new(&mut f);
    bw.write_all(&hdr)
        .map_err(|e| format!("write WAV header {}: {e}", path.display()))?;
    for &s in pcm {
        bw.write_all(&s.to_le_bytes())
            .map_err(|e| format!("write WAV data {}: {e}", path.display()))?;
    }
    bw.flush()
        .map_err(|e| format!("flush WAV {}: {e}", path.display()))
}

fn prune_old_wav_sets(dir: &Path, max_sets: usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut prefixes: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.strip_suffix("_mic.wav").map(ToOwned::to_owned)
        })
        .collect();
    if prefixes.len() <= max_sets {
        return;
    }
    prefixes.sort();
    let to_remove = prefixes.len() - max_sets;
    for prefix in prefixes.into_iter().take(to_remove) {
        for suffix in ["_mic.wav", "_far.wav", "_clean.wav"] {
            let _ = fs::remove_file(dir.join(format!("{prefix}{suffix}")));
        }
    }
}

/// CLI options for `isr inspect-interrupts`.
pub struct InspectInterruptsOptions {
    pub log_path: PathBuf,
    pub session_id: Option<String>,
    pub last_n: usize,
    pub show_frames: bool,
    pub hard_only: bool,
    pub json_out: bool,
}

/// Analyze `interrupts.jsonl` and print a forensic diagnostic report.
pub fn run_inspect_interrupts(opts: InspectInterruptsOptions) -> Result<(), String> {
    if !opts.log_path.is_file() {
        return Err(format!(
            "interrupt log not found at {} — run `isr tui` (or `./ops/launch-mac.sh`) first to capture live interruption telemetry",
            opts.log_path.display()
        ));
    }

    let file =
        File::open(&opts.log_path).map_err(|e| format!("open {}: {e}", opts.log_path.display()))?;
    let reader = BufReader::new(file);

    let mut entries = Vec::new();
    for (line_idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read line {}: {e}", line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<InterruptLogEntry>(trimmed) {
            entries.push(entry);
        }
    }

    if entries.is_empty() {
        return Err(format!("no valid records in {}", opts.log_path.display()));
    }

    // Default to the latest session unless `--session all` or a specific session ID was requested.
    let target_session: Option<String> = match opts.session_id.as_deref() {
        Some("all") => None,
        Some(id) => Some(id.to_owned()),
        None => entries.last().map(|e| match e {
            InterruptLogEntry::SessionStart { session_id, .. }
            | InterruptLogEntry::InterruptEvent { session_id, .. }
            | InterruptLogEntry::TurnCompleteSummary { session_id, .. }
            | InterruptLogEntry::PostInterruptTranscript { session_id, .. } => session_id.clone(),
        }),
    };

    let matches_session = |sid: &str| -> bool {
        target_session
            .as_deref()
            .is_none_or(|t| sid == t || sid.starts_with(t))
    };

    let mut session_meta: Option<&InterruptLogEntry> = None;
    let mut events: Vec<&InterruptLogEntry> = Vec::new();
    let mut clean_turns = 0usize;
    let mut post_by_id: HashMap<String, &InterruptLogEntry> = HashMap::new();

    for entry in &entries {
        match entry {
            InterruptLogEntry::SessionStart { session_id, .. } if matches_session(session_id) => {
                session_meta = Some(entry);
            }
            InterruptLogEntry::InterruptEvent { session_id, .. } if matches_session(session_id) => {
                events.push(entry);
            }
            InterruptLogEntry::PostInterruptTranscript {
                session_id,
                interrupt_id,
                ..
            } if matches_session(session_id) => {
                post_by_id.insert(interrupt_id.clone(), entry);
            }
            InterruptLogEntry::TurnCompleteSummary { session_id, .. }
                if matches_session(session_id) =>
            {
                clean_turns += 1;
            }
            _ => {}
        }
    }

    let mut soft_ducks = 0usize;
    let mut false_alarms = 0usize;
    let mut hard_vad = 0usize;
    let mut hard_asr = 0usize;
    let mut hard_manual = 0usize;
    let mut hard_typed = 0usize;
    let mut hard_before_audio = 0usize;
    let mut self_echo_count = 0usize;
    let mut ambiguous_count = 0usize;
    let mut user_speech_count = 0usize;
    let mut ratios = Vec::new();
    let mut erles = Vec::new();
    let mut nccs = Vec::new();
    let mut played_at_hard = Vec::new();
    let mut total_ref_dropped = 0usize;
    let mut total_ref_zero_padded = 0usize;
    let mut locked_pcts = Vec::new();

    for ev in &events {
        if let InterruptLogEntry::InterruptEvent {
            interrupt_id,
            event_kind,
            sink_playing,
            turn_played_ms,
            window_summary,
            ..
        } = ev
        {
            match event_kind {
                InterruptEventKind::SoftDuck => soft_ducks += 1,
                InterruptEventKind::FalseAlarmResume => false_alarms += 1,
                InterruptEventKind::HardInterruptVad => hard_vad += 1,
                InterruptEventKind::HardInterruptAsr => hard_asr += 1,
                InterruptEventKind::HardInterruptManual => hard_manual += 1,
                InterruptEventKind::HardInterruptTyped => hard_typed += 1,
            }
            if event_kind.is_hard() {
                if !*sink_playing && *turn_played_ms == 0 {
                    hard_before_audio += 1;
                }
                played_at_hard.push(*turn_played_ms as f32);
                if window_summary.median_mic_to_ref_ratio > 0.0 {
                    ratios.push(window_summary.median_mic_to_ref_ratio);
                }
                erles.push(window_summary.median_aec_erle_db);
                nccs.push(window_summary.max_aec_ncc);
                locked_pcts.push(window_summary.pct_delay_locked);
                total_ref_dropped += window_summary.total_ref_dropped;
                total_ref_zero_padded += window_summary.total_ref_zero_padded;

                if let Some(InterruptLogEntry::PostInterruptTranscript { classification, .. }) =
                    post_by_id.get(interrupt_id)
                {
                    match classification {
                        EchoClassification::LikelySelfEcho => self_echo_count += 1,
                        EchoClassification::PossibleEchoOrShort => ambiguous_count += 1,
                        EchoClassification::LikelyUserSpeech => user_speech_count += 1,
                    }
                }
            }
        }
    }

    let total_hard = hard_vad + hard_asr + hard_manual + hard_typed;
    let total_turns = clean_turns + total_hard;
    let med_ratio = median_f32(&mut ratios);
    let med_erle = median_f32(&mut erles);
    let med_ncc = median_f32(&mut nccs);
    let med_locked = median_f32(&mut locked_pcts);
    let med_played_ms = median_f32(&mut played_at_hard);

    if opts.json_out {
        let out = serde_json::json!({
            "log_path": opts.log_path.display().to_string(),
            "session_id": target_session,
            "total_turns": total_turns,
            "clean_turns": clean_turns,
            "soft_ducks": soft_ducks,
            "false_alarm_resumes": false_alarms,
            "hard_interrupts": {
                "total": total_hard,
                "vad": hard_vad,
                "asr": hard_asr,
                "manual": hard_manual,
                "typed": hard_typed,
                "before_audio_0ms": hard_before_audio,
            },
            "post_interrupt_classification": {
                "likely_self_echo": self_echo_count,
                "ambiguous": ambiguous_count,
                "likely_user_speech": user_speech_count,
            },
            "acoustics_median": {
                "played_ms_at_hard_interrupt": round2(med_played_ms),
                "mic_to_ref_ratio": round4(med_ratio),
                "aec_erle_db": round2(med_erle),
                "aec_max_ncc": round4(med_ncc),
                "aec_delay_locked_pct": round2(med_locked),
                "total_ref_ring_dropped": total_ref_dropped,
                "total_ref_ring_zero_padded": total_ref_zero_padded,
            }
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out)
                .map_err(|e| format!("cannot encode JSON report: {e}"))?
        );
        return Ok(());
    }

    println!("=== ISR Interruption Forensic Report ===");
    println!("Log file : {}", opts.log_path.display());
    println!(
        "Session  : {}",
        target_session.as_deref().unwrap_or("all sessions")
    );
    if let Some(InterruptLogEntry::SessionStart {
        barge_in_mode,
        soft_duck_ms,
        hard_interrupt_ms,
        tts_speed,
        mic_label,
        sink_label,
        wav_dir,
        ..
    }) = session_meta
    {
        println!(
            "Config   : mode={} soft_duck={}ms hard_int={}ms speed={:.2}x",
            barge_in_mode.label(),
            soft_duck_ms,
            hard_interrupt_ms,
            tts_speed
        );
        println!("Audio    : mic=\"{mic_label}\" | sink=\"{sink_label}\"");
        if let Some(wd) = wav_dir {
            println!("WAV dir  : {wd}");
        }
    }

    println!();
    println!(
        "Turns    : {} total ({} clean, {} hard interrupts -> {:.1}% interrupt rate)",
        total_turns,
        clean_turns,
        total_hard,
        if total_turns > 0 {
            (total_hard as f32 * 100.0) / total_turns as f32
        } else {
            0.0
        }
    );
    println!(
        "Triggers : soft_duck={soft_ducks} false_alarm={false_alarms} | hard: vad={hard_vad} asr={hard_asr} manual={hard_manual} typed={hard_typed} (before_audio_0ms={hard_before_audio})"
    );
    println!(
        "Echo Cls : SELF-ECHO={self_echo_count}  AMBIGUOUS={ambiguous_count}  USER={user_speech_count}"
    );
    println!(
        "Acoustics: med_played={med_played_ms:.0}ms | mic/ref={med_ratio:.2}x | AEC ERLE={med_erle:.1}dB | max_NCC={med_ncc:.2} | delay_locked={med_locked:.0}% | ref_drop={total_ref_dropped} ref_zero={total_ref_zero_padded}"
    );

    let filtered: Vec<&InterruptLogEntry> = events
        .into_iter()
        .filter(|e| {
            !opts.hard_only
                || matches!(
                    e,
                    InterruptLogEntry::InterruptEvent { event_kind, .. } if event_kind.is_hard()
                )
        })
        .collect();

    let start_idx = filtered.len().saturating_sub(opts.last_n);
    println!();
    println!(
        "--- Last {} Interrupt Events (of {}) ---",
        filtered.len() - start_idx,
        filtered.len()
    );

    for ev in &filtered[start_idx..] {
        if let InterruptLogEntry::InterruptEvent {
            interrupt_id,
            timestamp_utc,
            event_kind,
            turn_state_before,
            sink_playing,
            sink_gain,
            turn_played_ms,
            ms_since_soft_duck,
            asr_confirm_partial,
            assistant_spoken_prefix,
            trigger_frame,
            window_summary,
            wav_paths,
            frames,
            ..
        } = ev
        {
            let ts = timestamp_utc.format("%H:%M:%S%.3f");
            let duck_dt = ms_since_soft_duck
                .map(|ms| format!("duck+{ms}ms"))
                .unwrap_or_else(|| "-".into());
            let tf_str = trigger_frame
                .as_ref()
                .map(|f| {
                    format!(
                        "mic={:.3} cln={:.3} ref={:.3} req={:.3} vad={:.2} erle={:.1}dB ncc={:.2} dly={:.0}ms({}) drop={}",
                        f.raw_mic_rms,
                        f.clean_mic_rms,
                        f.raw_ref_rms,
                        f.required_rms,
                        f.vad_prob,
                        f.aec_erle_db,
                        f.aec_best_ncc,
                        f.aec_delay_ms,
                        if f.aec_delay_locked { "L" } else { "U" },
                        window_summary.total_ref_dropped,
                    )
                })
                .unwrap_or_else(|| "no_frame".into());

            let post_str = post_by_id
                .get(interrupt_id)
                .and_then(|p| match p {
                    InterruptLogEntry::PostInterruptTranscript {
                        next_asr_live,
                        classification,
                        word_overlap_ratio,
                        ..
                    } => Some(format!(
                        " => [{} ov={:.0}%] next_asr={:?}",
                        classification.label(),
                        word_overlap_ratio * 100.0,
                        next_asr_live
                    )),
                    _ => None,
                })
                .unwrap_or_default();

            println!(
                "[{ts}] {:11} state={:11} play={:<5} at={:>4}ms gain={:.2} {:>9} | {tf_str}",
                event_kind.label(),
                turn_state_before.badge(),
                sink_playing,
                turn_played_ms,
                sink_gain,
                duck_dt
            );
            if !assistant_spoken_prefix.is_empty()
                || asr_confirm_partial.is_some()
                || !post_str.is_empty()
            {
                println!(
                    "    spoken={:?}{}{post_str}",
                    assistant_spoken_prefix,
                    asr_confirm_partial
                        .as_deref()
                        .map(|p| format!(" | asr_confirm={p:?}"))
                        .unwrap_or_default()
                );
            }
            if let Some(wp) = wav_paths {
                println!("    wavs  : {}", wp.mic_wav);
            }
            if opts.show_frames && !frames.is_empty() {
                println!(
                    "    {:>6} {:>6} {:>4} {:>4} {:>6} {:>6} {:>6} {:>6} {:>5} {:>5} {:>4} {:>3} {:>2} {:>2} {:>5}",
                    "rel_ms",
                    "playms",
                    "play",
                    "gain",
                    "mic",
                    "clean",
                    "ref",
                    "req",
                    "erle",
                    "ncc",
                    "vad",
                    "sp",
                    "dk",
                    "cs",
                    "rdrop"
                );
                // Show the last 30 frames (600 ms) leading right up to the trigger.
                let fstart = frames.len().saturating_sub(30);
                for f in &frames[fstart..] {
                    println!(
                        "    {:>6} {:>6} {:>4} {:>4.2} {:>6.3} {:>6.3} {:>6.3} {:>6.3} {:>5.1} {:>5.2} {:>4.2} {:>3} {:>2} {:>2} {:>5}",
                        f.rel_ms,
                        f.turn_played_ms,
                        if f.sink_playing { "Y" } else { "N" },
                        f.sink_gain,
                        f.raw_mic_rms,
                        f.clean_mic_rms,
                        f.raw_ref_rms,
                        f.required_rms,
                        f.aec_erle_db,
                        f.aec_best_ncc,
                        f.vad_prob,
                        if f.speech_active { "1" } else { "0" },
                        if f.soft_ducking { "D" } else { "." },
                        f.consec_speech,
                        f.ref_ring_dropped
                    );
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logger_writes_jsonl_wavs_and_classifies_self_echo() {
        let tmp = std::env::temp_dir().join(format!("isr-int-log-test-{}", Uuid::new_v4()));
        let log_path = tmp.join("interrupts.jsonl");
        let wav_dir = tmp.join("wavs");

        {
            let mut logger = InterruptLogger::open(
                log_path.clone(),
                Some(wav_dir.clone()),
                SessionLogMeta {
                    session_id: "sess-1".into(),
                    barge_in_mode: BargeInMode::Auto,
                    soft_duck_ms: 60,
                    hard_interrupt_ms: 120,
                    hangover_ms: 320,
                    tts_speed: 1.25,
                    speaker_id: 0,
                    trim_leading_silence: true,
                    mic_label: "Test Mic".into(),
                    sink_label: "Test Sink".into(),
                    fast_model: "4b".into(),
                },
            )
            .expect("open interrupt logger");

            let mic = vec![4000i16; 320];
            let far = vec![3500i16; 320];
            let clean = vec![3800i16; 320];
            for step in 0..5u32 {
                logger.record_packet(&PacketObservation {
                    raw_mic_pcm: &mic,
                    far_end_pcm: &far,
                    clean_mic_pcm: &clean,
                    raw_mic_rms: 0.12,
                    raw_mic_peak: 0.25,
                    raw_ref_rms: 0.10,
                    eff_ref_rms: 0.10,
                    aec_stats: AecStats {
                        active: true,
                        erle_db: 0.5,
                        inst_erle_db: 0.4,
                        delay_ms: 0.0,
                        delay_locked: false,
                        best_ncc: 0.18,
                        adapted_frames: step,
                        double_talk: false,
                        dtd_trigger: false,
                        mic_rms: 0.12,
                        far_rms: 0.10,
                        pred_echo_rms: 0.01,
                        clean_rms: 0.115,
                        echo_gain_est: 1.2,
                    },
                    ref_pop: RefPopStats {
                        queued_before_pop: 3200,
                        dropped_overflow: 640,
                        zero_padded: 0,
                    },
                    barge_tel: BargeInTelemetry {
                        mic_rms: 0.115,
                        ref_rms: 0.10,
                        eff_ref_rms: 0.035,
                        required_rms: 0.048,
                        voice_score: None,
                        vad_prob: 0.92,
                        vad_thresh: 0.55,
                        speech_active: true,
                        soft_ducking: step >= 2,
                        consec_speech_frames: step + 1,
                        consec_silence_frames: 0,
                        soft_duck_frames: 3,
                        hard_interrupt_frames: 6,
                        preroll_samples: 1600,
                    },
                    assistant_speaking: true,
                    sink_playing: true,
                    tts_synth_done: false,
                    sink_gain: if step >= 2 { 0.15 } else { 1.0 },
                    turn_played_ms: u64::from(step) * 20 + 180,
                });
            }

            let _id = logger.record_interrupt(&InterruptContext {
                turn_id: Some("turn-1"),
                event_kind: InterruptEventKind::HardInterruptVad,
                barge_in_mode: BargeInMode::Auto,
                turn_state_before: TurnState::SoftDucking,
                assistant_speaking: true,
                sink_playing: true,
                tts_synth_done: false,
                llm_done: false,
                sink_gain: 0.15,
                turn_played_ms: 260,
                ms_since_turn_endpoint: Some(520),
                ms_since_first_audio: Some(260),
                preroll_samples: 1600,
                asr_confirm_partial: None,
                asr_confirm_echo_overlap: None,
                assistant_spoken_prefix: "My name is",
                assistant_full_response: "My name is JARVIS.",
            });

            logger.record_post_interrupt_transcript("turn-2", "MY NAME");
        }

        let content = fs::read_to_string(&log_path).expect("read log");
        let lines: Vec<InterruptLogEntry> = content
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid jsonl entry"))
            .collect();
        assert_eq!(
            lines.len(),
            3,
            "expected SessionStart + InterruptEvent + PostInterruptTranscript"
        );
        match &lines[1] {
            InterruptLogEntry::InterruptEvent {
                frames,
                window_summary,
                wav_paths,
                ..
            } => {
                assert_eq!(frames.len(), 5);
                assert!(window_summary.total_ref_dropped > 0);
                let wp = wav_paths.as_ref().expect("expected wav paths");
                assert!(Path::new(&wp.mic_wav).is_file());
                assert!(Path::new(&wp.far_wav).is_file());
                assert!(Path::new(&wp.clean_wav).is_file());
            }
            other => panic!("unexpected entry: {other:?}"),
        }
        match &lines[2] {
            InterruptLogEntry::PostInterruptTranscript { classification, .. } => {
                assert_eq!(*classification, EchoClassification::LikelySelfEcho);
            }
            other => panic!("unexpected entry: {other:?}"),
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
