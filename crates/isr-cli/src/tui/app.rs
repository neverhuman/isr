//! TUI presentation state shared between the voice orchestrator, Cinema FX engine, and `ratatui`.

use std::collections::VecDeque;

use isr_audio::{AecStats, BargeInTelemetry, WAVEFORM_BINS};
use isr_core::{BargeInMode, LatencyStats, TeacherReview, TurnState, DEFAULT_TTS_SPEED};

use crate::power::PowerSnapshot;
use crate::tui::fx::{Spring, WaveTrail};
use crate::tui::theme::ThemeKind;

#[derive(Debug, Clone)]
pub struct DisplayTurn {
    pub turn_id: String,
    pub user_live: String,
    pub user_text: String,
    pub user_refined: bool,
    pub assistant_spoken: String,
    pub assistant_unspoken: String,
    pub was_interrupted: bool,
    pub interrupted_at_ms: Option<u64>,
    pub latencies: LatencyStats,
    pub teacher_review: Option<TeacherReview>,
    /// Human-in-the-loop curation override (`Some(true)` = accept, `Some(false)` = skip).
    pub human_override: Option<bool>,
    /// Optional fast-path tool/route badge (e.g. `get_time`, `memory saved`, `deep think`).
    pub tool_badge: Option<String>,
}

pub struct AppState {
    pub state: TurnState,
    pub theme: ThemeKind,
    pub zen_mode: bool,
    pub show_inspector: bool,
    pub input_mode: bool,
    pub input_buf: String,
    pub muted: bool,
    pub barge_in_mode: BargeInMode,
    pub sleep_gate_enabled: bool,
    pub wake_word: Option<String>,
    pub wake_window_remaining_s: Option<u32>,
    pub chimes_enabled: bool,
    pub speaker_id: usize,
    pub num_speakers: usize,
    pub tts_speed: f32,

    pub fast_model_label: String,
    pub abliterated: bool,
    pub ws_transport: bool,
    pub ws_bridge_addr: Option<String>,
    pub teacher_label: String,
    pub mic_label: String,
    pub sink_label: String,
    pub asr_ready: bool,
    pub tts_ready: bool,

    pub live_partial: String,
    pub turns: Vec<DisplayTurn>,
    /// Optional historical turn cursor (`None` = auto-follow latest turn).
    pub selected_turn: Option<usize>,
    pub last_latencies: LatencyStats,
    pub last_error: Option<String>,
    pub status_toast: Option<String>,

    // Audio, AEC & Power telemetry
    pub mic_waveform: VecDeque<f32>,
    pub tts_waveform: Vec<f32>,
    pub tts_gain: f32,
    pub barge_telemetry: BargeInTelemetry,
    pub aec_stats: AecStats,
    pub power: PowerSnapshot,

    // Cinema FX state
    pub phase_s: f32,
    pub mic_spring: Spring,
    pub tts_spring: Spring,
    pub mic_trail: WaveTrail,
    pub tts_trail: WaveTrail,

    // Teacher & dataset telemetry
    pub latest_review: Option<TeacherReview>,
    pub memory_facts: Vec<String>,
    pub dataset_turns: usize,
    pub dataset_reviewed: usize,
    pub dataset_interrupted: usize,
}

impl AppState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        theme: ThemeKind,
        barge_in_mode: BargeInMode,
        speaker_id: usize,
        num_speakers: usize,
        fast_model_label: String,
        teacher_label: String,
        mic_label: String,
        sink_label: String,
        asr_ready: bool,
        tts_ready: bool,
    ) -> Self {
        let mut mic_wf = VecDeque::with_capacity(WAVEFORM_BINS);
        for _ in 0..WAVEFORM_BINS {
            mic_wf.push_back(0.0);
        }
        Self {
            state: TurnState::Listening,
            theme,
            zen_mode: false,
            show_inspector: true,
            input_mode: false,
            input_buf: String::new(),
            muted: false,
            barge_in_mode,
            sleep_gate_enabled: true,
            wake_word: None,
            wake_window_remaining_s: None,
            chimes_enabled: true,
            speaker_id,
            num_speakers: num_speakers.max(1),
            tts_speed: DEFAULT_TTS_SPEED,
            fast_model_label,
            abliterated: false,
            ws_transport: false,
            ws_bridge_addr: None,
            teacher_label,
            mic_label,
            sink_label,
            asr_ready,
            tts_ready,
            live_partial: String::new(),
            turns: Vec::new(),
            selected_turn: None,
            last_latencies: LatencyStats::default(),
            last_error: None,
            status_toast: None,
            mic_waveform: mic_wf,
            tts_waveform: vec![0.0; WAVEFORM_BINS],
            tts_gain: 1.0,
            barge_telemetry: BargeInTelemetry::default(),
            aec_stats: AecStats::default(),
            power: PowerSnapshot::default(),
            phase_s: 0.0,
            mic_spring: Spring::default(),
            tts_spring: Spring::default(),
            mic_trail: WaveTrail::default(),
            tts_trail: WaveTrail::default(),
            latest_review: None,
            memory_facts: Vec::new(),
            dataset_turns: 0,
            dataset_reviewed: 0,
            dataset_interrupted: 0,
        }
    }

    pub fn push_mic_level(&mut self, peak: f32) {
        if self.mic_waveform.len() >= WAVEFORM_BINS {
            self.mic_waveform.pop_front();
        }
        self.mic_waveform.push_back(peak.clamp(0.0, 1.0));
    }

    pub fn step_fx(&mut self, dt_s: f32) {
        self.phase_s += dt_s.clamp(0.0, 0.35);
        let mic_target = self.mic_waveform.back().copied().unwrap_or(0.0);
        let tts_target = self
            .tts_waveform
            .iter()
            .rev()
            .take(4)
            .copied()
            .fold(0.0f32, f32::max);
        self.mic_spring.step(mic_target, dt_s);
        self.tts_spring.step(tts_target, dt_s);
        let mic_slice: Vec<f32> = self.mic_waveform.iter().copied().collect();
        self.mic_trail.push(&mic_slice);
        self.tts_trail.push(&self.tts_waveform);
    }

    pub fn attach_commit_refinement(&mut self, turn_id: &str, commit_text: String) {
        if let Some(t) = self.turns.iter_mut().rev().find(|t| t.turn_id == turn_id) {
            if t.user_text != commit_text {
                t.user_text = commit_text;
                t.user_refined = true;
            }
        }
    }

    pub fn attach_teacher_review(&mut self, review: TeacherReview) {
        self.dataset_reviewed += 1;
        if let Some(t) = self
            .turns
            .iter_mut()
            .rev()
            .find(|t| t.turn_id == review.turn_id)
        {
            t.teacher_review = Some(review.clone());
        }
        self.latest_review = Some(review);
    }

    pub fn inspected_index(&self) -> Option<usize> {
        if self.turns.is_empty() {
            return None;
        }
        Some(
            self.selected_turn
                .map(|i| i.min(self.turns.len() - 1))
                .unwrap_or(self.turns.len() - 1),
        )
    }

    pub fn inspected_turn(&self) -> Option<&DisplayTurn> {
        self.inspected_index().and_then(|i| self.turns.get(i))
    }

    pub fn select_prev_turn(&mut self) {
        if self.turns.is_empty() {
            return;
        }
        let cur = self.inspected_index().unwrap_or(0);
        self.selected_turn = Some(cur.saturating_sub(1));
    }

    pub fn select_next_turn(&mut self) {
        if self.turns.is_empty() {
            return;
        }
        let cur = self.inspected_index().unwrap_or(0);
        if cur + 1 >= self.turns.len() {
            self.selected_turn = None;
        } else {
            self.selected_turn = Some(cur + 1);
        }
    }

    pub fn apply_human_override(&mut self, train_worthy: bool) -> Option<String> {
        let idx = self.inspected_index()?;
        let t = self.turns.get_mut(idx)?;
        t.human_override = Some(train_worthy);
        Some(t.turn_id.clone())
    }
}
