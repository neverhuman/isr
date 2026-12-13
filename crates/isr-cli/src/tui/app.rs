//! TUI presentation state shared between the voice orchestrator, Cinema FX engine, and `ratatui`.

use std::collections::VecDeque;

use isr_audio::{AecStats, BargeInTelemetry, WAVEFORM_BINS};
use isr_core::{
    BargeInMode, LatencyStats, TeacherReview, TurnState, DEFAULT_TTS_SPEED, JSR_PIN_VERSION,
    XSR_PIN_VERSION,
};
use isr_runtime::{ActionCard, PendingApproval};
use isr_theme::SolvedTheme;

use crate::power::PowerSnapshot;
use crate::tui::fx::{Spring, WaveTrail};
use crate::tui::theme::{Palette, ThemeKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    Core,
    Actions,
    State,
    Tape,
    Hub,
    Training,
    Commands,
}

impl InspectorTab {
    pub fn all() -> [Self; 7] {
        [
            Self::Core,
            Self::Actions,
            Self::State,
            Self::Tape,
            Self::Hub,
            Self::Training,
            Self::Commands,
        ]
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Core => "1:Core",
            Self::Actions => "2:Actions",
            Self::State => "3:State",
            Self::Tape => "4:Tape",
            Self::Hub => "5:Hub",
            Self::Training => "6:Training",
            Self::Commands => "7:Commands",
        }
    }

    pub fn from_digit(d: char) -> Option<Self> {
        match d {
            '1' => Some(Self::Core),
            '2' => Some(Self::Actions),
            '3' => Some(Self::State),
            '4' => Some(Self::Tape),
            '5' => Some(Self::Hub),
            '6' => Some(Self::Training),
            '7' => Some(Self::Commands),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PaletteCommand {
    pub label: String,
    pub hint: String,
    pub command: String,
}

pub fn default_palette_commands() -> Vec<PaletteCommand> {
    vec![
        PaletteCommand {
            label: "Switch to Light Mode (Paper)".into(),
            hint: "OKLCH daylight theme".into(),
            command: "light mode".into(),
        },
        PaletteCommand {
            label: "Switch to Dark Mode (Obsidian)".into(),
            hint: "OKLCH midnight theme".into(),
            command: "dark mode".into(),
        },
        PaletteCommand {
            label: "Theme: Auto (Follow Terminal)".into(),
            hint: "COLORFGBG polarity".into(),
            command: "auto mode".into(),
        },
        PaletteCommand {
            label: "Theme: OLED Pure Black".into(),
            hint: "True zero-black canvas".into(),
            command: "oled theme".into(),
        },
        PaletteCommand {
            label: "Theme: Solar Light".into(),
            hint: "Warm sunlit sand".into(),
            command: "solar theme".into(),
        },
        PaletteCommand {
            label: "Theme: Slate Light".into(),
            hint: "Crisp cool daylight".into(),
            command: "slate-light theme".into(),
        },
        PaletteCommand {
            label: "Theme: Ember Dark".into(),
            hint: "Warm low-glare espresso".into(),
            command: "ember theme".into(),
        },
        PaletteCommand {
            label: "Theme: Warmer".into(),
            hint: "Shift OKLCH warmth +0.25".into(),
            command: "make it warmer".into(),
        },
        PaletteCommand {
            label: "Theme: Fix Grey Text (Boost Dim Contrast)".into(),
            hint: "WCAG AAA readability".into(),
            command: "fix grey text".into(),
        },
        PaletteCommand {
            label: "Theme: Colorblind-Safe Mode".into(),
            hint: "CVD Delta-E separation".into(),
            command: "colorblind mode".into(),
        },
        PaletteCommand {
            label: "Undo Last Action".into(),
            hint: "128-deep Undo Ring".into(),
            command: "undo that".into(),
        },
        PaletteCommand {
            label: "Redo Action".into(),
            hint: "Re-apply undone tx".into(),
            command: "redo".into(),
        },
        PaletteCommand {
            label: "Brief Me (Catch Up)".into(),
            hint: "Timers, alerts & approvals".into(),
            command: "brief me".into(),
        },
        PaletteCommand {
            label: "Toggle Private Mode (Zero-Leak Tape)".into(),
            hint: "Off the record".into(),
            command: "go private".into(),
        },
        PaletteCommand {
            label: "Hands-Off Read-Only Lock".into(),
            hint: "Block all write tools".into(),
            command: "hands off".into(),
        },
        PaletteCommand {
            label: "Unlock Writes (Hands On)".into(),
            hint: "Disable read-only lock".into(),
            command: "hands on".into(),
        },
        PaletteCommand {
            label: "Start 25m Focus Block".into(),
            hint: "Deep work + DND".into(),
            command: "focus for 25 minutes".into(),
        },
        PaletteCommand {
            label: "System Health & Diagnostics".into(),
            hint: "Latency, Tape & Hub".into(),
            command: "diagnostics".into(),
        },
    ]
}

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
    /// Optional fast-path tool/route badge (e.g. `ui.mode`, `memory saved`, `deep think`).
    pub tool_badge: Option<String>,
}

pub struct AppState {
    pub state: TurnState,
    pub theme: ThemeKind,
    pub solved_theme: SolvedTheme,
    pub zen_mode: bool,
    pub show_inspector: bool,
    pub inspector_tab: InspectorTab,
    pub training: crate::training::ReviewFeed,
    pub commands: crate::commands::practice::Lab,
    /// Snapshot of the last frame, so a feed update cannot retarget a review keystroke.
    pub(super) displayed_training: Option<super::training::DisplayedRecord>,
    pub input_mode: bool,
    pub input_buf: String,
    pub command_palette_open: bool,
    pub palette_query: String,
    pub palette_cursor: usize,
    pub muted: bool,
    pub private_mode: bool,
    pub safety_read_only: bool,
    pub barge_in_mode: BargeInMode,
    pub apple_voice_processing: bool,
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
    pub jsr_version: String,
    pub xsr_version: String,
    pub xsr_schema: Option<String>,
    pub xsr_sample_rate_hz: Option<u32>,
    pub xsr_vocoder_tag: Option<String>,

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

    // Hub v1.0 telemetry (Actions, State, Approvals, MCP servers)
    pub recent_action_cards: VecDeque<ActionCard>,
    pub editor: Option<isr_runtime::EditorView>,
    pub surface_panel: Option<isr_core::SurfacePanel>,
    pub pending_approvals: Vec<PendingApproval>,
    pub displayed_plugin: Option<String>,
    pub state_snapshot_lines: Vec<(String, String)>,
    pub connected_mcp_servers: Vec<String>,
    pub total_tools: usize,
    pub tape_head_seq: u64,
    pub state_rev: u64,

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
        let solved_theme = theme.solve(None);
        Self {
            state: TurnState::Listening,
            theme,
            solved_theme,
            zen_mode: false,
            show_inspector: true,
            inspector_tab: InspectorTab::Core,
            training: Default::default(),
            commands: Default::default(),
            displayed_training: None,
            input_mode: false,
            input_buf: String::new(),
            command_palette_open: false,
            palette_query: String::new(),
            palette_cursor: 0,
            muted: false,
            private_mode: false,
            safety_read_only: false,
            barge_in_mode,
            apple_voice_processing: false,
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
            jsr_version: JSR_PIN_VERSION.to_owned(),
            xsr_version: XSR_PIN_VERSION.to_owned(),
            xsr_schema: None,
            xsr_sample_rate_hz: None,
            xsr_vocoder_tag: None,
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
            recent_action_cards: VecDeque::with_capacity(16),
            editor: None,
            surface_panel: None,
            pending_approvals: Vec::new(),
            displayed_plugin: None,
            state_snapshot_lines: Vec::new(),
            connected_mcp_servers: Vec::new(),
            total_tools: 0,
            tape_head_seq: 0,
            state_rev: 0,
            latest_review: None,
            memory_facts: Vec::new(),
            dataset_turns: 0,
            dataset_reviewed: 0,
            dataset_interrupted: 0,
        }
    }

    pub fn commands_visible(&self) -> bool {
        self.show_inspector && !self.zen_mode && self.inspector_tab == InspectorTab::Commands
    }
    pub fn show_commands(&mut self) {
        self.zen_mode = false;
        self.show_inspector = true;
        self.inspector_tab = InspectorTab::Commands;
    }

    pub fn training_visible(&self) -> bool {
        self.show_inspector && !self.zen_mode && self.inspector_tab == InspectorTab::Training
    }

    pub fn active_palette(&self) -> Palette {
        Palette::from_solved(&self.solved_theme)
    }

    pub fn apply_solved_theme(&mut self, solved: SolvedTheme) {
        if let Ok(tk) = ThemeKind::parse(&solved.seed.preset) {
            self.theme = tk;
        }
        self.solved_theme = solved;
    }

    pub fn push_action_card(&mut self, card: ActionCard) {
        if self.recent_action_cards.len() >= 16 {
            self.recent_action_cards.pop_back();
        }
        self.recent_action_cards.push_front(card);
    }

    pub fn filtered_palette_commands(&self) -> Vec<PaletteCommand> {
        let q = self.palette_query.trim().to_ascii_lowercase();
        let all = default_palette_commands();
        if q.is_empty() {
            return all;
        }
        all.into_iter()
            .filter(|c| {
                c.label.to_ascii_lowercase().contains(&q)
                    || c.hint.to_ascii_lowercase().contains(&q)
                    || c.command.to_ascii_lowercase().contains(&q)
            })
            .collect()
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
