//! Zero-audio, deterministic automated CI suite proving every TUI hotkey, modal, Tier-0 reflex,
//! Universal Undo/Redo hook, Second-Channel Policy Gate approval flow, Turn Curation/Export,
//! `LiveVoiceCommand` hub bus hook, and active JSR/XSR version readout works end-to-end.

use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use isr_core::{
    BargeInMode, LatencyStats, TurnState, DEFAULT_TTS_SPEED, JSR_PIN_VERSION, MAX_TTS_SPEED,
    MIN_TTS_SPEED, TTS_SPEED_STEP, XSR_PIN_VERSION,
};
use isr_theme::ResolvedPolarity;
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::json;
use uuid::Uuid;

use crate::doctor::{detect_active_jsr_version, detect_active_xsr_version, extract_semver_tag};
use crate::orchestrator::VoiceOrchestrator;
use crate::tui::app::{AppState, DisplayTurn, InspectorTab};
use crate::tui::{dispatch_key_event, render, KeyDispatchOutcome};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("isr-tui-ci-{tag}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create isolated test tempdir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn ctrl(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
}

fn alt(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::ALT)
}

fn send_str(s: &str, orch: &mut VoiceOrchestrator, app: &mut AppState) {
    for ch in s.chars() {
        let out = dispatch_key_event(key(KeyCode::Char(ch)), orch, app);
        assert_eq!(out, KeyDispatchOutcome::Continue);
    }
}

fn render_frame(app: &AppState) -> String {
    render_sized(app, 132, 38).0
}

fn render_sized(
    app: &AppState,
    width: u16,
    height: u16,
) -> (String, Option<super::training::DisplayedRecord>) {
    let backend = TestBackend::new(width, height);
    let mut terminal = Terminal::new(backend).expect("create test terminal");
    let mut displayed = None;
    terminal
        .draw(|f| displayed = render::draw_frame(f, app))
        .expect("draw test frame");
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    (out, displayed)
}

fn build_harness(tag: &str) -> (TempDirGuard, VoiceOrchestrator, AppState) {
    let td = TempDirGuard::new(tag);
    let (orch, app) = VoiceOrchestrator::build_headless_for_test(td.path().to_path_buf())
        .expect("build headless test orchestrator");
    (td, orch, app)
}

#[tokio::test]
async fn quit_and_session_lifecycle_hooks() {
    let (_td, mut orch, mut app) = build_harness("lifecycle");

    // Seed a turn and verify Ctrl+N clears session state cleanly.
    app.turns.push(DisplayTurn {
        turn_id: "turn-1".into(),
        user_live: "hello".into(),
        user_text: "hello".into(),
        user_refined: false,
        assistant_spoken: "hi there".into(),
        assistant_unspoken: String::new(),
        was_interrupted: false,
        interrupted_at_ms: None,
        latencies: LatencyStats::default(),
        teacher_review: None,
        human_override: None,
        tool_badge: None,
    });
    app.selected_turn = Some(0);
    assert_eq!(
        dispatch_key_event(ctrl('n'), &mut orch, &mut app),
        KeyDispatchOutcome::Continue
    );
    assert!(app.turns.is_empty(), "Ctrl+N must clear conversation turns");
    assert_eq!(app.selected_turn, None);

    // Space and Esc in normal mode fire manual interrupt hook on an active turn.
    orch.submit_typed_text("tell me a quick story".into(), &mut app);
    app.status_toast = None;
    assert_eq!(
        dispatch_key_event(key(KeyCode::Char(' ')), &mut orch, &mut app),
        KeyDispatchOutcome::Continue
    );
    assert!(
        app.status_toast
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("interrupt"),
        "Space must fire manual interrupt hook, toast={:?}",
        app.status_toast
    );

    orch.submit_typed_text("tell me another quick story".into(), &mut app);
    app.status_toast = None;
    assert_eq!(
        dispatch_key_event(key(KeyCode::Esc), &mut orch, &mut app),
        KeyDispatchOutcome::Continue
    );
    assert!(
        app.status_toast
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("interrupt"),
        "Esc must fire manual interrupt hook, toast={:?}",
        app.status_toast
    );

    // Ctrl+Q and Ctrl+C both signal clean TUI exit.
    assert_eq!(
        dispatch_key_event(ctrl('q'), &mut orch, &mut app),
        KeyDispatchOutcome::Quit
    );
    assert_eq!(
        dispatch_key_event(ctrl('c'), &mut orch, &mut app),
        KeyDispatchOutcome::Quit
    );
}

#[tokio::test]
async fn global_and_normal_tts_speed_shortcuts() {
    let (_td, mut orch, mut app) = build_harness("speed");

    assert!((app.tts_speed - DEFAULT_TTS_SPEED).abs() < 1e-5);

    // Normal mode ']', '[', '0'
    dispatch_key_event(key(KeyCode::Char(']')), &mut orch, &mut app);
    assert!((app.tts_speed - (DEFAULT_TTS_SPEED + TTS_SPEED_STEP)).abs() < 1e-5);
    dispatch_key_event(key(KeyCode::Char('[')), &mut orch, &mut app);
    assert!((app.tts_speed - DEFAULT_TTS_SPEED).abs() < 1e-5);

    // Global Ctrl+], Ctrl+[, Ctrl+0
    dispatch_key_event(ctrl(']'), &mut orch, &mut app);
    dispatch_key_event(ctrl(']'), &mut orch, &mut app);
    assert!((app.tts_speed - (DEFAULT_TTS_SPEED + 2.0 * TTS_SPEED_STEP)).abs() < 1e-5);
    dispatch_key_event(ctrl('['), &mut orch, &mut app);
    assert!((app.tts_speed - (DEFAULT_TTS_SPEED + TTS_SPEED_STEP)).abs() < 1e-5);
    dispatch_key_event(ctrl('0'), &mut orch, &mut app);
    assert!((app.tts_speed - DEFAULT_TTS_SPEED).abs() < 1e-5);

    // Global F10 / F9 / Alt+Right / Alt+Left MUST work even while typing in input mode
    // without corrupting app.input_buf!
    dispatch_key_event(key(KeyCode::Char('i')), &mut orch, &mut app);
    assert!(app.input_mode);
    send_str("abc", &mut orch, &mut app);

    dispatch_key_event(key(KeyCode::F(10)), &mut orch, &mut app);
    assert!((app.tts_speed - (DEFAULT_TTS_SPEED + TTS_SPEED_STEP)).abs() < 1e-5);
    dispatch_key_event(alt(KeyCode::Right), &mut orch, &mut app);
    assert!((app.tts_speed - (DEFAULT_TTS_SPEED + 2.0 * TTS_SPEED_STEP)).abs() < 1e-5);
    dispatch_key_event(key(KeyCode::F(9)), &mut orch, &mut app);
    assert!((app.tts_speed - (DEFAULT_TTS_SPEED + TTS_SPEED_STEP)).abs() < 1e-5);
    dispatch_key_event(alt(KeyCode::Left), &mut orch, &mut app);
    assert!((app.tts_speed - DEFAULT_TTS_SPEED).abs() < 1e-5);
    assert_eq!(
        app.input_buf, "abc",
        "global speed keys must not alter input_buf"
    );

    dispatch_key_event(key(KeyCode::Esc), &mut orch, &mut app);
    assert!(!app.input_mode);

    // Clamping bounds at MAX_TTS_SPEED and MIN_TTS_SPEED + '0' reset
    for _ in 0..40 {
        dispatch_key_event(key(KeyCode::Char(']')), &mut orch, &mut app);
    }
    assert!((app.tts_speed - MAX_TTS_SPEED).abs() < 1e-5);
    for _ in 0..80 {
        dispatch_key_event(key(KeyCode::Char('[')), &mut orch, &mut app);
    }
    assert!((app.tts_speed - MIN_TTS_SPEED).abs() < 1e-5);
    dispatch_key_event(key(KeyCode::Char('0')), &mut orch, &mut app);
    assert!((app.tts_speed - DEFAULT_TTS_SPEED).abs() < 1e-5);
}

#[tokio::test]
async fn theme_polarity_presets_and_undo_redo_ring() {
    let (_td, mut orch, mut app) = build_harness("theme_undo");

    let initial_pol = app.solved_theme.resolved_polarity;
    let initial_rev = app.state_rev;

    // 'l' flips Light <-> Dark through ActionGateway + Undo Ring
    dispatch_key_event(key(KeyCode::Char('l')), &mut orch, &mut app);
    orch.tick(&mut app);
    let flipped_pol = app.solved_theme.resolved_polarity;
    assert_ne!(
        flipped_pol, initial_pol,
        "'l' must toggle Light/Dark polarity"
    );
    assert!(
        app.state_rev > initial_rev,
        "theme toggle must advance World State rev"
    );
    assert!(
        !app.recent_action_cards.is_empty(),
        "theme toggle must push an ActionCard"
    );

    // 'u' undoes the polarity change via the 128-deep Undo Ring
    dispatch_key_event(key(KeyCode::Char('u')), &mut orch, &mut app);
    orch.tick(&mut app);
    assert_eq!(
        app.solved_theme.resolved_polarity, initial_pol,
        "'u' must undo the previous polarity toggle"
    );

    // 'U' redoes the undone polarity change
    dispatch_key_event(key(KeyCode::Char('U')), &mut orch, &mut app);
    orch.tick(&mut app);
    assert_eq!(
        app.solved_theme.resolved_polarity, flipped_pol,
        "'U' must redo the undone polarity toggle"
    );

    // F2 cycles OKLCH presets
    let preset_before = app.solved_theme.seed.preset.clone();
    dispatch_key_event(key(KeyCode::F(2)), &mut orch, &mut app);
    orch.tick(&mut app);
    assert_ne!(
        app.solved_theme.seed.preset, preset_before,
        "F2 must cycle to the next OKLCH preset"
    );
}

#[tokio::test]
async fn command_palette_filter_navigation_and_execution() {
    let (_td, mut orch, mut app) = build_harness("palette");

    // '/' opens Command Palette; Esc closes it cleanly.
    dispatch_key_event(key(KeyCode::Char('/')), &mut orch, &mut app);
    assert!(app.command_palette_open);
    let open_frame = render_frame(&app);
    assert!(
        open_frame.contains("Command Palette") || open_frame.contains("Palette"),
        "rendered frame must show Command Palette overlay"
    );
    send_str("unmatchedzzzzz", &mut orch, &mut app);
    assert!(app.filtered_palette_commands().is_empty());
    dispatch_key_event(key(KeyCode::Down), &mut orch, &mut app);
    assert_eq!(app.palette_cursor, 0);
    dispatch_key_event(key(KeyCode::Esc), &mut orch, &mut app);
    assert!(!app.command_palette_open);

    // Ctrl+P opens Command Palette; typing filters; Backspace edits; Down/Up navigates; Enter executes!
    dispatch_key_event(ctrl('p'), &mut orch, &mut app);
    assert!(app.command_palette_open);
    dispatch_key_event(key(KeyCode::Down), &mut orch, &mut app);
    assert_eq!(app.palette_cursor, 1);
    dispatch_key_event(key(KeyCode::Up), &mut orch, &mut app);
    assert_eq!(app.palette_cursor, 0);

    // Filter to "hands off" -> Enter activates safety_read_only + READ-ONLY HUD badge
    send_str("hands ofx", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Backspace), &mut orch, &mut app);
    send_str("f", &mut orch, &mut app);
    let filtered = app.filtered_palette_commands();
    assert!(
        !filtered.is_empty(),
        "query 'hands off' must match palette item"
    );
    assert_eq!(filtered[0].command, "hands off");
    dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
    orch.tick(&mut app);
    assert!(!app.command_palette_open);
    assert!(
        app.safety_read_only,
        "'hands off' palette action must enable safety_read_only"
    );
    let ro_frame = render_frame(&app);
    assert!(
        ro_frame.contains("READ-ONLY"),
        "Header HUD must render READ-ONLY badge after 'hands off'"
    );

    // Unlock via palette: "hands on"
    dispatch_key_event(key(KeyCode::Char('/')), &mut orch, &mut app);
    send_str("hands on", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
    orch.tick(&mut app);
    assert!(
        !app.safety_read_only,
        "'hands on' must disable safety_read_only"
    );

    // Theme warmer + colorblind + light mode + private mode + focus + brief me + diagnostics via palette
    let warmth_before = app.solved_theme.seed.warmth;
    dispatch_key_event(key(KeyCode::Char('/')), &mut orch, &mut app);
    send_str("warmer", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
    orch.tick(&mut app);
    assert!(
        app.solved_theme.seed.warmth > warmth_before,
        "'make it warmer' must increase OKLCH warmth"
    );

    dispatch_key_event(key(KeyCode::Char('/')), &mut orch, &mut app);
    send_str("colorblind", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
    orch.tick(&mut app);
    assert!(
        app.solved_theme.seed.colorblind_safe,
        "'colorblind mode' must enable CVD-safe separation"
    );

    dispatch_key_event(key(KeyCode::Char('/')), &mut orch, &mut app);
    send_str("light mode", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
    orch.tick(&mut app);
    assert_eq!(
        app.solved_theme.resolved_polarity,
        ResolvedPolarity::Light,
        "'light mode' must resolve Light polarity"
    );

    dispatch_key_event(key(KeyCode::Char('/')), &mut orch, &mut app);
    send_str("focus", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
    orch.tick(&mut app);
    assert!(
        app.turns.iter().any(|t| t
            .assistant_spoken
            .to_ascii_lowercase()
            .contains("focus mode")),
        "focus block command must start focus mode turn, turns={:?}",
        app.turns
    );
    let rt_state = orch
        .runtime_handle()
        .expect("runtime handle")
        .get_state_map()
        .expect("get_state_map");
    assert!(
        rt_state.get("focus/active").is_some(),
        "focus block command must write focus/active to World State"
    );

    for query in ["brief me", "diagnostics"] {
        let cards_before = app.recent_action_cards.len();
        dispatch_key_event(key(KeyCode::Char('/')), &mut orch, &mut app);
        send_str(query, &mut orch, &mut app);
        dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
        orch.tick(&mut app);
        assert!(
            app.recent_action_cards.len() >= cards_before,
            "palette command '{query}' must execute cleanly"
        );
    }

    dispatch_key_event(key(KeyCode::Char('/')), &mut orch, &mut app);
    send_str("go private", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
    orch.tick(&mut app);
    assert!(
        app.private_mode,
        "'go private' must enable zero-leak Private Mode"
    );
    let priv_frame = render_frame(&app);
    assert!(
        priv_frame.contains("PRIVATE"),
        "Header HUD must render PRIVATE badge in Private Mode"
    );
}

#[tokio::test]
async fn typed_input_mode_reflex_and_mock_llm_turn() {
    let (_td, mut orch, mut app) = build_harness("input_mode");

    // 'i' enters input mode, typing + Backspace + Esc cancels cleanly
    dispatch_key_event(key(KeyCode::Char('i')), &mut orch, &mut app);
    assert!(app.input_mode);
    send_str("hello!", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Backspace), &mut orch, &mut app);
    assert_eq!(app.input_buf, "hello");
    dispatch_key_event(key(KeyCode::Esc), &mut orch, &mut app);
    assert!(!app.input_mode);
    assert!(app.input_buf.is_empty());

    // Deterministic Tier-0 calculator reflex via 'i' -> Enter (0 ms, zero audio, zero LLM)
    dispatch_key_event(key(KeyCode::Char('i')), &mut orch, &mut app);
    send_str("what is 17 * 24", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
    orch.tick(&mut app);
    assert!(!app.input_mode);
    assert!(
        app.turns.iter().any(|t| t.assistant_spoken.contains("408"))
            || app
                .recent_action_cards
                .iter()
                .any(|c| c.summary.contains("408")),
        "Tier-0 calculator reflex must compute 17 * 24 = 408"
    );

    // General conversational prompt -> Mock Fast LLM streams a full assistant reply with zero audio
    let turns_before = app.turns.len();
    dispatch_key_event(key(KeyCode::Char('i')), &mut orch, &mut app);
    send_str("tell me a short hello", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
    for _ in 0..40 {
        orch.tick(&mut app);
        if app.turns.len() > turns_before
            && !app
                .turns
                .last()
                .map(|t| t.assistant_spoken.is_empty())
                .unwrap_or(true)
        {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        app.turns.len() > turns_before,
        "Mock Fast LLM must append a DisplayTurn"
    );
    let last = app.turns.last().expect("last turn");
    assert!(
        !last.assistant_spoken.trim().is_empty(),
        "Mock Fast LLM must populate assistant_spoken without audio"
    );
}

#[tokio::test]
async fn second_channel_policy_gate_approve_and_deny() {
    let (_td, mut orch, mut app) = build_harness("approvals");

    let rt = orch
        .runtime_handle()
        .expect("headless orchestrator must have active RuntimeHandle")
        .clone();

    // Register a deterministic tool gated by ConfirmTier::SecondChannel and invoke it twice
    // without owner_channel_approved so the Policy Gate queues 2 real PendingApprovals.
    let spec = isr_tools::ToolSpec {
        name: "test.confirm_op".to_owned(),
        server: "builtin".to_owned(),
        description: "Deterministic CI test action requiring second-channel approval".to_owned(),
        input_schema: json!({ "type": "object" }),
        card: isr_core::VoiceCard {
            schema: isr_core::TOOLCARD_SCHEMA_VERSION.to_owned(),
            tool: "test.confirm_op".to_owned(),
            speakable: "run confirmed test action".to_owned(),
            latency_class: isr_core::LatencyClass::Instant,
            side_effect: isr_core::SideEffectClass::WriteReversible,
            confirm: isr_core::ConfirmTier::SecondChannel,
            interruptible: true,
            filler: vec![],
            result_say: None,
            state_writes: vec![],
            examples: vec![],
            enabled_when: "awake".to_owned(),
        },
    };
    rt.register_tool(spec, true)
        .expect("register second-channel test tool");

    let r1 = rt
        .execute_action(
            "test.confirm_op",
            json!({ "op": 1 }),
            "ci",
            Some(1),
            false,
            None,
        )
        .expect("queue first pending approval");
    let r2 = rt
        .execute_action(
            "test.confirm_op",
            json!({ "op": 2 }),
            "ci",
            Some(2),
            false,
            None,
        )
        .expect("queue second pending approval");
    assert!(r1.pending_approval_id.is_some());
    assert!(r2.pending_approval_id.is_some());

    // Populate TUI approval queue from RuntimeHandle and verify Approval Modal renders!
    app.pending_approvals = rt.list_pending_approvals().expect("list pending approvals");
    assert_eq!(app.pending_approvals.len(), 2);
    let modal_frame = render_frame(&app);
    assert!(
        modal_frame.contains("Shift+A") || modal_frame.contains("Approval"),
        "rendered frame must show Second-Channel Approval Modal"
    );

    // Shift+A ('A') approves first item -> queue drops from 2 to 1
    dispatch_key_event(key(KeyCode::Char('A')), &mut orch, &mut app);
    assert_eq!(
        app.pending_approvals.len(),
        1,
        "Shift+A must resolve and dequeue first pending approval"
    );

    // Shift+D ('D') denies remaining item -> queue drops from 1 to 0
    dispatch_key_event(key(KeyCode::Char('D')), &mut orch, &mut app);
    assert!(
        app.pending_approvals.is_empty(),
        "Shift+D must deny and dequeue remaining pending approval"
    );
    assert!(
        rt.list_pending_approvals()
            .expect("list pending after deny")
            .is_empty(),
        "RuntimeHandle approval queue must be empty after Shift+A + Shift+D"
    );
}

#[tokio::test]
async fn layout_inspector_tabs_turn_curation_and_export() {
    let (td, mut orch, mut app) = build_harness("layout_curation");

    // Layout toggles: 'z' (Zen) and 't' (Inspector)
    assert!(!app.zen_mode);
    dispatch_key_event(key(KeyCode::Char('z')), &mut orch, &mut app);
    assert!(app.zen_mode);
    dispatch_key_event(key(KeyCode::Char('t')), &mut orch, &mut app);
    let after_t = app.show_inspector;
    dispatch_key_event(key(KeyCode::Char('t')), &mut orch, &mut app);
    assert_ne!(app.show_inspector, after_t);

    // Digit shortcuts select an inspector tab and exit Zen mode
    for (digit, expected_tab) in [
        ('1', InspectorTab::Core),
        ('2', InspectorTab::Actions),
        ('3', InspectorTab::State),
        ('4', InspectorTab::Tape),
        ('5', InspectorTab::Hub),
        ('6', InspectorTab::Training),
    ] {
        dispatch_key_event(key(KeyCode::Char(digit)), &mut orch, &mut app);
        assert_eq!(app.inspector_tab, expected_tab);
        assert!(app.show_inspector);
        assert!(!app.zen_mode);
    }

    dispatch_key_event(key(KeyCode::Char('1')), &mut orch, &mut app);
    assert!(!app.training_visible());

    // Seed two turns and test Up/k, Down/j, Home/End/g, 'y' (TRAIN), 'n' (SKIP), 'x' (Export)
    for id in ["curate-1", "curate-2"] {
        app.turns.push(DisplayTurn {
            turn_id: id.into(),
            user_live: format!("prompt {id}"),
            user_text: format!("prompt {id}"),
            user_refined: true,
            assistant_spoken: format!("reply {id}"),
            assistant_unspoken: String::new(),
            was_interrupted: false,
            interrupted_at_ms: None,
            latencies: LatencyStats::default(),
            teacher_review: None,
            human_override: None,
            tool_badge: None,
        });
    }

    // Starting from auto-follow (None = latest index 1): Down/'j' selects older (0), Up/'k' moves newer (1 -> None).
    dispatch_key_event(key(KeyCode::Down), &mut orch, &mut app);
    assert_eq!(app.selected_turn, Some(0));
    dispatch_key_event(key(KeyCode::Char('y')), &mut orch, &mut app);
    assert_eq!(
        app.turns[0].human_override,
        Some(true),
        "'y' must label turn TRAIN"
    );

    dispatch_key_event(key(KeyCode::Up), &mut orch, &mut app);
    assert_eq!(app.selected_turn, Some(1));
    dispatch_key_event(key(KeyCode::Char('n')), &mut orch, &mut app);
    assert_eq!(
        app.turns[1].human_override,
        Some(false),
        "'n' must label turn SKIP"
    );

    dispatch_key_event(key(KeyCode::Char('j')), &mut orch, &mut app);
    assert_eq!(app.selected_turn, Some(0));
    dispatch_key_event(key(KeyCode::Char('k')), &mut orch, &mut app);
    assert_eq!(app.selected_turn, Some(1));
    dispatch_key_event(key(KeyCode::Char('g')), &mut orch, &mut app);
    assert_eq!(
        app.selected_turn, None,
        "'g' must reset selection to auto-follow"
    );

    // 'x' exports dataset into isolated tempdir/exports
    app.last_error = None;
    dispatch_key_event(key(KeyCode::Char('x')), &mut orch, &mut app);
    assert!(
        app.last_error.is_none(),
        "'x' export must succeed cleanly: {:?}",
        app.last_error
    );
    assert!(
        td.path().join("exports").is_dir(),
        "'x' export must create exports directory in data_dir"
    );
}

#[tokio::test]
async fn voice_control_toggles_and_speaker_cycle() {
    let (_td, mut orch, mut app) = build_harness("voice_toggles");

    // 'm' mute
    let muted0 = app.muted;
    dispatch_key_event(key(KeyCode::Char('m')), &mut orch, &mut app);
    assert_eq!(app.muted, !muted0);

    // 'e' cycles barge-in through all 4 modes
    let b0 = app.barge_in_mode;
    let mut seen = vec![b0];
    for _ in 0..4 {
        dispatch_key_event(key(KeyCode::Char('e')), &mut orch, &mut app);
        seen.push(app.barge_in_mode);
    }
    assert_eq!(
        seen[0], seen[4],
        "'e' must cycle through all 4 BargeInModes back to start"
    );
    assert_ne!(seen[0], seen[1]);
    assert_ne!(seen[1], seen[2]);
    assert_ne!(seen[2], seen[3]);

    // 'p' private mode
    let p0 = app.private_mode;
    dispatch_key_event(key(KeyCode::Char('p')), &mut orch, &mut app);
    assert_eq!(app.private_mode, !p0);

    // 's' sleep gate
    let s0 = app.sleep_gate_enabled;
    dispatch_key_event(key(KeyCode::Char('s')), &mut orch, &mut app);
    assert_eq!(app.sleep_gate_enabled, !s0);

    // 'w' wake word
    let w0 = app.wake_word.is_some();
    dispatch_key_event(key(KeyCode::Char('w')), &mut orch, &mut app);
    assert_ne!(app.wake_word.is_some(), w0);

    // 'c' chimes
    let c0 = app.chimes_enabled;
    dispatch_key_event(key(KeyCode::Char('c')), &mut orch, &mut app);
    assert_eq!(app.chimes_enabled, !c0);

    // 'a' abliterated SAFE <-> ABLIT
    let a0 = app.abliterated;
    dispatch_key_event(key(KeyCode::Char('a')), &mut orch, &mut app);
    assert_eq!(app.abliterated, !a0);
    let ablit_frame = render_frame(&app);
    assert!(
        ablit_frame.contains(if app.abliterated { "ABLIT" } else { "SAFE" }),
        "Header HUD must reflect SAFE/ABLIT toggle"
    );

    // Tab / BackTab speaker cycling
    app.num_speakers = 4;
    app.speaker_id = 0;
    dispatch_key_event(key(KeyCode::Tab), &mut orch, &mut app);
    assert_eq!(app.speaker_id, 1);
    dispatch_key_event(key(KeyCode::BackTab), &mut orch, &mut app);
    assert_eq!(app.speaker_id, 0);
    dispatch_key_event(key(KeyCode::BackTab), &mut orch, &mut app);
    assert_eq!(app.speaker_id, 3, "BackTab must wrap modulo num_speakers");
}

#[tokio::test]
async fn live_voice_command_bus_hooks_sync_tui() {
    let (_td, mut orch, mut app) = build_harness("voice_bus");

    let rt = orch
        .runtime_handle()
        .expect("headless orchestrator must have active RuntimeHandle")
        .clone();

    // 1. PrivateModeSync via RuntimeHandle::set_private_mode
    rt.set_private_mode(true, "mcp_ci")
        .expect("set_private_mode true");
    orch.tick(&mut app);
    assert!(
        app.private_mode,
        "PrivateModeSync must update app.private_mode"
    );

    // 2. ReadOnlySync via safety.read_only tool
    rt.execute_action(
        "safety.read_only",
        json!({ "enabled": true }),
        "mcp_ci",
        Some(1),
        true,
        None,
    )
    .expect("enable read_only");
    orch.tick(&mut app);
    assert!(
        app.safety_read_only,
        "ReadOnlySync must update app.safety_read_only"
    );
    rt.execute_action(
        "safety.read_only",
        json!({ "enabled": false }),
        "mcp_ci",
        Some(2),
        true,
        None,
    )
    .expect("disable read_only");
    orch.tick(&mut app);
    assert!(!app.safety_read_only);

    // 3. ThemeSync via ui.mode tool
    rt.execute_action(
        "ui.mode",
        json!({ "mode": "light" }),
        "mcp_ci",
        Some(3),
        true,
        None,
    )
    .expect("ui.mode light");
    orch.tick(&mut app);
    assert_eq!(
        app.solved_theme.resolved_polarity,
        ResolvedPolarity::Light,
        "ThemeSync must apply Light polarity to TUI"
    );

    // 4. LayoutSync via ui.layout tool
    rt.execute_action(
        "ui.layout",
        json!({ "layout": "zen" }),
        "mcp_ci",
        Some(4),
        true,
        None,
    )
    .expect("ui.layout zen");
    orch.tick(&mut app);
    assert!(app.zen_mode, "LayoutSync must switch TUI into Zen layout");

    // 5. VoiceSpeedSync + VoiceSpeakerSync + MuteSync + BargeInSync via settings.set
    for (idx, (key_name, value)) in [
        ("voice.speed", json!(1.25)),
        ("voice.speaker", json!(2)),
        ("audio.muted", json!(true)),
        ("audio.barge_in", json!(true)),
    ]
    .into_iter()
    .enumerate()
    {
        rt.execute_action(
            "settings.set",
            json!({ "key": key_name, "value": value }),
            "mcp_ci",
            Some(10 + idx as u64),
            true,
            None,
        )
        .unwrap_or_else(|e| panic!("settings.set {key_name} failed: {e}"));
    }
    orch.tick(&mut app);
    assert!(
        (app.tts_speed - 1.25).abs() < 1e-4,
        "VoiceSpeedSync must update tts_speed"
    );
    assert_eq!(app.speaker_id, 2, "VoiceSpeakerSync must update speaker_id");
    assert!(app.muted, "MuteSync must update muted");
    assert_eq!(
        app.barge_in_mode,
        BargeInMode::Auto,
        "BargeInSync(true) must set BargeInMode::Auto"
    );

    // 6. Speak via say_external -> sets Speaking + Hub toast
    rt.say_external(
        "mcp_ci",
        "Hub check complete",
        isr_core::AttentionLevel::Info,
    )
    .expect("say_external");
    orch.tick(&mut app);
    assert_eq!(app.state, TurnState::Speaking);
    assert!(
        app.status_toast
            .as_deref()
            .unwrap_or("")
            .contains("Hub check complete"),
        "Speak bus command must display Hub toast"
    );

    // 7. Interrupt via RuntimeHandle::interrupt -> triggers manual interrupt hook on active turn
    orch.submit_typed_text("tell me a story".into(), &mut app);
    app.status_toast = None;
    rt.interrupt("mcp_ci", "ci_test").expect("interrupt");
    orch.tick(&mut app);
    assert!(
        app.status_toast
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("interrupt"),
        "Interrupt bus command must fire interrupt hook"
    );
}

#[tokio::test]
async fn active_jsr_and_xsr_versions_render_in_all_views() {
    let (td, _orch, mut app) = build_harness("active_versions");

    // 1. Default headless state renders compiled pins JSR v6.2.0 and XSR v6.1.0
    assert_eq!(app.jsr_version, JSR_PIN_VERSION);
    assert_eq!(app.xsr_version, XSR_PIN_VERSION);
    app.asr_ready = true;
    app.tts_ready = true;
    app.xsr_schema = Some("xsr.bundle/v5".into());
    app.xsr_sample_rate_hz = Some(48_000);
    app.inspector_tab = InspectorTab::Hub;

    let studio_v61 = render_frame(&app);
    assert!(
        studio_v61.contains("JSR v6.2.0"),
        "Studio missing JSR v6.2.0"
    );
    assert!(
        studio_v61.contains("XSR v6.1.0"),
        "Studio missing XSR v6.1.0"
    );

    // 2. Active version detector identifies JSR v6.2.0 vs <=v6.1 and XSR v6.1.0 vs v6.2.0
    assert_eq!(
        extract_semver_tag("xsr-v6.2.0-jenny-48k").as_deref(),
        Some("v6.2.0")
    );
    assert_eq!(
        extract_semver_tag("xsr-v6.1.0-jenny-48k").as_deref(),
        Some("v6.1.0")
    );

    let jsr_v62_dir = td.path().join("jsr_model");
    std::fs::create_dir_all(jsr_v62_dir.join("lm")).expect("mkdir jsr lm");
    std::fs::write(jsr_v62_dir.join("arch.json"), "{}").expect("write arch");
    std::fs::write(jsr_v62_dir.join("lm/live-content-fit.json"), "{}").expect("write fit");
    let md_v62 = isr_asr::AsrModelDir::resolve(&jsr_v62_dir).expect("resolve jsr v6.2 dir");
    assert_eq!(detect_active_jsr_version(&md_v62), "v6.2.0");

    let xsr_v61_dir = td.path().join("xsr_model_kestrel");
    std::fs::create_dir_all(&xsr_v61_dir).expect("mkdir xsr v61");
    std::fs::write(xsr_v61_dir.join("hsi_v6_receipt.json"), "{}").expect("write receipt");
    std::fs::write(
        xsr_v61_dir.join("provenance.json"),
        r#"{"bundle_name":"wise_a05_int8"}"#,
    )
    .expect("write provenance");
    assert_eq!(detect_active_xsr_version(&xsr_v61_dir, None), "v6.1.0");

    let xsr_v62_dir = td.path().join("xsr-v6.2.0-jenny-48k");
    std::fs::create_dir_all(&xsr_v62_dir).expect("mkdir xsr v62");
    assert_eq!(detect_active_xsr_version(&xsr_v62_dir, None), "v6.2.0");

    // 3. When an active XSR v6.2.0 W1440 bundle is loaded, Header, Zen, and 5:Hub all display it!
    app.xsr_version = "v6.2.0".into();
    app.xsr_vocoder_tag = Some("W1440".into());

    let studio_v62 = render_frame(&app);
    let header_row = studio_v62.lines().nth(1).unwrap_or("");
    assert!(
        header_row.contains("JSR v6.2.0"),
        "Header missing active JSR v6.2.0"
    );
    assert!(
        header_row.contains("XSR v6.2.0"),
        "Header missing active XSR v6.2.0"
    );
    assert!(
        studio_v62.contains("W1440"),
        "5:Hub missing active XSR W1440 vocoder tag"
    );

    app.zen_mode = true;
    let zen_v62 = render_frame(&app);
    assert!(
        zen_v62.contains("JSR v6.2.0"),
        "Zen view missing active JSR v6.2.0"
    );
    assert!(
        zen_v62.contains("XSR v6.2.0"),
        "Zen view missing active XSR v6.2.0"
    );
    assert!(
        zen_v62.contains("48kHz·W1440"),
        "Zen view missing 48kHz·W1440 tag"
    );
}

#[tokio::test]
async fn owner_draft_never_becomes_a_prompt_after_remote_discard() {
    let (_td, mut orch, mut app) = build_harness("editor_conflict");
    let rt = orch.runtime_handle().expect("runtime").clone();
    orch.submit_typed_text("edit mission".into(), &mut app);
    let view = app.editor.as_ref().expect("open draft");
    rt.editor_request(Some(&view.nonce), Some("discard"))
        .expect("studio discards");
    let before = rt.tape().head_seq().expect("head");
    orch.submit_typed_text("sensitive uncommitted idea".into(), &mut app);
    assert_eq!(before, rt.tape().head_seq().expect("head"));
    assert!(app.editor.is_none());
    assert!(app
        .status_toast
        .as_deref()
        .is_some_and(|s| s.contains("conflict")));
}

#[tokio::test]
async fn plugin_review_requires_visible_complete_subject() {
    let (_td, mut orch, mut app) = build_harness("owner-visibility");
    let sha = "a".repeat(40);
    app.pending_approvals.push(isr_runtime::PendingApproval {
        id: "plugin_example".into(),
        tool_name: "jeryu.pr_review".into(),
        speakable: "Review".into(),
        args: json!({"head_sha":sha,"repo":"demo","number":7}),
        reason: "Owner review".into(),
        requires_second_channel: true,
        created_at: chrono::Utc::now(),
        turn_id: None,
    });
    let full = ratatui::layout::Rect::new(0, 0, 132, 38);
    assert!(render_frame(&app).contains(&sha));
    app.training = demo_training();
    app.training.older();
    send_str("6yn", &mut orch, &mut app);
    assert!(app.training.current().unwrap().label.is_none());
    let (under_approval, displayed) = render_sized(&app, 132, 38);
    assert!(under_approval.contains(&sha));
    assert!(displayed.is_none());
    assert_eq!(
        render::displayed_plugin(full, &app).as_deref(),
        Some("plugin_example")
    );
    assert!(render::displayed_plugin(ratatui::layout::Rect::new(0, 0, 40, 6), &app).is_none());
    app.command_palette_open = true;
    assert!(render::displayed_plugin(full, &app).is_none());
    app.command_palette_open = false;
    orch.resolve_first_approval(true, &mut app);
    assert_eq!(app.pending_approvals.len(), 1);
    app.pending_approvals[0].args = json!({"body":"x".repeat(5000)});
    assert!(render::displayed_plugin(full, &app).is_none());
}

/// Synthetic records for headless rendering only.
fn demo_training() -> crate::training::ReviewFeed {
    use crate::training::{ReviewFeed, TrainingRow};
    ReviewFeed {
        rows: vec![
            TrainingRow {
                turn_id: "demo-active".into(),
                time: "09:17:35".into(),
                status: "Listening".into(),
                active: true,
                live: "What about tomorrow".into(),
                ..Default::default()
            },
            TrainingRow {
                turn_id: "demo-interrupted".into(),
                time: "09:17:21".into(),
                status: "Recorded".into(),
                route: "Local reasoning".into(),
                audio: "2.4 s  ·  16 kHz mono  ·  abcdef012345".into(),
                live: "Is there time for a walk for lunch".into(),
                refined: "Is there time for a walk before lunch?".into(),
                state: "Free until 12:00. Calendar last synced at 09:15.".into(),
                persona: "Helpful and direct".into(),
                goals: "Give one concrete option and leave a buffer for travel.".into(),
                model: "Local model (demo)".into(),
                generated: "Yes, you have nearly three hours before lunch.".into(),
                spoken: "Yes, you have".into(),
                target: "Yes. A 30-minute walk at 11 leaves half an hour to get back.".into(),
                reviewer: "Local reviewer (demo)".into(),
                critique: "Offer a start time and leave room to return.".into(),
                latency_ms: Some(486.2),
                interrupted: true,
                clip_sha: Some("abcdef0123456789".repeat(4)),
                ..Default::default()
            },
            TrainingRow {
                turn_id: "demo-labeled".into(),
                time: "09:17:03".into(),
                status: "Recorded".into(),
                offline_asr: "When is lunch?".into(),
                label: Some(true),
                ..Default::default()
            },
        ],
        retain_audio: true,
        ..Default::default()
    }
}

#[tokio::test]
async fn training_reviews_full_and_stacked_layouts_without_leaking_private_records() {
    let (_td, mut orch, mut app) = build_harness("training_layout");
    send_str("6", &mut orch, &mut app);
    assert!(app.training_visible());
    assert!(render_frame(&app).contains("Waiting for the first turn"));
    app.training = demo_training();
    app.state = TurnState::Listening;
    app.status_toast = None;
    assert!(render_frame(&app).contains("In progress"));
    send_str("j", &mut orch, &mut app);
    let (wide, shown) = render_sized(&app, 132, 38);
    assert!(shown.is_some());
    for text in [
        "6 Training",
        "Recent turns  2/3",
        "Audio saving on",
        "Recent 3",
        "Clips 1",
        "Targets 1",
        "Labeled 1",
        "LIVE",
        "KEEP",
        "Endpoint → first PCM   486 ms",
        "Interrupted",
        "2.4 s",
        "JSR commit",
        "Offline ASR  Pending",
        "Local reasoning",
        "Local model (demo)",
        "Generated",
        "Played",
        "Local reviewer",
        "Offer a start",
        "Target",
        "Calendar last synced",
        "Helpful and direct",
        "Give one concrete",
        "demo-interrupted",
        "abcdef012345",
        "accept/skip",
    ] {
        assert!(wide.contains(text), "missing {text:?}\n{wide}");
    }
    let (small, shown) = render_sized(&app, 72, 24);
    assert!(shown.is_some());
    assert!(small.contains("Endpoint → first PCM"));
    assert!(small.contains("PgUp/PgDn"));
    assert!(render_sized(&app, 26, 10).1.is_none());
    app.training.error = Some("demo read failure".into());
    assert!(render_frame(&app).contains("demo read failure"));
    app.training.error = None;
    app.last_error = Some("demo label save failed".into());
    assert!(render_frame(&app).contains("demo label save failed"));
    app.private_mode = true;
    app.status_toast = Some("sensitive reminder".into());
    for (w, h) in [(132, 38), (72, 24)] {
        let (hidden, displayed) = render_sized(&app, w, h);
        assert!(displayed.is_none());
        assert!(hidden.contains("Training records hidden"));
        for secret in [
            "demo",
            "abcdef",
            "lunch",
            "09:17",
            "sensitive reminder",
            "accept/skip",
        ] {
            assert!(!hidden.contains(secret));
        }
    }
}

#[tokio::test]
async fn training_navigation_pins_turn_ids_and_respects_input_and_modals() {
    let (_td, mut orch, mut app) = build_harness("training_navigation");
    app.training = demo_training();
    send_str("i6yn", &mut orch, &mut app);
    assert!(!app.training_visible());
    assert_eq!(app.input_buf, "6yn");
    dispatch_key_event(key(KeyCode::Esc), &mut orch, &mut app);
    send_str("6", &mut orch, &mut app);
    app.displayed_training = render_sized(&app, 64, 24).1;
    send_str("yn", &mut orch, &mut app);
    assert!(app.training.rows[0].label.is_none());
    dispatch_key_event(key(KeyCode::Down), &mut orch, &mut app);
    assert_eq!(app.training.selected.as_deref(), Some("demo-interrupted"));
    assert_eq!(app.selected_turn, None);
    // The active row was displayed, not the newly selected completed record.
    send_str("y", &mut orch, &mut app);
    assert!(app.training.rows[1].label.is_none());
    app.displayed_training = render_sized(&app, 64, 24).1;
    dispatch_key_event(key(KeyCode::PageDown), &mut orch, &mut app);
    assert!(app.training.scroll > 0);
    for _ in 0..10 {
        dispatch_key_event(key(KeyCode::PageDown), &mut orch, &mut app);
    }
    let end = render_sized(&app, 64, 24).0;
    assert!(end.contains("Clip SHA256"));
    let end_offset = app.training.scroll;
    dispatch_key_event(key(KeyCode::PageUp), &mut orch, &mut app);
    assert!(app.training.scroll < end_offset);
    app.training.rows.insert(
        0,
        crate::training::TrainingRow {
            turn_id: "demo-later".into(),
            ..Default::default()
        },
    );
    assert_eq!(app.training.current().unwrap().turn_id, "demo-interrupted");
    send_str("/jny", &mut orch, &mut app);
    assert_eq!(app.palette_query, "jny");
    assert!(render_sized(&app, 132, 38).1.is_none());
    dispatch_key_event(key(KeyCode::Esc), &mut orch, &mut app);
    app.private_mode = true;
    send_str("gyn", &mut orch, &mut app);
    assert_eq!(app.training.selected.as_deref(), Some("demo-interrupted"));
    assert!(app.training.current().unwrap().label.is_none());
    app.private_mode = false;
    dispatch_key_event(key(KeyCode::Up), &mut orch, &mut app);
    assert_eq!(app.training.current().unwrap().turn_id, "demo-active");
    assert_eq!(app.training.scroll, 0);
    dispatch_key_event(key(KeyCode::End), &mut orch, &mut app);
    assert_eq!(app.training.selected, None);
    assert_eq!(app.training.current().unwrap().turn_id, "demo-later");
    send_str("z", &mut orch, &mut app);
    assert!(!app.training_visible());
}

#[tokio::test]
async fn training_labels_the_visible_model_record_in_tape() {
    let (_td, mut orch, mut app) = build_harness("training_labels");
    send_str("6", &mut orch, &mut app);
    orch.submit_typed_text("Why is the night sky dark?".into(), &mut app);

    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            orch.tick(&mut app);
            if app.training.current().is_some_and(|r| !r.active) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("mock model turn must appear after it closes");
    let turn_id = app.training.current().unwrap().turn_id.clone();
    let tape = orch.runtime_handle().unwrap().tape().clone();
    let label = || tape.project_turn(&turn_id).unwrap().unwrap().human_decision;
    assert_eq!(label(), None);
    send_str("y", &mut orch, &mut app);
    assert_eq!(
        label(),
        None,
        "do not label before the first displayed frame"
    );
    app.displayed_training = render_sized(&app, 132, 38).1;
    dispatch_key_event(alt(KeyCode::Char('y')), &mut orch, &mut app);
    assert_eq!(label(), None);
    app.training.rows[0].target = "Changed since the last draw".into();
    send_str("y", &mut orch, &mut app);
    assert_eq!(label(), None, "a replacement target needs its own frame");
    app.displayed_training = render_sized(&app, 132, 38).1;
    send_str("y", &mut orch, &mut app);
    assert_eq!(label().as_deref(), Some("accepted"));
    app.displayed_training = render_sized(&app, 132, 38).1;
    send_str("n", &mut orch, &mut app);
    assert_eq!(label().as_deref(), Some("discarded"));
}

#[tokio::test]
async fn training_does_not_revive_a_private_turn_when_privacy_changes_mid_reply() {
    let (td, mut orch, mut app) = build_harness("training_private");
    send_str("6p", &mut orch, &mut app);
    assert!(app.private_mode);
    orch.submit_typed_text("Explain a private astronomy idea".into(), &mut app);
    let id = app.turns.last().unwrap().turn_id.clone();
    send_str("p", &mut orch, &mut app);
    let tape = orch.runtime_handle().unwrap().tape().clone();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            orch.tick(&mut app);
            let v = tape.project_turn(&id).unwrap().unwrap();
            if let Some(outcome) = v.outcome {
                assert_eq!(outcome, isr_core::TurnOutcome::Private);
                assert!(v.spoken_text.is_empty());
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(app.training.rows.is_empty());
    assert_eq!(app.dataset_turns, 0);
    let ds = isr_teacher::DatasetStore::open(td.path()).unwrap();
    assert!(ds.read_all().unwrap().is_empty());
}

#[tokio::test]
async fn training_waits_for_tape_writer_then_recovers_without_restart() {
    use std::time::Duration;

    let td = TempDirGuard::new("training_writer_handoff");
    let writer = isr_tape::TapeStore::open(td.path()).expect("first ISR owns Tape");
    let initial_seq = writer.head_seq().unwrap();
    let (mut orch, mut app) = VoiceOrchestrator::build_headless_for_test(td.path().to_owned())
        .expect("second ISR can start while Tape is busy");
    assert!(orch.runtime_handle().is_none());

    send_str("6", &mut orch, &mut app);
    orch.tick(&mut app);
    let (frame, displayed) = render_sized(&app, 132, 38);
    let waiting = frame.to_ascii_lowercase();
    assert!(
        waiting.contains("wait") || waiting.contains("retry"),
        "{frame}"
    );
    assert!(
        waiting.contains("pid") && frame.contains(&std::process::id().to_string()),
        "{frame}"
    );
    assert!(displayed.is_none() && app.training.rows.is_empty());
    assert!(!frame.contains("accept/skip"));
    send_str("ynp", &mut orch, &mut app);
    orch.tick(&mut app);
    assert!(render_frame(&app).contains("Training records hidden"));
    send_str("p", &mut orch, &mut app);
    assert!(orch.runtime_handle().is_none());
    assert_eq!(writer.head_seq().unwrap(), initial_seq);
    assert!(isr_teacher::DatasetStore::open(td.path())
        .unwrap()
        .read_all()
        .unwrap()
        .is_empty());

    drop(writer);
    tokio::time::timeout(Duration::from_secs(8), async {
        loop {
            orch.tick(&mut app);
            if orch.runtime_handle().is_some() && app.training.error.is_none() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("second ISR must acquire Tape and clear the waiting notice");
    assert!(app.training_visible());
    let prompt = "How do glaciers form?";
    orch.submit_typed_text(prompt.into(), &mut app);
    let id = app.turns.last().expect("new model turn").turn_id.clone();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            orch.tick(&mut app);
            if app
                .training
                .current()
                .is_some_and(|r| r.turn_id == id && !r.active)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("new turn must become reviewable in the open Training view");
    let (frame, displayed) = render_sized(&app, 132, 38);
    assert!(
        frame.contains(prompt) && frame.contains("accept/skip"),
        "{frame}"
    );
    app.displayed_training = displayed;
    send_str("y", &mut orch, &mut app);
    let turn = orch
        .runtime_handle()
        .unwrap()
        .tape()
        .project_turn(&id)
        .unwrap()
        .unwrap();
    assert_eq!(turn.human_decision.as_deref(), Some("accepted"));
}

#[tokio::test]
async fn instant_question_bypasses_model_and_only_records_the_action_id() {
    use isr_core::TapePayload;
    let (_td, mut orch, mut app) = build_harness("instant");
    send_str("7", &mut orch, &mut app);
    assert!(render_frame(&app).contains("Run Jankurai audit"));
    send_str("iJarvis, please tell me the time!", &mut orch, &mut app);
    dispatch_key_event(key(KeyCode::Enter), &mut orch, &mut app);
    tokio::time::timeout(std::time::Duration::from_secs(3), async {
        while app.turns.is_empty() {
            orch.tick(&mut app);
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("instant answer");
    assert_eq!(app.turns.len(), 1);
    assert_eq!(
        app.turns[0].tool_badge.as_deref(),
        Some("command:clock.local")
    );
    assert!(render_frame(&app).contains("clock.local"));
    let events = orch
        .runtime_handle()
        .unwrap()
        .tape()
        .query_events(&Default::default())
        .unwrap();
    assert!(events.iter().any(|e| matches!(&e.payload, TapePayload::CommandFired { command_id, .. } if command_id == "clock.local")));
    assert!(!events.iter().any(|e| matches!(
        e.payload,
        TapePayload::LlmRequest { .. } | TapePayload::InputTyped { .. }
    )));
}

#[tokio::test]
async fn commands_require_visible_confirmation_and_practice_is_discardable() {
    use crate::commands::practice::Mode;
    let (_td, mut orch, mut app) = build_harness("practice");
    app.commands.ready = true;
    orch.submit_typed_text("Add new command".into(), &mut app);
    assert!(app.commands_visible());
    assert!(matches!(app.commands.mode, Mode::Edit { .. }));
    send_str("Run January audit", &mut orch, &mut app);
    dispatch_key_event(ctrl('u'), &mut orch, &mut app);
    send_str("My Jankurai audit", &mut orch, &mut app);
    assert!(render_frame(&app).contains("My Jankurai audit"));
    dispatch_key_event(key(KeyCode::Esc), &mut orch, &mut app);
    send_str("------", &mut orch, &mut app);
    assert_eq!(app.commands.goal, 5);
    send_str("++++++++++t", &mut orch, &mut app);
    assert!(render_frame(&app).contains("Take 1 of 10"));
    assert!(matches!(app.commands.mode, Mode::Practice(_)));
    dispatch_key_event(key(KeyCode::Esc), &mut orch, &mut app);
    assert!(!app.commands.modal());
    orch.submit_typed_text("Run Jankurai audit".into(), &mut app);
    assert!(matches!(app.commands.mode, Mode::Confirm { .. }));
    assert!(render_sized(&app, 42, 16).0.contains("Enlarge"));
    send_str("Y", &mut orch, &mut app);
    assert!(app.commands.modal(), "unseen audit must not start");
    app.commands.confirmation_visible = true;
    send_str("y", &mut orch, &mut app);
    assert!(app.commands.modal());
    dispatch_key_event(key(KeyCode::Esc), &mut orch, &mut app);
    app.safety_read_only = true;
    orch.submit_typed_text("Run Jankurai audit".into(), &mut app);
    assert!(!app.commands.modal());
    assert!(app.turns.is_empty());
    assert!(!orch
        .runtime_handle()
        .unwrap()
        .tape()
        .query_events(&Default::default())
        .unwrap()
        .iter()
        .any(|e| matches!(
            e.payload,
            isr_core::TapePayload::CommandFired { .. } | isr_core::TapePayload::LlmRequest { .. }
        )));
}
