//! Interactive power-aware terminal event loop (4 Hz Dormant / 35 Hz Active) and headless
//! `--smoke-render` verification across all 8 OKLCH Light/Dark themes, states, modals, and layouts.

pub mod app;
pub mod canvas;
mod commands;
pub mod fx;
pub mod panels;
pub mod render;
pub mod theme;
mod training;

#[cfg(test)]
mod action_tests;

use std::io;
use std::time::Instant;

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use isr_core::{IsrConfig, LatencyStats, TeacherReview, TeacherScores, TurnState, TTS_SPEED_STEP};
use isr_runtime::{ActionCard, PendingApproval};
use isr_theme::Polarity;
use ratatui::backend::{CrosstermBackend, TestBackend};
use ratatui::Terminal;

use crate::orchestrator::VoiceOrchestrator;
use crate::power::PowerSnapshot;
use crate::tui::app::{AppState, DisplayTurn, InspectorTab};
use crate::tui::fx::AdaptiveCadence;
use crate::tui::theme::ThemeKind;

pub fn run_tui(
    cfg: IsrConfig,
    initial_theme: ThemeKind,
    mode_override: Option<Polarity>,
    smoke_render: bool,
) -> Result<(), String> {
    if smoke_render {
        return run_smoke_render();
    }

    let (mut orch, mut app) = VoiceOrchestrator::build(cfg)?;
    let solved = initial_theme.solve(mode_override);
    app.apply_solved_theme(solved);
    if let Some(pol) = mode_override {
        let mode_str = match pol {
            Polarity::Dark => "dark",
            Polarity::Light => "light",
            Polarity::Auto => "auto",
        };
        orch.apply_theme_mode(mode_str, &mut app);
    } else if initial_theme != ThemeKind::Obsidian {
        orch.apply_theme_preset(initial_theme.id(), &mut app);
    }

    enable_raw_mode().map_err(|e| format!("failed to enable raw mode: {e}"))?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen).map_err(|e| e.to_string())?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend).map_err(|e| e.to_string())?;

    let result = run_loop(&mut terminal, &mut orch, &mut app);

    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen);
    let _ = terminal.show_cursor();
    result
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyDispatchOutcome {
    Continue,
    Quit,
}

/// Dispatch a single terminal key event against the live [`VoiceOrchestrator`] and [`AppState`].
/// Shared 1:1 between the interactive terminal loop and zero-audio automated CI action tests.
pub fn dispatch_key_event(
    key: KeyEvent,
    orch: &mut VoiceOrchestrator,
    app: &mut AppState,
) -> KeyDispatchOutcome {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);

    if !ctrl
        && !alt
        && !app.command_palette_open
        && !app.input_mode
        && !app.training_visible()
        && !app.commands_visible()
        && !matches!(key.code, KeyCode::Char('6' | '7'))
    {
        if let Some(panel) = app.surface_panel.clone() {
            if let Some(action) = panels::dispatch_surface_key(&panel, key.code) {
                if let Some(cmd) = action.args.get("command").and_then(|v| v.as_str()) {
                    orch.submit_typed_text(cmd.to_owned(), app);
                    return KeyDispatchOutcome::Continue;
                }
            }
        }
    }
    if app.commands_visible()
        && !app.command_palette_open
        && !app.input_mode
        && commands::key(key, orch, app)
    {
        return KeyDispatchOutcome::Continue;
    }
    if ctrl && app.editor.is_some() && !app.command_palette_open && !app.training_visible() {
        let action = match key.code {
            KeyCode::Char('s') => Some("save"),
            KeyCode::Char('z') => Some("undo edit"),
            _ => None,
        };
        if let Some(action) = action {
            if app.input_buf.is_empty() {
                orch.submit_typed_text(action.into(), app)
            } else {
                app.status_toast = Some("Finish this line first.".into());
            }
            return KeyDispatchOutcome::Continue;
        }
    }
    if ctrl {
        match key.code {
            KeyCode::Char('q') | KeyCode::Char('c') => return KeyDispatchOutcome::Quit,
            KeyCode::Char('p') => {
                app.command_palette_open = !app.command_palette_open;
                app.palette_query.clear();
                app.palette_cursor = 0;
                return KeyDispatchOutcome::Continue;
            }
            KeyCode::Char('n') => {
                orch.new_session(app);
                return KeyDispatchOutcome::Continue;
            }
            KeyCode::Char(']') => {
                orch.adjust_speed(TTS_SPEED_STEP, app);
                return KeyDispatchOutcome::Continue;
            }
            KeyCode::Char('[') => {
                orch.adjust_speed(-TTS_SPEED_STEP, app);
                return KeyDispatchOutcome::Continue;
            }
            KeyCode::Char('0') => {
                orch.reset_speed(app);
                return KeyDispatchOutcome::Continue;
            }
            _ => {}
        }
    }

    // Command Palette Modal key handling
    if app.command_palette_open {
        let filtered = app.filtered_palette_commands();
        match key.code {
            KeyCode::Esc => {
                app.command_palette_open = false;
                app.palette_query.clear();
            }
            KeyCode::Up => {
                app.palette_cursor = app.palette_cursor.saturating_sub(1);
            }
            KeyCode::Down if !filtered.is_empty() => {
                app.palette_cursor = (app.palette_cursor + 1).min(filtered.len() - 1);
            }
            KeyCode::Enter => {
                let cmd_text = filtered
                    .get(app.palette_cursor)
                    .map(|c| c.command.clone())
                    .unwrap_or_else(|| app.palette_query.trim().to_owned());
                app.command_palette_open = false;
                app.palette_query.clear();
                if !cmd_text.is_empty() {
                    orch.submit_typed_text(cmd_text, app);
                }
            }
            KeyCode::Backspace => {
                app.palette_query.pop();
                app.palette_cursor = 0;
            }
            KeyCode::Char(c) if !ctrl && !alt => {
                app.palette_query.push(c);
                app.palette_cursor = 0;
            }
            _ => {}
        }
        return KeyDispatchOutcome::Continue;
    }

    // XSR-compatible global speed shortcuts (work even while typing in input mode).
    match key.code {
        KeyCode::F(10) => {
            orch.adjust_speed(TTS_SPEED_STEP, app);
            return KeyDispatchOutcome::Continue;
        }
        KeyCode::F(9) => {
            orch.adjust_speed(-TTS_SPEED_STEP, app);
            return KeyDispatchOutcome::Continue;
        }
        KeyCode::Right if alt => {
            orch.adjust_speed(TTS_SPEED_STEP, app);
            return KeyDispatchOutcome::Continue;
        }
        KeyCode::Left if alt => {
            orch.adjust_speed(-TTS_SPEED_STEP, app);
            return KeyDispatchOutcome::Continue;
        }
        _ => {}
    }

    if app.input_mode {
        match key.code {
            KeyCode::Esc => {
                app.input_mode = false;
                app.input_buf.clear();
            }
            KeyCode::Enter => {
                let text = std::mem::take(&mut app.input_buf);
                app.input_mode = false;
                orch.submit_typed_text(text, app);
            }
            KeyCode::Backspace => {
                app.input_buf.pop();
            }
            KeyCode::Char(c) if !ctrl && !alt => {
                app.input_buf.push(c);
            }
            _ => {}
        }
        return KeyDispatchOutcome::Continue;
    }

    if app.training_visible() && (ctrl || alt || training::handle_key(key, app, orch)) {
        return KeyDispatchOutcome::Continue;
    }

    match key.code {
        KeyCode::Char(' ') | KeyCode::Esc => {
            orch.trigger_manual_interrupt(app);
        }
        KeyCode::Char('/') => {
            app.command_palette_open = true;
            app.palette_query.clear();
            app.palette_cursor = 0;
        }
        KeyCode::Char('i') => {
            app.input_mode = true;
            app.input_buf.clear();
        }
        KeyCode::Char('u') => {
            orch.undo_last(app);
        }
        KeyCode::Char('U') => {
            orch.redo_last(app);
        }
        KeyCode::Char('l') => {
            orch.toggle_light_dark(app);
        }
        KeyCode::Char('A') => {
            orch.resolve_first_approval(true, app);
        }
        KeyCode::Char('D') => {
            orch.resolve_first_approval(false, app);
        }
        KeyCode::Char(d @ '1'..='7') if !ctrl && !alt => {
            if let Some(tab) = InspectorTab::from_digit(d) {
                app.inspector_tab = tab;
                app.show_inspector = true;
                app.zen_mode = false;
            }
        }
        KeyCode::Char('z') => {
            app.zen_mode = !app.zen_mode;
            app.status_toast = Some(
                if app.zen_mode {
                    "JARVIS Zen layout"
                } else {
                    "Studio Inspector layout"
                }
                .into(),
            );
        }
        KeyCode::Char('s') => {
            orch.toggle_sleep_gate(app);
        }
        KeyCode::Char('w') => {
            orch.toggle_wake_word(app);
        }
        KeyCode::Char('c') => {
            orch.toggle_chimes(app);
        }
        KeyCode::Char('a') => {
            orch.toggle_abliterated(app);
        }
        KeyCode::Char('[') => {
            orch.adjust_speed(-TTS_SPEED_STEP, app);
        }
        KeyCode::Char(']') => {
            orch.adjust_speed(TTS_SPEED_STEP, app);
        }
        KeyCode::Char('0') => {
            orch.reset_speed(app);
        }
        KeyCode::Char('m') => {
            orch.toggle_mute(app);
        }
        KeyCode::Char('e') => {
            orch.cycle_barge_in(app);
        }
        KeyCode::Char('p') => {
            orch.toggle_private_mode(app);
        }
        KeyCode::Char('t') => {
            app.show_inspector = !app.show_inspector;
        }
        KeyCode::Up | KeyCode::Char('k') => {
            app.select_next_turn();
        }
        KeyCode::Down | KeyCode::Char('j') => {
            app.select_prev_turn();
        }
        KeyCode::Home | KeyCode::End | KeyCode::Char('g') => {
            app.selected_turn = None;
        }
        KeyCode::Char(c @ ('y' | 'n')) if app.displayed_training.is_none() => {
            orch.set_selected_turn_override(c == 'y', app);
        }
        KeyCode::Char('x') => {
            orch.export_dataset_now(app);
        }
        KeyCode::Tab => {
            orch.cycle_speaker(app, 1);
        }
        KeyCode::BackTab => {
            orch.cycle_speaker(app, -1);
        }
        KeyCode::F(2) => {
            let next = app.theme.cycle();
            orch.apply_theme_preset(next.id(), app);
        }
        _ => {}
    }
    KeyDispatchOutcome::Continue
}

fn run_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    orch: &mut VoiceOrchestrator,
    app: &mut AppState,
) -> Result<(), String> {
    let mut last_frame = Instant::now();
    let mut last_draw = Instant::now();
    let mut redraw = true;
    loop {
        orch.tick(app);
        let dt_s = last_frame.elapsed().as_secs_f32();
        last_frame = Instant::now();
        app.step_fx(dt_s);

        let (draw_interval, _fps) =
            AdaptiveCadence::poll_interval(app.state, app.input_mode || app.command_palette_open);
        if redraw || last_draw.elapsed() >= draw_interval {
            redraw = false;
            let mut displayed_training = None;
            let frame = terminal
                .draw(|f| displayed_training = render::draw_frame(f, app))
                .map_err(|e| e.to_string())?;
            app.displayed_training = displayed_training;
            let visible = app.commands_visible()
                && !app.private_mode
                && !app.input_mode
                && !app.command_palette_open
                && app.pending_approvals.is_empty();
            app.commands.confirmation_visible = visible
                && frame.area.width >= 56
                && frame.area.height >= 20
                && matches!(
                    app.commands.mode,
                    crate::commands::practice::Mode::Confirm { .. }
                        | crate::commands::practice::Mode::Remove
                );
            app.commands.practice_visible = visible
                && frame.area.width >= 38
                && frame.area.height >= 16
                && matches!(
                    app.commands.mode,
                    crate::commands::practice::Mode::Practice(_)
                );
            app.displayed_plugin = render::displayed_plugin(frame.area, app);
            last_draw = Instant::now();
        }

        let poll_dur = draw_interval.min(std::time::Duration::from_millis(20));
        if event::poll(poll_dur).map_err(|e| e.to_string())? {
            match event::read().map_err(|e| e.to_string())? {
                Event::Key(key) => {
                    // Render selection changes before reading a possible label, even at 4 Hz.
                    let was_training = app.training_visible() || app.commands_visible();
                    if dispatch_key_event(key, orch, app) == KeyDispatchOutcome::Quit {
                        break;
                    }
                    redraw = was_training || app.training_visible() || app.commands_visible();
                }
                Event::Resize(_, _) => redraw = true,
                _ => {}
            }
        }
    }
    Ok(())
}

/// Render all 8 Light & Dark OKLCH themes × 7 states × 7 inspector tabs + Command Palette +
/// Second-Channel Approval modal via `TestBackend`.
pub fn run_smoke_render() -> Result<(), String> {
    let themes = [
        ThemeKind::Obsidian,
        ThemeKind::Paper,
        ThemeKind::Ember,
        ThemeKind::Solar,
        ThemeKind::Phosphor,
        ThemeKind::Nord,
        ThemeKind::SlateLight,
        ThemeKind::Oled,
    ];
    let states = [
        TurnState::Dormant,
        TurnState::Listening,
        TurnState::Thinking,
        TurnState::Speaking,
        TurnState::SoftDucking,
        TurnState::Interrupted,
        TurnState::Muted,
    ];
    let layouts = [false, true];
    let mut frames = 0usize;

    for theme in themes {
        let mut app = AppState::new(
            theme,
            isr_core::BargeInMode::Auto,
            0,
            2338,
            "mlx-community/Qwen3.5-4B-4bit".into(),
            "Anthropic:claude-sonnet-4-5".into(),
            "CoreAudio (MacBook Pro Mic @ 48000Hz)".into(),
            "CoreAudio (48000Hz)".into(),
            true,
            true,
        );
        app.live_partial = "switch to paper light mode".into();
        app.memory_facts = vec![
            "User prefers concise 2-sentence spoken answers".into(),
            "User runs ISR on Apple Silicon".into(),
        ];
        app.connected_mcp_servers = vec!["fleet".into(), "dev".into(), "calendar".into()];
        app.total_tools = 58;
        app.tape_head_seq = 42;
        app.state_rev = 19;
        app.state_snapshot_lines = vec![
            ("ui/theme/preset".into(), theme.id().into()),
            ("fleet/xbabe2/run".into(), "417/600 running".into()),
        ];
        app.push_action_card(ActionCard {
            title: format!("Theme: {}", theme.name()),
            summary: app.solved_theme.spoken_explanation(),
            badge: app.solved_theme.resolved_polarity.label().to_uppercase(),
            undo_token: Some("undo_19_abcd1234".into()),
            details: serde_json::json!({}),
        });
        app.dataset_turns = 12;
        app.dataset_reviewed = 11;
        app.dataset_interrupted = 3;
        app.power = PowerSnapshot {
            cpu_pct: Some(0.4),
            rss_mb: Some(168.0),
            sleep_duty_pct: 88.5,
            current_fps: 4,
            wake_count: 7,
        };
        app.last_latencies = LatencyStats {
            asr_live_ms: 5.2,
            asr_commit_ms: Some(38.0),
            llm_ttft_ms: 62.4,
            llm_total_ms: 215.0,
            llm_tokens: 34,
            tts_ttfa_ms: 7.8,
            e2e_speech_to_audio_ms: 412.0,
        };
        app.aec_stats = isr_audio::AecStats {
            active: true,
            erle_db: 20.7,
            delay_ms: 30.5,
            double_talk: false,
            ..Default::default()
        };
        app.turns.push(DisplayTurn {
            turn_id: "smoke-1".into(),
            user_live: "what is the fastest way to get from tokyo to kyoto".into(),
            user_text: "What is the fastest way to get from Tokyo to Kyoto?".into(),
            user_refined: true,
            assistant_spoken: "Take the Nozomi Shinkansen from Tokyo Station, it takes about"
                .into(),
            assistant_unspoken: "two hours and fifteen minutes and departs every ten minutes."
                .into(),
            was_interrupted: true,
            interrupted_at_ms: Some(1420),
            latencies: app.last_latencies.clone(),
            teacher_review: Some(TeacherReview {
                turn_id: "smoke-1".into(),
                teacher_model: "claude-sonnet-4-5".into(),
                reviewed_at_utc: chrono::Utc::now(),
                ideal_response:
                    "The Nozomi bullet train gets you from Tokyo to Kyoto in just over two hours."
                        .into(),
                should_have_routed: None,
                scores: TeacherScores {
                    helpfulness: 5,
                    naturalness: 4,
                    conciseness: 4,
                    interruption_recovery: 5,
                },
                critique: "Cut schedule details since the user interrupted early.".into(),
                memory_updates: vec![],
                train_worthy: true,
            }),
            human_override: Some(true),
            tool_badge: Some("ui.mode".into()),
        });
        app.selected_turn = Some(0);
        app.latest_review = app.turns[0].teacher_review.clone();
        app.push_mic_level(0.55);
        app.tts_waveform = vec![0.2, 0.65, 0.9, 0.4, 0.3];
        app.step_fx(0.03);

        for zen in layouts {
            app.zen_mode = zen;
            for st in states {
                app.state = st;
                let backend = TestBackend::new(132, 38);
                let Ok(mut terminal) = Terminal::new(backend);
                let Ok(_) = terminal.draw(|f| render::draw(f, &app));
                frames += 1;
            }
        }

        // Verify all Inspector Tabs + Command Palette + Approval Modal + Private/Read-Only badges
        app.zen_mode = false;
        app.private_mode = true;
        app.safety_read_only = true;
        for tab in InspectorTab::all() {
            app.inspector_tab = tab;
            let backend = TestBackend::new(132, 38);
            let Ok(mut terminal) = Terminal::new(backend);
            let Ok(_) = terminal.draw(|f| render::draw(f, &app));
            frames += 1;
        }
        app.private_mode = false;
        app.inspector_tab = InspectorTab::Training;
        app.training.rows = vec![crate::training::TrainingRow {
            turn_id: "smoke-1".into(),
            time: "12:34:56".into(),
            status: "Demo".into(),
            live: app.turns[0].user_live.clone(),
            generated: app.turns[0].assistant_spoken.clone(),
            ..Default::default()
        }];
        let Ok(mut terminal) = Terminal::new(TestBackend::new(80, 24));
        let Ok(_) = terminal.draw(|f| render::draw(f, &app));
        frames += 1;
        app.private_mode = true;
        app.command_palette_open = true;
        app.pending_approvals.push(PendingApproval {
            id: "appr_smoke".into(),
            tool_name: "calendar.create_event".into(),
            speakable: "create calendar event".into(),
            args: serde_json::json!({"title": "Design Review"}),
            reason: "Confirm create calendar event?".into(),
            requires_second_channel: true,
            created_at: chrono::Utc::now(),
            turn_id: Some("smoke-1".into()),
        });
        let backend = TestBackend::new(132, 38);
        let Ok(mut terminal) = Terminal::new(backend);
        let Ok(_) = terminal.draw(|f| render::draw(f, &app));
        frames += 1;
    }
    println!(
        "OK: rendered {} OKLCH Light/Dark themes x {} states x {} layouts + 7 tabs + modals ({} frames) cleanly via TestBackend",
        themes.len(),
        states.len(),
        layouts.len(),
        frames
    );
    Ok(())
}
