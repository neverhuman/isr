//! Interactive terminal event loop and headless `--smoke-render` verification.

pub mod app;
pub mod render;
pub mod theme;

use std::io;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use isr_core::{IsrConfig, LatencyStats, TeacherReview, TeacherScores, TurnState};
use ratatui::backend::{CrosstermBackend, TestBackend};
use ratatui::Terminal;

use crate::orchestrator::VoiceOrchestrator;
use crate::tui::app::{AppState, DisplayTurn};
use crate::tui::theme::ThemeKind;

pub fn run_tui(cfg: IsrConfig, initial_theme: ThemeKind, smoke_render: bool) -> Result<(), String> {
    if smoke_render {
        return run_smoke_render();
    }

    let (mut orch, mut app) = VoiceOrchestrator::build(cfg)?;
    app.theme = initial_theme;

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

fn run_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    orch: &mut VoiceOrchestrator,
    app: &mut AppState,
) -> Result<(), String> {
    loop {
        orch.tick(app);
        terminal
            .draw(|f| render::draw(f, app))
            .map_err(|e| e.to_string())?;

        if event::poll(Duration::from_millis(18)).map_err(|e| e.to_string())? {
            if let Event::Key(key) = event::read().map_err(|e| e.to_string())? {
                if key.modifiers.contains(KeyModifiers::CONTROL)
                    && matches!(key.code, KeyCode::Char('q') | KeyCode::Char('c'))
                {
                    break;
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
                        KeyCode::Char(c) => {
                            app.input_buf.push(c);
                        }
                        _ => {}
                    }
                    continue;
                }

                match key.code {
                    KeyCode::Char(' ') | KeyCode::Esc => {
                        orch.trigger_manual_interrupt(app);
                    }
                    KeyCode::Char('i') => {
                        app.input_mode = true;
                        app.input_buf.clear();
                    }
                    KeyCode::Char('m') => {
                        orch.toggle_mute(app);
                    }
                    KeyCode::Char('e') => {
                        orch.cycle_barge_in(app);
                    }
                    KeyCode::Char('t') => {
                        app.show_inspector = !app.show_inspector;
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        app.select_prev_turn();
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        app.select_next_turn();
                    }
                    KeyCode::End | KeyCode::Char('g') => {
                        app.selected_turn = None;
                    }
                    KeyCode::Char('y') => {
                        orch.set_selected_turn_override(true, app);
                    }
                    KeyCode::Char('n') => {
                        orch.set_selected_turn_override(false, app);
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
                        app.theme = app.theme.cycle();
                        app.status_toast = Some(format!("Theme: {}", app.theme.name()));
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

/// Render all 4 themes across all conversation states via headless `TestBackend`.
pub fn run_smoke_render() -> Result<(), String> {
    let themes = [
        ThemeKind::Obsidian,
        ThemeKind::Ember,
        ThemeKind::Phosphor,
        ThemeKind::Nord,
    ];
    let states = [
        TurnState::Listening,
        TurnState::Thinking,
        TurnState::Speaking,
        TurnState::SoftDucking,
        TurnState::Interrupted,
        TurnState::Muted,
    ];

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
        app.live_partial = "actually tell me about Kyoto".into();
        app.memory_facts = vec![
            "User prefers concise 2-sentence spoken answers".into(),
            "User runs ISR on Apple Silicon".into(),
        ];
        app.dataset_turns = 12;
        app.dataset_reviewed = 11;
        app.dataset_interrupted = 3;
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
            erle_db: 15.8,
            delay_ms: 28.0,
            double_talk: false,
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
        });
        app.selected_turn = Some(0);
        app.latest_review = app.turns[0].teacher_review.clone();

        for st in states {
            app.state = st;
            let backend = TestBackend::new(128, 36);
            let mut terminal = Terminal::new(backend).map_err(|e| e.to_string())?;
            terminal
                .draw(|f| render::draw(f, &app))
                .map_err(|e| e.to_string())?;
        }
    }
    println!(
        "OK: rendered {} themes x {} states cleanly via TestBackend",
        themes.len(),
        states.len()
    );
    Ok(())
}
