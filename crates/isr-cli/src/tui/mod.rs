//! Interactive power-aware terminal event loop (4 Hz Dormant / 35 Hz Active) and headless
//! `--smoke-render` verification across all themes, states, and Zen/Studio layouts.

pub mod app;
pub mod canvas;
pub mod fx;
pub mod render;
pub mod theme;

use std::io;
use std::time::Instant;

use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use isr_core::{IsrConfig, LatencyStats, TeacherReview, TeacherScores, TurnState, TTS_SPEED_STEP};
use ratatui::backend::{CrosstermBackend, TestBackend};
use ratatui::Terminal;

use crate::orchestrator::VoiceOrchestrator;
use crate::power::PowerSnapshot;
use crate::tui::app::{AppState, DisplayTurn};
use crate::tui::fx::AdaptiveCadence;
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
    let mut last_frame = Instant::now();
    let mut last_draw = Instant::now() - std::time::Duration::from_secs(1);
    loop {
        orch.tick(app);
        let dt_s = last_frame.elapsed().as_secs_f32();
        last_frame = Instant::now();
        app.step_fx(dt_s);

        // D2: Decouple adaptive draw cadence (4 Hz Dormant vs 35 Hz Active) from audio polling
        // cadence (<= 20 ms) so dormant sleep never starves microphone capture.
        let (draw_interval, _fps) = AdaptiveCadence::poll_interval(app.state, app.input_mode);
        if last_draw.elapsed() >= draw_interval {
            terminal
                .draw(|f| render::draw(f, app))
                .map_err(|e| e.to_string())?;
            last_draw = Instant::now();
        }

        let poll_dur = draw_interval.min(std::time::Duration::from_millis(20));
        if event::poll(poll_dur).map_err(|e| e.to_string())? {
            if let Event::Key(key) = event::read().map_err(|e| e.to_string())? {
                let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
                let alt = key.modifiers.contains(KeyModifiers::ALT);

                if ctrl {
                    match key.code {
                        KeyCode::Char('q') | KeyCode::Char('c') => break,
                        KeyCode::Char('n') => {
                            orch.new_session(app);
                            continue;
                        }
                        KeyCode::Char(']') => {
                            orch.adjust_speed(TTS_SPEED_STEP, app);
                            continue;
                        }
                        KeyCode::Char('[') => {
                            orch.adjust_speed(-TTS_SPEED_STEP, app);
                            continue;
                        }
                        KeyCode::Char('0') => {
                            orch.reset_speed(app);
                            continue;
                        }
                        _ => {}
                    }
                }

                // XSR-compatible global speed shortcuts (work even while typing in input mode).
                match key.code {
                    KeyCode::F(10) => {
                        orch.adjust_speed(TTS_SPEED_STEP, app);
                        continue;
                    }
                    KeyCode::F(9) => {
                        orch.adjust_speed(-TTS_SPEED_STEP, app);
                        continue;
                    }
                    KeyCode::Right if alt => {
                        orch.adjust_speed(TTS_SPEED_STEP, app);
                        continue;
                    }
                    KeyCode::Left if alt => {
                        orch.adjust_speed(-TTS_SPEED_STEP, app);
                        continue;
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

/// Render all 4 themes × 7 states (including `Dormant`) × 2 layouts (Zen + Studio) via `TestBackend`.
pub fn run_smoke_render() -> Result<(), String> {
    let themes = [
        ThemeKind::Obsidian,
        ThemeKind::Ember,
        ThemeKind::Phosphor,
        ThemeKind::Nord,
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
        app.power = PowerSnapshot {
            cpu_pct: 0.4,
            rss_mb: 168.0,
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
            tool_badge: Some("memory saved".into()),
        });
        app.selected_turn = Some(0);
        app.latest_review = app.turns[0].teacher_review.clone();
        app.push_mic_level(0.55);
        app.tts_waveform = vec![0.2, 0.65, 0.9, 0.4, 0.3];
        app.step_fx(0.03);

        for zen in layouts {
            app.zen_mode = zen;
            for ablit in [false, true] {
                app.abliterated = ablit;
                for st in states {
                    app.state = st;
                    let backend = TestBackend::new(132, 38);
                    let Ok(mut terminal) = Terminal::new(backend);
                    let Ok(_) = terminal.draw(|f| render::draw(f, &app));
                }
            }
        }
    }
    println!(
        "OK: rendered {} themes x {} states x {} layouts ({} frames) cleanly via TestBackend",
        themes.len(),
        states.len(),
        layouts.len(),
        themes.len() * states.len() * layouts.len()
    );
    Ok(())
}
