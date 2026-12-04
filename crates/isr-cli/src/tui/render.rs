//! Pure-Rust `ratatui` renderer for the `isr` full-duplex voice assistant studio.

use isr_core::TurnState;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, Paragraph, Sparkline, Wrap};
use ratatui::Frame;

use crate::tui::app::AppState;
use crate::tui::theme::Palette;

pub fn draw(f: &mut Frame<'_>, app: &AppState) {
    let p = app.theme.palette();
    let area = f.area();

    // Fill background cleanly
    f.render_widget(Block::default().style(Style::default().bg(p.bg)), area);

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Header + latency strip
            Constraint::Min(10),   // Main workspace
            Constraint::Length(3), // Input / hotkey footer
        ])
        .split(area);

    render_header(f, root[0], app, p);

    if app.show_inspector && area.width >= 96 {
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(63), Constraint::Percentage(37)])
            .split(root[1]);
        render_conversation(f, body[0], app, p);
        render_inspector(f, body[1], app, p);
    } else {
        render_conversation(f, root[1], app, p);
    }

    render_footer(f, root[2], app, p);
}

fn render_header(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let (badge_color, icon) = match app.state {
        TurnState::Listening => (p.user, "●"),
        TurnState::Thinking => (p.accent, "⚡"),
        TurnState::Speaking => (p.assistant, "▶"),
        TurnState::SoftDucking => (p.warn, "◐"),
        TurnState::Interrupted => (p.danger, "✋"),
        TurnState::Muted => (p.dim, "⏸"),
        TurnState::Idle => (p.dim, "○"),
    };

    let lat = &app.last_latencies;
    let line = Line::from(vec![
        Span::styled(
            format!(" {icon} {} ", app.state.badge()),
            Style::default()
                .fg(p.bg)
                .bg(badge_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(
            "ISR",
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                "  JSR:{}  LLM:{}  XSR:{}  Teacher:{}",
                if app.asr_ready { "INT8" } else { "OFF" },
                short_model(&app.fast_model_label),
                if app.tts_ready {
                    format!("spk#{}", app.speaker_id)
                } else {
                    "OFF".to_owned()
                },
                app.teacher_label
            ),
            Style::default().fg(p.fg),
        ),
        Span::raw("   "),
        Span::styled(
            format!(
                "ASR {:.0}ms │ TTFT {:.0}ms │ TTFA {:.0}ms │ E2E {:.0}ms",
                lat.asr_live_ms, lat.llm_ttft_ms, lat.tts_ttfa_ms, lat.e2e_speech_to_audio_ms
            ),
            Style::default().fg(p.teacher),
        ),
    ]);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(Paragraph::new(line).block(block), area);
}

fn render_conversation(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let mut lines: Vec<Line<'_>> = Vec::new();

    if app.turns.is_empty() && app.live_partial.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled(
                "  Ready for full-duplex conversation. ",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "Speak naturally — or press 'i' to type a prompt.",
                Style::default().fg(p.dim),
            ),
        ]));
        lines.push(Line::from(Span::styled(
            "  Interrupt anytime while the assistant is speaking; 2-stage barge-in ducks in ~60ms and cuts cleanly in ~140ms.",
            Style::default().fg(p.dim),
        )));
    }

    let inspected_idx = app.inspected_index();
    for (idx, turn) in app.turns.iter().enumerate() {
        let is_selected = app.selected_turn.is_some() && inspected_idx == Some(idx);
        let marker = if is_selected { "▸" } else { " " };
        // User line
        let mut user_spans = vec![
            Span::styled(
                format!("{marker}YOU "),
                Style::default().fg(p.user).add_modifier(Modifier::BOLD),
            ),
            Span::styled(&turn.user_text, Style::default().fg(p.fg)),
        ];
        if turn.user_refined {
            user_spans.push(Span::styled("  [refined]", Style::default().fg(p.dim)));
        }
        lines.push(Line::from(user_spans));

        // Assistant line (spoken highlighted, unspoken dimmed if interrupted)
        let mut asst_spans = vec![
            Span::styled(
                format!("{marker}ISR "),
                Style::default()
                    .fg(p.assistant)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(&turn.assistant_spoken, Style::default().fg(p.fg)),
        ];
        if !turn.assistant_unspoken.is_empty() {
            asst_spans.push(Span::styled(
                format!(" {}", turn.assistant_unspoken),
                Style::default()
                    .fg(p.dim)
                    .add_modifier(Modifier::CROSSED_OUT),
            ));
        }
        if turn.was_interrupted {
            let ms = turn.interrupted_at_ms.unwrap_or(0);
            asst_spans.push(Span::styled(
                format!("  [interrupted @ {:.1}s]", ms as f64 / 1000.0),
                Style::default().fg(p.danger).add_modifier(Modifier::BOLD),
            ));
        }
        lines.push(Line::from(asst_spans));

        // Compact telemetry + teacher badge line
        let mut meta_spans = vec![Span::styled(
            format!(
                "     TTFT {:.0}ms · TTFA {:.0}ms · E2E {:.0}ms",
                turn.latencies.llm_ttft_ms,
                turn.latencies.tts_ttfa_ms,
                turn.latencies.e2e_speech_to_audio_ms
            ),
            Style::default().fg(p.dim),
        )];
        if let Some(rev) = &turn.teacher_review {
            meta_spans.push(Span::styled(
                format!(
                    "   ★ {:.1}/5 {}",
                    rev.scores.average(),
                    if rev.train_worthy { "✎ train" } else { "" }
                ),
                Style::default().fg(p.teacher),
            ));
        }
        if let Some(ov) = turn.human_override {
            meta_spans.push(Span::styled(
                if ov { "  [✓ TRAIN]" } else { "  [✗ SKIP]" },
                Style::default()
                    .fg(if ov { p.user } else { p.danger })
                    .add_modifier(Modifier::BOLD),
            ));
        }
        lines.push(Line::from(meta_spans));
        lines.push(Line::from(""));
    }

    // Live streaming ASR partial at bottom
    if !app.live_partial.is_empty() {
        lines.push(Line::from(vec![
            Span::styled(
                "LIVE ",
                Style::default().fg(p.user).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                &app.live_partial,
                Style::default().fg(p.accent).add_modifier(Modifier::ITALIC),
            ),
            Span::styled(" ▍", Style::default().fg(p.accent)),
        ]));
    }

    if let Some(err) = &app.last_error {
        lines.push(Line::from(Span::styled(
            format!("ERR  {err}"),
            Style::default().fg(p.danger),
        )));
    }

    let inner_height = area.height.saturating_sub(2) as usize;
    let scroll_y = lines.len().saturating_sub(inner_height) as u16;

    let title = format!(
        " Conversation │ Barge-In: {} │ Mic: {} ",
        app.barge_in_mode.label(),
        app.mic_label
    );
    let block = Block::default()
        .title(Span::styled(title, Style::default().fg(p.accent)))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));

    let para = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    f.render_widget(para, area);
}

fn render_inspector(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(5), // Mic waveform
            Constraint::Length(5), // TTS waveform
            Constraint::Length(3), // VAD / Echo gauge
            Constraint::Min(7),    // Teacher QA & Dataset
            Constraint::Length(6), // Active Memory
        ])
        .split(area);

    // 1. Mic waveform
    let mic_data: Vec<u64> = app
        .mic_waveform
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 100.0) as u64)
        .collect();
    let mic_spark = Sparkline::default()
        .block(
            Block::default()
                .title(Span::styled(
                    format!(
                        " Mic Input {} ",
                        if app.muted { "(MUTED)" } else { "(LIVE)" }
                    ),
                    Style::default().fg(p.user),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(p.border))
                .style(Style::default().bg(p.panel)),
        )
        .data(&mic_data)
        .max(100)
        .style(Style::default().fg(p.user));
    f.render_widget(mic_spark, chunks[0]);

    // 2. TTS waveform
    let tts_data: Vec<u64> = app
        .tts_waveform
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 100.0) as u64)
        .collect();
    let tts_spark = Sparkline::default()
        .block(
            Block::default()
                .title(Span::styled(
                    format!(
                        " XSR Output │ Gain {:3.0}% │ {} ",
                        app.tts_gain * 100.0,
                        app.sink_label
                    ),
                    Style::default().fg(p.assistant),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(p.border))
                .style(Style::default().bg(p.panel)),
        )
        .data(&tts_data)
        .max(100)
        .style(Style::default().fg(p.assistant));
    f.render_widget(tts_spark, chunks[1]);

    // 3. VAD & NLMS AEC bar
    let vad_pct = (app.barge_telemetry.vad_prob.clamp(0.0, 1.0) * 100.0) as u16;
    let gauge_color = if app.barge_telemetry.soft_ducking {
        p.warn
    } else if app.barge_telemetry.speech_active {
        p.user
    } else {
        p.dim
    };
    let aec_tag = if app.aec_stats.active {
        format!(
            "AEC {:.1}dB @{:.0}ms{}",
            app.aec_stats.erle_db,
            app.aec_stats.delay_ms,
            if app.aec_stats.double_talk {
                " DTD"
            } else {
                ""
            }
        )
    } else {
        "AEC idle".to_owned()
    };
    let vad_gauge = Gauge::default()
        .block(
            Block::default()
                .title(Span::styled(
                    format!(" VAD {:3}% │ {} ", vad_pct, aec_tag),
                    Style::default().fg(p.accent),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(p.border))
                .style(Style::default().bg(p.panel)),
        )
        .gauge_style(Style::default().fg(gauge_color).bg(p.bg))
        .percent(vad_pct);
    f.render_widget(vad_gauge, chunks[2]);

    // 4. Async Teacher QA & Interactive Dataset Curation Studio
    let mut t_lines = vec![Line::from(Span::styled(
        format!(
            "Dataset: {} turns │ {} reviewed │ {} intr",
            app.dataset_turns, app.dataset_reviewed, app.dataset_interrupted
        ),
        Style::default().fg(p.teacher).add_modifier(Modifier::BOLD),
    ))];
    let inspected = app.inspected_turn();
    let review_to_show = inspected
        .and_then(|t| t.teacher_review.as_ref())
        .or(app.latest_review.as_ref());

    if let Some(turn) = inspected {
        if turn.user_refined {
            t_lines.push(Line::from(vec![
                Span::styled("ASR Δ: ", Style::default().fg(p.dim)),
                Span::styled(&turn.user_live, Style::default().fg(p.dim)),
                Span::styled(" -> ", Style::default().fg(p.accent)),
                Span::styled(&turn.user_text, Style::default().fg(p.user)),
            ]));
        }
        if let Some(ov) = turn.human_override {
            t_lines.push(Line::from(Span::styled(
                if ov {
                    "Human Override: ✓ ACCEPTED for training"
                } else {
                    "Human Override: ✗ SKIPPED from export"
                },
                Style::default()
                    .fg(if ov { p.user } else { p.danger })
                    .add_modifier(Modifier::BOLD),
            )));
        }
    }

    if let Some(rev) = review_to_show {
        t_lines.push(Line::from(Span::styled(
            format!(
                "Scores: H:{} N:{} C:{} I:{} ({})",
                rev.scores.helpfulness,
                rev.scores.naturalness,
                rev.scores.conciseness,
                rev.scores.interruption_recovery,
                rev.teacher_model
            ),
            Style::default().fg(p.accent),
        )));
        t_lines.push(Line::from(vec![
            Span::styled("Ideal: ", Style::default().fg(p.user)),
            Span::styled(&rev.ideal_response, Style::default().fg(p.fg)),
        ]));
        t_lines.push(Line::from(vec![
            Span::styled("Note:  ", Style::default().fg(p.dim)),
            Span::styled(&rev.critique, Style::default().fg(p.dim)),
        ]));
    } else {
        t_lines.push(Line::from(Span::styled(
            "Waiting for Teacher QA review (↑↓ inspect, y/n curate, x export)...",
            Style::default().fg(p.dim),
        )));
    }
    let inspect_title = match (app.selected_turn, app.turns.len()) {
        (Some(i), n) if n > 0 => format!(" Teacher Studio [Turn {}/{n}] (y/n/x) ", i + 1),
        _ => " Teacher Studio [Live] (↑↓ y/n/x) ".to_owned(),
    };
    let teacher_block = Block::default()
        .title(Span::styled(inspect_title, Style::default().fg(p.teacher)))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(
        Paragraph::new(t_lines)
            .block(teacher_block)
            .wrap(Wrap { trim: true }),
        chunks[3],
    );

    // 5. Active Memory Facts
    let mem_lines: Vec<Line<'_>> = if app.memory_facts.is_empty() {
        vec![Line::from(Span::styled(
            "No stored memory facts yet (auto-updated from Teacher).",
            Style::default().fg(p.dim),
        ))]
    } else {
        app.memory_facts
            .iter()
            .rev()
            .take(4)
            .map(|f| Line::from(Span::styled(format!("• {f}"), Style::default().fg(p.fg))))
            .collect()
    };
    let mem_block = Block::default()
        .title(Span::styled(
            format!(" Memory ({}) ", app.memory_facts.len()),
            Style::default().fg(p.accent),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(
        Paragraph::new(mem_lines)
            .block(mem_block)
            .wrap(Wrap { trim: true }),
        chunks[4],
    );
}

fn render_footer(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let content = if app.input_mode {
        Line::from(vec![
            Span::styled(
                " TYPE PROMPT > ",
                Style::default()
                    .fg(p.bg)
                    .bg(p.accent)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::styled(&app.input_buf, Style::default().fg(p.fg)),
            Span::styled("▍  (Enter send · Esc cancel)", Style::default().fg(p.dim)),
        ])
    } else {
        let toast = app
            .status_toast
            .as_deref()
            .map(|t| format!("  │  {t}"))
            .unwrap_or_default();
        Line::from(vec![
            Span::styled(
                " Space",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" interrupt  ", Style::default().fg(p.dim)),
            Span::styled(
                "i",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" type  ", Style::default().fg(p.dim)),
            Span::styled(
                "m",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" mute  ", Style::default().fg(p.dim)),
            Span::styled(
                "e",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" barge-in  ", Style::default().fg(p.dim)),
            Span::styled(
                "Tab",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" voice  ", Style::default().fg(p.dim)),
            Span::styled(
                "↑↓",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" turn  ", Style::default().fg(p.dim)),
            Span::styled(
                "y/n",
                Style::default().fg(p.teacher).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" curate  ", Style::default().fg(p.dim)),
            Span::styled(
                "x",
                Style::default().fg(p.teacher).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" export  ", Style::default().fg(p.dim)),
            Span::styled(
                "F2",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" {}  ", app.theme.name()),
                Style::default().fg(p.dim),
            ),
            Span::styled(
                "Ctrl+Q",
                Style::default().fg(p.danger).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" quit", Style::default().fg(p.dim)),
            Span::styled(toast, Style::default().fg(p.teacher)),
        ])
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(if app.input_mode { p.accent } else { p.border }))
        .style(Style::default().bg(p.panel));
    f.render_widget(Paragraph::new(content).block(block), area);
}

fn short_model(m: &str) -> &str {
    m.rsplit('/').next().unwrap_or(m)
}
