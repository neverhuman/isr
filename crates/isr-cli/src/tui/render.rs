//! Pure-Rust JARVIS-grade `ratatui` renderer with high-res Unicode Braille Arc Core orb,
//! dual-channel phosphor oscilloscope, low-power HUD, and Zen vs Studio layouts.

use isr_core::{BargeInMode, TurnState, JSR_PIN_REV, MAX_TTS_SPEED, MIN_TTS_SPEED, XSR_PIN_REV};
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Gauge, Paragraph, Wrap};
use ratatui::Frame;

use crate::tui::app::{AppState, InspectorTab};
use crate::tui::canvas::{render_braille_scope, render_jarvis_orb};
use crate::tui::theme::Palette;

fn apple_audio_label(mode: BargeInMode) -> &'static str {
    match mode {
        BargeInMode::Auto => "Apple AEC + Silero",
        BargeInMode::Strict => "Apple AEC + Silero + Jenny ML",
        BargeInMode::Headphones | BargeInMode::PushToTalk => "Apple AEC",
    }
}

pub fn draw(f: &mut Frame<'_>, app: &AppState) {
    draw_frame(f, app);
}

pub(super) fn draw_frame(
    f: &mut Frame<'_>,
    app: &AppState,
) -> Option<super::training::DisplayedRecord> {
    let mut displayed = None;
    let p = app.active_palette();
    let area = f.area();

    f.render_widget(Block::default().style(Style::default().bg(p.bg)), area);

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Power + Latency HUD header
            Constraint::Min(12),   // Hero workspace
            Constraint::Length(3), // Input / hotkey footer
        ])
        .split(area);

    render_header(f, root[0], app, p);

    if app.commands_visible() {
        super::commands::draw(f, root[1], app, p);
    } else if app.training_visible() {
        displayed = super::training::draw(f, root[1], app, p);
    } else if app.zen_mode && area.width >= 76 {
        // JARVIS Zen Mode: Hero Arc Core left + spacious live Conversation right
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(34), Constraint::Percentage(66)])
            .split(root[1]);
        render_zen_presence(f, body[0], app, p);
        render_conversation(f, body[1], app, p);
    } else if app.show_inspector && area.width >= 96 {
        // Studio Mode: Conversation left + Hub Inspector right
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(59), Constraint::Percentage(41)])
            .split(root[1]);
        render_conversation(f, body[0], app, p);
        render_studio_inspector(f, body[1], app, p);
    } else {
        render_conversation(f, root[1], app, p);
    }

    if let Some(panel) = app
        .surface_panel
        .as_ref()
        .filter(|_| !app.private_mode && !app.training_visible() && !app.commands_visible())
    {
        let region = root[1];
        f.render_widget(Clear, region);
        crate::tui::panels::render_surface_panel(f, region, panel, &app.solved_theme);
    } else if let Some(view) = app
        .editor
        .as_ref()
        .filter(|_| !app.private_mode && !app.training_visible() && !app.commands_visible())
    {
        let region = root[1];
        f.render_widget(Clear, region);
        let panes = Layout::default()
            .direction(if region.width >= 100 {
                Direction::Horizontal
            } else {
                Direction::Vertical
            })
            .constraints([Constraint::Percentage(40), Constraint::Percentage(60)])
            .split(region);
        for (index, title, body) in [
            (
                0,
                format!(" {} · {} ", view.document, view.revision),
                view.current.as_str(),
            ),
            (
                1,
                format!(
                    " + {} · Ctrl+S save · Ctrl+Z undo ",
                    if view.review { "Review" } else { "Draft" }
                ),
                view.additions.as_str(),
            ),
        ] {
            let lines: Vec<_> = body
                .lines()
                .map(|s| {
                    Line::from(if index == 1 {
                        format!("+ {s}")
                    } else {
                        s.to_owned()
                    })
                })
                .collect();
            f.render_widget(
                Paragraph::new(lines)
                    .style(Style::default().fg(p.fg))
                    .wrap(Wrap { trim: false })
                    .block(Block::default().borders(Borders::ALL).title(title)),
                panes[index],
            );
        }
    }
    render_footer(f, root[2], app, p);

    // Protected Second-Channel Approval Card Modal (if an approval awaits owner confirmation)
    if let Some(appr) = app.pending_approvals.first() {
        if appr.id.starts_with("plugin_") {
            render_plugin_review(f, area, appr, p);
        } else {
            render_approval_modal(f, area, appr, p);
        }
    }

    // Command Palette Modal (Ctrl+P or '/')
    if app.command_palette_open {
        render_command_palette(f, area, app, p);
    }
    displayed
}

fn render_header(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let (badge_color, icon) = match app.state {
        TurnState::Dormant => (p.dim, "☾"),
        TurnState::Listening => (p.ind_mic_live, "●"),
        TurnState::Thinking => (p.accent, "⚡"),
        TurnState::Speaking => (p.assistant, "▶"),
        TurnState::SoftDucking => (p.warn, "◐"),
        TurnState::Interrupted => (p.danger, "✋"),
        TurnState::Muted => (p.dim, "⏸"),
        TurnState::Idle => (p.dim, "○"),
    };

    let lat = &app.last_latencies;
    let pw = &app.power;
    let wake_pill = match (&app.wake_word, app.wake_window_remaining_s) {
        (Some(w), Some(rem)) => format!("Wake:{w}({rem}s)"),
        (Some(w), None) => format!("Wake:{w}"),
        (None, _) => "Direct".to_owned(),
    };

    let speed_style = if (app.tts_speed - 1.0).abs() > 1e-3 {
        Style::default().fg(p.accent).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(p.fg)
    };

    let mut line = Line::from(vec![
        Span::styled(
            format!(" {icon} {} ", app.state.badge()),
            Style::default()
                .fg(p.bg)
                .bg(badge_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(
            "ISR·JARVIS",
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        if app.asr_ready {
            Span::styled(
                format!("JSR {}", app.jsr_version),
                Style::default().fg(p.fg),
            )
        } else {
            Span::styled(
                format!("JSR {}:OFF", app.jsr_version),
                Style::default().fg(p.dim),
            )
        },
        Span::styled(
            format!(" │ {} ", short_model(&app.fast_model_label)),
            Style::default().fg(p.fg),
        ),
        if app.abliterated {
            Span::styled(
                " ABLIT ",
                Style::default()
                    .fg(p.bg)
                    .bg(p.danger)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::styled("SAFE", Style::default().fg(p.user))
        },
        if app.ws_transport || app.ws_bridge_addr.is_some() {
            Span::styled(
                " WS",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            )
        } else {
            Span::raw("")
        },
        Span::styled(
            format!(
                " {} ",
                app.solved_theme.resolved_polarity.label().to_uppercase()
            ),
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        ),
        if app.private_mode {
            Span::styled(
                " PRIVATE ",
                Style::default()
                    .fg(p.bg)
                    .bg(p.ind_private)
                    .add_modifier(Modifier::BOLD),
            )
        } else if app.asr_ready && !app.muted {
            Span::styled(
                " REC ",
                Style::default()
                    .fg(p.bg)
                    .bg(p.ind_recording)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::raw("")
        },
        if app.safety_read_only {
            Span::styled(
                " READ-ONLY ",
                Style::default()
                    .fg(p.bg)
                    .bg(p.warn)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::raw("")
        },
        Span::styled(" │ ", Style::default().fg(p.fg)),
        if app.tts_ready {
            Span::styled(
                format!(
                    "XSR {} #{} {:.2}×",
                    app.xsr_version, app.speaker_id, app.tts_speed
                ),
                speed_style,
            )
        } else {
            Span::styled(
                format!("XSR {}:OFF", app.xsr_version),
                Style::default().fg(p.dim),
            )
        },
        Span::styled(format!(" │ {wake_pill}"), Style::default().fg(p.fg)),
        Span::raw("   "),
        Span::styled(
            format!(
                "Sleep {:2.0}% · {} · {}Hz",
                pw.sleep_duty_pct,
                pw.display_usage(),
                pw.current_fps
            ),
            Style::default().fg(p.user),
        ),
    ]);
    if app.training_visible() || app.commands_visible() {
        // Keep complete status fields. Timing belongs to the selected record below.
        while line.width() > usize::from(area.width.saturating_sub(2)) {
            line.spans.pop();
        }
    } else {
        line.push_span("   ");
        line.push_span(Span::styled(
            format!(
                "TTFT {:.0}ms │ TTFA {:.0}ms │ E2E {:.0}ms",
                lat.llm_ttft_ms, lat.tts_ttfa_ms, lat.e2e_speech_to_audio_ms
            ),
            Style::default().fg(p.teacher),
        ));
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(Paragraph::new(line).block(block), area);
}

fn render_zen_presence(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(9),    // Large animated Arc Core orb
            Constraint::Length(5), // Live Braille voice ribbon
            Constraint::Length(8), // Clean status + JSR/XSR versions + TTS speed + power readout
        ])
        .split(area);

    // 1. Hero Arc Core Orb
    let orb_cols = sections[0].width.saturating_sub(2) as usize;
    let orb_rows = sections[0].height.saturating_sub(2) as usize;
    let orb_lines = render_jarvis_orb(
        orb_cols,
        orb_rows,
        app.state,
        app.phase_s,
        app.mic_spring.value,
        app.tts_spring.value,
        p,
    );
    let orb_block = Block::default()
        .title(Span::styled(
            format!(
                " Arc Core │ {} ",
                if app.sleep_gate_enabled {
                    "Sentinel-0 Low-Power"
                } else {
                    "Always-Hot"
                }
            ),
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(Paragraph::new(orb_lines).block(orb_block), sections[0]);

    // 2. Active Braille Voice Ribbon (switches smoothly between Mic and XSR!)
    let scope_cols = sections[1].width.saturating_sub(2) as usize;
    let scope_rows = sections[1].height.saturating_sub(2) as usize;
    let (scope_lines, scope_title, scope_color) =
        if app.state == TurnState::Speaking || app.state == TurnState::SoftDucking {
            (
                render_braille_scope(
                    scope_cols,
                    scope_rows,
                    &app.tts_waveform,
                    &app.tts_trail,
                    p.assistant,
                    p.border,
                ),
                format!(
                    " XSR Voice Stream │ {:.2}× │ Gain {:3.0}% ",
                    app.tts_speed,
                    app.tts_gain * 100.0
                ),
                p.assistant,
            )
        } else {
            let mic_vec: Vec<f32> = app.mic_waveform.iter().copied().collect();
            (
                render_braille_scope(
                    scope_cols,
                    scope_rows,
                    &mic_vec,
                    &app.mic_trail,
                    p.user,
                    p.border,
                ),
                format!(" Mic Ribbon │ {} ", app.barge_in_mode.label()),
                p.user,
            )
        };
    let scope_block = Block::default()
        .title(Span::styled(scope_title, Style::default().fg(scope_color)))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(Paragraph::new(scope_lines).block(scope_block), sections[1]);

    // 3. Compact Power / AEC / Dataset summary
    let aec_str = if app.apple_voice_processing {
        apple_audio_label(app.barge_in_mode).to_owned()
    } else if app.aec_stats.active {
        format!(
            "NLMS AEC {:.1} dB (@{:.0} ms{})",
            app.aec_stats.erle_db,
            app.aec_stats.delay_ms,
            if app.aec_stats.double_talk {
                ", DTD"
            } else {
                ""
            }
        )
    } else {
        "NLMS AEC standby".to_owned()
    };
    let xsr_rate_tag = match (app.xsr_sample_rate_hz, app.xsr_vocoder_tag.as_deref()) {
        (Some(sr), Some(tag)) => format!(" ({}kHz·{tag})", sr / 1000),
        (Some(sr), None) => format!(" ({}kHz)", sr / 1000),
        (None, Some(tag)) => format!(" ({tag})"),
        (None, None) => String::new(),
    };
    let info_lines = vec![
        Line::from(Span::styled(
            state_caption(app.state),
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            format!(
                "JSR {} {} │ XSR {}{} {}",
                app.jsr_version,
                if app.asr_ready { "INT8" } else { "OFF" },
                app.xsr_version,
                xsr_rate_tag,
                if app.tts_ready { "INT8" } else { "OFF" },
            ),
            Style::default().fg(p.fg),
        )),
        Line::from(Span::styled(
            format!(
                "Sleep {:2.0}% · Wakes {} · {}",
                app.power.sleep_duty_pct,
                app.power.wake_count,
                app.power.display_usage()
            ),
            Style::default().fg(p.user),
        )),
        Line::from(vec![
            Span::styled("TTS Speed ", Style::default().fg(p.dim)),
            Span::styled(
                format!("{:.2}×  ", app.tts_speed),
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format_speed_track(app.tts_speed, 12),
                Style::default().fg(p.assistant),
            ),
        ]),
        Line::from(Span::styled(aec_str, Style::default().fg(p.fg))),
        Line::from(Span::styled(
            format!(
                "Teacher: {} turns ({} reviewed) · Press 'z' for Studio",
                app.dataset_turns, app.dataset_reviewed
            ),
            Style::default().fg(p.teacher),
        )),
    ];
    let info_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(
        Paragraph::new(info_lines)
            .alignment(Alignment::Center)
            .block(info_block),
        sections[2],
    );
}

fn render_conversation(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let mut lines: Vec<Line<'_>> = Vec::new();
    let inner_width = area.width.saturating_sub(2).max(1) as usize;
    let inner_height = area.height.saturating_sub(2) as usize;

    // Newest-first feed: errors & live ASR partial appear right at the top.
    if let Some(err) = &app.last_error {
        lines.push(Line::from(Span::styled(
            format!("ERR  {err}"),
            Style::default().fg(p.danger),
        )));
    }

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
        lines.push(Line::from(""));
    }

    if app.turns.is_empty() && app.live_partial.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled(
                "  JARVIS online. ",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                if app.state == TurnState::Dormant {
                    "Low-power Sentinel-0 sleep active — speak anytime to wake instantly."
                } else {
                    "Speak naturally — or press 'i' to type a prompt."
                },
                Style::default().fg(p.dim),
            ),
        ]));
        lines.push(Line::from(Span::styled(
            match (app.apple_voice_processing, app.barge_in_mode) {
                (_, BargeInMode::PushToTalk) => "  Press Space or Esc to interrupt playback.",
                (true, BargeInMode::Strict) => "  Apple echo cancellation is on. Silero and the Jenny classifier must agree to interrupt.",
                (true, BargeInMode::Auto) => "  Apple echo cancellation is on. Two fresh speech scores can interrupt playback.",
                _ => "  Speak during playback to duck the assistant and interrupt.",
            },
            Style::default().fg(p.dim),
        )));
    }

    let inspected_idx = app.inspected_index();
    let mut selected_visual_top: Option<usize> = None;
    let mut visual_rows: usize = lines
        .iter()
        .map(|l| wrapped_line_rows(l, inner_width))
        .sum();

    // Render newest turns at the top, scrolling downward into older history.
    for (idx, turn) in app.turns.iter().enumerate().rev() {
        let is_selected = app.selected_turn.is_some() && inspected_idx == Some(idx);
        if is_selected {
            selected_visual_top = Some(visual_rows);
        }
        let marker = if is_selected { "▸" } else { " " };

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
        let user_line = Line::from(user_spans);
        visual_rows += wrapped_line_rows(&user_line, inner_width);
        lines.push(user_line);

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
        if let Some(badge) = &turn.tool_badge {
            asst_spans.push(Span::styled(
                format!("  [⚡ {badge}]"),
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ));
        }
        if turn.was_interrupted {
            let ms = turn.interrupted_at_ms.unwrap_or(0);
            asst_spans.push(Span::styled(
                format!("  [interrupted @ {:.1}s]", ms as f64 / 1000.0),
                Style::default().fg(p.danger).add_modifier(Modifier::BOLD),
            ));
        }
        let asst_line = Line::from(asst_spans);
        visual_rows += wrapped_line_rows(&asst_line, inner_width);
        lines.push(asst_line);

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
        let meta_line = Line::from(meta_spans);
        visual_rows += wrapped_line_rows(&meta_line, inner_width);
        lines.push(meta_line);

        visual_rows += 1;
        lines.push(Line::from(""));
    }

    // Stay pinned to the top (0) in Live mode; scroll down smoothly when inspecting older turns.
    let scroll_y = match selected_visual_top {
        Some(top) if top + 4 > inner_height => {
            top.saturating_sub(inner_height / 3).min(u16::MAX as usize) as u16
        }
        _ => 0,
    };

    let title = format!(
        " Conversation │ {} │ {} │ {} ",
        app.barge_in_mode.label(),
        if app.chimes_enabled {
            "Chimes:ON"
        } else {
            "Chimes:OFF"
        },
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

fn render_studio_inspector(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(10)])
        .split(area);

    // Hub Inspector Header
    let mut tab_spans = Vec::new();
    let padded = area.width >= 54;
    for tab in InspectorTab::all() {
        let active = app.inspector_tab == tab;
        tab_spans.push(Span::styled(
            if padded {
                format!(" {} ", tab.label())
            } else {
                format!("{} ", tab.label())
            },
            if active {
                Style::default()
                    .fg(p.bg)
                    .bg(p.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(p.dim).bg(p.panel)
            },
        ));
    }
    f.render_widget(
        Paragraph::new(Line::from(tab_spans)).style(Style::default().bg(p.bg)),
        outer[0],
    );

    match app.inspector_tab {
        InspectorTab::Core => render_inspector_core(f, outer[1], app, p),
        InspectorTab::Actions => render_inspector_actions(f, outer[1], app, p),
        InspectorTab::State => render_inspector_state(f, outer[1], app, p),
        InspectorTab::Tape => render_inspector_tape(f, outer[1], app, p),
        InspectorTab::Hub => render_inspector_hub(f, outer[1], app, p),
        InspectorTab::Training | InspectorTab::Commands => {} // Uses the whole workspace in draw_frame.
    }
}

fn render_inspector_actions(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let mut lines = vec![Line::from(Span::styled(
        format!(
            "Action Cards ({}) │ Pending Approvals ({}) │ Press 'u' to Undo",
            app.recent_action_cards.len(),
            app.pending_approvals.len()
        ),
        Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
    ))];
    if app.recent_action_cards.is_empty() {
        lines.push(Line::from(Span::styled(
            "No actions executed yet. Try '/' Command Palette or say 'light mode', 'timer 5m', 'undo'.",
            Style::default().fg(p.dim),
        )));
    } else {
        for card in app.recent_action_cards.iter().take(10) {
            let undo_tag = card
                .undo_token
                .as_deref()
                .map(|t| format!(" [{t}]"))
                .unwrap_or_default();
            lines.push(Line::from(vec![
                Span::styled(
                    format!("[{}] ", card.badge),
                    Style::default().fg(p.user).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    &card.title,
                    Style::default().fg(p.fg).add_modifier(Modifier::BOLD),
                ),
                Span::styled(undo_tag, Style::default().fg(p.dim)),
            ]));
            lines.push(Line::from(Span::styled(
                format!("  {}", card.summary),
                Style::default().fg(p.dim),
            )));
        }
    }
    let block = Block::default()
        .title(Span::styled(
            " Actions & Undo Ring ",
            Style::default().fg(p.accent),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(
        Paragraph::new(lines).block(block).wrap(Wrap { trim: true }),
        area,
    );
}

fn render_inspector_state(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let mut lines = vec![Line::from(Span::styled(
        format!(
            "World State v2 │ rev={} │ {} leaves",
            app.state_rev,
            app.state_snapshot_lines.len()
        ),
        Style::default().fg(p.ok).add_modifier(Modifier::BOLD),
    ))];
    if app.state_snapshot_lines.is_empty() {
        lines.push(Line::from(Span::styled(
            "No state leaves hydrated yet.",
            Style::default().fg(p.dim),
        )));
    } else {
        for (k, v) in app.state_snapshot_lines.iter().take(24) {
            lines.push(Line::from(vec![
                Span::styled(format!("{k} = "), Style::default().fg(p.accent)),
                Span::styled(v, Style::default().fg(p.fg)),
            ]));
        }
    }
    let block = Block::default()
        .title(Span::styled(
            " Live World State (Known Lane) ",
            Style::default().fg(p.ok),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(
        Paragraph::new(lines).block(block).wrap(Wrap { trim: true }),
        area,
    );
}

fn render_inspector_tape(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let mut lines = vec![
        Line::from(Span::styled(
            format!(
                "6-Lane Causal Tape │ head_seq={} │ {} turns ({} reviewed)",
                app.tape_head_seq, app.dataset_turns, app.dataset_reviewed
            ),
            Style::default().fg(p.teacher).add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            format!(
                "Privacy: {} │ Safety Lock: {}",
                if app.private_mode {
                    "PRIVATE (zero-leak)"
                } else {
                    "Normal"
                },
                if app.safety_read_only {
                    "READ-ONLY"
                } else {
                    "Unlocked"
                }
            ),
            Style::default().fg(p.fg),
        )),
    ];
    for t in app.turns.iter().rev().take(6) {
        let badge = t.tool_badge.as_deref().unwrap_or("direct");
        lines.push(Line::from(vec![
            Span::styled(format!("[{badge}] "), Style::default().fg(p.accent)),
            Span::styled(&t.user_text, Style::default().fg(p.user)),
        ]));
        lines.push(Line::from(Span::styled(
            format!(
                "  -> {} ({:.0}ms)",
                t.assistant_spoken, t.latencies.e2e_speech_to_audio_ms
            ),
            Style::default().fg(p.dim),
        )));
    }
    let block = Block::default()
        .title(Span::styled(
            " Tape & Critic Telemetry ",
            Style::default().fg(p.teacher),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(
        Paragraph::new(lines).block(block).wrap(Wrap { trim: true }),
        area,
    );
}

fn render_inspector_hub(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let rep = &app.solved_theme.report;
    let servers = if app.connected_mcp_servers.is_empty() {
        "none".to_owned()
    } else {
        app.connected_mcp_servers.join(", ")
    };
    let xsr_detail = {
        let mut parts = Vec::new();
        if let Some(schema) = &app.xsr_schema {
            parts.push(schema.clone());
        }
        if let Some(sr) = app.xsr_sample_rate_hz {
            parts.push(format!("{}kHz", sr / 1000));
        }
        if let Some(tag) = &app.xsr_vocoder_tag {
            parts.push(tag.clone());
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!(" ({})", parts.join(" · "))
        }
    };
    let mut lines = vec![
        Line::from(Span::styled(
            format!(
                "J.A.R.V.I.S. Hub v{} │ {} pinned tools",
                env!("CARGO_PKG_VERSION"),
                app.total_tools
            ),
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            format!(
                "Speech: JSR {} ({}) │ XSR {} ({}){xsr_detail}",
                app.jsr_version,
                &JSR_PIN_REV[..8],
                app.xsr_version,
                &XSR_PIN_REV[..8],
            ),
            Style::default().fg(p.fg),
        )),
        Line::from(Span::styled(
            format!("MCP Servers: {servers}"),
            Style::default().fg(p.user),
        )),
        Line::from(Span::styled(
            format!(
                "Theme: {} ({}) │ WCAG FG {:.1}:1 · DIM {:.1}:1 · ACC {:.1}:1",
                app.solved_theme.seed.preset,
                app.solved_theme.resolved_polarity.label(),
                rep.fg_on_panel_contrast,
                rep.dim_on_panel_contrast,
                rep.accent_on_panel_contrast
            ),
            Style::default().fg(p.ok),
        )),
        Line::from(Span::styled(
            format!(
                "Warmth: {:+.2} │ Contrast: {:.2} │ CVD Safe: {}",
                app.solved_theme.seed.warmth,
                app.solved_theme.seed.contrast_boost,
                app.solved_theme.seed.colorblind_safe
            ),
            Style::default().fg(p.dim),
        )),
        Line::raw(""),
        Line::from(Span::styled(
            format!("Memory Facts ({}):", app.memory_facts.len()),
            Style::default().fg(p.teacher).add_modifier(Modifier::BOLD),
        )),
    ];
    for fact in app.memory_facts.iter().rev().take(6) {
        lines.push(Line::from(Span::styled(
            format!("• {fact}"),
            Style::default().fg(p.fg),
        )));
    }
    let block = Block::default()
        .title(Span::styled(
            " Hub, Theme Lab & Memory ",
            Style::default().fg(p.accent),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(
        Paragraph::new(lines).block(block).wrap(Wrap { trim: true }),
        area,
    );
}

fn render_command_palette(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let w = area.width.clamp(48, 76);
    let h = area.height.clamp(12, 20);
    let rect = Rect {
        x: area.x + area.width.saturating_sub(w) / 2,
        y: area.y + area.height.saturating_sub(h) / 2,
        width: w,
        height: h,
    };
    f.render_widget(Clear, rect);
    let items = app.filtered_palette_commands();
    let mut lines = vec![
        Line::from(vec![
            Span::styled(
                " > ",
                Style::default()
                    .fg(p.bg)
                    .bg(p.accent)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::styled(&app.palette_query, Style::default().fg(p.fg)),
            Span::styled(
                "▍  (↑↓ select · Enter run · Esc close)",
                Style::default().fg(p.dim),
            ),
        ]),
        Line::raw(""),
    ];
    for (idx, cmd) in items.iter().take(h.saturating_sub(5) as usize).enumerate() {
        let selected = idx == app.palette_cursor;
        lines.push(Line::from(vec![
            Span::styled(
                if selected { "▸ " } else { "  " },
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                &cmd.label,
                if selected {
                    Style::default()
                        .fg(p.bg)
                        .bg(p.accent)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(p.fg)
                },
            ),
            Span::styled(format!("  — {}", cmd.hint), Style::default().fg(p.dim)),
        ]));
    }
    let block = Block::default()
        .title(Span::styled(
            " Command Palette (Ctrl+P / /) ",
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.focus))
        .style(Style::default().bg(p.panel));
    f.render_widget(
        Paragraph::new(lines).block(block).wrap(Wrap { trim: true }),
        rect,
    );
}

// Use the same bounded, untruncated layout for rendering and arming consent.
// Escape control and non-ASCII characters so an argument cannot reorder the UI.
fn plugin_lines(area: Rect, appr: &isr_runtime::PendingApproval) -> Option<Vec<String>> {
    let width = usize::from(area.width.min(100).saturating_sub(2));
    if width < 40 || area.height < 6 {
        return None;
    }
    let encoded = serde_json::to_string_pretty(&appr.args).ok()?;
    if encoded.len() > 4096 {
        return None;
    }
    let mut lines = Vec::new();
    for line in std::iter::once(appr.tool_name.as_str()).chain(encoded.lines()) {
        let literal: String = line.chars().flat_map(|c| c.escape_default()).collect();
        for part in literal.as_bytes().chunks(width) {
            lines.push(std::str::from_utf8(part).ok()?.to_owned());
        }
    }
    lines.push("Shift+A to approve, Shift+D to deny".into());
    (lines.len() + 2 <= usize::from(area.height)).then_some(lines)
}

pub(super) fn displayed_plugin(area: Rect, app: &AppState) -> Option<String> {
    let appr = app.pending_approvals.first()?;
    if app.command_palette_open || !appr.id.starts_with("plugin_") {
        return None;
    }
    plugin_lines(area, appr).map(|_| appr.id.clone())
}

fn render_plugin_review(
    f: &mut Frame<'_>,
    area: Rect,
    appr: &isr_runtime::PendingApproval,
    p: Palette,
) {
    let lines = plugin_lines(area, appr).unwrap_or_else(|| {
        vec![
            "Approval blocked. Enlarge the terminal.".into(),
            "Shift+D to deny".into(),
        ]
    });
    let w = area.width.min(100);
    let h = area.height.min(lines.len() as u16 + 2);
    let rect = Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    );
    let block = Block::bordered()
        .title(" Review owner action ")
        .style(Style::default().fg(p.warn).bg(p.panel));
    f.render_widget(Clear, rect);
    f.render_widget(Paragraph::new(lines.join("\n")).block(block), rect);
}

fn render_approval_modal(
    f: &mut Frame<'_>,
    area: Rect,
    appr: &isr_runtime::PendingApproval,
    p: Palette,
) {
    let w = area.width.min(74);
    let h = 8u16.min(area.height);
    let rect = Rect {
        x: area.x + area.width.saturating_sub(w) / 2,
        y: area.y + area.height.saturating_sub(h + 3),
        width: w,
        height: h,
    };
    f.render_widget(Clear, rect);
    let lines = vec![
        Line::from(vec![
            Span::styled(
                if appr.requires_second_channel {
                    " 2CH APPROVAL REQUIRED "
                } else {
                    " CONFIRM ACTION "
                },
                Style::default()
                    .fg(p.bg)
                    .bg(p.warn)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::styled(
                &appr.tool_name,
                Style::default().fg(p.fg).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(Span::styled(&appr.reason, Style::default().fg(p.fg))),
        Line::from(Span::styled(
            format!("Args: {}", appr.args),
            Style::default().fg(p.dim),
        )),
        Line::from(vec![
            Span::styled(
                " Shift+A ",
                Style::default()
                    .fg(p.bg)
                    .bg(p.ok)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Approve   ", Style::default().fg(p.fg)),
            Span::styled(
                " Shift+D ",
                Style::default()
                    .fg(p.bg)
                    .bg(p.danger)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Deny", Style::default().fg(p.fg)),
        ]),
    ];
    let block = Block::default()
        .title(Span::styled(" Policy Gate ", Style::default().fg(p.warn)))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.warn))
        .style(Style::default().bg(p.panel));
    f.render_widget(
        Paragraph::new(lines).block(block).wrap(Wrap { trim: true }),
        rect,
    );
}

fn render_inspector_core(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(8), // Animated Braille JARVIS Arc Core
            Constraint::Length(5), // Braille Dual Oscilloscope (Mic + XSR)
            Constraint::Length(3), // VAD + NLMS AEC gauge
            Constraint::Min(6),    // Interactive Teacher Curation Studio
            Constraint::Length(5), // Active Memory
        ])
        .split(area);

    // 1. Compact Hero Arc Core Orb
    let orb_cols = chunks[0].width.saturating_sub(2) as usize;
    let orb_rows = chunks[0].height.saturating_sub(2) as usize;
    let orb_lines = render_jarvis_orb(
        orb_cols,
        orb_rows,
        app.state,
        app.phase_s,
        app.mic_spring.value,
        app.tts_spring.value,
        p,
    );
    let orb_block = Block::default()
        .title(Span::styled(
            format!(" Arc Core │ {} ", state_caption(app.state)),
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(Paragraph::new(orb_lines).block(orb_block), chunks[0]);

    // 2. Dual-channel High-Res Braille Oscilloscope (side-by-side Mic + XSR)
    let scopes = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(chunks[1]);

    let mic_vec: Vec<f32> = app.mic_waveform.iter().copied().collect();
    let mic_scope = render_braille_scope(
        scopes[0].width.saturating_sub(2) as usize,
        scopes[0].height.saturating_sub(2) as usize,
        &mic_vec,
        &app.mic_trail,
        p.user,
        p.border,
    );
    let mic_block = Block::default()
        .title(Span::styled(
            format!(" Mic {} ", if app.muted { "(MUTE)" } else { "" }),
            Style::default().fg(p.user),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(Paragraph::new(mic_scope).block(mic_block), scopes[0]);

    let tts_scope = render_braille_scope(
        scopes[1].width.saturating_sub(2) as usize,
        scopes[1].height.saturating_sub(2) as usize,
        &app.tts_waveform,
        &app.tts_trail,
        p.assistant,
        p.border,
    );
    let tts_block = Block::default()
        .title(Span::styled(
            format!(
                " XSR #{} · {:.2}× · {:3.0}% ({}) ",
                app.speaker_id,
                app.tts_speed,
                app.tts_gain * 100.0,
                app.sink_label
            ),
            Style::default().fg(p.assistant),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel));
    f.render_widget(Paragraph::new(tts_scope).block(tts_block), scopes[1]);

    // 3. VAD & NLMS AEC gauge (left) + live XSR TTS Speed gauge (right)
    let gauges = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(chunks[2]);

    let vad_pct = (app.barge_telemetry.vad_prob.clamp(0.0, 1.0) * 100.0) as u16;
    let gauge_color = if app.barge_telemetry.soft_ducking {
        p.warn
    } else if app.barge_telemetry.speech_active {
        p.user
    } else {
        p.dim
    };
    let aec_tag = if app.apple_voice_processing {
        apple_audio_label(app.barge_in_mode).to_owned()
    } else if app.aec_stats.active {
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
    f.render_widget(vad_gauge, gauges[0]);

    let speed_norm =
        ((app.tts_speed - MIN_TTS_SPEED) / (MAX_TTS_SPEED - MIN_TTS_SPEED)).clamp(0.0, 1.0);
    let speed_pct = (speed_norm * 100.0).round() as u16;
    let speed_gauge = Gauge::default()
        .block(
            Block::default()
                .title(Span::styled(
                    " TTS Speed ([/] F9/F10) ",
                    Style::default().fg(p.assistant),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(p.border))
                .style(Style::default().bg(p.panel)),
        )
        .gauge_style(Style::default().fg(p.accent).bg(p.bg))
        .percent(speed_pct)
        .label(Span::styled(
            format!("{:.2}×", app.tts_speed),
            Style::default().fg(p.fg).add_modifier(Modifier::BOLD),
        ));
    f.render_widget(speed_gauge, gauges[1]);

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
        (Some(i), n) if n > 0 => format!(
            " Teacher ({}) [Turn {}/{n}] (y/n/x) ",
            app.teacher_label,
            i + 1
        ),
        _ => format!(" Teacher ({}) [Live] (↑↓ y/n/x) ", app.teacher_label),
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
            .take(3)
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
    } else if app.commands_visible() {
        super::commands::footer(app, p)
    } else if app.training_visible() {
        super::training::footer(app, p, area.width)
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
            Span::styled(" cut ", Style::default().fg(p.dim)),
            Span::styled(
                "6",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" training ", Style::default().fg(p.dim)),
            Span::styled("7", Style::default().fg(p.accent)),
            Span::styled(" commands ", Style::default().fg(p.dim)),
            Span::styled(
                "z",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                if app.zen_mode { " studio " } else { " zen " },
                Style::default().fg(p.dim),
            ),
            Span::styled(
                "s",
                Style::default().fg(p.user).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" sleep ", Style::default().fg(p.dim)),
            Span::styled(
                "w",
                Style::default().fg(p.user).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" wake ", Style::default().fg(p.dim)),
            Span::styled(
                "c",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" chime ", Style::default().fg(p.dim)),
            Span::styled(
                "a",
                Style::default()
                    .fg(if app.abliterated { p.danger } else { p.user })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" ablit ", Style::default().fg(p.dim)),
            Span::styled(
                "i",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" type ", Style::default().fg(p.dim)),
            Span::styled(
                "m",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" mute ", Style::default().fg(p.dim)),
            Span::styled(
                "[/] F9/10",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" spd ", Style::default().fg(p.dim)),
            Span::styled(
                "↑↓ y/n x",
                Style::default().fg(p.teacher).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" curate ", Style::default().fg(p.dim)),
            Span::styled(
                "/",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" cmd ", Style::default().fg(p.dim)),
            Span::styled("u", Style::default().fg(p.ok).add_modifier(Modifier::BOLD)),
            Span::styled(" undo ", Style::default().fg(p.dim)),
            Span::styled(
                "l",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" light/dark ", Style::default().fg(p.dim)),
            Span::styled(
                "1-6",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" tabs ", Style::default().fg(p.dim)),
            Span::styled(
                "F2",
                Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" theme ", Style::default().fg(p.dim)),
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

fn state_caption(state: TurnState) -> &'static str {
    match state {
        TurnState::Dormant => "Sentinel-0 Sleep · 0% ASR Compute",
        TurnState::Listening => "Listening · JSR INT8 Streaming",
        TurnState::Thinking => "Reasoning · Fast No-Think Path",
        TurnState::Speaking => "Speaking · XSR Dual-Stream INT8",
        TurnState::SoftDucking => "Voice Detected · Ducking Playback",
        TurnState::Interrupted => "Barge-In · Pre-Roll Preserved",
        TurnState::Muted => "Microphone Muted",
        TurnState::Idle => "Standby",
    }
}

fn short_model(m: &str) -> &str {
    let base = m.strip_suffix(":abliterated").unwrap_or(m);
    base.rsplit('/').next().unwrap_or(base)
}

fn wrapped_line_rows(line: &Line<'_>, width: usize) -> usize {
    let w = line.width();
    if w == 0 || width == 0 {
        1
    } else {
        w.div_ceil(width)
    }
}

fn format_speed_track(speed: f32, slots: usize) -> String {
    let n = slots.max(4);
    let frac = ((speed - MIN_TTS_SPEED) / (MAX_TTS_SPEED - MIN_TTS_SPEED)).clamp(0.0, 1.0);
    let pos = (frac * (n - 1) as f32).round() as usize;
    let mut bar = String::with_capacity(n * 3 + 16);
    bar.push_str("0.5× [");
    for i in 0..n {
        if i == pos {
            bar.push('●');
        } else if i < pos {
            bar.push('━');
        } else {
            bar.push('─');
        }
    }
    bar.push_str("] 2.0×");
    bar
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::app::DisplayTurn;
    use crate::tui::theme::ThemeKind;
    use isr_core::{BargeInMode, LatencyStats};
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    #[test]
    fn newest_turns_render_at_top_and_scroll_down_into_history() {
        let mut app = AppState::new(
            ThemeKind::Obsidian,
            BargeInMode::PushToTalk,
            0,
            10,
            "mlx-community/Qwen3.5-4B-4bit".into(),
            "Disabled:none".into(),
            "Mic".into(),
            "Sink".into(),
            true,
            true,
        );
        app.live_partial = "LIVE_PARTIAL_TOP".into();
        app.turns.push(DisplayTurn {
            turn_id: "t1".into(),
            user_live: "FIRST_OLDER_TURN".into(),
            user_text: "FIRST_OLDER_TURN".into(),
            user_refined: false,
            assistant_spoken: "OLD_REPLY".into(),
            assistant_unspoken: String::new(),
            was_interrupted: false,
            interrupted_at_ms: None,
            latencies: LatencyStats::default(),
            teacher_review: None,
            human_override: None,
            tool_badge: None,
        });
        app.turns.push(DisplayTurn {
            turn_id: "t2".into(),
            user_live: "SECOND_NEWEST_TURN".into(),
            user_text: "SECOND_NEWEST_TURN".into(),
            user_refined: false,
            assistant_spoken: "NEW_REPLY".into(),
            assistant_unspoken: String::new(),
            was_interrupted: false,
            interrupted_at_ms: None,
            latencies: LatencyStats::default(),
            teacher_review: None,
            human_override: None,
            tool_badge: None,
        });

        let backend = TestBackend::new(120, 32);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        terminal.draw(|f| draw(f, &app)).expect("draw");
        let buf = terminal.backend().buffer();

        let find_row = |needle: &str| -> Option<u16> {
            for y in 0..buf.area.height {
                let row: String = (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect();
                if row.contains(needle) {
                    return Some(y);
                }
            }
            None
        };

        let y_live = find_row("LIVE_PARTIAL_TOP").expect("live partial visible");
        let y_new = find_row("SECOND_NEWEST_TURN").expect("newest turn visible");
        let y_old = find_row("FIRST_OLDER_TURN").expect("older turn visible");
        assert!(
            y_live < y_new,
            "live partial ({y_live}) should be above newest turn ({y_new})"
        );
        assert!(
            y_new < y_old,
            "newest turn ({y_new}) should be above older turn ({y_old})"
        );
    }

    #[test]
    fn header_zen_and_hub_display_jsr_and_xsr_versions() {
        use isr_core::{BargeInMode, JSR_PIN_VERSION, XSR_PIN_VERSION};
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;

        let mut app = AppState::new(
            crate::tui::theme::ThemeKind::Obsidian,
            BargeInMode::PushToTalk,
            0,
            1,
            "mlx-community/Qwen3.5-4B-4bit".into(),
            "Disabled:none".into(),
            "Mic".into(),
            "Sink".into(),
            true,
            true,
        );
        app.xsr_schema = Some("xsr.bundle/v5".into());
        app.xsr_sample_rate_hz = Some(48_000);
        app.inspector_tab = InspectorTab::Hub;

        let render_text = |state: &AppState| -> String {
            let backend = TestBackend::new(120, 32);
            let mut terminal = Terminal::new(backend).expect("test terminal");
            terminal.draw(|f| draw(f, state)).expect("draw");
            let buf = terminal.backend().buffer();
            let mut out = String::new();
            for y in 0..buf.area.height {
                for x in 0..buf.area.width {
                    out.push_str(buf[(x, y)].symbol());
                }
                out.push('\n');
            }
            out
        };

        let jsr_expected = format!("JSR {JSR_PIN_VERSION}");
        let xsr_expected = format!("XSR {XSR_PIN_VERSION}");

        // Studio mode (Header + 5:Hub tab)
        let studio = render_text(&app);
        let header_row = studio.lines().nth(1).unwrap_or("");
        assert!(
            header_row.contains(&jsr_expected),
            "header missing '{jsr_expected}': {header_row}"
        );
        assert!(
            header_row.contains(&xsr_expected),
            "header missing '{xsr_expected}': {header_row}"
        );
        assert!(
            studio.contains("xsr.bundle/v5"),
            "Hub tab missing loaded XSR bundle schema"
        );

        // Zen mode (Header + Zen Presence panel)
        app.zen_mode = true;
        let zen = render_text(&app);
        assert!(
            zen.contains(&jsr_expected),
            "Zen view missing '{jsr_expected}'"
        );
        assert!(
            zen.contains(&xsr_expected),
            "Zen view missing '{xsr_expected}'"
        );
        assert!(zen.contains("48kHz"), "Zen view missing XSR 48kHz readout");
    }
}
