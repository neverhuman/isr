//! Unified `isr.surface/v1` TUI widget dispatcher (N2 / U5.3).
//!
//! Renders any `SurfacePanel` using OKLCH `SolvedTheme` tokens (never hardcoded
//! RGB literals) with responsive narrow/wide layout and deterministic key-to-action
//! dispatch matching Web Studio and spoken commands.

use crossterm::event::KeyCode;
use isr_core::{SurfaceAction, SurfacePanel, SurfaceRegion};
use isr_theme::SolvedTheme;
use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
    Frame,
};

fn rgb(c: isr_theme::Srgb) -> Color {
    Color::Rgb(c.r, c.g, c.b)
}

/// Resolve a TUI key press against the top active `SurfacePanel`'s actions.
pub fn dispatch_surface_key(panel: &SurfacePanel, code: KeyCode) -> Option<&SurfaceAction> {
    let KeyCode::Char(c) = code else {
        return None;
    };
    let s = c.to_string();
    panel.resolve_action(Some(&s), None, None)
}

/// Render an `isr.surface/v1` panel inside `area` using solved OKLCH theme tokens.
pub fn render_surface_panel(
    frame: &mut Frame<'_>,
    area: Rect,
    panel: &SurfacePanel,
    theme: &SolvedTheme,
) {
    let fg = rgb(theme.tokens.fg);
    let dim = rgb(theme.tokens.dim);
    let accent = rgb(theme.tokens.accent);
    let ok = rgb(theme.tokens.ok);
    let warn = rgb(theme.tokens.warn);
    let danger = rgb(theme.tokens.danger);
    let border = rgb(theme.tokens.border);

    let outer_title = format!(
        " {} -- {} -- {} -- checks: {} ",
        panel.title,
        &panel.revision[..panel.revision.len().min(12)],
        panel.phase,
        panel.checks_status
    );
    let outer = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(accent))
        .title(Span::styled(
            outer_title,
            Style::default().fg(fg).add_modifier(Modifier::BOLD),
        ));
    let inner = outer.inner(area);
    frame.render_widget(outer, area);

    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(5), Constraint::Length(3)])
        .split(inner);

    let body_area = vertical[0];
    let action_area = vertical[1];

    // Split Ideas + Diff side-by-side on wide terminals (>= 90 cols), stacked on narrow.
    let split_dir = if body_area.width >= 90 {
        Direction::Horizontal
    } else {
        Direction::Vertical
    };
    let panes = Layout::default()
        .direction(split_dir)
        .constraints([Constraint::Percentage(45), Constraint::Percentage(55)])
        .split(body_area);

    let mut left_lines: Vec<Line<'_>> = Vec::new();
    let mut right_lines: Vec<Line<'_>> = Vec::new();

    for region in &panel.regions {
        match region {
            SurfaceRegion::Ideas {
                title,
                items,
                listening,
            } => {
                left_lines.push(Line::from(Span::styled(
                    title.clone(),
                    Style::default().fg(accent).add_modifier(Modifier::BOLD),
                )));
                for item in items {
                    let (marker, color) = match item.state.as_str() {
                        "applied" => ("+", ok),
                        "refused" => ("?", danger),
                        _ => (".", dim),
                    };
                    left_lines.push(Line::from(vec![
                        Span::styled(
                            format!(" {marker} {} ", item.id),
                            Style::default().fg(color),
                        ),
                        Span::styled(item.text.clone(), Style::default().fg(fg)),
                    ]));
                }
                if *listening {
                    left_lines.push(Line::from(Span::styled(
                        " > listening...",
                        Style::default().fg(accent),
                    )));
                }
            }
            SurfaceRegion::Diff { title, rows } => {
                right_lines.push(Line::from(Span::styled(
                    title.clone(),
                    Style::default().fg(accent).add_modifier(Modifier::BOLD),
                )));
                for row in rows {
                    let color = match row.kind.as_str() {
                        "add" => ok,
                        "remove" => danger,
                        "conflict" => warn,
                        _ => fg,
                    };
                    right_lines.push(Line::from(Span::styled(
                        row.text.clone(),
                        Style::default().fg(color),
                    )));
                }
            }
            SurfaceRegion::Impact {
                token_delta,
                checks_status,
                notes,
            } => {
                right_lines.push(Line::from(Span::styled(
                    format!("Impact: {token_delta:+} tokens | checks: {checks_status}"),
                    Style::default().fg(dim),
                )));
                for n in notes {
                    right_lines.push(Line::from(Span::styled(n.clone(), Style::default().fg(fg))));
                }
            }
            SurfaceRegion::AudioAb { title, rows } => {
                right_lines.push(Line::from(Span::styled(
                    title.clone(),
                    Style::default().fg(accent).add_modifier(Modifier::BOLD),
                )));
                for r in rows {
                    right_lines.push(Line::from(Span::styled(
                        format!("Before: {}", r.before),
                        Style::default().fg(dim),
                    )));
                    right_lines.push(Line::from(Span::styled(
                        format!("After:  {}", r.after),
                        Style::default().fg(ok),
                    )));
                }
            }
            SurfaceRegion::List { title, rows }
            | SurfaceRegion::Timeline {
                title,
                entries: rows,
            } => {
                left_lines.push(Line::from(Span::styled(
                    title.clone(),
                    Style::default().fg(accent).add_modifier(Modifier::BOLD),
                )));
                for r in rows {
                    left_lines.push(Line::from(Span::styled(
                        format!(" - {}: {}", r.title, r.detail),
                        Style::default().fg(fg),
                    )));
                }
            }
            SurfaceRegion::Confirm { question, detail } => {
                right_lines.push(Line::from(Span::styled(
                    question.clone(),
                    Style::default().fg(warn).add_modifier(Modifier::BOLD),
                )));
                right_lines.push(Line::from(Span::styled(
                    detail.clone(),
                    Style::default().fg(fg),
                )));
            }
            SurfaceRegion::Text { title, body } => {
                right_lines.push(Line::from(Span::styled(
                    title.clone(),
                    Style::default().fg(accent).add_modifier(Modifier::BOLD),
                )));
                right_lines.push(Line::from(Span::styled(
                    body.clone(),
                    Style::default().fg(fg),
                )));
            }
        }
    }

    frame.render_widget(
        Paragraph::new(left_lines)
            .block(
                Block::default()
                    .borders(Borders::RIGHT)
                    .border_style(Style::default().fg(border)),
            )
            .wrap(Wrap { trim: false }),
        panes[0],
    );
    frame.render_widget(
        Paragraph::new(right_lines).wrap(Wrap { trim: false }),
        panes[1],
    );

    let mut action_spans: Vec<Span<'_>> = Vec::new();
    for action in &panel.actions {
        let color = if !action.enabled {
            dim
        } else if action.destructive {
            danger
        } else {
            accent
        };
        let key_part = action
            .key
            .as_deref()
            .map(|k| format!("[{k}]"))
            .unwrap_or_default();
        let say_part = action
            .say
            .as_deref()
            .map(|s| format!(" \"{s}\""))
            .unwrap_or_default();
        action_spans.push(Span::styled(
            format!("{key_part}{}{say_part}   ", action.label),
            Style::default().fg(color),
        ));
    }
    frame.render_widget(
        Paragraph::new(Line::from(action_spans))
            .block(
                Block::default()
                    .borders(Borders::TOP)
                    .border_style(Style::default().fg(border)),
            )
            .wrap(Wrap { trim: false }),
        action_area,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use isr_theme::{preset_seed, solve_theme, ResolvedPolarity};
    use ratatui::{backend::TestBackend, Terminal};

    #[test]
    fn renders_surface_fixtures_in_narrow_and_wide_views_with_action_parity() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let theme = solve_theme(
            &preset_seed("obsidian").expect("obsidian"),
            ResolvedPolarity::Dark,
        );
        for name in ["doc_edit_persona.json", "doc_edit_mission.json"] {
            let raw = std::fs::read_to_string(root.join("fixtures/surface").join(name))
                .expect("read surface fixture");
            let panel: SurfacePanel = serde_json::from_str(&raw).expect("parse surface fixture");

            for (w, h) in [(64u16, 24u16), (120u16, 32u16)] {
                let backend = TestBackend::new(w, h);
                let mut term = Terminal::new(backend).unwrap();
                term.draw(|f| render_surface_panel(f, f.area(), &panel, &theme))
                    .unwrap();
                let buf = term.backend().buffer();
                let mut text = String::new();
                for y in 0..h {
                    for x in 0..w {
                        text.push_str(buf[(x, y)].symbol());
                    }
                    text.push('\n');
                }
                assert!(
                    text.contains(&panel.title),
                    "{name} missing title in {w}x{h}"
                );
                for action in &panel.actions {
                    assert!(
                        text.contains(&action.label),
                        "{name} missing action {} in {w}x{h}",
                        action.label
                    );
                }
            }

            // U5-b parity: key press, action_id, and spoken phrase produce identical ToolCall payload
            let by_key = dispatch_surface_key(&panel, KeyCode::Char('S')).expect("S key");
            let by_say = panel
                .resolve_action(None, None, Some("save"))
                .expect("spoken save");
            let by_id = panel
                .resolve_action(None, Some("save"), None)
                .expect("click save");
            assert_eq!(by_key.tool, by_say.tool);
            assert_eq!(by_key.args, by_say.args);
            assert_eq!(by_key.tool, by_id.tool);
            assert_eq!(by_key.args, by_id.args);
        }
    }
}
