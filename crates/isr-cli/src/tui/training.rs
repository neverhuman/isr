//! Local training records. The last frame identifies the only turn eligible for a label.

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Wrap};
use ratatui::Frame;

use super::{app::AppState, theme::Palette};
use crate::orchestrator::VoiceOrchestrator;
use crate::training::{ReviewFeed, TrainingRow};

mod queue_bar;
mod waveform;
use queue_bar::State;

pub(super) struct DisplayedRecord {
    turn_id: String,
    complete: bool,
    target: String,
    page: u16,
    max_scroll: u16,
}

pub(super) fn handle_key(key: KeyEvent, app: &mut AppState, orch: &mut VoiceOrchestrator) -> bool {
    use KeyCode::{Char, Down, End, Home, PageDown, PageUp, Up};
    // Consume review keys even when masked. Never fall through to conversation curation.
    if !matches!(
        key.code,
        Up | Down | Home | End | PageUp | PageDown | Char('j' | 'k' | 'g' | 'y' | 'n' | 'r')
    ) {
        return false;
    }
    if !key.modifiers.is_empty()
        || key.kind == KeyEventKind::Release
        || app.private_mode
        || !app.pending_approvals.is_empty()
        || app.training.error.is_some()
    {
        return true;
    }
    if key.code == Char('r') {
        if key.kind == KeyEventKind::Press {
            orch.start_training_asr(app);
        }
        return true;
    }
    let feed = &mut app.training;
    match key.code {
        Up | Char('k') => feed.newer(),
        Down | Char('j') => feed.older(),
        End | Home | Char('g') => feed.follow(),
        _ => {
            let Some(row) = feed.current() else {
                return true;
            };
            let Some(seen) = app
                .displayed_training
                .as_ref()
                .filter(|s| s.turn_id == row.turn_id)
            else {
                return true;
            };
            match key.code {
                PageDown | PageUp if seen.max_scroll > 0 => {
                    // Keep the record under the reader's cursor as new turns arrive.
                    feed.selected = Some(seen.turn_id.clone());
                    let offset = feed.scroll.min(seen.max_scroll);
                    feed.scroll = if key.code == PageDown {
                        offset.saturating_add(seen.page).min(seen.max_scroll)
                    } else {
                        offset.saturating_sub(seen.page)
                    };
                }
                Char(c @ ('y' | 'n'))
                    if key.kind == KeyEventKind::Press
                        && seen.complete
                        && !row.active
                        && seen.target == row.target =>
                {
                    orch.set_selected_turn_override(c == 'y', app);
                }
                _ => {}
            }
        }
    }
    true
}

fn bold(color: Color) -> Style {
    Style::default().fg(color).add_modifier(Modifier::BOLD)
}

fn panel(title: String, p: Palette) -> Block<'static> {
    Block::bordered()
        .border_style(Style::default().fg(p.border))
        .style(Style::default().bg(p.panel).fg(p.fg))
        .title(Span::styled(title, bold(p.accent)))
}

// Transcript and model output can contain embedded terminal controls.
fn clean(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

pub(super) fn draw(
    f: &mut Frame<'_>,
    area: Rect,
    app: &AppState,
    p: Palette,
) -> Option<DisplayedRecord> {
    let feed = &app.training;
    let message = if app.private_mode {
        Some("PRIVATE · Training records hidden".to_owned())
    } else if let Some(error) = &feed.error {
        Some(format!("Training unavailable · {}", clean(error)))
    } else if area.width < 36 || area.height < 11 || f.area().height < 17 {
        Some("Enlarge the terminal to review records.".to_owned())
    } else {
        None
    };
    if let Some(message) = message {
        f.render_widget(
            Paragraph::new(message)
                .wrap(Wrap { trim: true })
                .centered()
                .block(panel(" 6 Training ".into(), p))
                .style(bold(p.warn)),
            area,
        );
        return None;
    }

    let [summary, queue, warning, body] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(u16::from(
            app.last_error.is_some() || (feed.batch_status.is_some() && !feed.queue.running()),
        )),
        Constraint::Min(0),
    ])
    .areas(area);
    f.render_widget(queue_bar::render(feed, queue.width, p), queue);
    if let Some(error) = app.last_error.as_deref() {
        f.render_widget(
            Line::styled(format!(" Error  {}", clean(error)), bold(p.danger)),
            warning,
        );
    } else if let Some(status) = &feed.batch_status {
        f.render_widget(
            Line::styled(format!(" {}", clean(status)), bold(p.teacher)),
            warning,
        );
    }
    let clips = feed.rows.iter().filter(|r| r.clip_sha.is_some()).count();
    let targets = feed.rows.iter().filter(|r| !r.target.is_empty()).count();
    let mode = if feed.selected.is_some() {
        "REVIEW"
    } else {
        "LIVE"
    };
    let retention = if feed.retain_audio { "on" } else { "off" };
    let mut banner = Line::from(vec![
        Span::styled(" 6 Training ", bold(p.bg).bg(p.accent)),
        Span::styled(format!("  {mode}  "), bold(p.ok)),
        Span::styled(
            format!("Audio saving {retention}"),
            Style::default().fg(p.fg),
        ),
    ]);
    let labeled = feed.rows.iter().filter(|r| r.label.is_some()).count();
    for segment in [
        format!("   Recent {}", feed.rows.len()),
        format!("  ·  Clips {clips}"),
        format!("  ·  Targets {targets}"),
        format!("  ·  Labeled {labeled}"),
    ] {
        let value = Span::styled(segment, Style::default().fg(p.dim));
        if banner.width() + value.width() > usize::from(summary.width) {
            break;
        }
        banner.push_span(value);
    }
    f.render_widget(banner, summary);

    let Some(row) = feed.current() else {
        let hint = if feed.rows.is_empty() {
            "Waiting for the first turn. Speech, responses and review targets will appear here."
        } else {
            "Record unavailable. Press End to follow new turns."
        };
        f.render_widget(
            Paragraph::new(hint)
                .wrap(Wrap { trim: true })
                .block(panel(" Recent turns ".into(), p)),
            body,
        );
        return None;
    };
    let stacked = body.width < 86;
    let [list, detail] = if stacked {
        Layout::vertical([
            Constraint::Length(if body.height >= 17 { 5 } else { 3 }),
            Constraint::Min(0),
        ])
        .areas(body)
    } else {
        Layout::horizontal([
            Constraint::Length((body.width / 3).min(44)),
            Constraint::Min(0),
        ])
        .areas(body)
    };
    draw_list(f, list, feed, row, stacked, p);

    let title = format!(
        " {}  ·  {}{} ",
        clean(&row.time),
        clean(&row.status),
        if row.interrupted && !row.status.to_ascii_lowercase().contains("interrupt") {
            "  ·  Interrupted"
        } else {
            ""
        }
    );
    let detail_block = panel(title, p);
    let inside = detail_block.inner(detail);
    let lines = detail_lines(row, usize::from(inside.width), p, &feed.queue);
    let max_scroll = u16::try_from(lines.len())
        .unwrap_or(u16::MAX)
        .saturating_sub(inside.height);
    let scroll = feed.scroll.min(max_scroll);
    let detail_block = if max_scroll > 0 {
        detail_block.title_bottom(
            Line::from(format!(
                " {}–{} of {}  ·  PgUp/PgDn ",
                scroll + 1,
                scroll + inside.height,
                lines.len()
            ))
            .right_aligned()
            .style(bold(p.accent)),
        )
    } else {
        detail_block
    };
    f.render_widget(
        Paragraph::new(lines)
            .block(detail_block)
            .scroll((scroll, 0)),
        detail,
    );
    if app.command_palette_open || app.input_mode || !app.pending_approvals.is_empty() {
        return None;
    }
    Some(DisplayedRecord {
        turn_id: row.turn_id.clone(),
        complete: !row.active,
        target: row.target.clone(),
        page: inside.height.saturating_sub(1).max(1),
        max_scroll,
    })
}

fn draw_list(
    f: &mut Frame<'_>,
    area: Rect,
    feed: &ReviewFeed,
    row: &TrainingRow,
    stacked: bool,
    p: Palette,
) {
    let index = feed
        .rows
        .iter()
        .position(|r| r.turn_id == row.turn_id)
        .unwrap_or_default();
    let capacity = usize::from(area.height.saturating_sub(2)) / if stacked { 1 } else { 2 };
    let start = index
        .saturating_sub(capacity / 2)
        .min(feed.rows.len().saturating_sub(capacity));
    let mut lines = Vec::new();
    for r in feed.rows.iter().skip(start).take(capacity) {
        let selected = r.turn_id == row.turn_id;
        let mark = if selected { "› " } else { "  " };
        let (badge, color) = if matches!(
            r.status.as_str(),
            "Prompt unavailable" | "Invalid offline review"
        ) {
            ("HOLD", p.warn)
        } else if r.active {
            ("LIVE", p.ok)
        } else if let Some(label) = r.label {
            if label {
                ("KEEP", p.ok)
            } else {
                ("SKIP", p.warn)
            }
        } else if r.interrupted {
            ("CUT ", p.warn)
        } else if !r.target.is_empty() {
            ("DONE", p.teacher)
        } else {
            (" •  ", p.dim)
        };
        let style = if selected {
            bold(p.bg).bg(p.accent)
        } else {
            Style::default().fg(p.fg)
        };
        let mut head = Line::from(vec![
            Span::raw(format!("{mark}{}  ", clean(&r.time))),
            Span::styled(badge, if selected { style } else { bold(color) }),
        ])
        .style(style);
        let preview = [&r.offline_asr, &r.refined, &r.live, &r.status]
            .into_iter()
            .find(|s| !s.is_empty())
            .map(|s| clean(s))
            .unwrap_or_default();
        let preview = Span::styled(
            format!("  {preview}"),
            if selected {
                style
            } else {
                Style::default().fg(p.dim)
            },
        );
        let (status, fg) = match queue_bar::state(&feed.queue, r) {
            State::Running => ("Decoding", p.accent),
            State::Failed => ("Failed", p.danger),
            State::Waiting => ("Pending", p.warn),
            State::Ready if r.offline_proposal => ("Reviewed", p.teacher),
            State::Ready => ("Ready", p.ok),
            State::Excluded => ("", p.dim),
        };
        if !status.is_empty() {
            head.push_span(Span::styled(
                format!("  {status}"),
                if selected { style } else { bold(fg) },
            ));
        }
        if stacked {
            head.push_span(preview);
            lines.push(head);
        } else {
            head.push_span(format!("  {}", clean(&r.status)));
            lines.push(head);
            lines.push(Line::from(preview).style(style));
        }
    }
    let title = format!(" Recent turns  {}/{} ", index + 1, feed.rows.len());
    f.render_widget(Paragraph::new(lines).block(panel(title, p)), area);
}

// Wrap actual cell widths before paging. Long clip hashes and multilingual text
// must remain readable, with no blank pages past the end of a record.
fn wrap_value(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.lines() {
        let paragraph = clean(paragraph);
        if Span::raw(paragraph.as_str()).width() <= width {
            lines.push(paragraph);
            continue;
        }
        let mut line = String::new();
        let mut used = 0;
        for word in paragraph.split_whitespace() {
            let span = Span::raw(word);
            let cells = span.width();
            if used > 0 && used + 1 + cells > width {
                lines.push(std::mem::take(&mut line));
                used = 0;
            }
            if used > 0 {
                line.push(' ');
                used += 1;
            }
            if cells <= width {
                line.push_str(word);
                used += cells;
            } else {
                for glyph in span.styled_graphemes(Style::default()) {
                    let w = Span::raw(glyph.symbol).width();
                    if used + w > width {
                        lines.push(std::mem::take(&mut line));
                        used = 0;
                    }
                    line.push_str(glyph.symbol);
                    used += w;
                }
            }
        }
        lines.push(line);
    }
    lines
}

fn detail_lines(
    row: &TrainingRow,
    width: usize,
    p: Palette,
    q: &crate::training::queue::Queue,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let field = |lines: &mut Vec<Line<'static>>, key: &str, value: &str, color: Color| {
        if key.is_empty() {
            lines.push(Line::styled(format!(" {value}"), bold(color)));
            return;
        }
        let (text, color) = if value.trim().is_empty() {
            ("—", p.dim)
        } else {
            (value, color)
        };
        for (i, line) in wrap_value(text, width.saturating_sub(15))
            .into_iter()
            .enumerate()
        {
            let name = if i == 0 { key } else { "" };
            lines.push(Line::from(vec![
                Span::styled(format!(" {name:>11}  "), Style::default().fg(p.dim)),
                Span::styled(line, Style::default().fg(color)),
            ]));
        }
    };
    let delay = row
        .latency_ms
        .map(|ms| format!("{ms:.0} ms"))
        .unwrap_or_else(|| "—".into());
    field(
        &mut lines,
        "",
        &format!("Endpoint → first PCM   {delay}"),
        p.accent,
    );
    field(&mut lines, "Audio", &row.audio, p.fg);
    if row.status == "Typed" {
        field(&mut lines, "Input", &row.live, p.user);
    } else {
        field(&mut lines, "Live", &row.live, p.user);
        field(&mut lines, "JSR commit", &row.refined, p.user);
        let offline = if !row.offline_asr.is_empty() {
            row.offline_asr.as_str()
        } else if row.active {
            "Pending"
        } else if row.label == Some(false) {
            "Skipped by reviewer"
        } else if row.clip_sha.is_some() {
            match queue_bar::state(q, row) {
                State::Failed => "Failed · r to retry",
                State::Running => "Decoding with Whisper large-v3…",
                _ if q.running() => "Pending · Whisper queue",
                _ => "Pending · r to run Whisper large-v3",
            }
        } else if row.audio == "No ASR clip retained" {
            "No saved audio for this turn"
        } else {
            "Audio failed verification"
        };
        field(
            &mut lines,
            "Offline ASR",
            offline,
            if row.offline_asr.is_empty() {
                p.dim
            } else {
                p.user
            },
        );
        if let Some(wave) = &row.waveform {
            lines.extend(waveform::render(wave, width, p));
        }
    }

    field(&mut lines, "", "Response", p.assistant);
    field(&mut lines, "Route", &row.route, p.fg);
    field(&mut lines, "Model", &row.model, p.fg);
    field(&mut lines, "Generated", &row.generated, p.assistant);
    field(&mut lines, "Played", &row.spoken, p.assistant);

    field(&mut lines, "", "Review", p.teacher);
    let (label, color) = match row.label {
        Some(true) => ("Accepted", p.ok),
        Some(false) => ("Skipped", p.warn),
        None if row.status == "Prompt unavailable" => ("Review unavailable", p.warn),
        None if row.active => ("In progress", p.dim),
        None => ("Unlabeled", p.dim),
    };
    field(&mut lines, "Human", label, color);
    field(&mut lines, "Reviewer", &row.reviewer, p.fg);
    field(&mut lines, "Critique", &row.critique, p.fg);
    field(
        &mut lines,
        "Target",
        if row.target.is_empty() {
            "Pending"
        } else {
            &row.target
        },
        p.teacher,
    );

    field(&mut lines, "", "Context", p.accent);
    field(&mut lines, "State", &row.state, p.fg);
    field(&mut lines, "Persona", &row.persona, p.fg);
    field(&mut lines, "Goals", &row.goals, p.fg);
    field(&mut lines, "Turn ID", &row.turn_id, p.dim);
    if let Some(sha) = &row.clip_sha {
        field(&mut lines, "Clip SHA256", sha, p.dim);
    }
    lines
}

pub(super) fn footer(app: &AppState, p: Palette, width: u16) -> Line<'static> {
    let mut line = Line::default();
    let mut key = |name: &'static str, hint: &'static str| {
        if line.width() + name.chars().count() + hint.len() <= usize::from(width.saturating_sub(2))
        {
            line.push_span(Span::styled(name, bold(p.accent)));
            line.push_span(Span::styled(hint, Style::default().fg(p.dim)));
        }
    };
    if !app.private_mode && app.training.error.is_none() && app.pending_approvals.is_empty() {
        key(" ↑↓", " turns ");
        key("End", " live ");
        if width >= 62 {
            key("PgUp/Dn", " detail ");
        }
        if app.training.current().is_some_and(|r| !r.active) {
            key("y/n", " accept/skip ");
        }
        if !app.training.queue.running() {
            key("r", " run ASR ");
        }
    }
    key("7", " commands ");
    key("1–5", " tabs ");
    key("Space", " cut ");
    key("p", " private ");
    key("i", " type ");
    key("Ctrl+Q", " quit ");
    if !app.private_mode {
        if let Some(toast) = &app.status_toast {
            let toast = Span::styled(clean(toast), Style::default().fg(p.teacher));
            if line.width() + toast.width() <= usize::from(width.saturating_sub(2)) {
                line.push_span(toast);
            }
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wraps_long_evidence_without_losing_unicode_or_leaking_controls() {
        let hash = "a".repeat(64);
        let rows = wrap_value(&format!("秘密の音声\n{hash}\n\u{1b}[2J\ttext"), 5);
        assert!(rows.iter().all(|row| Span::raw(row.as_str()).width() <= 5));
        assert!(rows.concat().starts_with(&format!("秘密の音声{hash}")));
        assert!(!rows.concat().chars().any(char::is_control));
    }
}
