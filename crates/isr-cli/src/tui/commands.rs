//! Keyboard-only authoring and confirmation. Practice takes never execute.
use super::{app::AppState, theme::Palette};
use crate::{
    commands::{
        self,
        practice::{Lab, Mode},
        store::Update,
        AUDIT, REPLY,
    },
    orchestrator::VoiceOrchestrator,
};
use crossterm::event::{KeyCode::*, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::{
    layout::{Constraint, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Paragraph, Wrap},
    Frame,
};

pub(super) fn key(k: KeyEvent, orch: &mut VoiceOrchestrator, app: &mut AppState) -> bool {
    let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
    if ctrl && matches!(k.code, Char('q' | 'c')) {
        return false;
    }
    if !app.pending_approvals.is_empty() || app.private_mode {
        return !matches!(k.code, Char('p' | 'A' | 'D' | '1'..='6') | Esc | Char(' '));
    }
    if k.kind == KeyEventKind::Release {
        return true;
    }
    let lab = &mut app.commands;
    if k.code == Esc && lab.modal() {
        lab.mode = Mode::Browse;
        lab.note = "Cancelled. No changes saved.".into();
        orch.reset_command_audio(app);
        return true;
    }
    if !lab.modal() && (ctrl || k.modifiers.contains(KeyModifiers::ALT)) {
        return false;
    }
    let write_allowed = !app.safety_read_only && !lab.busy();
    let editable = write_allowed && lab.ready;
    let selected = lab.current().id.clone();
    let is_new = match &lab.mode {
        Mode::Edit { draft, .. } => !lab.entries().iter().any(|e| e.id == draft.id),
        _ => false,
    };
    match &mut lab.mode {
        Mode::Browse => match k.code {
            Up | Char('k') => lab.cursor = lab.cursor.saturating_sub(1),
            Down | Char('j') => lab.cursor = (lab.cursor + 1).min(lab.entries().len() - 1),
            PageUp => lab.cursor = lab.cursor.saturating_sub(10),
            PageDown => lab.cursor = (lab.cursor + 10).min(lab.entries().len() - 1),
            Home => lab.cursor = 0,
            End => lab.cursor = lab.entries().len() - 1,
            Char('+' | '=') => lab.goal = (lab.goal + 1).min(10),
            Char('-') => lab.goal = (lab.goal - 1).max(5),
            Char('r') if !lab.busy() => lab.update(Update::Load),
            Char('a' | 'e') if editable => {
                lab.edit(k.code == Char('e'));
                orch.reset_command_audio(app);
            }
            Char('d')
                if editable && (lab.current().personal() || !lab.current().clips.is_empty()) =>
            {
                lab.confirmation_visible = false;
                lab.mode = Mode::Remove;
                orch.reset_command_audio(app);
            }
            Char('t') if editable => orch.begin_command_practice(app),
            Char('a' | 'e' | 't' | 'd' | 'r') | Enter if lab.busy() => {}
            Char('a' | 'e' | 't' | 'd') => {
                lab.note = "Editing needs writable playground storage and normal mode.".into()
            }
            Enter if k.kind == KeyEventKind::Press => orch.test_command(app, false),
            Char('y' | 'n') => {}
            _ => return false,
        },
        Mode::Edit { draft, reply_field } => {
            let field = if *reply_field {
                &mut draft.reply
            } else {
                &mut draft.label
            };
            match k.code {
                Char('u') if ctrl => field.clear(),
                Backspace => {
                    field.pop();
                }
                Char(c) if !ctrl && !c.is_control() && field.len() < 320 => field.push(c),
                Up | Down if is_new && !*reply_field => {
                    Lab::cycle(draft, if k.code == Up { -1 } else { 1 })
                }
                Tab if draft.action == REPLY => *reply_field = !*reply_field,
                Enter if draft.action == REPLY && !*reply_field => *reply_field = true,
                Enter if editable && k.kind == KeyEventKind::Press => {
                    draft.label = draft.label.trim().into();
                    draft.reply = draft.reply.trim().into();
                    let entry = draft.clone();
                    if let Err(e) = entry.validate() {
                        lab.note = e;
                        return true;
                    }
                    if lab.entries().iter().any(|e| {
                        e.id != entry.id
                            && commands::normalize(&e.label) == commands::normalize(&entry.label)
                    }) || lab
                        .lib
                        .index
                        .find(&commands::normalize(&entry.label))
                        .is_some_and(|i| lab.entries()[i].id != entry.id)
                    {
                        lab.note =
                            "This phrase is already assigned. Select it in the list to practice."
                                .into();
                        return true;
                    }
                    lab.mode = Mode::Browse;
                    lab.update(Update::Edit(entry));
                }
                _ => {}
            }
        }
        Mode::Practice(rec) => match k.code {
            Backspace => {
                if !rec.recording {
                    rec.takes.pop();
                }
                rec.clear_take();
                rec.message = "Retake when ready.".into();
            }
            Enter if editable && rec.takes.len() == lab.goal && k.kind == KeyEventKind::Press => {
                let takes = std::mem::take(&mut rec.takes);
                lab.mode = Mode::Browse;
                lab.update(Update::Record {
                    label: selected,
                    takes,
                });
                orch.reset_command_audio(app);
            }
            Char('p' | 'm') => {
                lab.mode = Mode::Browse;
                orch.reset_command_audio(app);
                return false;
            }
            _ => {}
        },
        Mode::Confirm { at, .. } => {
            if matches!(k.code, Char('Y'))
                && k.kind == KeyEventKind::Press
                && lab.confirmation_visible
                && !ctrl
                && at.elapsed().as_secs() < 30
            {
                lab.mode = Mode::Browse;
                orch.test_command(app, true);
            }
        }
        Mode::Remove => {
            if k.code == Char('Y')
                && lab.confirmation_visible
                && k.kind == KeyEventKind::Press
                && !ctrl
                && editable
            {
                lab.mode = Mode::Browse;
                lab.update(Update::Remove(selected));
            }
        }
    }
    true
}

fn bold(color: Color) -> Style {
    Style::default().fg(color).add_modifier(Modifier::BOLD)
}
fn panel(title: &str, p: Palette) -> Block<'static> {
    Block::bordered()
        .title(Span::styled(format!(" {title} "), bold(p.accent)))
        .style(Style::default().bg(p.panel).fg(p.fg))
        .border_style(Style::default().fg(p.border))
}
pub(super) fn footer(app: &AppState, p: Palette) -> Line<'static> {
    let text = if app.private_mode {
        " p exit private   1–6 tabs   Ctrl+Q quit"
    } else {
        match &app.commands.mode{
            Mode::Browse=>" ↑↓ select   t practice   a add   e edit   ± takes   Enter test   d remove   r reload   i type   1–6 tabs",
            Mode::Edit{..}=>" Enter save   ↑↓ action for new phrase   Ctrl+U clear   Tab field   Esc cancel",
            Mode::Practice(_)=>" Backspace redo   Enter save completed set   Esc discard   p private",
            Mode::Confirm{..}|Mode::Remove=>" Shift+Y confirm   Esc cancel"
        }
    };
    Line::styled(text, bold(p.accent))
}
pub(super) fn draw(f: &mut Frame<'_>, area: Rect, app: &AppState, p: Palette) {
    let confirming = matches!(app.commands.mode, Mode::Confirm { .. } | Mode::Remove);
    if app.private_mode
        || area.width < 38
        || area.height < 10
        || confirming && (area.width < 56 || area.height < 14)
    {
        let msg = if app.private_mode {
            "PRIVATE · Commands hidden. Practice is off."
        } else {
            "Enlarge the terminal for Commands."
        };
        f.render_widget(
            Paragraph::new(msg)
                .style(bold(p.warn))
                .block(panel("7 Commands", p))
                .wrap(Wrap { trim: true }),
            area,
        );
        return;
    }
    let lab = &app.commands;
    let entry = lab.current();
    let ready = lab
        .entries()
        .iter()
        .filter(|e| lab.lib.classifier.contains(&e.id))
        .count();
    let [head, body] = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).areas(area);
    f.render_widget(
        Line::from(vec![
            Span::styled(" 7 Commands ", bold(p.bg).bg(p.accent)),
            Span::styled(
                format!(
                    "  {} commands   {} trained   {} active takes",
                    lab.entries().len(),
                    ready,
                    lab.lib.sample_count
                ),
                bold(p.fg),
            ),
            Span::styled(
                if lab.ready {
                    "   ● playground"
                } else {
                    "   ○ built-ins only"
                },
                bold(if lab.ready { p.ok } else { p.warn }),
            ),
        ]),
        head,
    );
    let (list, pane) = if body.width >= 90 {
        let [a, b] = Layout::horizontal([
            Constraint::Length((body.width * 2 / 5).min(60)),
            Constraint::Min(0),
        ])
        .areas(body);
        (a, b)
    } else if !lab.modal() && body.height >= 16 {
        let [a, b] = Layout::vertical([Constraint::Length(5), Constraint::Min(0)]).areas(body);
        (a, b)
    } else {
        (Rect::default(), body)
    };
    if list.height > 2 {
        let room = usize::from(list.height - 2);
        let start = lab
            .cursor
            .saturating_sub(room / 2)
            .min(lab.entries().len().saturating_sub(room));
        let items: Vec<_> = lab
            .entries()
            .iter()
            .enumerate()
            .skip(start)
            .take(room)
            .map(|(i, e)| {
                let mark = if i == lab.cursor { "›" } else { " " };
                let icon = if lab.lib.classifier.contains(&e.id) {
                    "●"
                } else if e.personal() {
                    "+"
                } else {
                    "·"
                };
                let text = format!("{mark} {icon} {:>2}  {}", e.clips.len(), e.label);
                Line::styled(
                    text,
                    if i == lab.cursor {
                        bold(p.bg).bg(p.accent)
                    } else {
                        Style::default().fg(if e.personal() { p.teacher } else { p.fg })
                    },
                )
            })
            .collect();
        f.render_widget(
            Paragraph::new(items).block(panel(
                &format!("Phrases   {} / {}", lab.cursor + 1, lab.entries().len()),
                p,
            )),
            list,
        );
    }
    let mut lines = Vec::new();
    let mut put = |s: String, color| lines.push(Line::styled(s, bold(color)));
    let title = match &lab.mode {
        Mode::Edit { draft, reply_field } => {
            put("Type the exact words you intend to say".into(), p.dim);
            put(
                format!("{}{}", draft.label, if *reply_field { "" } else { "▍" }),
                p.user,
            );
            put(format!("Action    {}", draft.title()), p.accent);
            if draft.action == REPLY {
                put(
                    format!(
                        "Reply     {}{}",
                        draft.reply,
                        if *reply_field { "▍" } else { "" }
                    ),
                    p.teacher,
                );
            } else {
                put(
                    "Use ↑↓ for a new binding. Choose “Speak a saved reply” for your own answer."
                        .into(),
                    p.dim,
                );
            }
            put("Press Enter to save, then t to practice. Speech recognition cannot change the label.".into(),p.fg);
            if !lab.note.is_empty() {
                put(lab.note.clone(), p.warn);
            }
            "Command editor"
        }
        Mode::Practice(rec) => {
            let n = rec.takes.len();
            let full = n == lab.goal;
            put(
                if full {
                    "All takes recorded".into()
                } else {
                    format!(
                        "Take {} of {}   ·   {}",
                        n + 1,
                        lab.goal,
                        if rec.recording { "RECORDING" } else { "SAY" }
                    )
                },
                if full { p.ok } else { p.accent },
            );
            put(format!("“{}”", entry.label), p.user);
            put(
                format!(
                    "{}{}   {n}/{}",
                    "● ".repeat(n),
                    "○ ".repeat(lab.goal - n),
                    lab.goal
                ),
                p.teacher,
            );
            if full {
                put(
                    "Enter saves and retrains. Backspace redoes the last take.".into(),
                    p.ok,
                );
            } else {
                let cells = ((rec.level * 250.).round() as usize).min(24);
                put(
                    format!("Mic  {}{}", "▰".repeat(cells), "▱".repeat(24 - cells)),
                    p.accent,
                );
                put(
                    "Say it once, then pause a second. Wait for the counter to advance.".into(),
                    p.fg,
                );
                if !rec.message.is_empty() {
                    put(rec.message.clone(), p.warn);
                }
            }
            put(
                "Practice only  ·  No action or model call  ·  Esc discards".into(),
                p.dim,
            );
            for (i, audio) in rec.takes.iter().enumerate() {
                put(
                    format!("✓  {:02}   {:.2} s", i + 1, audio.len() as f32 / 16000.),
                    p.ok,
                );
            }
            "Voice practice"
        }
        Mode::Remove => {
            put(entry.label.clone(), p.user);
            put(
                format!(
                    "Delete all {} saved takes{}?",
                    entry.clips.len(),
                    if entry.personal() {
                        " and the personal label"
                    } else {
                        ""
                    }
                ),
                p.danger,
            );
            put("Shift+Y deletes permanently. Esc cancels.".into(), p.warn);
            "Review deletion"
        }
        Mode::Confirm { reason, .. } => {
            put(entry.label.clone(), p.user);
            put(format!("Action   {}", entry.title()), p.fg);
            put(reason.clone(), p.teacher);
            if entry.action == AUDIT {
                put("Run the full Jankurai audit of this ISR checkout and write reports to target/audit.".into(),p.warn);
            }
            put(
                "Shift+Y to run within 30 seconds. Esc cancels.".into(),
                p.accent,
            );
            "Confirm command"
        }
        Mode::Browse => {
            put(entry.label.clone(), p.user);
            put(
                format!(
                    "{}   ·   {} takes   ·   {}",
                    entry.action,
                    entry.clips.len(),
                    if lab.lib.classifier.contains(&entry.id) {
                        "Audio + exact text"
                    } else {
                        "Exact text"
                    }
                ),
                p.accent,
            );
            if !lab.training.is_empty() {
                put(lab.training.clone(), if lab.busy() { p.warn } else { p.ok });
            }
            if !lab.outcome.is_empty() {
                put(lab.outcome.clone(), p.ok);
            }
            if !lab.preview.is_empty() {
                put(lab.preview.clone(), p.teacher);
            }
            if !lab.note.is_empty() {
                put(lab.note.clone(), if lab.ready { p.dim } else { p.warn });
            }
            put(String::new(), p.dim);
            put(
                format!("Practice   {} takes    − / + to adjust", lab.goal),
                p.teacher,
            );
            put(
                "Press t and repeat the phrase. Pause between takes. Enter saves the complete set."
                    .into(),
                p.fg,
            );
            put("a adds a phrase or saved reply. e corrects the spelling. Built-ins keep their original wording.".into(),p.dim);
            if entry.action == AUDIT {
                put(
                    "A keyboard confirmation is required to run this audit.".into(),
                    p.warn,
                );
            }
            if entry.personal() {
                put(format!("Bound to   {}", entry.title()), p.accent);
                if !entry.reply.is_empty() {
                    put(entry.reply.clone(), p.fg);
                }
            }
            if let Some(s) = commands::spec(&entry.id) {
                put(String::new(), p.dim);
                put("Other ways to ask".into(), p.accent);
                for phrase in s.phrases.iter().take(6) {
                    put(format!("· {phrase}"), p.fg);
                }
            }
            put(lab.location.clone(), p.dim);
            "Selected command"
        }
    };
    f.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: true })
            .block(panel(title, p)),
        pane,
    );
}
