//! Recent clip status when idle and whole-batch progress while the worker runs.
use super::{bold, clean, Line, Palette, ReviewFeed, Span, Style, TrainingRow};
use crate::training::queue::{key, Queue, Stage};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Waiting,
    Running,
    Failed,
    Ready,
    Excluded,
}

pub(super) fn state(q: &Queue, row: &TrainingRow) -> State {
    if !row.offline_asr.is_empty() {
        return State::Ready;
    }
    if row.active || row.label == Some(false) || row.clip_sha.is_none() {
        return State::Excluded;
    }
    if q.current.is_some() || !q.failed.is_empty() {
        let id = key(&row.turn_id);
        if q.current.as_ref() == Some(&id) {
            return State::Running;
        }
        if q.failed.contains(&id) {
            return State::Failed;
        }
    }
    State::Waiting
}

pub(super) fn render(feed: &ReviewFeed, width: u16, p: Palette) -> Line<'static> {
    let q = &feed.queue;
    let mut pending = 0;
    let mut failed = 0;
    let mut ready = 0;
    let mut current = None;
    let mut next = vec![];
    for r in &feed.rows {
        match state(q, r) {
            State::Waiting => {
                pending += 1;
                if next.len() < 3 {
                    next.push(clean(&r.time));
                }
            }
            State::Running => current = Some(clean(&r.time)),
            State::Ready => ready += 1,
            State::Failed => failed += 1,
            State::Excluded => {}
        }
    }
    let mut line = Line::from(Span::styled(" Whisper ", bold(p.teacher)));
    let mut add = |text: String, color| {
        let value = Span::styled(text, Style::default().fg(color));
        if line.width() + value.width() <= usize::from(width) {
            line.push_span(value);
        }
    };
    if q.running() {
        let step = match q.stage {
            Stage::Scanning => "Scanning".to_owned(),
            Stage::Loading => "Loading model".into(),
            Stage::Decoding => format!(
                "Decoding {}",
                current.unwrap_or_else(|| "older clip".into())
            ),
            Stage::Idle => unreachable!(),
        };
        add(step, p.accent);
        add(format!("  {} waiting", q.waiting), p.warn);
        add(format!("  {} done", q.done), p.ok);
        if !q.failed.is_empty() {
            add(format!("  {} failed", q.failed.len()), p.danger);
        }
    } else {
        add(
            format!("{pending} pending"),
            if pending > 0 { p.warn } else { p.dim },
        );
        if failed > 0 {
            add(format!("  {failed} failed"), p.danger);
        }
        if pending + failed > 0 {
            add("  [r] run".into(), p.accent);
        }
        add(format!("  {ready} ready"), p.ok);
        add("  ·  recent".into(), p.dim);
    }
    if !next.is_empty() {
        add(format!("  ·  Pending  {}", next.join("  ")), p.fg);
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::theme::ThemeKind;
    #[test]
    fn queue_counts_only_eligible_clips_and_links_running_and_failed_to_their_turns() {
        let p = ThemeKind::Nord.palette();
        let mut feed = ReviewFeed::default();
        for i in 0..6 {
            feed.rows.push(TrainingRow {
                turn_id: i.to_string(),
                time: format!("12:04:0{i}"),
                clip_sha: (i != 2).then(|| "sha".into()),
                active: i == 3,
                label: (i == 4).then_some(false),
                ..Default::default()
            });
        }
        feed.rows[5].offline_asr = "verified".into();
        let idle = render(&feed, 132, p).to_string();
        assert!(
            idle.contains("2 pending") && idle.contains("1 ready") && !idle.contains("12:04:02")
        );
        feed.queue = Queue {
            stage: Stage::Decoding,
            current: Some(key("0")),
            failed: vec![key("1")],
            waiting: 35,
            done: 6,
        };
        let active = render(&feed, 132, p).to_string();
        assert!(
            active.contains("Decoding 12:04:00")
                && active.contains("35 waiting")
                && active.contains("1 failed")
        );
        assert_eq!(
            render(&feed, 36, p).width().min(36),
            render(&feed, 36, p).width()
        );
    }
}
