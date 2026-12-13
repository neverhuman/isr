//! A signed PCM envelope and the word estimates for the same retained clip.
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};

use super::{bold, clean, wrap_value, Palette};
use crate::training::Waveform;
use crate::tui::canvas::BrailleCanvas;

struct Label {
    word: String,
    score: String,
    color: Color,
    from: usize,
    to: usize,
}

fn level((lo, hi): (i16, i16)) -> u16 {
    lo.unsigned_abs().max(hi.unsigned_abs())
}

// Without timestamps, spread words by their length across the audible part of the
// clip. These are display estimates only and never become alignment evidence.
fn annotations(wave: &Waveform, cols: usize, peak: u16, p: Palette) -> Vec<Label> {
    let audible = |&pair: &(i16, i16)| level(pair) > peak / 20;
    let first = wave.peaks.iter().position(audible).unwrap_or(0);
    let last = wave
        .peaks
        .iter()
        .rposition(audible)
        .map_or(wave.peaks.len(), |n| n + 1);
    let weight = |text: &str| Span::raw(text.trim()).width().max(3);
    let total = wave
        .words
        .iter()
        .map(|w| weight(&w.text))
        .sum::<usize>()
        .max(1);
    let estimate = |n: usize| {
        let pos = first as f64 + (last - first) as f64 * n as f64 / total as f64;
        (pos / wave.peaks.len() as f64 * cols as f64).round() as usize
    };
    let col = |ms: u64| (ms as f64 / wave.duration_ms as f64 * cols as f64).round() as usize;
    let mut cursor = 0;
    let mut labels = Vec::new();
    for w in &wave.words {
        let before = cursor;
        cursor += weight(&w.text);
        let word = clean(&w.text).trim().to_owned();
        if word.is_empty() {
            continue;
        }
        let (from, to) = match (w.start_ms, w.end_ms) {
            (Some(a), Some(b)) if a < b && b <= wave.duration_ms => (col(a), col(b)),
            _ => (estimate(before), estimate(cursor)),
        };
        let (score, color) = match w.confidence.filter(|value| (0.0..=1.0).contains(value)) {
            Some(c) => (
                format!("{:.0}%", 100.0 * c),
                if c >= 0.85 {
                    p.ok
                } else if c >= 0.60 {
                    p.warn
                } else {
                    p.danger
                },
            ),
            None => ("—".to_owned(), p.user),
        };
        labels.push(Label {
            word,
            score,
            color,
            from,
            to,
        });
    }
    labels
}

// Use the word's actual center, allowing at most two cells of adjustment. If
// that would obscure any word, switch the whole annotation layer to a legend.
fn centers(labels: &[Label], cols: usize) -> Option<Vec<usize>> {
    let mut left = 0;
    labels
        .iter()
        .map(|label| {
            let width = Span::raw(&label.word)
                .width()
                .max(Span::raw(&label.score).width())
                + 2;
            let center = (label.from + label.to) / 2;
            let x = center
                .saturating_sub(width / 2)
                .min(cols.checked_sub(width)?)
                .max(left);
            let aligned = x + width / 2;
            left = x + width;
            (x + width <= cols && aligned.abs_diff(center) <= 2).then_some(aligned)
        })
        .collect()
}

fn trace(
    wave: &Waveform,
    labels: &[Label],
    peak: u16,
    cols: usize,
    p: Palette,
) -> Vec<Line<'static>> {
    let mut canvas = BrailleCanvas::new(cols, if cols < 54 { 3 } else { 5 });
    let mut tint = vec![p.user; cols];
    for l in labels {
        tint[l.from..l.to].fill(l.color);
    }
    let dots = canvas.px_width();
    let height = canvas.px_height();
    let scale = f32::from(peak.max(1));
    let y = |s: i16| ((1.0 - f32::from(s) / scale) * (height - 1) as f32 / 2.0).round() as usize;
    // Aggregate both extrema. Sampling one bucket at a time would miss narrow transients.
    for x in 0..dots {
        let a = x * wave.peaks.len() / dots;
        let b = ((x + 1) * wave.peaks.len() / dots).max(a + 1);
        let (lo, hi) = wave.peaks[a..b]
            .iter()
            .fold((i16::MAX, i16::MIN), |(lo, hi), &(a, b)| {
                (lo.min(a), hi.max(b))
            });
        for row in y(hi)..=y(lo) {
            let color = if level((lo, hi)) <= peak / 100 {
                p.dim
            } else if row.abs_diff(height / 2) < 2 {
                p.accent
            } else {
                tint[x / 2]
            };
            canvas.set(x as isize, row as isize, color);
        }
    }
    canvas.to_lines(p.dim)
}

fn overlay(
    signal: &mut [Line<'static>],
    labels: &[Label],
    centers: &[usize],
    p: Palette,
) -> Line<'static> {
    let mid = &mut signal[signal.len() / 2];
    // The canvas consists entirely of single-cell Braille. Keep its original
    // samples between labels and replace only the center row under each word.
    let mut background = mid.styled_graphemes(Style::default());
    let mut words = Line::default();
    let mut scores = Line::default();
    let mut cursor = 0;
    for (label, &center) in labels.iter().zip(centers) {
        let width = Span::raw(&label.word).width() + 2;
        let start = center - width / 2;
        for dot in background.by_ref().take(start - cursor) {
            words.push_span(Span::styled(dot.symbol.to_owned(), dot.style));
        }
        background.by_ref().take(width).for_each(drop);
        cursor = start + width;
        let style = bold(label.color).bg(p.panel);
        words.push_span(Span::styled(" ", style));
        words.push_span(Span::styled(label.word.clone(), style));
        words.push_span(Span::styled(" ", style));
        let gap = center - Span::raw(&label.score).width() / 2 - scores.width();
        scores.push_span(" ".repeat(gap));
        scores.push_span(Span::styled(label.score.clone(), bold(label.color)));
    }
    for dot in background {
        words.push_span(Span::styled(dot.symbol.to_owned(), dot.style));
    }
    *mid = words;
    scores
}

fn legend(labels: &[Label], cols: usize, p: Palette) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut line = Line::default();
    for label in labels {
        let token = format!("{} {}", label.word, label.score);
        for part in wrap_value(&token, cols) {
            if !line.spans.is_empty() {
                if line.width() + 2 + Span::raw(&part).width() <= cols {
                    line.push_span("  ");
                } else {
                    lines.push(std::mem::take(&mut line));
                }
            }
            let color = if label.score == "—" {
                p.fg
            } else {
                label.color
            };
            line.push_span(Span::styled(part, bold(color)));
        }
    }
    if !line.spans.is_empty() {
        lines.push(line);
    }
    lines
}

fn ruler(ms: u64, cols: usize, p: Palette) -> Line<'static> {
    let steps = if ms < 4 {
        1
    } else if cols >= 62 {
        4
    } else if cols >= 32 {
        2
    } else {
        1
    };
    let mut line = Line::styled("0s", Style::default().fg(p.dim));
    for i in 1..=steps {
        let time = ms as f64 * i as f64 / steps as f64;
        let label = if ms < 100 {
            format!("{time:.0}ms")
        } else {
            format!("{:.2}s", time / 1000.0)
        };
        let stop = if i == steps {
            cols.saturating_sub(label.len())
        } else {
            (i * cols / steps).saturating_sub(label.len() / 2)
        };
        let gap = stop.saturating_sub(line.width());
        if gap >= 5 {
            line.push_span(Span::styled(
                format!(" ├{}┤ ", "─".repeat(gap - 4)),
                Style::default().fg(p.border),
            ));
        } else {
            line.push_span(" ".repeat(gap));
        }
        line.push_span(label);
    }
    line
}

pub(super) fn render(wave: &Waveform, width: usize, p: Palette) -> Vec<Line<'static>> {
    if width < 20 || wave.duration_ms == 0 || wave.peaks.is_empty() {
        return Vec::new();
    }
    let cols = width - 2;
    let peak = wave
        .peaks
        .iter()
        .copied()
        .map(level)
        .max()
        .unwrap_or_default();
    let labels = annotations(wave, cols, peak, p);
    let has_scores = labels.iter().any(|l| l.score != "—");
    let note = if has_scores {
        "Approx. timing & confidence"
    } else if labels.is_empty() {
        "No confidence scores"
    } else {
        "Approx. timing · No confidence scores"
    };
    let source = clean(&wave.source);
    let heading = if source.trim().is_empty() {
        "Waveform".to_owned()
    } else {
        format!("Waveform  ·  {source}")
    };
    let heading = if Span::raw(&heading).width() + Span::raw(note).width() + 5 <= cols {
        format!("{heading}  ·  {note}")
    } else {
        format!("{heading}\n{note}")
    };
    let mut lines: Vec<_> = wrap_value(&heading, cols)
        .into_iter()
        .map(|s| Line::styled(s, bold(p.accent)))
        .collect();
    let level = if peak == 0 {
        "Silence".to_owned()
    } else {
        format!(
            "Peak {:.1} dBFS",
            20.0 * (f32::from(peak) / 32768.0).log10()
        )
    };
    if let Some(last) = lines.last_mut() {
        if last.width() + level.len() + 2 <= cols {
            last.push_span(" ".repeat(cols - last.width() - level.len()));
            last.push_span(Span::styled(level, Style::default().fg(p.dim)));
        }
    }
    let mut signal = trace(wave, &labels, peak, cols, p);
    let timeline = if labels.is_empty() {
        vec![]
    } else if let Some(x) = centers(&labels, cols) {
        let row = overlay(&mut signal, &labels, &x, p);
        if has_scores {
            vec![row]
        } else {
            vec![]
        }
    } else {
        legend(&labels, cols, p)
    };
    lines.extend(signal);
    lines.extend(timeline);
    lines.push(ruler(wave.duration_ms, cols, p));
    for line in &mut lines {
        line.spans.insert(0, Span::raw(" "));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::{TrainingRow, WaveWord};
    use crate::tui::theme::ThemeKind;

    fn fixture() -> Waveform {
        Waveform {
            peaks: vec![(i16::MIN, i16::MAX); 2048],
            duration_ms: 2_000,
            source: "Whisper large-v3".into(),
            words: [
                ("First", Some(0.94), 100, 300),
                ("次", Some(0.71), 800, 1_200),
                ("last", Some(0.46), 1_700, 1_900),
            ]
            .into_iter()
            .map(|(word, confidence, start, end)| WaveWord {
                text: word.into(),
                confidence,
                start_ms: Some(start),
                end_ms: Some(end),
            })
            .collect(),
        }
    }

    #[test]
    fn timestamped_labels_and_scores_share_their_time_columns() {
        let p = Palette {
            ok: Color::Green,
            warn: Color::Yellow,
            danger: Color::Red,
            ..ThemeKind::Obsidian.palette()
        };
        let lines = render(&fixture(), 102, p);
        for (word, score, center, color) in [
            ("First", "94%", 11, p.ok),
            ("次", "71%", 51, p.warn),
            ("last", "46%", 91, p.danger),
        ] {
            for value in [word, score] {
                let (line, index) = lines
                    .iter()
                    .find_map(|line| {
                        line.spans
                            .iter()
                            .position(|s| s.content == value)
                            .map(|i| (line, i))
                    })
                    .unwrap();
                let before: usize = line.spans[..index].iter().map(Span::width).sum();
                assert_eq!(before + line.spans[index].width() / 2, center);
                assert_eq!(line.spans[index].style.fg, Some(color));
            }
        }
        let text = lines
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("2.00s") && text.contains("Approx."));
    }

    #[test]
    fn dense_and_untimed_words_survive_small_widths_and_unknown_scores() {
        let p = ThemeKind::Paper.palette();
        let mut wave = fixture();
        wave.source = "JSR commit".into();
        wave.words = (0..18)
            .map(|i| WaveWord {
                text: format!("語{i:02}"),
                confidence: Some(0.92),
                ..Default::default()
            })
            .collect();
        wave.words.push(WaveWord {
            text: "音".repeat(25),
            confidence: Some(f32::NAN),
            ..Default::default()
        });
        for width in [20, 34, 48, 72, 86, 110, 200] {
            let lines = render(&wave, width, p);
            assert!(lines.iter().all(|l| l.width() <= width));
            let text = lines
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("\n");
            assert_eq!(text.matches("92%").count(), 18);
            assert!(!text.contains("92%92%"));
            assert_eq!(text.matches('音').count(), 25);
            assert!(text.contains('—'));
            for i in 0..18 {
                assert!(text.contains(&format!("語{i:02}")));
            }
        }
    }

    #[test]
    fn signed_extrema_survive_resampling_and_missing_audio_has_no_graph() {
        let p = ThemeKind::Nord.palette();
        let mut wave = fixture();
        wave.words.clear();
        wave.peaks.fill((0, 0));
        wave.peaks[73] = (0, i16::MAX);
        wave.peaks[2047] = (i16::MIN, 0);
        let rows = trace(&wave, &[], 32_768, 80, p);
        let raised = |row: usize| {
            rows[row]
                .to_string()
                .chars()
                .position(|c| c != '\u{2800}')
                .unwrap()
        };
        assert_eq!(raised(0), 2);
        assert_eq!(raised(4), 79);
        let mut row = TrainingRow::default();
        let detail = |r: &TrainingRow| {
            super::super::detail_lines(r, 86, p, &Default::default())
                .into_iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert!(!detail(&row).contains("Waveform"));
        row.waveform = Some(wave);
        let text = detail(&row);
        assert!(text.find("Offline ASR").unwrap() < text.find("Waveform").unwrap());
        assert!(text.find("Waveform").unwrap() < text.find("Response").unwrap());
        assert!(text.contains("No confidence scores") && !text.contains('%'));
        assert!(render(&Waveform::default(), 86, p).is_empty());
    }
}
