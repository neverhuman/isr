//! Text echo evidence is tied to the turn's 16 kHz output clock. A later
//! candidate may consult rendered words, never queued or unsynthesized text.
use std::sync::Arc;

const PAST: u64 = 40_000; // 2.5 s
const AHEAD: u64 = 4_800; // 300 ms for delayed ASR results
const CUE: u64 = 9_600; // 600 ms
const MAX_WORDS: usize = 128;

#[derive(Debug, Clone)]
struct Span {
    word: String,
    start: u64,
    end: u64,
}

/// A short, immutable history of completed output words. Clones share text.
#[derive(Debug, Clone, Default)]
pub struct PlayedWindow {
    spans: Arc<[Span]>,
    cursor: u64,
}

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|w| w.trim_matches('\'').to_lowercase())
        .filter(|w| !w.is_empty())
}

fn cue(word: &str, persona: &str) -> bool {
    matches!(
        word,
        "wait" | "stop" | "no" | "actually" | "hold" | "cancel" | "quiet"
    ) || word.eq_ignore_ascii_case(persona.trim())
}

pub fn has_floor_take_cue(candidate: &str, persona: &str) -> bool {
    words(candidate).any(|w| cue(&w, persona))
}

/// Match exact normalized words in order. Repeated tokens consume separate
/// reference words. Bound the work done on external transcripts.
fn ordered_echo(
    candidate: &[String],
    reference: impl IntoIterator<Item = impl AsRef<str>>,
) -> bool {
    if candidate.is_empty() {
        return true;
    }
    if candidate.len() > MAX_WORDS {
        return false;
    }
    let mut row = [0usize; MAX_WORDS + 1];
    for word in reference.into_iter().take(MAX_WORDS) {
        let mut diagonal = 0;
        for (index, token) in candidate.iter().enumerate() {
            let above = row[index + 1];
            row[index + 1] = if token == word.as_ref() {
                diagonal + 1
            } else {
                row[index].max(above)
            };
            diagonal = above;
        }
    }
    row[candidate.len()] * 5 >= candidate.len() * 4
}

/// Without sample alignment, text alone cannot veto a floor-take cue.
pub fn is_echo_overlap(candidate: &str, spoken_window: &str) -> bool {
    let candidate: Vec<_> = words(candidate).take(MAX_WORDS + 1).collect();
    !candidate.iter().any(|word| cue(word, "")) && ordered_echo(&candidate, words(spoken_window))
}

impl PlayedWindow {
    /// Input spans in playback order, with exclusive end offsets. Discard
    /// incomplete words, and reject out-of-order timing rather than guessing.
    pub fn from_spans<'a>(
        played: u64,
        spans: impl IntoIterator<Item = (&'a str, u64, u64)>,
    ) -> Self {
        let mut rendered = Vec::new();
        let mut last = 0;
        for (text, start, end) in spans {
            if start < last || end <= start {
                return Self::default();
            }
            if end > played {
                break;
            }
            last = end;
            if end < played.saturating_sub(PAST + AHEAD) {
                continue;
            }
            for word in words(text) {
                if rendered.len() >= MAX_WORDS {
                    return Self::default();
                }
                rendered.push(Span { word, start, end });
            }
        }
        Self {
            spans: rendered.into(),
            cursor: played,
        }
    }

    /// Advance a captured playback tail without inventing more spoken words.
    pub fn advanced(&self, elapsed_samples_16k: u64) -> Self {
        Self {
            cursor: self.cursor.saturating_add(elapsed_samples_16k),
            spans: self.spans.clone(),
        }
    }

    /// Set the query to a mic sample on this same clock, e.g. an ASR result
    /// that arrived shortly after the captured interruption.
    pub fn at_sample(&self, sample: u64) -> Self {
        Self {
            cursor: sample,
            spans: self.spans.clone(),
        }
    }

    pub fn is_echo(&self, candidate: &str, persona: &str) -> bool {
        let heard: Vec<_> = words(candidate).take(MAX_WORDS + 1).collect();
        let near = |span: &&Span| {
            span.end >= self.cursor.saturating_sub(PAST)
                && span.start <= self.cursor.saturating_add(AHEAD)
        };
        let mut aligned = self.spans.iter().filter(near);
        for token in heard.iter().filter(|w| cue(w, persona)) {
            if !aligned.any(|span| {
                span.word == *token
                    && span.end >= self.cursor.saturating_sub(CUE)
                    && span.start <= self.cursor.saturating_add(CUE)
            }) {
                return false;
            }
        }
        ordered_echo(&heard, self.spans.iter().filter(near).map(|s| &s.word))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_repetition_and_complete_words_matter() {
        assert!(is_echo_overlap(
            "one two three four five",
            "ONE TWO four five"
        ));
        assert!(!is_echo_overlap("one two three four", "one two three"));
        assert!(!is_echo_overlap("one two three", "three two one"));
        assert!(!is_echo_overlap("red red", "red"));
        assert!(!is_echo_overlap("deploy", "deployment"));
        assert!(!is_echo_overlap("stop", "stop"));
        let repeated =
            PlayedWindow::from_spans(20_000, [("stop", 0, 4000), ("stop", 18000, 20000)]);
        assert!(!repeated.is_echo("stop stop", ""));
    }

    #[test]
    fn window_excludes_future_words_and_expires_cues_before_ordinary_text() {
        let w = PlayedWindow::from_spans(
            40_000,
            [
                ("stop", 0, 4_000),
                ("the", 4_000, 20_000),
                ("deploy", 20_000, 40_000),
                ("cancel", 40_000, 49_000),
            ],
        );
        assert!(!w.is_echo("stop the deploy", ""));
        assert!(w.is_echo("the deploy", ""));
        assert!(!w.is_echo("cancel", ""));
        assert!(w.at_sample(4_000).is_echo("stop", ""));
        assert!(!w.at_sample(4_000).is_echo("deploy", ""));
        assert!(w.advanced(PAST).is_echo("deploy", ""));
        assert!(!w.advanced(PAST + 1).is_echo("deploy", ""));
        assert!(w.advanced(CUE).is_echo("deploy", "deploy"));
        assert!(!w.advanced(CUE + 1).is_echo("deploy", "deploy"));
    }
}
