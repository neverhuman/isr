//! Tracks cumulative pushed text bytes vs native synthesized samples so when a user
//! interrupts mid-utterance at `played_samples`, we know which words they actually heard.

#[derive(Debug, Clone, Default)]
pub struct AlignmentTracker {
    /// `(char_byte_len, cumulative_native_samples)` checkpoints emitted per chunk.
    points: Vec<(usize, u64)>,
    total_chars: usize,
    total_samples: u64,
}

impl AlignmentTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_text_push(&mut self, added_bytes: usize) {
        self.total_chars += added_bytes;
    }

    pub fn record_audio_chunk(&mut self, chunk_samples: u64) {
        self.total_samples += chunk_samples;
        self.points.push((self.total_chars, self.total_samples));
    }

    pub fn total_samples(&self) -> u64 {
        self.total_samples
    }

    /// Estimate complete word intervals from the audio checkpoints. Text
    /// pushed after the final checkpoint has no audio evidence. Multiple
    /// consecutive chunks for one text push share its entire sample span.
    pub fn played_window(&self, full_text: &str, played_samples: u64) -> isr_core::PlayedWindow {
        self.played_window_at_rate(full_text, played_samples, 16_000)
    }

    /// The sink counts native TTS input samples. Check completion in that
    /// domain before rescaling to the 16 kHz echo clock so rounding cannot
    /// introduce a word that still has a sample in the output queue.
    pub fn played_window_at_rate(
        &self,
        full_text: &str,
        played_samples: u64,
        sample_rate: u32,
    ) -> isr_core::PlayedWindow {
        if sample_rate == 0 {
            return isr_core::PlayedWindow::default();
        }
        let clock = |native: u64| {
            (u128::from(native) * 16_000 / u128::from(sample_rate)).min(u128::from(u64::MAX)) as u64
        };
        let Some(&(last_bytes, _)) = self.points.last() else {
            return isr_core::PlayedWindow::default();
        };
        let mut offset = 0;
        let spans = full_text.split_whitespace().map_while(|word| {
            let start = offset + full_text[offset..].find(word)?;
            let end = start + word.len();
            offset = end;
            if end > last_bytes {
                return None;
            }
            let completed = self.sample_at_offset(end);
            if completed > played_samples {
                return None;
            }
            Some((word, clock(self.sample_at_offset(start)), clock(completed)))
        });
        isr_core::PlayedWindow::from_spans(clock(played_samples), spans)
    }

    fn sample_at_offset(&self, offset: usize) -> u64 {
        if offset == 0 {
            return 0;
        }
        let index = self.points.partition_point(|&(bytes, _)| bytes < offset);
        let (bytes, _) = self.points[index];
        let last = self.points.partition_point(|&(n, _)| n <= bytes) - 1;
        let (left, begin) = index.checked_sub(1).map_or((0, 0), |i| self.points[i]);
        let count = self.points[last].1 - begin;
        let position = (offset - left) as u128 * u128::from(count);
        begin + position.div_ceil((bytes - left) as u128) as u64
    }

    /// Estimate the prefix of `full_text` that was actually heard by the user up to `played_samples`,
    /// snapped cleanly to a UTF-8 word boundary.
    pub fn spoken_prefix(&self, full_text: &str, played_samples: u64) -> String {
        let trimmed = full_text.trim();
        if trimmed.is_empty() || played_samples == 0 {
            return String::new();
        }
        if self.total_samples == 0 || played_samples >= self.total_samples {
            return trimmed.to_owned();
        }

        // Interpolate character position using recorded chunk checkpoints.
        let mut prev_chars = 0usize;
        let mut prev_samp = 0u64;
        let mut est_bytes = trimmed.len();
        for &(c_len, s_cum) in &self.points {
            if played_samples <= s_cum {
                let ds = s_cum.saturating_sub(prev_samp).max(1);
                let frac = (played_samples.saturating_sub(prev_samp)) as f64 / ds as f64;
                let dc = c_len.saturating_sub(prev_chars) as f64;
                est_bytes = (prev_chars + (dc * frac).round() as usize).min(trimmed.len());
                break;
            }
            prev_chars = c_len;
            prev_samp = s_cum;
        }

        // Clamp to valid UTF-8 char boundary.
        while est_bytes > 0 && !trimmed.is_char_boundary(est_bytes) {
            est_bytes -= 1;
        }
        if est_bytes >= trimmed.len() {
            return trimmed.to_owned();
        }
        // Snap forward to end of the partially spoken word (or back if right after space).
        let prefix = &trimmed[..est_bytes];
        if let Some(last_ws) = prefix.rfind(char::is_whitespace) {
            if est_bytes - last_ws <= 2 {
                return prefix[..last_ws].trim_end().to_owned();
            }
        }
        prefix.trim_end().to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_is_invariant_across_tts_rates() {
        for rate in [16_000_u32, 24_000, 44_100, 48_000] {
            let mut tracker = AlignmentTracker::new();
            let count = u64::from(rate) + 1;
            tracker.record_text_push(4);
            tracker.record_audio_chunk(count);
            let played = |rate, n| tracker.played_window_at_rate("stop", n, rate);
            assert!(!played(0, count).is_echo("stop", ""));
            assert!(!played(rate, count - 1).is_echo("stop", ""));
            assert!(played(rate, count).is_echo("stop", ""));
            assert!(played(rate, count + u64::from(rate) * 3 / 5).is_echo("stop", ""));
            assert!(!played(rate, count + u64::from(rate) * 61 / 100).is_echo("stop", ""));
        }
    }

    #[test]
    fn evidence_excludes_queued_and_partial_words_and_tracks_chunk_batches() {
        let mut tr = AlignmentTracker::new();
        let text = "café press stop";
        tr.record_text_push("café press".len());
        assert!(!tr.played_window(text, 16000).is_echo("café", ""));
        tr.record_audio_chunk(8000);
        tr.record_audio_chunk(8000);
        tr.record_text_push(" stop".len());
        assert!(tr.played_window(text, 8000).is_echo("café", ""));
        assert!(!tr.played_window(text, 8000).is_echo("press", ""));
        assert!(tr.played_window(text, 16000).is_echo("press", ""));
        assert!(!tr.played_window(text, 16000).is_echo("stop", ""));
        tr.record_audio_chunk(6400);
        assert!(!tr.played_window(text, 22399).is_echo("stop", ""));
        assert!(tr.played_window(text, 22400).is_echo("stop", ""));
    }

    #[test]
    fn spoken_prefix_tracks_mid_sentence_interruption() {
        let text = "Hello there, I can definitely help you plan your trip to Tokyo next spring.";
        let mut tr = AlignmentTracker::new();
        tr.record_text_push(36);
        tr.record_audio_chunk(16_000); // 1.0 s -> ~first half
        tr.record_text_push(text.len() - 36);
        tr.record_audio_chunk(16_000); // 2.0 s -> full text

        let half = tr.spoken_prefix(text, 16_000);
        assert!(half.starts_with("Hello there, I can"));
        assert!(half.len() < text.len());

        let full = tr.spoken_prefix(text, 32_000);
        assert_eq!(full, text);

        assert_eq!(tr.spoken_prefix(text, 0), "");
    }
}
