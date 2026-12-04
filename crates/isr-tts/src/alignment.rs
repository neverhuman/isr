//! Tracks cumulative pushed text characters vs synthesized 16 kHz audio samples so when a user
//! interrupts mid-utterance at `played_samples`, we know which words they actually heard.

#[derive(Debug, Clone, Default)]
pub struct AlignmentTracker {
    /// `(char_byte_len, cumulative_samples_16k)` checkpoints emitted per chunk.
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
