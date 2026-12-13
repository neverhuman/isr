//! Deterministic eligibility fence for capture packets. The VAD and echo
//! canceller supply independent speech evidence. Text alone grants no rights.

/// Input clock is 16 kHz. Use one observation per 20 ms capture packet.
#[derive(Clone, Copy, Debug, Default)]
pub struct DuplexFrame {
    pub sample: u64,
    pub rendering: bool,
    pub tail: bool,
    pub reference_ok: bool,
    /// Near speech supported independently of the playback reference.
    pub independent: bool,
    pub directed: bool,
    pub backchannel: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DuplexVerdict {
    pub duck: bool,
    pub can_interrupt: bool,
    pub can_recognize: bool,
    /// Necessary acoustic condition only. Finality, session identity,
    /// operation grants and current preview checks remain separate.
    pub can_commit: bool,
}

#[derive(Default)]
pub struct DuplexGate {
    latest: Option<u64>,
    recent: u8,
    last: DuplexVerdict,
}

impl DuplexGate {
    pub fn last(&self) -> DuplexVerdict {
        self.last
    }

    pub fn observe(&mut self, f: DuplexFrame) -> DuplexVerdict {
        let mut gap = false;
        if let Some(previous) = self.latest {
            if f.sample <= previous {
                self.recent = 0;
                self.last = DuplexVerdict::default();
                return self.last;
            }
            gap = f.sample - previous != 320;
        }
        self.latest = Some(f.sample);
        let playback = f.rendering || f.tail;
        let uncertain = gap || (playback && !f.reference_ok);
        let near = f.independent && !f.backchannel;
        self.recent = if uncertain || f.backchannel {
            0
        } else {
            ((self.recent << 1) | u8::from(near)) & 7
        };
        let take = !uncertain && near && f.directed && self.recent.count_ones() >= 2;
        self.last = DuplexVerdict {
            duck: f.rendering && near && (uncertain || self.recent.count_ones() >= 2),
            can_interrupt: playback && take,
            can_recognize: !uncertain && (!playback || take),
            // Never let a short playback overlap grant an edit or command.
            can_commit: !playback && take,
        };
        self.last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_words_are_never_commands_even_with_a_lost_reference() {
        let mut gate = DuplexGate::default();
        for (i, _) in ["save", "stop", "edit mission", "next"].iter().enumerate() {
            let f = DuplexFrame {
                sample: i as u64 * 320,
                rendering: true,
                directed: true,
                reference_ok: i < 2,
                independent: i >= 2,
                ..Default::default()
            };
            let decision = gate.observe(f);
            assert!(!decision.can_commit && !decision.can_recognize && !decision.can_interrupt);
            assert_eq!(decision.duck, i >= 2);
        }
    }

    #[test]
    fn repeated_word_requires_independent_evidence_and_never_grants_an_edit() {
        let mut gate = DuplexGate::default();
        let mut f = DuplexFrame {
            rendering: true,
            reference_ok: true,
            independent: true,
            directed: true,
            ..Default::default()
        };
        assert!(!gate.observe(f).can_interrupt);
        f.sample += 320;
        let second = gate.observe(f);
        assert!(second.can_interrupt && second.can_recognize);
        assert!(!second.can_commit);
        f.sample += 320;
        f.backchannel = true;
        assert_eq!(gate.observe(f), DuplexVerdict::default());
        f.sample += 320;
        f.backchannel = false;
        f.rendering = false;
        f.tail = true;
        assert!(!gate.observe(f).can_commit);
    }

    #[test]
    fn reordered_packets_and_capture_gaps_invalidate_eligibility() {
        let mut gate = DuplexGate::default();
        let mut f = DuplexFrame {
            independent: true,
            directed: true,
            ..Default::default()
        };
        assert!(!gate.observe(f).can_commit);
        f.sample = 320;
        assert!(gate.observe(f).can_commit);
        assert_eq!(gate.observe(f), DuplexVerdict::default());
        f.sample = 3200;
        assert_eq!(gate.observe(f), DuplexVerdict::default());
        f.sample = 3520;
        assert!(!gate.observe(f).can_commit);
    }
}
