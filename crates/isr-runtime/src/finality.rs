//! One pending candidate per device. A new input or view change invalidates the previous one.
#[derive(Default)]
pub struct Finality {
    pending: Option<(String, String, u64, String, std::time::Instant)>,
}
impl Finality {
    pub fn stage(&mut self, session: &str, turn: &str, generation: u64, text: &str) {
        self.pending = Some((
            session.into(),
            turn.into(),
            generation,
            text.trim().into(),
            std::time::Instant::now(),
        ))
    }
    pub fn clear(&mut self) {
        self.pending = None
    }
    pub fn expired(&mut self) -> bool {
        if self
            .pending
            .as_ref()
            .is_some_and(|(_, _, _, _, t)| t.elapsed().as_millis() >= 700)
        {
            self.clear();
            true
        } else {
            false
        }
    }
    pub fn resolve(
        &mut self,
        session: &str,
        turn: &str,
        generation: u64,
        text: &str,
    ) -> Option<bool> {
        if self.pending.as_ref()?.1 != turn {
            return None;
        }
        let (s, _, g, candidate, t) = self.pending.take()?;
        Some(
            s == session
                && g == generation
                && t.elapsed().as_millis() < 700
                && candidate.eq_ignore_ascii_case(text.trim()),
        )
    }
}
