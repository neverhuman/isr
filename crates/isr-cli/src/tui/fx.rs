//! Critically-damped Cinema `Spring` physics, phosphor `WaveTrail`, and power-aware
//! `AdaptiveCadence` (4 Hz in `Dormant` sleep vs ~35 Hz during active speech).

use std::collections::VecDeque;
use std::time::Duration;

use isr_core::TurnState;

const MAX_DT_S: f32 = 0.1;
const WAVE_TRAIL_FRAMES: usize = 4;

/// Critically-damped harmonic spring (`ω = 14 rad/s`) for silky meters & orb breathing without overshoot.
#[derive(Debug, Default, Clone, Copy)]
pub struct Spring {
    pub value: f32,
    velocity: f32,
}

impl Spring {
    pub fn step(&mut self, target: f32, dt_s: f32) -> f32 {
        let target = if target.is_finite() { target } else { 0.0 };
        let dt = dt_s.clamp(0.0, MAX_DT_S);
        let omega = 14.0_f32;
        let x = self.value - target;
        let exp = (-omega * dt).exp();
        let next_x = (x + (self.velocity + omega * x) * dt) * exp;
        let next_v = (self.velocity - (self.velocity + omega * x) * omega * dt) * exp;
        self.value = target + next_x;
        self.velocity = next_v;
        self.value
    }
}

/// 4-frame stepped phosphor persistence trail for Braille oscilloscopes.
#[derive(Debug, Default, Clone)]
pub struct WaveTrail {
    frames: VecDeque<Vec<f32>>,
}

impl WaveTrail {
    pub fn push(&mut self, waveform: &[f32]) {
        if self.frames.len() >= WAVE_TRAIL_FRAMES {
            self.frames.pop_front();
        }
        self.frames.push_back(waveform.to_vec());
    }

    pub fn blended_peak(&self, index: usize, total: usize, current: f32) -> f32 {
        const WEIGHTS: [f32; 4] = [0.22, 0.38, 0.58, 0.78];
        let mut best = current;
        let offset = WAVE_TRAIL_FRAMES.saturating_sub(self.frames.len());
        for (i, frame) in self.frames.iter().enumerate() {
            if frame.is_empty() || total == 0 {
                continue;
            }
            let pos = (index * frame.len()) / total;
            let v = frame[pos.min(frame.len() - 1)] * WEIGHTS[(i + offset).min(3)];
            if v.abs() > best.abs() {
                best = v;
            }
        }
        best
    }
}

/// Power-aware TUI frame cadence: drops to 4 Hz when Dormant/Muted (9× fewer redraws!).
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveCadence;

impl AdaptiveCadence {
    pub fn poll_interval(state: TurnState, input_mode: bool) -> (Duration, u32) {
        if input_mode {
            return (Duration::from_millis(28), 35);
        }
        match state {
            TurnState::Dormant | TurnState::Muted | TurnState::Idle => {
                (Duration::from_millis(250), 4)
            }
            TurnState::Listening
            | TurnState::Thinking
            | TurnState::Speaking
            | TurnState::SoftDucking
            | TurnState::Interrupted => (Duration::from_millis(28), 35),
        }
    }
}

/// Gentle 0.22 Hz breathing curve `[0.0, 1.0]` for Dormant ambient presence.
pub fn dormant_breath(phase_s: f32) -> f32 {
    0.5 + 0.5 * (phase_s * std::f32::consts::TAU * 0.22).sin()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_converges_without_overshoot() {
        let mut s = Spring::default();
        for _ in 0..45 {
            let v = s.step(1.0, 0.016);
            assert!((0.0..=1.01).contains(&v), "overshoot {v}");
        }
        assert!((s.value - 1.0).abs() < 0.02);
    }

    #[test]
    fn adaptive_cadence_throttles_in_dormant_and_boosts_when_active() {
        let (d_dur, d_fps) = AdaptiveCadence::poll_interval(TurnState::Dormant, false);
        assert_eq!(d_fps, 4);
        assert_eq!(d_dur, Duration::from_millis(250));

        let (a_dur, a_fps) = AdaptiveCadence::poll_interval(TurnState::Speaking, false);
        assert_eq!(a_fps, 35);
        assert!(a_dur <= Duration::from_millis(30));
    }
}
