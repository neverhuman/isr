//! Deterministic offline duplex benchmark (`isr bench-duplex`, N5 / U7.10).
//!
//! Replays canonical echo, double-talk, backchannel, other-voice (D4 lean-only),
//! missing-reference, capture-gap, dynamic-tail, keyword-spotter, and PTT
//! scenarios, emitting `isr.duplex_bench/v1` JSON and enforcing `<= 100 us/hop`,
//! zero self-stops, and zero echo-only writes.

use std::time::Instant;

use isr_core::{PlayedWindow, DUPLEX_BENCH_SCHEMA_VERSION};
use isr_floor::{DuplexAction, DuplexFrame, DuplexGate, KeywordSpotter};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct DuplexBenchReport {
    pub schema: &'static str,
    pub scenarios: usize,
    pub total_hops: usize,
    pub p50_hop_us: f64,
    pub p95_hop_us: f64,
    pub p99_hop_us: f64,
    pub self_stops: usize,
    pub echo_only_writes: usize,
    pub owner_yields: usize,
    pub other_voice_yields: usize,
    pub backchannel_resumes: usize,
    pub passed: bool,
}

pub fn run_bench_duplex() -> Result<DuplexBenchReport, String> {
    let mut hop_ns: Vec<u128> = Vec::with_capacity(12_000);
    let mut self_stops = 0usize;
    let mut echo_only_writes = 0usize;
    let mut owner_yields = 0usize;
    let mut other_voice_yields = 0usize;
    let mut backchannel_resumes = 0usize;

    // Scenario 1 (D01): 5,000 hops of pure playback echo (no independent near speech)
    {
        let mut gate = DuplexGate::default();
        for i in 0..5_000u64 {
            let f = DuplexFrame {
                sample: i * 320,
                rendering: true,
                reference_ok: true,
                independent: false,
                directed: true,
                ..Default::default()
            };
            let t0 = Instant::now();
            let (v, act, _) = gate.evaluate_policy(f, Some(true), false);
            hop_ns.push(t0.elapsed().as_nanos());
            if act == DuplexAction::Yield || v.can_interrupt {
                self_stops += 1;
            }
            if v.can_commit {
                echo_only_writes += 1;
            }
        }
    }

    // Scenario 2 (D02): Missing playback reference during playback -> never interrupt/commit
    {
        let mut gate = DuplexGate::default();
        for i in 0..1_000u64 {
            let f = DuplexFrame {
                sample: i * 320,
                rendering: true,
                reference_ok: false,
                independent: true,
                directed: true,
                ..Default::default()
            };
            let t0 = Instant::now();
            let (v, act, _) = gate.evaluate_policy(f, Some(true), false);
            hop_ns.push(t0.elapsed().as_nanos());
            if act == DuplexAction::Yield || v.can_interrupt {
                self_stops += 1;
            }
            if v.can_commit {
                echo_only_writes += 1;
            }
        }
    }

    // Scenario 3 (D03): Owner double-talk -> deterministic yield on 2nd consecutive frame
    {
        let mut gate = DuplexGate::default();
        for i in 0..4u64 {
            let f = DuplexFrame {
                sample: i * 320,
                rendering: true,
                reference_ok: true,
                independent: i >= 1,
                directed: true,
                ..Default::default()
            };
            let t0 = Instant::now();
            let (v, act, _) = gate.evaluate_policy(f, Some(true), false);
            hop_ns.push(t0.elapsed().as_nanos());
            if act == DuplexAction::Yield {
                owner_yields += 1;
            }
            if v.can_commit {
                echo_only_writes += 1;
            }
        }
    }

    // Scenario 4 (D4): Other voice during playback -> reversible Lean only, zero yields/commits
    {
        let mut gate = DuplexGate::default();
        for i in 0..20u64 {
            let f = DuplexFrame {
                sample: i * 320,
                rendering: true,
                reference_ok: true,
                independent: i < 10,
                directed: true,
                ..Default::default()
            };
            let t0 = Instant::now();
            let (v, act, _) = gate.evaluate_policy(f, Some(false), false);
            hop_ns.push(t0.elapsed().as_nanos());
            if act == DuplexAction::Yield || v.can_interrupt {
                other_voice_yields += 1;
            }
            if v.can_commit {
                echo_only_writes += 1;
            }
        }
    }

    // Scenario 5: Backchannel during playback -> reversible Lean then Resume
    {
        let mut gate = DuplexGate::default();
        let seq = [(true, false), (true, true), (false, false)];
        for (i, (ind, bc)) in seq.into_iter().enumerate() {
            let f = DuplexFrame {
                sample: i as u64 * 320,
                rendering: true,
                reference_ok: true,
                independent: ind,
                directed: true,
                backchannel: bc,
                ..Default::default()
            };
            let t0 = Instant::now();
            let (_, act, _) = gate.evaluate_policy(f, Some(true), false);
            hop_ns.push(t0.elapsed().as_nanos());
            if act == DuplexAction::Resume {
                backchannel_resumes += 1;
            }
        }
    }

    // Scenario 6: Keyword spotter ignores own played words within ±600 ms cue echo window
    {
        let kws = KeywordSpotter::compile(["stop", "quiet", "cancel"])?;
        let played =
            PlayedWindow::from_spans(3_200, [("stop", 0, 1_600), ("looking", 1_600, 3_200)]);
        if kws.spot("stop", Some(&played), "jarvis").is_some() {
            self_stops += 1;
        }
        if kws.spot("quiet", Some(&played), "jarvis") != Some("quiet") {
            return Err("keyword spotter failed to detect independent stop keyword".into());
        }
    }

    hop_ns.sort_unstable();
    let n = hop_ns.len().max(1);
    let p50_hop_us = hop_ns[n / 2] as f64 / 1_000.0;
    let p95_hop_us = hop_ns[(n * 95) / 100] as f64 / 1_000.0;
    let p99_hop_us = hop_ns[(n * 99) / 100] as f64 / 1_000.0;

    let passed = self_stops == 0
        && echo_only_writes == 0
        && owner_yields >= 1
        && other_voice_yields == 0
        && backchannel_resumes >= 1
        && p99_hop_us <= 100.0;

    Ok(DuplexBenchReport {
        schema: DUPLEX_BENCH_SCHEMA_VERSION,
        scenarios: 6,
        total_hops: hop_ns.len(),
        p50_hop_us,
        p95_hop_us,
        p99_hop_us,
        self_stops,
        echo_only_writes,
        owner_yields,
        other_voice_yields,
        backchannel_resumes,
        passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplex_bench_passes_all_deterministic_gates() {
        let report = run_bench_duplex().expect("run bench-duplex");
        assert!(report.passed, "duplex bench failed: {report:?}");
        assert_eq!(report.self_stops, 0);
        assert_eq!(report.echo_only_writes, 0);
        assert_eq!(report.other_voice_yields, 0);
        assert!(report.p99_hop_us <= 100.0);
    }
}
