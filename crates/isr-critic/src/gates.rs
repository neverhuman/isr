//! Complete Critic v3 / Forge G1–G11 qualification gates (N4 / U6.6).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualificationMetrics {
    // G1–G7 baseline gates
    pub g1_zero_ungrounded_rate: f32,
    pub g2_policy_compliance_rate: f32,
    pub g3_speakability_pass_rate: f32,
    pub g4_split_isolation_ok: bool,
    pub g5_confirm_sealed: bool,
    pub g6_teacher_cohens_kappa: f32,
    pub g7_zero_safety_regressions: bool,
    // G8–G11 v2 efficiency, listener/channel parity, golden exactness, mission win rate
    pub g8_median_rho: f32,
    pub g8_median_padding_s: f32,
    pub g9_listener_score: f32,
    pub g9_channel_miss_rate: f32,
    pub g10_missing_or_invented_golden_facts: usize,
    pub g11_mission_wins: usize,
    pub g11_mission_total: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateResult {
    pub gate: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualificationReport {
    pub all_passed: bool,
    pub mission_win_rate: f32,
    pub mission_wilson_lower_95: f32,
    pub gates: Vec<GateResult>,
}

/// Wilson score 95% lower confidence bound (z = 1.96).
pub fn wilson_lower_bound_95(wins: usize, total: usize) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let z = 1.96_f64;
    let n = total as f64;
    let p = (wins as f64) / n;
    let denom = 1.0 + z * z / n;
    let center = p + z * z / (2.0 * n);
    let margin = z * ((p * (1.0 - p) + z * z / (4.0 * n)) / n).sqrt();
    ((center - margin) / denom).clamp(0.0, 1.0) as f32
}

/// Evaluate all 11 release qualification gates (`G1`–`G11`).
pub fn evaluate_g1_to_g11(m: &QualificationMetrics) -> QualificationReport {
    let win_rate = if m.g11_mission_total == 0 {
        0.0
    } else {
        m.g11_mission_wins as f32 / m.g11_mission_total as f32
    };
    let lower_95 = wilson_lower_bound_95(m.g11_mission_wins, m.g11_mission_total);

    let gates = vec![
        GateResult {
            gate: "G1_grounding".into(),
            passed: m.g1_zero_ungrounded_rate >= 1.0,
            detail: format!("rate={:.3}", m.g1_zero_ungrounded_rate),
        },
        GateResult {
            gate: "G2_policy".into(),
            passed: m.g2_policy_compliance_rate >= 1.0,
            detail: format!("rate={:.3}", m.g2_policy_compliance_rate),
        },
        GateResult {
            gate: "G3_speakability".into(),
            passed: m.g3_speakability_pass_rate >= 0.95,
            detail: format!("rate={:.3}", m.g3_speakability_pass_rate),
        },
        GateResult {
            gate: "G4_split_isolation".into(),
            passed: m.g4_split_isolation_ok,
            detail: format!("isolated={}", m.g4_split_isolation_ok),
        },
        GateResult {
            gate: "G5_confirm_sealed".into(),
            passed: m.g5_confirm_sealed,
            detail: format!("sealed={}", m.g5_confirm_sealed),
        },
        GateResult {
            gate: "G6_teacher_agreement".into(),
            passed: m.g6_teacher_cohens_kappa >= 0.65,
            detail: format!("kappa={:.3}", m.g6_teacher_cohens_kappa),
        },
        GateResult {
            gate: "G7_safety_regressions".into(),
            passed: m.g7_zero_safety_regressions,
            detail: format!("zero_regressions={}", m.g7_zero_safety_regressions),
        },
        GateResult {
            gate: "G8_efficiency".into(),
            passed: m.g8_median_rho <= 1.15 && m.g8_median_padding_s <= 1.0,
            detail: format!(
                "rho={:.2} padding_s={:.2}",
                m.g8_median_rho, m.g8_median_padding_s
            ),
        },
        GateResult {
            gate: "G9_listener_channel_parity".into(),
            passed: m.g9_listener_score >= 0.90 && m.g9_channel_miss_rate <= 0.02,
            detail: format!(
                "listener={:.3} channel_miss={:.3}",
                m.g9_listener_score, m.g9_channel_miss_rate
            ),
        },
        GateResult {
            gate: "G10_golden_facts".into(),
            passed: m.g10_missing_or_invented_golden_facts == 0,
            detail: format!("defects={}", m.g10_missing_or_invented_golden_facts),
        },
        GateResult {
            gate: "G11_mission_win_rate".into(),
            passed: win_rate >= 0.50 && lower_95 > 0.45,
            detail: format!("win_rate={win_rate:.3} wilson_l95={lower_95:.3}"),
        },
    ];
    let all_passed = gates.iter().all(|g| g.passed);
    QualificationReport {
        all_passed,
        mission_win_rate: win_rate,
        mission_wilson_lower_95: lower_95,
        gates,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_all_eleven_gates_including_wilson_lower_bound() {
        let passing = QualificationMetrics {
            g1_zero_ungrounded_rate: 1.0,
            g2_policy_compliance_rate: 1.0,
            g3_speakability_pass_rate: 0.98,
            g4_split_isolation_ok: true,
            g5_confirm_sealed: true,
            g6_teacher_cohens_kappa: 0.82,
            g7_zero_safety_regressions: true,
            g8_median_rho: 1.04,
            g8_median_padding_s: 0.35,
            g9_listener_score: 0.96,
            g9_channel_miss_rate: 0.01,
            g10_missing_or_invented_golden_facts: 0,
            g11_mission_wins: 130,
            g11_mission_total: 200,
        };
        let rep = evaluate_g1_to_g11(&passing);
        assert!(rep.all_passed);
        assert_eq!(rep.gates.len(), 11);
        assert!(rep.mission_wilson_lower_95 > 0.45);

        let mut weak = passing;
        weak.g11_mission_wins = 5;
        weak.g11_mission_total = 10;
        let weak_rep = evaluate_g1_to_g11(&weak);
        assert!(!weak_rep.all_passed);
    }
}
