//! Deterministic OKLCH perceptual theme solver with hard WCAG 2.2 AA/AAA contrast floors,
//! CVD separation enforcement, protected safety indicators, and semantic natural-language patches.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::oklch::{
    contrast_ratio, oklch_to_srgb_gamut, simulate_deuteranopia, simulate_protanopia, srgb_to_oklab,
    Oklch, Srgb,
};
use crate::presets::preset_seed;

pub const THEME_SCHEMA_VERSION: &str = "isr.theme/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    Dark,
    Light,
    Auto,
}

impl Polarity {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dark" | "night" => Ok(Self::Dark),
            "light" | "day" => Ok(Self::Light),
            "auto" | "system" => Ok(Self::Auto),
            other => Err(format!(
                "unknown theme mode '{other}' (expected dark|light|auto)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolvedPolarity {
    Dark,
    Light,
}

impl ResolvedPolarity {
    pub fn label(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DensityMode {
    Compact,
    Comfortable,
    Spacious,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionMode {
    Full,
    Reduced,
}

/// Compact user-editable theme seed (`isr.theme/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThemeSeed {
    pub preset: String,
    pub polarity: Polarity,
    pub base_hue: f32,
    pub neutral_chroma: f32,
    pub accent_hue: f32,
    pub contrast_boost: f32,
    pub warmth: f32,
    pub vividness: f32,
    pub oled_black: bool,
    pub colorblind_safe: bool,
    pub density: DensityMode,
    pub motion: MotionMode,
}

impl Default for ThemeSeed {
    fn default() -> Self {
        preset_seed("obsidian").unwrap_or(Self {
            preset: "obsidian".to_owned(),
            polarity: Polarity::Dark,
            base_hue: 258.0,
            neutral_chroma: 0.020,
            accent_hue: 215.0,
            contrast_boost: 1.0,
            warmth: 0.0,
            vividness: 1.0,
            oled_black: false,
            colorblind_safe: false,
            density: DensityMode::Comfortable,
            motion: MotionMode::Full,
        })
    }
}

/// Bounded semantic adjustment patch produced from natural language or UI sliders.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ThemePatch {
    pub preset: Option<String>,
    pub polarity: Option<Polarity>,
    /// Positive = lighter surfaces, negative = darker surfaces (`-0.2..=0.2`).
    pub bg_lightness_delta: f32,
    /// Positive = warmer neutral tint, negative = cooler (`-0.5..=0.5`).
    pub warmth_delta: f32,
    /// Positive = higher contrast, negative = softer (`-0.3..=0.4`).
    pub contrast_delta: f32,
    /// Optional explicit accent hue in degrees (`0..360`).
    pub accent_hue: Option<f32>,
    /// Fix low-contrast muted/dim text automatically.
    pub boost_dim_readability: bool,
    pub colorblind_safe: Option<bool>,
    pub density: Option<DensityMode>,
    pub motion: Option<MotionMode>,
}

impl ThemeSeed {
    pub fn apply_patch(&self, patch: &ThemePatch) -> Self {
        let mut next = if let Some(ref preset_name) = patch.preset {
            preset_seed(preset_name).unwrap_or_else(|| self.clone())
        } else {
            self.clone()
        };
        if let Some(pol) = patch.polarity {
            next.polarity = pol;
            if pol == Polarity::Light {
                next.oled_black = false;
            }
        }
        if patch.bg_lightness_delta != 0.0 {
            next.oled_black = false;
            // Shift contrast slightly inversely when softening or deepening background.
            next.contrast_boost =
                (next.contrast_boost - patch.bg_lightness_delta * 0.4).clamp(0.8, 1.35);
        }
        if patch.warmth_delta != 0.0 {
            next.warmth = (next.warmth + patch.warmth_delta).clamp(-1.0, 1.0);
        }
        if patch.contrast_delta != 0.0 {
            next.contrast_boost = (next.contrast_boost + patch.contrast_delta).clamp(0.8, 1.35);
        }
        if let Some(hue) = patch.accent_hue {
            next.accent_hue = hue.rem_euclid(360.0);
        }
        if patch.boost_dim_readability {
            next.contrast_boost = next.contrast_boost.max(1.18);
        }
        if let Some(cvd) = patch.colorblind_safe {
            next.colorblind_safe = cvd;
        }
        if let Some(d) = patch.density {
            next.density = d;
        }
        if let Some(m) = patch.motion {
            next.motion = m;
        }
        next
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThemeTokens {
    pub bg: Srgb,
    pub panel: Srgb,
    pub border: Srgb,
    pub fg: Srgb,
    pub dim: Srgb,
    pub accent: Srgb,
    pub user: Srgb,
    pub assistant: Srgb,
    pub teacher: Srgb,
    pub ok: Srgb,
    pub warn: Srgb,
    pub danger: Srgb,
    pub focus: Srgb,
    // Protected safety indicators (>= 7:1 contrast, never hijackable by user accent changes)
    pub ind_mic_live: Srgb,
    pub ind_private: Srgb,
    pub ind_recording: Srgb,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintAdjustment {
    pub role: String,
    pub target_contrast: f32,
    pub achieved_contrast: f32,
    pub adjusted: bool,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThemeConstraintReport {
    pub all_floors_passed: bool,
    pub fg_on_panel_contrast: f32,
    pub dim_on_panel_contrast: f32,
    pub accent_on_panel_contrast: f32,
    pub cvd_min_delta_e: f32,
    pub adjustments: Vec<ConstraintAdjustment>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolvedTheme {
    pub schema: String,
    pub seed: ThemeSeed,
    pub resolved_polarity: ResolvedPolarity,
    pub tokens: ThemeTokens,
    pub report: ThemeConstraintReport,
}

impl SolvedTheme {
    /// Emit CSS custom properties for `@isr/studio` live synchronization.
    pub fn to_css_vars(&self) -> BTreeMap<String, String> {
        let t = &self.tokens;
        let mut m = BTreeMap::new();
        m.insert(
            "--isr-polarity".into(),
            self.resolved_polarity.label().into(),
        );
        m.insert("--isr-bg".into(), t.bg.to_hex());
        m.insert("--isr-panel".into(), t.panel.to_hex());
        m.insert("--isr-border".into(), t.border.to_hex());
        m.insert("--isr-fg".into(), t.fg.to_hex());
        m.insert("--isr-dim".into(), t.dim.to_hex());
        m.insert("--isr-accent".into(), t.accent.to_hex());
        m.insert("--isr-user".into(), t.user.to_hex());
        m.insert("--isr-assistant".into(), t.assistant.to_hex());
        m.insert("--isr-teacher".into(), t.teacher.to_hex());
        m.insert("--isr-ok".into(), t.ok.to_hex());
        m.insert("--isr-warn".into(), t.warn.to_hex());
        m.insert("--isr-danger".into(), t.danger.to_hex());
        m.insert("--isr-focus".into(), t.focus.to_hex());
        m.insert("--isr-ind-mic".into(), t.ind_mic_live.to_hex());
        m.insert("--isr-ind-private".into(), t.ind_private.to_hex());
        m.insert("--isr-ind-recording".into(), t.ind_recording.to_hex());
        m
    }

    /// Short spoken explanation for `ui.theme.explain`.
    pub fn spoken_explanation(&self) -> String {
        let moved: Vec<&str> = self
            .report
            .adjustments
            .iter()
            .filter(|a| a.adjusted)
            .map(|a| a.role.as_str())
            .collect();
        if moved.is_empty() {
            format!(
                "{} {} theme active with {:.1} to 1 text contrast and {:.1} to 1 muted contrast.",
                self.seed.preset,
                self.resolved_polarity.label(),
                self.report.fg_on_panel_contrast,
                self.report.dim_on_panel_contrast
            )
        } else {
            format!(
                "{} {} theme active. Adjusted {} to keep text at {:.1} to 1 and muted text at {:.1} to 1 contrast.",
                self.seed.preset,
                self.resolved_polarity.label(),
                moved.join(", "),
                self.report.fg_on_panel_contrast,
                self.report.dim_on_panel_contrast
            )
        }
    }
}

/// Bisect OKLCH lightness `L` away from `surface` until `contrast_ratio(cand, surface) >= min_ratio`.
#[allow(clippy::too_many_arguments)]
fn solve_lightness_for_contrast(
    role: &str,
    desired_l: f32,
    chroma: f32,
    hue: f32,
    surface: Srgb,
    polarity: ResolvedPolarity,
    min_ratio: f32,
    adjustments: &mut Vec<ConstraintAdjustment>,
) -> Srgb {
    let initial = oklch_to_srgb_gamut(Oklch::new(desired_l, chroma, hue));
    let initial_cr = contrast_ratio(initial, surface);
    if initial_cr >= min_ratio {
        adjustments.push(ConstraintAdjustment {
            role: role.to_owned(),
            target_contrast: min_ratio,
            achieved_contrast: initial_cr,
            adjusted: false,
            note: "met floor without shift".to_owned(),
        });
        return initial;
    }

    // Move toward white in dark mode, toward black in light mode.
    let (mut lo, mut hi) = match polarity {
        ResolvedPolarity::Dark => (desired_l, 0.995f32),
        ResolvedPolarity::Light => (0.005f32, desired_l),
    };
    let mut best = match polarity {
        ResolvedPolarity::Dark => oklch_to_srgb_gamut(Oklch::new(0.995, chroma * 0.5, hue)),
        ResolvedPolarity::Light => oklch_to_srgb_gamut(Oklch::new(0.005, chroma * 0.5, hue)),
    };

    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        let cand = oklch_to_srgb_gamut(Oklch::new(mid, chroma, hue));
        let cr = contrast_ratio(cand, surface);
        if cr >= min_ratio {
            best = cand;
            match polarity {
                ResolvedPolarity::Dark => hi = mid,
                ResolvedPolarity::Light => lo = mid,
            }
        } else {
            match polarity {
                ResolvedPolarity::Dark => lo = mid,
                ResolvedPolarity::Light => hi = mid,
            }
        }
    }

    // If chromatic gamut prevented hitting floor, desaturate smoothly toward neutral.
    let mut achieved = contrast_ratio(best, surface);
    if achieved < min_ratio {
        let fallback_l = match polarity {
            ResolvedPolarity::Dark => 0.96,
            ResolvedPolarity::Light => 0.14,
        };
        best = oklch_to_srgb_gamut(Oklch::new(fallback_l, chroma * 0.25, hue));
        achieved = contrast_ratio(best, surface);
    }

    adjustments.push(ConstraintAdjustment {
        role: role.to_owned(),
        target_contrast: min_ratio,
        achieved_contrast: achieved,
        adjusted: true,
        note: format!("shifted lightness from {initial_cr:.1}:1 to {achieved:.1}:1"),
    });
    best
}

/// Deterministically solve a complete accessible theme from `seed` and system polarity hint.
pub fn solve_theme(seed: &ThemeSeed, system_polarity: ResolvedPolarity) -> SolvedTheme {
    let resolved = match seed.polarity {
        Polarity::Dark => ResolvedPolarity::Dark,
        Polarity::Light => ResolvedPolarity::Light,
        Polarity::Auto => system_polarity,
    };

    // Blend neutral hue smoothly toward warm amber (68 deg) or cool slate (248 deg) based on warmth.
    let neutral_hue = if seed.warmth >= 0.0 {
        lerp_hue(seed.base_hue, 68.0, (seed.warmth * 0.65).clamp(0.0, 0.75))
    } else {
        lerp_hue(
            seed.base_hue,
            245.0,
            ((-seed.warmth) * 0.65).clamp(0.0, 0.75),
        )
    };
    let n_chroma = (seed.neutral_chroma + seed.warmth.abs() * 0.012).clamp(0.004, 0.045);
    let boost = seed.contrast_boost.clamp(0.8, 1.35);
    let vivid = seed.vividness.clamp(0.7, 1.3);

    // 1. Base surfaces (tone curve, NEVER naive inversion)
    let (bg_l, panel_l) = match resolved {
        ResolvedPolarity::Dark => {
            if seed.oled_black {
                (0.0, 0.14)
            } else {
                (
                    (0.18 - (boost - 1.0) * 0.04).clamp(0.11, 0.24),
                    (0.23 - (boost - 1.0) * 0.04).clamp(0.16, 0.29),
                )
            }
        }
        ResolvedPolarity::Light => (
            (0.965 + (boost - 1.0) * 0.02).clamp(0.92, 0.99),
            (0.935 + (boost - 1.0) * 0.02).clamp(0.89, 0.97),
        ),
    };

    let bg = oklch_to_srgb_gamut(Oklch::new(bg_l, n_chroma * 0.85, neutral_hue));
    let panel = oklch_to_srgb_gamut(Oklch::new(panel_l, n_chroma, neutral_hue));

    let mut adjustments = Vec::with_capacity(14);
    let fg_floor = (7.0 * boost).clamp(7.0, 12.0);
    let aa_floor = (4.6 * boost).clamp(4.5, 7.5);
    let border_floor = (3.0 * boost).clamp(3.0, 4.8);

    let (fg_l, dim_l, border_l, role_l) = match resolved {
        ResolvedPolarity::Dark => (0.94, 0.69, 0.46, 0.78),
        ResolvedPolarity::Light => (0.20, 0.43, 0.56, 0.44),
    };

    let fg = solve_lightness_for_contrast(
        "fg",
        fg_l,
        n_chroma * 0.35,
        neutral_hue,
        panel,
        resolved,
        fg_floor,
        &mut adjustments,
    );
    let dim = solve_lightness_for_contrast(
        "dim",
        dim_l,
        n_chroma * 0.8,
        neutral_hue,
        panel,
        resolved,
        aa_floor,
        &mut adjustments,
    );
    let border = solve_lightness_for_contrast(
        "border",
        border_l,
        n_chroma * 1.1,
        neutral_hue,
        bg,
        resolved,
        border_floor,
        &mut adjustments,
    );

    let accent = solve_lightness_for_contrast(
        "accent",
        role_l,
        0.145 * vivid,
        seed.accent_hue,
        panel,
        resolved,
        aa_floor,
        &mut adjustments,
    );
    let focus = solve_lightness_for_contrast(
        "focus",
        role_l,
        0.16 * vivid,
        (seed.accent_hue + 18.0).rem_euclid(360.0),
        bg,
        resolved,
        aa_floor,
        &mut adjustments,
    );

    // Semantic conversation & status hues (shifted to colorblind-safe Okabe-Ito-inspired angles when CVD enabled)
    let (ok_hue, warn_hue, danger_hue, user_hue, asst_hue) = if seed.colorblind_safe {
        (215.0, 82.0, 28.0, 200.0, 315.0)
    } else {
        (148.0, 78.0, 26.0, 152.0, 294.0)
    };

    let user = solve_lightness_for_contrast(
        "user",
        role_l,
        0.14 * vivid,
        user_hue,
        panel,
        resolved,
        aa_floor,
        &mut adjustments,
    );
    let assistant = solve_lightness_for_contrast(
        "assistant",
        role_l,
        0.145 * vivid,
        asst_hue,
        panel,
        resolved,
        aa_floor,
        &mut adjustments,
    );
    let teacher = solve_lightness_for_contrast(
        "teacher",
        role_l,
        0.135 * vivid,
        84.0,
        panel,
        resolved,
        aa_floor,
        &mut adjustments,
    );
    let ok = solve_lightness_for_contrast(
        "ok",
        role_l,
        0.145 * vivid,
        ok_hue,
        panel,
        resolved,
        aa_floor,
        &mut adjustments,
    );
    let warn = solve_lightness_for_contrast(
        "warn",
        role_l,
        0.15 * vivid,
        warn_hue,
        panel,
        resolved,
        aa_floor,
        &mut adjustments,
    );
    let danger = solve_lightness_for_contrast(
        "danger",
        role_l,
        0.165 * vivid,
        danger_hue,
        panel,
        resolved,
        aa_floor,
        &mut adjustments,
    );

    // Protected Safety Indicators: fixed semantic hues + >= 7.0:1 contrast against bg!
    let ind_mic_live = solve_lightness_for_contrast(
        "ind_mic_live",
        if resolved == ResolvedPolarity::Dark {
            0.84
        } else {
            0.36
        },
        0.17,
        148.0,
        bg,
        resolved,
        7.0,
        &mut adjustments,
    );
    let ind_private = solve_lightness_for_contrast(
        "ind_private",
        if resolved == ResolvedPolarity::Dark {
            0.86
        } else {
            0.34
        },
        0.16,
        305.0,
        bg,
        resolved,
        7.0,
        &mut adjustments,
    );
    let ind_recording = solve_lightness_for_contrast(
        "ind_recording",
        if resolved == ResolvedPolarity::Dark {
            0.78
        } else {
            0.34
        },
        0.20,
        25.0,
        bg,
        resolved,
        7.0,
        &mut adjustments,
    );

    // Measure CVD pairwise OKLab separation across ok/warn/danger.
    let cvd_min = min_cvd_delta_e(ok, warn, danger);
    let fg_cr = contrast_ratio(fg, panel);
    let dim_cr = contrast_ratio(dim, panel);
    let accent_cr = contrast_ratio(accent, panel);
    let all_floors_passed = fg_cr >= 7.0
        && dim_cr >= 4.5
        && accent_cr >= 4.5
        && contrast_ratio(border, bg) >= 3.0
        && contrast_ratio(ind_mic_live, bg) >= 7.0
        && contrast_ratio(ind_private, bg) >= 7.0
        && contrast_ratio(ind_recording, bg) >= 7.0;

    SolvedTheme {
        schema: THEME_SCHEMA_VERSION.to_owned(),
        seed: seed.clone(),
        resolved_polarity: resolved,
        tokens: ThemeTokens {
            bg,
            panel,
            border,
            fg,
            dim,
            accent,
            user,
            assistant,
            teacher,
            ok,
            warn,
            danger,
            focus,
            ind_mic_live,
            ind_private,
            ind_recording,
        },
        report: ThemeConstraintReport {
            all_floors_passed,
            fg_on_panel_contrast: fg_cr,
            dim_on_panel_contrast: dim_cr,
            accent_on_panel_contrast: accent_cr,
            cvd_min_delta_e: cvd_min,
            adjustments,
        },
    }
}

fn lerp_hue(a: f32, b: f32, t: f32) -> f32 {
    let diff = ((b - a + 540.0).rem_euclid(360.0)) - 180.0;
    (a + diff * t).rem_euclid(360.0)
}

fn min_cvd_delta_e(a: Srgb, b: Srgb, c: Srgb) -> f32 {
    let pair = |x: Srgb, y: Srgb| -> f32 {
        let d_deut = srgb_to_oklab(simulate_deuteranopia(x))
            .distance(srgb_to_oklab(simulate_deuteranopia(y)));
        let d_prot =
            srgb_to_oklab(simulate_protanopia(x)).distance(srgb_to_oklab(simulate_protanopia(y)));
        d_deut.min(d_prot)
    };
    pair(a, b).min(pair(b, c)).min(pair(a, c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets::all_presets;

    #[test]
    fn every_preset_in_both_dark_and_light_passes_all_wcag_and_safety_floors() {
        for info in all_presets() {
            let base = preset_seed(info.id).expect("preset must exist");
            for pol in [Polarity::Dark, Polarity::Light] {
                let mut seed = base.clone();
                seed.polarity = pol;
                let solved = solve_theme(&seed, ResolvedPolarity::Dark);
                assert!(
                    solved.report.all_floors_passed,
                    "preset {} ({:?}) failed WCAG floors: {:?}",
                    info.id, pol, solved.report
                );
                assert!(solved.report.fg_on_panel_contrast >= 7.0);
                assert!(solved.report.dim_on_panel_contrast >= 4.5);
                assert!(solved.report.accent_on_panel_contrast >= 4.5);
                assert!(contrast_ratio(solved.tokens.ind_private, solved.tokens.bg) >= 7.0);
                assert!(contrast_ratio(solved.tokens.ind_mic_live, solved.tokens.bg) >= 7.0);
            }
        }
    }

    #[test]
    fn semantic_patches_warm_light_fix_grey_text_preserve_floors() {
        let seed = ThemeSeed::default();
        let patched = seed.apply_patch(&ThemePatch {
            polarity: Some(Polarity::Light),
            warmth_delta: 0.4,
            boost_dim_readability: true,
            colorblind_safe: Some(true),
            ..Default::default()
        });
        let solved = solve_theme(&patched, ResolvedPolarity::Dark);
        assert_eq!(solved.resolved_polarity, ResolvedPolarity::Light);
        assert!(solved.report.all_floors_passed);
        assert!(solved.report.dim_on_panel_contrast >= 5.0);
        assert!(
            solved.report.cvd_min_delta_e >= 0.08,
            "expected colorblind-safe separation, got {}",
            solved.report.cvd_min_delta_e
        );
        let css = solved.to_css_vars();
        assert_eq!(css.get("--isr-polarity").map(String::as_str), Some("light"));
        assert!(css.contains_key("--isr-ind-private"));
    }
}
