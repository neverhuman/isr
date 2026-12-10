//! Pure, zero-I/O perceptual OKLCH theme engine (`isr.theme/v1`) for ISR v1.0.
//!
//! Solves semantic Light, Dark, OLED, and High-Contrast themes deterministically in <0.5 ms,
//! guaranteeing WCAG 2.2 AA/AAA contrast floors, optional CVD pairwise separation, and
//! protected non-hijackable safety indicators (`ind_mic_live`, `ind_private`, `ind_recording`)
//! shared identically across the Rust TUI and TypeScript Studio.

pub mod oklch;
pub mod presets;
pub mod solver;

pub use oklch::{contrast_ratio, oklch_to_srgb_gamut, srgb_to_ansi256, srgb_to_hex, Oklch, Srgb};
pub use presets::{all_presets, preset_seed, PresetInfo};
pub use solver::{
    solve_theme, ConstraintAdjustment, DensityMode, MotionMode, Polarity, ResolvedPolarity,
    SolvedTheme, ThemeConstraintReport, ThemePatch, ThemeSeed, ThemeTokens, THEME_SCHEMA_VERSION,
};
