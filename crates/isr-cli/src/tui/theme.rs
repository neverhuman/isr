//! OKLCH constraint-solved Light & Dark color themes for the `isr` full-duplex voice TUI.
//! Backed by the pure `isr-theme` WCAG 2.2 AA/AAA solver so TUI and `@isr/studio` stay 1:1 synced.

use isr_theme::{preset_seed, solve_theme, Polarity, ResolvedPolarity, SolvedTheme, Srgb};
use ratatui::style::Color;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeKind {
    Obsidian,
    Paper,
    Ember,
    Solar,
    Phosphor,
    Nord,
    SlateLight,
    Oled,
}

impl ThemeKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "obsidian" | "cyberpunk" | "dark" => Ok(Self::Obsidian),
            "paper" | "light" | "day" => Ok(Self::Paper),
            "ember" | "amber" | "warm" => Ok(Self::Ember),
            "solar" | "solarized" | "sand" => Ok(Self::Solar),
            "phosphor" | "mono" | "matrix" => Ok(Self::Phosphor),
            "nord" | "cool" => Ok(Self::Nord),
            "slate-light" | "slate" | "crisp" => Ok(Self::SlateLight),
            "oled" | "pitch" | "black" => Ok(Self::Oled),
            other => Err(format!(
                "unknown --theme '{other}' (expected obsidian|paper|ember|solar|phosphor|nord|slate-light|oled)"
            )),
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::Obsidian => "obsidian",
            Self::Paper => "paper",
            Self::Ember => "ember",
            Self::Solar => "solar",
            Self::Phosphor => "phosphor",
            Self::Nord => "nord",
            Self::SlateLight => "slate-light",
            Self::Oled => "oled",
        }
    }

    pub fn cycle(self) -> Self {
        match self {
            Self::Obsidian => Self::Paper,
            Self::Paper => Self::Ember,
            Self::Ember => Self::Solar,
            Self::Solar => Self::Phosphor,
            Self::Phosphor => Self::Nord,
            Self::Nord => Self::SlateLight,
            Self::SlateLight => Self::Oled,
            Self::Oled => Self::Obsidian,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Obsidian => "Obsidian",
            Self::Paper => "Paper Light",
            Self::Ember => "Ember",
            Self::Solar => "Solar Light",
            Self::Phosphor => "Phosphor",
            Self::Nord => "Nord",
            Self::SlateLight => "Slate Light",
            Self::Oled => "OLED Pure",
        }
    }

    pub fn solve(self, mode_override: Option<Polarity>) -> SolvedTheme {
        let mut seed = preset_seed(self.id()).unwrap_or_default();
        if let Some(pol) = mode_override {
            seed.polarity = pol;
            if pol == Polarity::Light {
                seed.oled_black = false;
            }
        }
        solve_theme(&seed, detect_terminal_polarity())
    }

    #[cfg(test)]
    pub fn palette(self) -> Palette {
        let solved = self.solve(None);
        Palette::from_solved(&solved)
    }
}

/// Detect light vs dark terminal background cleanly from `$COLORFGBG` (zero escape-code hang).
pub fn detect_terminal_polarity() -> ResolvedPolarity {
    if let Ok(val) = std::env::var("COLORFGBG") {
        if let Some(bg_str) = val.split(';').next_back() {
            if let Ok(bg) = bg_str.trim().parse::<u8>() {
                if bg >= 7 && bg != 8 {
                    return ResolvedPolarity::Light;
                }
            }
        }
    }
    ResolvedPolarity::Dark
}

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub bg: Color,
    pub panel: Color,
    pub border: Color,
    pub accent: Color,
    pub user: Color,
    pub assistant: Color,
    pub teacher: Color,
    pub ok: Color,
    pub warn: Color,
    pub danger: Color,
    pub focus: Color,
    pub fg: Color,
    pub dim: Color,
    // Protected safety indicators (>= 7:1 contrast, never hijackable)
    pub ind_mic_live: Color,
    pub ind_private: Color,
    pub ind_recording: Color,
}

impl Palette {
    pub fn from_solved(solved: &SolvedTheme) -> Self {
        let no_color = std::env::var_os("NO_COLOR").is_some();
        let t = &solved.tokens;
        if no_color {
            return Self {
                bg: Color::Reset,
                panel: Color::Reset,
                border: Color::Gray,
                accent: Color::White,
                user: Color::White,
                assistant: Color::White,
                teacher: Color::Gray,
                ok: Color::White,
                warn: Color::White,
                danger: Color::White,
                focus: Color::White,
                fg: Color::White,
                dim: Color::DarkGray,
                ind_mic_live: Color::White,
                ind_private: Color::White,
                ind_recording: Color::White,
            };
        }
        let c = |rgb: Srgb| Color::Rgb(rgb.r, rgb.g, rgb.b);
        Self {
            bg: c(t.bg),
            panel: c(t.panel),
            border: c(t.border),
            accent: c(t.accent),
            user: c(t.user),
            assistant: c(t.assistant),
            teacher: c(t.teacher),
            ok: c(t.ok),
            warn: c(t.warn),
            danger: c(t.danger),
            focus: c(t.focus),
            fg: c(t.fg),
            dim: c(t.dim),
            ind_mic_live: c(t.ind_mic_live),
            ind_private: c(t.ind_private),
            ind_recording: c(t.ind_recording),
        }
    }
}
