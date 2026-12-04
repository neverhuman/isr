//! Color themes for the `isr` full-duplex voice TUI.

use ratatui::style::Color;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeKind {
    Obsidian,
    Ember,
    Phosphor,
    Nord,
}

impl ThemeKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "obsidian" | "cyberpunk" => Ok(Self::Obsidian),
            "ember" | "amber" => Ok(Self::Ember),
            "phosphor" | "mono" => Ok(Self::Phosphor),
            "nord" => Ok(Self::Nord),
            other => Err(format!(
                "unknown --theme '{other}' (expected obsidian|ember|phosphor|nord)"
            )),
        }
    }

    pub fn cycle(self) -> Self {
        match self {
            Self::Obsidian => Self::Ember,
            Self::Ember => Self::Phosphor,
            Self::Phosphor => Self::Nord,
            Self::Nord => Self::Obsidian,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Obsidian => "Obsidian",
            Self::Ember => "Ember",
            Self::Phosphor => "Phosphor",
            Self::Nord => "Nord",
        }
    }

    pub fn palette(self) -> Palette {
        match self {
            Self::Obsidian => Palette {
                bg: Color::Rgb(12, 14, 22),
                panel: Color::Rgb(18, 22, 34),
                border: Color::Rgb(54, 66, 98),
                accent: Color::Rgb(86, 204, 242),
                user: Color::Rgb(111, 207, 151),
                assistant: Color::Rgb(187, 134, 252),
                teacher: Color::Rgb(242, 201, 76),
                warn: Color::Rgb(242, 153, 74),
                danger: Color::Rgb(235, 87, 87),
                fg: Color::Rgb(234, 238, 248),
                dim: Color::Rgb(120, 132, 160),
            },
            Self::Ember => Palette {
                bg: Color::Rgb(18, 12, 10),
                panel: Color::Rgb(28, 19, 15),
                border: Color::Rgb(92, 60, 44),
                accent: Color::Rgb(255, 166, 87),
                user: Color::Rgb(255, 214, 138),
                assistant: Color::Rgb(255, 122, 89),
                teacher: Color::Rgb(130, 217, 168),
                warn: Color::Rgb(255, 193, 7),
                danger: Color::Rgb(244, 67, 54),
                fg: Color::Rgb(246, 236, 226),
                dim: Color::Rgb(150, 124, 108),
            },
            Self::Phosphor => Palette {
                bg: Color::Rgb(8, 14, 10),
                panel: Color::Rgb(12, 22, 15),
                border: Color::Rgb(42, 92, 58),
                accent: Color::Rgb(74, 246, 138),
                user: Color::Rgb(144, 255, 178),
                assistant: Color::Rgb(56, 217, 169),
                teacher: Color::Rgb(210, 255, 114),
                warn: Color::Rgb(245, 208, 66),
                danger: Color::Rgb(255, 92, 92),
                fg: Color::Rgb(214, 250, 224),
                dim: Color::Rgb(96, 142, 110),
            },
            Self::Nord => Palette {
                bg: Color::Rgb(36, 41, 51),
                panel: Color::Rgb(46, 52, 64),
                border: Color::Rgb(76, 86, 106),
                accent: Color::Rgb(136, 192, 208),
                user: Color::Rgb(163, 190, 140),
                assistant: Color::Rgb(180, 142, 173),
                teacher: Color::Rgb(235, 203, 139),
                warn: Color::Rgb(208, 135, 112),
                danger: Color::Rgb(191, 97, 106),
                fg: Color::Rgb(236, 239, 244),
                dim: Color::Rgb(138, 150, 172),
            },
        }
    }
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
    pub warn: Color,
    pub danger: Color,
    pub fg: Color,
    pub dim: Color,
}
