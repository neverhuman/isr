//! Exact sRGB <-> OKLab <-> OKLCH color math, WCAG 2.2 luminance/contrast, sRGB gamut
//! binary-search chroma clamping, CVD simulation, and 256-color ANSI quantization.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Srgb {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Srgb {
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    pub fn to_hex(self) -> String {
        srgb_to_hex(self)
    }

    pub fn to_ansi256(self) -> u8 {
        srgb_to_ansi256(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Oklch {
    /// Perceptual lightness `0.0..=1.0`.
    pub l: f32,
    /// Chroma `0.0..=0.4`.
    pub c: f32,
    /// Hue in degrees `0.0..360.0`.
    pub h: f32,
}

impl Oklch {
    pub fn new(l: f32, c: f32, h: f32) -> Self {
        Self {
            l: l.clamp(0.0, 1.0),
            c: c.max(0.0),
            h: h.rem_euclid(360.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Oklab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

impl Oklab {
    pub fn distance(self, other: Self) -> f32 {
        let dl = self.l - other.l;
        let da = self.a - other.a;
        let db = self.b - other.b;
        (dl * dl + da * da + db * db).sqrt()
    }
}

pub fn oklch_to_oklab(c: Oklch) -> Oklab {
    let rad = c.h.to_radians();
    Oklab {
        l: c.l,
        a: c.c * rad.cos(),
        b: c.c * rad.sin(),
    }
}

fn oklab_to_linear_srgb(lab: Oklab) -> (f32, f32, f32) {
    let l_ = lab.l + 0.396_337_78 * lab.a + 0.215_803_76 * lab.b;
    let m_ = lab.l - 0.105_561_35 * lab.a - 0.063_854_17 * lab.b;
    let s_ = lab.l - 0.089_484_18 * lab.a - 1.291_485_5 * lab.b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = 4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s;
    let g = -1.268_438 * l + 2.609_757_4 * m - 0.341_319_4 * s;
    let b = -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s;
    (r, g, b)
}

pub fn linear_srgb_to_oklab(r: f32, g: f32, b: f32) -> Oklab {
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b)
        .max(0.0)
        .cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b)
        .max(0.0)
        .cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b)
        .max(0.0)
        .cbrt();

    Oklab {
        l: 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        a: 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        b: 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    }
}

#[inline]
fn linear_to_srgb_ch(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let v = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
pub fn srgb_ch_to_linear(ch: u8) -> f32 {
    let v = f32::from(ch) / 255.0;
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

pub fn srgb_to_oklab(c: Srgb) -> Oklab {
    linear_srgb_to_oklab(
        srgb_ch_to_linear(c.r),
        srgb_ch_to_linear(c.g),
        srgb_ch_to_linear(c.b),
    )
}

fn in_srgb_gamut(r: f32, g: f32, b: f32) -> bool {
    const EPS: f32 = 1e-4;
    let range = -EPS..=1.0 + EPS;
    range.contains(&r) && range.contains(&g) && range.contains(&b)
}

/// Convert OKLCH into in-gamut sRGB by binary-searching chroma while preserving lightness & hue.
pub fn oklch_to_srgb_gamut(c: Oklch) -> Srgb {
    let l = c.l.clamp(0.0, 1.0);
    let h = c.h.rem_euclid(360.0);
    let (r, g, b) = oklab_to_linear_srgb(oklch_to_oklab(Oklch::new(l, c.c, h)));
    if in_srgb_gamut(r, g, b) {
        return Srgb::new(
            linear_to_srgb_ch(r),
            linear_to_srgb_ch(g),
            linear_to_srgb_ch(b),
        );
    }

    let mut lo = 0.0f32;
    let mut hi = c.c.max(0.0);
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        let (mr, mg, mb) = oklab_to_linear_srgb(oklch_to_oklab(Oklch::new(l, mid, h)));
        if in_srgb_gamut(mr, mg, mb) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (fr, fg, fb) = oklab_to_linear_srgb(oklch_to_oklab(Oklch::new(l, lo, h)));
    Srgb::new(
        linear_to_srgb_ch(fr),
        linear_to_srgb_ch(fg),
        linear_to_srgb_ch(fb),
    )
}

/// WCAG 2.2 relative luminance `Y` in `0.0..=1.0`.
pub fn relative_luminance(c: Srgb) -> f32 {
    0.2126 * srgb_ch_to_linear(c.r)
        + 0.7152 * srgb_ch_to_linear(c.g)
        + 0.0722 * srgb_ch_to_linear(c.b)
}

/// Exact WCAG 2.2 contrast ratio in `1.0..=21.0`.
pub fn contrast_ratio(a: Srgb, b: Srgb) -> f32 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

pub fn srgb_to_hex(c: Srgb) -> String {
    format!("#{:02x}{:02x}{:02x}", c.r, c.g, c.b)
}

/// Simulate red-green deuteranopia in linear sRGB (Viénot 1999 matrix) for CVD separation checks.
pub fn simulate_deuteranopia(c: Srgb) -> Srgb {
    let r = srgb_ch_to_linear(c.r);
    let g = srgb_ch_to_linear(c.g);
    let b = srgb_ch_to_linear(c.b);
    let dr = 0.625 * r + 0.375 * g;
    let dg = 0.70 * r + 0.30 * g;
    let db = 0.30 * g + 0.70 * b;
    Srgb::new(
        linear_to_srgb_ch(dr),
        linear_to_srgb_ch(dg),
        linear_to_srgb_ch(db),
    )
}

/// Simulate protanopia in linear sRGB for CVD separation checks.
pub fn simulate_protanopia(c: Srgb) -> Srgb {
    let r = srgb_ch_to_linear(c.r);
    let g = srgb_ch_to_linear(c.g);
    let b = srgb_ch_to_linear(c.b);
    let pr = 0.566_67 * r + 0.433_33 * g;
    let pg = 0.558_33 * r + 0.441_67 * g;
    let pb = 0.241_67 * g + 0.758_33 * b;
    Srgb::new(
        linear_to_srgb_ch(pr),
        linear_to_srgb_ch(pg),
        linear_to_srgb_ch(pb),
    )
}

/// Quantize sRGB to nearest xterm 256-color index (indices 16..=255) using OKLab distance.
pub fn srgb_to_ansi256(c: Srgb) -> u8 {
    let target = srgb_to_oklab(c);
    let mut best_idx = 16u8;
    let mut best_dist = f32::INFINITY;
    const CUBE: [u8; 6] = [0, 95, 135, 175, 215, 255];

    for r in 0..6u8 {
        for g in 0..6u8 {
            for b in 0..6u8 {
                let idx = 16 + 36 * r + 6 * g + b;
                let cand = srgb_to_oklab(Srgb::new(
                    CUBE[r as usize],
                    CUBE[g as usize],
                    CUBE[b as usize],
                ));
                let d = target.distance(cand);
                if d < best_dist {
                    best_dist = d;
                    best_idx = idx;
                }
            }
        }
    }
    for k in 0..24u8 {
        let v = 8 + k * 10;
        let cand = srgb_to_oklab(Srgb::new(v, v, v));
        let d = target.distance(cand);
        if d < best_dist {
            best_dist = d;
            best_idx = 232 + k;
        }
    }
    best_idx
}
