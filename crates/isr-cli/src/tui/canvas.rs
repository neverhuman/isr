//! Pure-Rust high-resolution Unicode Braille (`2×4` subpixels per terminal cell) canvas for
//! the animated JARVIS "Arc Core" presence orb and dual-channel phosphor oscilloscope.

use isr_core::TurnState;
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};

use crate::tui::fx::{dormant_breath, WaveTrail};
use crate::tui::theme::Palette;

// Standard Unicode Braille dot bit positions for (dx in 0..2, dy in 0..4).
const BRAILLE_DOT: [[u8; 4]; 2] = [[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]];

/// 2×4 subpixel Braille canvas with per-cell color tinting.
pub struct BrailleCanvas {
    cols: usize,
    rows: usize,
    bits: Vec<u8>,
    colors: Vec<Option<Color>>,
}

impl BrailleCanvas {
    pub fn new(cols: usize, rows: usize) -> Self {
        let cells = cols.saturating_mul(rows);
        Self {
            cols,
            rows,
            bits: vec![0; cells],
            colors: vec![None; cells],
        }
    }

    pub fn px_width(&self) -> usize {
        self.cols * 2
    }

    pub fn px_height(&self) -> usize {
        self.rows * 4
    }

    pub fn set(&mut self, x: isize, y: isize, color: Color) {
        if x < 0 || y < 0 {
            return;
        }
        let (ux, uy) = (x as usize, y as usize);
        if ux >= self.px_width() || uy >= self.px_height() {
            return;
        }
        let cx = ux / 2;
        let cy = uy / 4;
        let idx = cy * self.cols + cx;
        self.bits[idx] |= BRAILLE_DOT[ux % 2][uy % 4];
        self.colors[idx] = Some(color);
    }

    pub fn draw_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, color: Color) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as usize;
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let x = (x0 + dx * t).round() as isize;
            let y = (y0 + dy * t).round() as isize;
            self.set(x, y, color);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_arc(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, a0: f32, a1: f32, color: Color) {
        let span = (a1 - a0).abs();
        let steps = ((rx.max(ry) * span * 1.8).ceil() as usize).max(12);
        for i in 0..=steps {
            let a = a0 + (a1 - a0) * (i as f32 / steps as f32);
            let x = (cx + a.cos() * rx).round() as isize;
            let y = (cy + a.sin() * ry).round() as isize;
            self.set(x, y, color);
        }
    }

    pub fn draw_ring(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, color: Color) {
        self.draw_arc(cx, cy, rx, ry, 0.0, std::f32::consts::TAU, color);
    }

    pub fn to_lines(&self, default_color: Color) -> Vec<Line<'static>> {
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let mut spans: Vec<Span<'static>> = Vec::new();
            let mut cur_color: Option<Color> = None;
            let mut buf = String::with_capacity(self.cols);

            for c in 0..self.cols {
                let idx = r * self.cols + c;
                let ch = char::from_u32(0x2800 + u32::from(self.bits[idx])).unwrap_or(' ');
                let col = self.colors[idx].unwrap_or(default_color);
                if cur_color != Some(col) {
                    if !buf.is_empty() {
                        spans.push(Span::styled(
                            std::mem::take(&mut buf),
                            Style::default().fg(cur_color.unwrap_or(default_color)),
                        ));
                    }
                    cur_color = Some(col);
                }
                buf.push(ch);
            }
            if !buf.is_empty() {
                spans.push(Span::styled(
                    buf,
                    Style::default().fg(cur_color.unwrap_or(default_color)),
                ));
            }
            out.push(Line::from(spans));
        }
        out
    }
}

/// Render the animated JARVIS "Arc Core" presence orb reacting smoothly to state & audio energy.
pub fn render_jarvis_orb(
    cols: usize,
    rows: usize,
    state: TurnState,
    phase_s: f32,
    mic_level: f32,
    tts_level: f32,
    p: Palette,
) -> Vec<Line<'static>> {
    let mut canvas = BrailleCanvas::new(cols.max(8), rows.max(4));
    let pw = canvas.px_width() as f32;
    let ph = canvas.px_height() as f32;
    let cx = pw * 0.5;
    let cy = ph * 0.5;
    // Terminal characters are roughly 1:2 aspect, while Braille is 2×4 dots -> pixels are ~square!
    let base_r = (pw.min(ph) * 0.36).max(4.0);

    match state {
        TurnState::Dormant | TurnState::Idle => {
            let b = dormant_breath(phase_s);
            let outer_r = base_r * (0.84 + 0.08 * b);
            let inner_r = base_r * (0.38 + 0.06 * b);
            canvas.draw_ring(cx, cy, outer_r, outer_r, p.border);
            canvas.draw_arc(
                cx,
                cy,
                outer_r * 0.66,
                outer_r * 0.66,
                phase_s * 0.4,
                phase_s * 0.4 + 2.1,
                p.dim,
            );
            canvas.draw_ring(cx, cy, inner_r, inner_r, p.accent);
        }
        TurnState::Listening => {
            let amp = mic_level.clamp(0.0, 1.0);
            let r_outer = base_r * (0.85 + 0.30 * amp);
            let r_inner = base_r * (0.42 + 0.16 * amp);
            canvas.draw_ring(cx, cy, r_outer, r_outer, p.user);
            canvas.draw_ring(cx, cy, r_inner, r_inner, p.accent);
            // 16 voice-reactive radial spikes dancing around the core
            let rays = 16;
            for i in 0..rays {
                let a = (i as f32 / rays as f32) * std::f32::consts::TAU + phase_s * 0.8;
                let mod_w = (phase_s * 9.0 + i as f32 * 1.3).sin().abs();
                let len = base_r * (0.12 + 0.36 * amp * (0.4 + 0.6 * mod_w));
                let x0 = cx + a.cos() * r_inner;
                let y0 = cy + a.sin() * r_inner;
                let x1 = cx + a.cos() * (r_inner + len);
                let y1 = cy + a.sin() * (r_inner + len);
                canvas.draw_line(x0, y0, x1, y1, p.user);
            }
        }
        TurnState::Thinking => {
            // Crisp dual counter-rotating orbital scanner arcs
            let a1 = phase_s * 4.6;
            let a2 = -phase_s * 3.1;
            canvas.draw_ring(cx, cy, base_r * 0.96, base_r * 0.96, p.border);
            canvas.draw_arc(cx, cy, base_r * 0.96, base_r * 0.96, a1, a1 + 1.8, p.accent);
            canvas.draw_arc(
                cx,
                cy,
                base_r * 0.96,
                base_r * 0.96,
                a1 + std::f32::consts::PI,
                a1 + std::f32::consts::PI + 1.4,
                p.accent,
            );
            canvas.draw_arc(
                cx,
                cy,
                base_r * 0.64,
                base_r * 0.64,
                a2,
                a2 + 2.2,
                p.teacher,
            );
            let core_r = base_r * (0.28 + 0.08 * (phase_s * 8.0).sin().abs());
            canvas.draw_ring(cx, cy, core_r, core_r, p.fg);
        }
        TurnState::Speaking => {
            let amp = tts_level.clamp(0.0, 1.0);
            let r_core = base_r * (0.44 + 0.14 * amp);
            canvas.draw_ring(cx, cy, r_core, r_core, p.accent);
            // Harmonic voice-reactive ring modulated by XSR output energy
            let steps = 64usize;
            for i in 0..steps {
                let a = (i as f32 / steps as f32) * std::f32::consts::TAU;
                let wave = (a * 6.0 + phase_s * 10.0).sin() * 0.18 * (0.25 + amp)
                    + (a * 3.0 - phase_s * 6.0).cos() * 0.12 * (0.25 + amp);
                let r = base_r * (0.86 + 0.24 * amp + wave);
                let x = (cx + a.cos() * r).round() as isize;
                let y = (cy + a.sin() * r).round() as isize;
                canvas.set(x, y, p.assistant);
            }
            // Outer echo halo
            let halo_r = base_r * (1.05 + 0.18 * amp);
            canvas.draw_arc(
                cx,
                cy,
                halo_r,
                halo_r,
                phase_s * 1.5,
                phase_s * 1.5 + 2.5,
                p.border,
            );
            canvas.draw_arc(
                cx,
                cy,
                halo_r,
                halo_r,
                phase_s * 1.5 + std::f32::consts::PI,
                phase_s * 1.5 + std::f32::consts::PI + 2.5,
                p.border,
            );
        }
        TurnState::SoftDucking => {
            let r = base_r * (0.72 - 0.12 * (phase_s * 14.0).sin().abs());
            canvas.draw_ring(cx, cy, base_r * 0.95, base_r * 0.95, p.border);
            canvas.draw_ring(cx, cy, r, r, p.warn);
            canvas.draw_ring(cx, cy, r * 0.55, r * 0.55, p.warn);
        }
        TurnState::Interrupted => {
            canvas.draw_ring(cx, cy, base_r * 1.05, base_r * 1.05, p.danger);
            for i in 0..12 {
                let a = (i as f32 / 12.0) * std::f32::consts::TAU;
                canvas.draw_line(
                    cx + a.cos() * base_r * 0.35,
                    cy + a.sin() * base_r * 0.35,
                    cx + a.cos() * base_r * 1.08,
                    cy + a.sin() * base_r * 1.08,
                    p.danger,
                );
            }
        }
        TurnState::Muted => {
            canvas.draw_ring(cx, cy, base_r * 0.85, base_r * 0.85, p.dim);
            canvas.draw_line(
                cx - base_r * 0.7,
                cy - base_r * 0.7,
                cx + base_r * 0.7,
                cy + base_r * 0.7,
                p.danger,
            );
        }
    }

    canvas.to_lines(p.dim)
}

/// Render a high-resolution Braille centered oscilloscope with phosphor trail.
pub fn render_braille_scope(
    cols: usize,
    rows: usize,
    waveform: &[f32],
    trail: &WaveTrail,
    fg: Color,
    ghost: Color,
) -> Vec<Line<'static>> {
    let mut canvas = BrailleCanvas::new(cols.max(4), rows.max(2));
    let pw = canvas.px_width();
    let ph = canvas.px_height();
    let mid = (ph as f32) * 0.5;
    let half = (ph as f32) * 0.44;

    if waveform.is_empty() || pw == 0 {
        for x in 0..pw {
            canvas.set(x as isize, mid.round() as isize, ghost);
        }
        return canvas.to_lines(ghost);
    }

    for x in 0..pw {
        let idx = (x * waveform.len()) / pw;
        let cur = waveform[idx.min(waveform.len() - 1)].clamp(0.0, 1.0);
        let blended = trail.blended_peak(x, pw, cur).clamp(0.0, 1.0);

        let ghost_span = (blended * half).round() as isize;
        let cur_span = (cur * half).round() as isize;
        let mid_i = mid.round() as isize;

        for dy in -ghost_span..=ghost_span {
            canvas.set(x as isize, mid_i + dy, ghost);
        }
        for dy in -cur_span..=cur_span {
            canvas.set(x as isize, mid_i + dy, fg);
        }
    }

    canvas.to_lines(ghost)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::theme::ThemeKind;

    #[test]
    fn braille_orb_and_scope_render_safely_for_all_states() {
        let p = ThemeKind::Obsidian.palette();
        let states = [
            TurnState::Dormant,
            TurnState::Listening,
            TurnState::Thinking,
            TurnState::Speaking,
            TurnState::SoftDucking,
            TurnState::Interrupted,
            TurnState::Muted,
        ];
        for st in states {
            let lines = render_jarvis_orb(26, 8, st, 1.25, 0.42, 0.65, p);
            assert_eq!(lines.len(), 8);
        }
        let mut trail = WaveTrail::default();
        let wf = vec![0.1, 0.5, 0.9, 0.4, 0.2];
        trail.push(&wf);
        let scope = render_braille_scope(30, 3, &wf, &trail, p.user, p.dim);
        assert_eq!(scope.len(), 3);
    }
}
