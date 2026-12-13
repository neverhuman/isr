//! Stage S2 deterministic phonetic rescue (U1.2).
//!
//! Uses a lightweight rule-based grapheme-to-phoneme encoder and weighted
//! confusable-phone edit distance with dual-margin `(tau, delta)` abstention.
//! Strictly restricted to `Read` / `WriteReversible` commands, `<= 4` words,
//! and utterances containing at least one low-confidence ASR token.

pub const DEFAULT_PHONETIC_TAU: f32 = 1.6;
pub const DEFAULT_PHONETIC_DELTA: f32 = 0.8;

/// Coarse ARPAbet-like phoneme encoding for fast deterministic offline G2P.
pub fn text_to_phones(text: &str) -> Vec<&'static str> {
    let mut phones = Vec::new();
    for word in text.split_whitespace() {
        let lower = word.to_ascii_lowercase();
        let b = lower.as_bytes();
        let mut i = 0;
        while i < b.len() {
            let pair = if i + 1 < b.len() {
                Some(&b[i..i + 2])
            } else {
                None
            };
            if let Some(p) = pair {
                let sym = match p {
                    b"ch" => Some("CH"),
                    b"sh" => Some("SH"),
                    b"th" => Some("TH"),
                    b"ph" => Some("F"),
                    b"wh" => Some("W"),
                    b"ng" => Some("NG"),
                    b"ck" => Some("K"),
                    b"ee" | b"ea" => Some("IY"),
                    b"oo" => Some("UW"),
                    b"ai" | b"ay" => Some("EY"),
                    b"ow" | b"ou" => Some("AW"),
                    _ => None,
                };
                if let Some(s) = sym {
                    phones.push(s);
                    i += 2;
                    continue;
                }
            }
            let sym = match b[i] {
                b'a' => Some("AE"),
                b'b' => Some("B"),
                b'c' => Some("K"),
                b'd' => Some("D"),
                b'e' => Some("EH"),
                b'f' => Some("F"),
                b'g' => Some("G"),
                b'h' => Some("HH"),
                b'i' => Some("IH"),
                b'j' => Some("JH"),
                b'k' => Some("K"),
                b'l' => Some("L"),
                b'm' => Some("M"),
                b'n' => Some("N"),
                b'o' => Some("AA"),
                b'p' => Some("P"),
                b'q' => Some("K"),
                b'r' => Some("R"),
                b's' => Some("S"),
                b't' => Some("T"),
                b'u' => Some("AH"),
                b'v' => Some("V"),
                b'w' => Some("W"),
                b'x' => Some("S"),
                b'y' => Some("Y"),
                b'z' => Some("Z"),
                _ => None,
            };
            if let Some(s) = sym {
                if phones.last() != Some(&s) {
                    phones.push(s);
                }
            }
            i += 1;
        }
    }
    phones
}

fn sub_cost(a: &str, b: &str) -> f32 {
    if a == b {
        return 0.0;
    }
    let pair = if a <= b { (a, b) } else { (b, a) };
    match pair {
        ("B", "P")
        | ("D", "T")
        | ("G", "K")
        | ("F", "V")
        | ("S", "Z")
        | ("M", "N")
        | ("CH", "JH")
        | ("CH", "SH")
        | ("S", "SH")
        | ("S", "TH")
        | ("T", "TH")
        | ("D", "TH")
        | ("L", "R")
        | ("IH", "IY")
        | ("AE", "EH")
        | ("AA", "AH")
        | ("AH", "UH")
        | ("AH", "UW") => 0.35,
        _ => 1.0,
    }
}

/// Weighted edit distance over phone sequences.
pub fn weighted_phone_distance(a: &[&str], b: &[&str]) -> f32 {
    if a.is_empty() {
        return b.len() as f32;
    }
    if b.is_empty() {
        return a.len() as f32;
    }
    let mut prev: Vec<f32> = (0..=b.len()).map(|j| j as f32 * 0.85).collect();
    let mut curr = vec![0.0; b.len() + 1];
    for (i, &pa) in a.iter().enumerate() {
        curr[0] = (i + 1) as f32 * 0.85;
        for (j, &pb) in b.iter().enumerate() {
            let del = prev[j + 1] + 0.85;
            let ins = curr[j] + 0.85;
            let sub = prev[j] + sub_cost(pa, pb);
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhoneticRescueMatch {
    pub index: usize,
    pub distance: f32,
    pub margin: f32,
}

/// Select the unique best candidate under dual-margin `(tau, delta)` abstention.
pub fn select_phonetic_rescue<'a>(
    query: &str,
    candidates: impl IntoIterator<Item = (usize, &'a [&'static str])>,
    tau: f32,
    delta: f32,
) -> Option<PhoneticRescueMatch> {
    if query.split_whitespace().count() > 4 {
        return None;
    }
    let q_phones = text_to_phones(query);
    if q_phones.len() < 2 {
        return None;
    }
    let mut best: Option<(usize, f32)> = None;
    let mut second = f32::INFINITY;
    for (idx, cand_phones) in candidates {
        let d = weighted_phone_distance(&q_phones, cand_phones);
        match best {
            None => best = Some((idx, d)),
            Some((best_idx, best_d)) if idx == best_idx => {
                if d < best_d {
                    best = Some((idx, d));
                }
            }
            Some((_, best_d)) if d < best_d => {
                second = best_d;
                best = Some((idx, d));
            }
            Some(_) if d < second => {
                second = d;
            }
            _ => {}
        }
    }
    let (index, distance) = best?;
    let margin = if second.is_finite() {
        second - distance
    } else {
        tau
    };
    (distance <= tau && margin >= delta).then_some(PhoneticRescueMatch {
        index,
        distance,
        margin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phonetic_rescue_matches_confusable_words_and_abstains_on_ties() {
        let c1 = text_to_phones("timer list");
        let c2 = text_to_phones("hub health");
        let hit = select_phonetic_rescue(
            "dimer list",
            [(0, c1.as_slice()), (1, c2.as_slice())],
            DEFAULT_PHONETIC_TAU,
            DEFAULT_PHONETIC_DELTA,
        )
        .expect("should rescue dimer -> timer");
        assert_eq!(hit.index, 0);
        assert!(hit.distance < 0.5);

        // Near-tie abstains
        let t1 = text_to_phones("show bat");
        let t2 = text_to_phones("show pat");
        assert!(select_phonetic_rescue(
            "show vat",
            [(0, t1.as_slice()), (1, t2.as_slice())],
            DEFAULT_PHONETIC_TAU,
            DEFAULT_PHONETIC_DELTA,
        )
        .is_none());
    }
}
