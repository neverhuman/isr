//! Safe deterministic arithmetic evaluator & built-in tool helper utilities for `isr-runtime`.

use serde_json::{json, Value};

/// Evaluate a basic arithmetic expression (`+`, `-`, `*`, `/`, parentheses, unary minus)
/// without external dependencies or code execution.
pub fn eval_arithmetic(expr: &str) -> Result<f64, String> {
    let tokens = tokenize(expr)?;
    let mut pos = 0usize;
    let val = parse_expr(&tokens, &mut pos)?;
    if pos != tokens.len() {
        return Err(format!("unexpected trailing token at position {pos}"));
    }
    if !val.is_finite() {
        return Err("arithmetic result is not finite".to_owned());
    }
    Ok(val)
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
}

fn tokenize(input: &str) -> Result<Vec<Tok>, String> {
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            '-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            '*' => {
                out.push(Tok::Star);
                i += 1;
            }
            '/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            '(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            '0'..='9' | '.' => {
                let start = i;
                while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                let num: f64 = input[start..i]
                    .parse()
                    .map_err(|_| format!("invalid number '{}'", &input[start..i]))?;
                out.push(Tok::Num(num));
            }
            other => return Err(format!("unsupported character '{other}' in expression")),
        }
    }
    if out.is_empty() {
        return Err("empty arithmetic expression".to_owned());
    }
    Ok(out)
}

fn parse_expr(toks: &[Tok], pos: &mut usize) -> Result<f64, String> {
    let mut lhs = parse_term(toks, pos)?;
    while let Some(tok) = toks.get(*pos) {
        match tok {
            Tok::Plus => {
                *pos += 1;
                lhs += parse_term(toks, pos)?;
            }
            Tok::Minus => {
                *pos += 1;
                lhs -= parse_term(toks, pos)?;
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_term(toks: &[Tok], pos: &mut usize) -> Result<f64, String> {
    let mut lhs = parse_factor(toks, pos)?;
    while let Some(tok) = toks.get(*pos) {
        match tok {
            Tok::Star => {
                *pos += 1;
                lhs *= parse_factor(toks, pos)?;
            }
            Tok::Slash => {
                *pos += 1;
                let rhs = parse_factor(toks, pos)?;
                if rhs.abs() < 1e-12 {
                    return Err("division by zero".to_owned());
                }
                lhs /= rhs;
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_factor(toks: &[Tok], pos: &mut usize) -> Result<f64, String> {
    match toks.get(*pos) {
        Some(Tok::Minus) => {
            *pos += 1;
            Ok(-parse_factor(toks, pos)?)
        }
        Some(Tok::Plus) => {
            *pos += 1;
            parse_factor(toks, pos)
        }
        Some(Tok::Num(n)) => {
            *pos += 1;
            Ok(*n)
        }
        Some(Tok::LParen) => {
            *pos += 1;
            let v = parse_expr(toks, pos)?;
            if toks.get(*pos) != Some(&Tok::RParen) {
                return Err("missing closing parenthesis".to_owned());
            }
            *pos += 1;
            Ok(v)
        }
        _ => Err("unexpected end of expression".to_owned()),
    }
}

pub fn format_duration_spoken(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    let mut parts = Vec::new();
    if h > 0 {
        parts.push(format!("{h} {}", if h == 1 { "hour" } else { "hours" }));
    }
    if m > 0 {
        parts.push(format!("{m} {}", if m == 1 { "minute" } else { "minutes" }));
    }
    if s > 0 || parts.is_empty() {
        parts.push(format!("{s} {}", if s == 1 { "second" } else { "seconds" }));
    }
    parts.join(" ")
}

pub fn format_number_spoken(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        format!("{:.4}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    }
}

pub fn parse_watch_op(op: &str, value: Option<&Value>) -> Result<isr_state::WatchOp, String> {
    match op.trim().to_ascii_lowercase().as_str() {
        "eq" | "==" | "equals" => Ok(isr_state::WatchOp::Eq {
            value: value.cloned().unwrap_or(json!(true)),
        }),
        "gt" | ">" | "above" => {
            let threshold = value
                .and_then(isr_state::value_as_f64)
                .ok_or_else(|| "watch op 'gt' requires a numeric 'value'".to_owned())?;
            Ok(isr_state::WatchOp::Gt { threshold })
        }
        "lt" | "<" | "below" => {
            let threshold = value
                .and_then(isr_state::value_as_f64)
                .ok_or_else(|| "watch op 'lt' requires a numeric 'value'".to_owned())?;
            Ok(isr_state::WatchOp::Lt { threshold })
        }
        "contains" => {
            let needle = value
                .and_then(|v| v.as_str())
                .ok_or_else(|| "watch op 'contains' requires string 'value'".to_owned())?;
            Ok(isr_state::WatchOp::Contains {
                needle: needle.to_owned(),
            })
        }
        "changed" => Ok(isr_state::WatchOp::Changed),
        "truthy" => Ok(isr_state::WatchOp::Truthy),
        other => Err(format!("unknown watch op '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_watch_thresholds_never_arm() {
        for op in ["gt", "lt"] {
            for bad in [
                json!("NaN"),
                json!("-inf"),
                json!("1e1000"),
                json!(null),
                json!([]),
            ] {
                assert!(parse_watch_op(op, Some(&bad)).is_err());
            }
            assert_eq!(
                parse_watch_op(op, Some(&json!("1.5"))),
                parse_watch_op(op, Some(&json!(1.5)))
            );
        }
    }

    #[test]
    fn arithmetic_handles_precedence_parens_and_div_by_zero() {
        assert!((eval_arithmetic("17 * 24").expect("mul") - 408.0).abs() < 1e-9);
        assert!((eval_arithmetic("(2 + 3) * 4 - 6 / 2").expect("expr") - 17.0).abs() < 1e-9);
        assert!(eval_arithmetic("10 / 0").is_err());
    }
}
