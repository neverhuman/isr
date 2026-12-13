use super::Program;
use serde_json::Value;

#[derive(Debug, Clone)]
pub(super) struct Predicate {
    index: usize,
    op: String,
    limit: f64,
}
impl Predicate {
    pub fn compile(s: &str, reads: &[String]) -> Result<Self, String> {
        let parts = s.split_whitespace().collect::<Vec<_>>();
        let [path, op, limit] = parts.as_slice() else {
            return Err("invalid predicate".into());
        };
        let index = reads
            .iter()
            .position(|p| p == path)
            .ok_or("predicate must use bound leaf")?;
        let limit = limit.parse::<f64>().map_err(|_| "invalid number")?;
        if !limit.is_finite() || !matches!(*op, ">" | ">=" | "<" | "<=" | "==" | "!=") {
            return Err("invalid comparison".into());
        }
        Ok(Self {
            index,
            op: op.to_string(),
            limit,
        })
    }
    fn fires(&self, values: &[Value]) -> bool {
        let Some(v) = values[self.index].as_f64() else {
            return true;
        };
        match self.op.as_str() {
            ">" => v > self.limit,
            ">=" => v >= self.limit,
            "<" => v < self.limit,
            "<=" => v <= self.limit,
            "==" => v == self.limit,
            _ => v != self.limit,
        }
    }
}

#[derive(Debug, Clone)]
enum Part {
    Text(String),
    Field(usize, Option<usize>),
}
#[derive(Debug, Clone)]
pub(super) struct Template {
    measured: Vec<Part>,
    modeled: Option<Vec<Part>>,
}

fn parts(mut s: &str, reads: &[String]) -> Result<Vec<Part>, String> {
    let mut out = Vec::new();
    while let Some((literal, rest)) = s.split_once("{{") {
        if literal.contains(['{', '}']) {
            return Err("malformed variant".into());
        }
        out.push(Part::Text(literal.to_owned()));
        let (field, remaining) = rest.split_once("}}").ok_or("unterminated field")?;
        let (name, precision) = if let Some((name, f)) = field
            .trim()
            .split_once(":.")
            .or_else(|| field.split_once('|'))
        {
            let n = f
                .strip_suffix('f')
                .unwrap_or(f)
                .parse::<usize>()
                .map_err(|_| "invalid precision")?;
            if n > 3 {
                return Err("unsupported precision".into());
            }
            (name, Some(n))
        } else {
            (field.trim(), None)
        };
        let mut candidates = reads
            .iter()
            .enumerate()
            .filter(|(_, p)| p.rsplit('/').next() == Some(name) || p.replace('/', ".") == name);
        let index = candidates.next().ok_or("unbound render field")?.0;
        if candidates.next().is_some() {
            return Err("ambiguous render field".into());
        }
        out.push(Part::Field(index, precision));
        s = remaining;
    }
    if out.is_empty() || s.contains(['{', '}']) {
        return Err("variant needs a live field".into());
    }
    out.push(Part::Text(s.to_owned()));
    Ok(out)
}

impl Template {
    pub fn compile(s: &str, reads: &[String]) -> Result<Self, String> {
        if s.len() > 1024 || s.contains(char::is_control) {
            return Err("invalid variant".into());
        }
        let (main, alternative) =
            if let Some(body) = s.strip_prefix("{{#if host.power.provenance == 'measured'}}") {
                if !reads.iter().any(|s| s == "host/power/provenance") {
                    return Err("missing provenance".into());
                }
                let (yes, no) = body
                    .strip_suffix("{{/if}}")
                    .and_then(|s| s.split_once("{{else}}"))
                    .ok_or("invalid power conditional")?;
                (yes, Some(parts(no, reads)?))
            } else {
                (s, None)
            };
        Ok(Self {
            measured: parts(main, reads)?,
            modeled: alternative,
        })
    }
    fn apply(&self, values: &[Value], modeled: bool) -> Option<String> {
        let mut text = String::new();
        if modeled && self.modeled.is_none() {
            text.push_str("Estimated. ");
        }
        let parts = if modeled {
            self.modeled.as_ref().unwrap_or(&self.measured)
        } else {
            &self.measured
        };
        for part in parts {
            match part {
                Part::Text(lit) => text.push_str(lit),
                Part::Field(i, Some(n)) => {
                    text.push_str(&format!("{:.*}", *n, values[*i].as_f64()?))
                }
                Part::Field(i, None) => match &values[*i] {
                    Value::Number(n) => text.push_str(&n.to_string()),
                    Value::Bool(v) => text.push_str(if *v { "yes" } else { "no" }),
                    Value::String(s)
                        if s.len() <= 100 && !s.is_empty() && !s.contains(char::is_control) =>
                    {
                        text.push_str(s)
                    }
                    _ => return None,
                },
            }
        }
        (text.len() <= 512).then_some(text)
    }
}

impl Program {
    pub fn render(
        &self,
        paths: &[String],
        read: impl Fn(&str) -> Option<(Value, u64)>,
    ) -> Option<String> {
        let values = paths
            .iter()
            .map(|p| {
                read(p)
                    .filter(|(_, age)| *age <= self.max_age)
                    .map(|(v, _)| v)
                    .unwrap_or(Value::Null)
            })
            .collect::<Vec<_>>();
        let power = |key: &str| {
            paths
                .iter()
                .position(|p| p.strip_prefix("host/power/") == Some(key))
                .map(|i| &values[i])
        };
        let mut modeled = false;
        if let Some(watts) = power("process_watts") {
            let provenance = power("provenance").and_then(Value::as_str);
            if let Some(cpu) = power("cpu_pct") {
                if !(0.0..=65.).contains(&cpu.as_f64()?) {
                    return None;
                }
            }
            if let Some(rss) = power("rss_mb") {
                if rss.as_f64()? < 0.0 {
                    return None;
                }
            }
            if let Some(duty) = power("sleep_duty_pct") {
                if !(0.0..=100.).contains(&duty.as_f64()?) {
                    return None;
                }
            }
            if watts.is_null() || !matches!(provenance, Some("measured" | "modeled")) {
                let cpu = power("cpu_pct")?.as_f64()?;
                let rss = power("rss_mb")?.as_f64()?;
                return Some(format!(
                    "Wattage unavailable. {cpu:.0} percent CPU and {rss:.0} megabytes of memory."
                ));
            }
            if !(0.0..=35.).contains(&watts.as_f64()?) {
                return None;
            }
            modeled = provenance == Some("modeled");
        }
        if values.iter().any(Value::is_null) || self.predicates.iter().any(|p| p.fires(&values)) {
            return None;
        }
        self.variants[self.variant % self.variants.len()].apply(&values, modeled)
    }
}
