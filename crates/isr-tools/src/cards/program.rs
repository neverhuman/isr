use super::{normalize, Status};
use serde::Deserialize;
#[path = "render.rs"]
mod render;
use render::{Predicate, Template};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    schema: String,
    id: String,
    tier: Option<String>,
    status: Option<String>,
    side_effect: Option<String>,
    confirm: Option<String>,
    #[serde(rename = "match")]
    matching: Matching,
    state: State,
    state_binding: Option<Binding>,
    #[serde(default)]
    escape_to_llm: Escape,
    render: Render,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum State {
    Binding(Binding),
    Lifecycle(String),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    reads: Vec<String>,
    #[serde(alias = "max_stale_ms")]
    max_staleness_ms: u64,
    #[serde(rename = "fallback_tool")]
    _fallback: Option<String>,
    #[serde(rename = "refresh_probe")]
    _probe: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Matching {
    #[serde(alias = "exact_phrases")]
    exact: Vec<String>,
    slot_patterns: Vec<String>,
    semantic_exemplars: Vec<String>,
    hard_negatives: Vec<String>,
    veto_tokens: Vec<String>,
    #[serde(alias = "min_cosine")]
    min_score: Option<f32>,
    min_margin: Option<f32>,
}
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Escape {
    when_any: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Render {
    variants: Vec<String>,
}

#[derive(Debug, Clone)]
pub(super) struct Program {
    pub id: String,
    pub status: Status,
    pub exact: Vec<String>,
    pub slots: Vec<String>,
    pub examples: Vec<String>,
    pub negatives: Vec<String>,
    pub initial_negatives: usize,
    pub veto: Vec<String>,
    pub min_score: f32,
    pub min_margin: f32,
    pub pending: Option<(String, String)>,
    pub readings: Vec<String>,
    pub misses: u8,
    pub clean: u8,
    pub comparisons: super::review::Comparisons,
    pub variant: usize,
    reads: Vec<String>,
    max_age: u64,
    predicates: Vec<Predicate>,
    variants: Vec<Template>,
}

fn phrases(items: Vec<String>) -> Result<Vec<String>, String> {
    if items.len() > 64 {
        return Err("too many phrases".into());
    }
    items
        .into_iter()
        .map(|s| normalize(&s).ok_or_else(|| "invalid phrase".to_owned()))
        .collect()
}

impl Program {
    pub fn compile(text: &str) -> Result<Self, String> {
        if text.len() > 65536 {
            return Err("reflex too large".into());
        }
        let spec: Spec = toml::from_str(text).map_err(|e| e.message().to_owned())?;
        if spec.schema != "isr.reflex/v1"
            || spec.id.is_empty()
            || spec.id.len() > 128
            || !spec
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            return Err("invalid reflex schema or id".into());
        }
        let (state, binding) = match (
            spec.state,
            spec.state_binding,
            spec.tier.as_deref(),
            spec.side_effect.as_deref(),
            spec.confirm.as_deref(),
            spec.status,
        ) {
            (State::Binding(b), None, Some("read_only"), None, None, Some(s)) => (s, b),
            (State::Lifecycle(s), Some(b), None, Some("read"), Some("none"), None) => (s, b),
            _ => return Err("expected unambiguous read-only reflex".into()),
        };
        let status = match state.as_str() {
            "active" | "promoted" => Status::Active,
            "shadow" | "candidate" | "proposed" => Status::Shadow,
            "demoted" | "quarantined" => Status::Quarantined,
            _ => return Err("invalid reflex lifecycle".into()),
        };
        if spec.id.starts_with("faq.mined.") && status == Status::Active {
            return Err("mined answers require independent review".into());
        }
        let m = spec.matching;
        let min_score = m.min_score.unwrap_or(0.88);
        let min_margin = m.min_margin.unwrap_or(0.12);
        let reads = binding.reads;
        if !(0.86..=1.).contains(&min_score)
            || !(0.08..=1.).contains(&min_margin)
            || !(1..=16).contains(&reads.len())
            || !(1..=300_000).contains(&binding.max_staleness_ms)
            || !(1..=8).contains(&spec.render.variants.len())
            || spec.escape_to_llm.when_any.len() > 16
            || (m.exact.is_empty() && m.semantic_exemplars.is_empty() && m.slot_patterns.is_empty())
        {
            return Err("invalid reflex limits".into());
        }
        let mut slots = Vec::new();
        for raw in m.slot_patterns {
            let Some(prefix) = raw
                .strip_suffix(" {project}")
                .or_else(|| raw.strip_suffix(" {repo}"))
            else {
                return Err("expected terminal project slot".into());
            };
            slots.push(normalize(prefix).ok_or("invalid slot prefix")?);
        }
        let mut has_slot = false;
        for (i, path) in reads.iter().enumerate() {
            if path.len() > 256
                || reads[..i].contains(path)
                || !matches!(
                    path.split('/').next(),
                    Some("host" | "system" | "proj" | "forge" | "fleet" | "attn" | "local")
                )
            {
                return Err("invalid live state path".into());
            }
            for (position, key) in path.split('/').enumerate() {
                if matches!(key, "{project}" | "{repo}")
                    && position == 1
                    && path.starts_with("proj/")
                {
                    has_slot = true;
                } else if !super::router::safe_id(key)
                    || matches!(
                        key,
                        "secret" | "secrets" | "token" | "credentials" | "password"
                    )
                {
                    return Err("invalid state path segment".into());
                }
            }
        }
        if slots.len() > 64
            || has_slot == slots.is_empty()
            || (has_slot && (!m.exact.is_empty() || !m.semantic_exemplars.is_empty()))
        {
            return Err("unbound or redundant project slot".into());
        }
        let variants = spec
            .render
            .variants
            .iter()
            .map(|s| Template::compile(s, &reads))
            .collect::<Result<_, _>>()?;
        let predicates = spec
            .escape_to_llm
            .when_any
            .iter()
            .filter(|s| *s != "any_leaf_missing")
            .map(|s| Predicate::compile(s, &reads))
            .collect::<Result<_, _>>()?;
        let negatives = phrases(m.hard_negatives)?;
        Ok(Self {
            id: spec.id,
            status,
            exact: phrases(m.exact)?,
            slots,
            examples: phrases(m.semantic_exemplars)?,
            initial_negatives: negatives.len(),
            negatives,
            veto: phrases(m.veto_tokens)?,
            min_score,
            min_margin,
            pending: None,
            readings: Vec::new(),
            misses: 0,
            clean: 0,
            comparisons: Default::default(),
            variant: 0,
            reads,
            max_age: binding.max_staleness_ms,
            predicates,
            variants,
        })
    }
    pub fn paths(&self, project: Option<&str>) -> Vec<String> {
        self.reads
            .iter()
            .map(|path| match project {
                Some(id) => path.replace("{project}", id).replace("{repo}", id),
                None => path.clone(),
            })
            .collect()
    }
}
