//! Unified `isr.instant/v1` command and answer table (N1 / U1).
//!
//! Supports full phrase grammar (`[optional]`, `(a|b)`, typed slots), scoped
//! arbitration, `SideEffectClass` fire-mode capping, confusability linting,
//! S0 exact -> S1 slot trie -> S2 phonetic rescue, and partial-utterance
//! prefix-safe matching with zero speculative writes.

use std::collections::{BTreeMap, HashMap};

use isr_core::SideEffectClass;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::grammar::{parse_phrase_patterns, GrammarTrie, PatternToken, SlotValue};
use super::lint::{lint_entries, scopes_overlap, LintEntry, LintIssue};
use super::phonetic::{
    select_phonetic_rescue, text_to_phones, DEFAULT_PHONETIC_DELTA, DEFAULT_PHONETIC_TAU,
};
use super::{normalize, router, Catalog, Program};
use crate::ReflexAction;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FireMode {
    Early,
    Endpoint,
    Confirm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowOrigin {
    User,
    Builtin,
    Plugin,
    Compiled,
}

impl RowOrigin {
    fn rank(self) -> u8 {
        match self {
            Self::User => 4,
            Self::Builtin => 3,
            Self::Plugin => 2,
            Self::Compiled => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplySpec {
    Earcon(String),
    Clip(String),
    Say(String),
    Program(String),
    None,
}

#[derive(Debug, Clone)]
pub struct InstantCommandRow {
    pub id: String,
    pub tool: String,
    pub arg_templates: BTreeMap<String, Value>,
    pub scopes: Vec<String>,
    pub fire: FireMode,
    pub side_effect: SideEffectClass,
    pub prefix_safe: bool,
    pub kws: bool,
    pub requires_owner: bool,
    pub asr_conf_min: f32,
    pub cooldown_ms: u64,
    pub origin: RowOrigin,
    pub active: bool,
    pub reply: ReplySpec,
    pub literal_phrases: Vec<String>,
    pub phone_phrases: Vec<Vec<&'static str>>,
    pub last_hit_seq: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScopedCommandMatch {
    pub command_id: String,
    pub action: ReflexAction,
    pub matched_by: &'static str,
    pub phase: &'static str,
    pub scope: String,
    pub reply: ReplySpec,
    pub shadow_only: bool,
    pub slots: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct MatchContext<'a> {
    pub active_scopes: &'a [&'a str],
    pub is_partial: bool,
    pub stable_ms: u64,
    pub asr_conf: Option<f32>,
    pub has_low_conf_word: bool,
    pub owner_verified: bool,
}

impl<'a> Default for MatchContext<'a> {
    fn default() -> Self {
        Self {
            active_scopes: &["global"],
            is_partial: false,
            stable_ms: 0,
            asr_conf: Some(1.0),
            has_low_conf_word: false,
            owner_verified: true,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    schema: String,
    #[serde(default)]
    command: Vec<CommandSpec>,
    #[serde(default)]
    answer: Vec<AnswerSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CommandSpec {
    id: String,
    phrases: Vec<String>,
    scope: Vec<String>,
    fire: String,
    action: ActionSpec,
    origin: String,
    state: String,
    #[serde(default)]
    prefix_safe: bool,
    #[serde(default)]
    kws: bool,
    #[serde(default)]
    requires_owner: Option<bool>,
    #[serde(default)]
    asr_conf_min: Option<f32>,
    #[serde(default)]
    cooldown_ms: Option<u64>,
    #[serde(default)]
    reply: Option<ReplyWire>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ActionSpec {
    tool: String,
    #[serde(default)]
    args: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplyWire {
    earcon: Option<String>,
    clip: Option<String>,
    say: Option<String>,
    program: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AnswerSpec {
    id: String,
    phrases: Vec<String>,
    #[serde(default)]
    not: Vec<String>,
    reads: Vec<ReadSpec>,
    say: SpeechSpec,
    origin: String,
    state: String,
    tests: Vec<ExampleSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadSpec {
    #[serde(rename = "as")]
    alias: String,
    path: String,
    max_age_ms: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpeechSpec {
    m: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExampleSpec {
    state: HashMap<String, Value>,
    expect: SpeechSpec,
}

fn parse_origin(raw: &str) -> Result<RowOrigin, String> {
    match raw {
        "user" => Ok(RowOrigin::User),
        "builtin" => Ok(RowOrigin::Builtin),
        "compiled" => Ok(RowOrigin::Compiled),
        s if s.starts_with("plugin:") && router::safe_id(&s[7..]) => Ok(RowOrigin::Plugin),
        _ => Err("unsupported instant row origin".into()),
    }
}

fn parse_fire_mode(raw: &str, side_effect: SideEffectClass) -> Result<FireMode, String> {
    let requested = match raw {
        "early" => FireMode::Early,
        "endpoint" => FireMode::Endpoint,
        "confirm" => FireMode::Confirm,
        _ => return Err("invalid instant fire mode".into()),
    };
    // SideEffectClass sets a hard ceiling: only Read / WriteReversible may be early.
    if requested == FireMode::Early
        && !matches!(
            side_effect,
            SideEffectClass::Read | SideEffectClass::WriteReversible
        )
    {
        return Ok(FireMode::Endpoint);
    }
    Ok(requested)
}

fn tool_side_effect(tool: &str) -> Option<SideEffectClass> {
    match tool {
        "time.now" | "timer.list" | "hub.health" | "hub.recall" | "brief.status"
        | "history.query" | "doc.diff" | "doc.preview" => Some(SideEffectClass::Read),
        "timer.set" | "timer.cancel" | "focus.start" | "doc.note" | "doc.undo"
        | "voice.set_speed" | "theme.set" => Some(SideEffectClass::WriteReversible),
        "doc.save" => Some(SideEffectClass::WriteIrreversible),
        _ => None,
    }
}

fn scope_valid(scope: &str) -> bool {
    matches!(
        scope,
        "global" | "speaking" | "approval" | "list" | "private"
    ) || scope.strip_prefix("session:").is_some_and(router::safe_id)
        || scope.strip_prefix("focus:").is_some_and(router::safe_id)
}

fn scope_specificity(scope: &str) -> u8 {
    if scope.starts_with("session:") || scope.starts_with("focus:") {
        4
    } else if matches!(scope, "approval" | "list") {
        3
    } else if matches!(scope, "speaking" | "private") {
        2
    } else {
        1
    }
}

fn parse_reply(wire: Option<ReplyWire>) -> Result<ReplySpec, String> {
    let Some(w) = wire else {
        return Ok(ReplySpec::None);
    };
    let count = usize::from(w.earcon.is_some())
        + usize::from(w.clip.is_some())
        + usize::from(w.say.is_some())
        + usize::from(w.program.is_some());
    if count > 1 {
        return Err("reply may specify at most one variant".into());
    }
    if let Some(e) = w.earcon {
        Ok(ReplySpec::Earcon(e))
    } else if let Some(c) = w.clip {
        Ok(ReplySpec::Clip(c))
    } else if let Some(s) = w.say {
        Ok(ReplySpec::Say(s))
    } else if let Some(p) = w.program {
        Ok(ReplySpec::Program(p))
    } else {
        Ok(ReplySpec::None)
    }
}

fn render_args(templates: &BTreeMap<String, Value>, slots: &BTreeMap<String, SlotValue>) -> Value {
    if templates.is_empty() && slots.is_empty() {
        return json!({});
    }
    let mut map = serde_json::Map::new();
    for (k, v) in templates {
        let rendered = match v {
            Value::String(s) => substitute_slot_value(s, slots),
            other => other.clone(),
        };
        map.insert(k.clone(), rendered);
    }
    if templates.is_empty() {
        for (name, sv) in slots {
            map.insert(name.clone(), Value::String(sv.canonical.clone()));
        }
    }
    Value::Object(map)
}

fn substitute_slot_value(tpl: &str, slots: &BTreeMap<String, SlotValue>) -> Value {
    if let Some(inner) = tpl.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        if let Some((slot, field)) = inner.split_once('.') {
            if let Some(sv) = slots.get(slot) {
                return match field {
                    "s" | "num" => sv
                        .numeric
                        .map(|n| json!(n as i64))
                        .unwrap_or_else(|| json!(sv.canonical)),
                    "spoken" => json!(sv.spoken.as_deref().unwrap_or(&sv.raw)),
                    "raw" => json!(sv.raw),
                    _ => json!(sv.canonical),
                };
            }
        } else if let Some(sv) = slots.get(inner) {
            return json!(sv.canonical);
        }
    }
    let mut out = tpl.to_owned();
    for (name, sv) in slots {
        out = out.replace(&format!("{{{name}}}"), &sv.canonical);
        out = out.replace(&format!("{{{name}.raw}}"), &sv.raw);
        out = out.replace(
            &format!("{{{name}.spoken}}"),
            sv.spoken.as_deref().unwrap_or(&sv.raw),
        );
        if let Some(n) = sv.numeric {
            out = out.replace(&format!("{{{name}.s}}"), &(n as i64).to_string());
        }
    }
    Value::String(out)
}

#[derive(Debug, Default, Clone)]
pub struct InstantCommandPlane {
    pub rows: Vec<InstantCommandRow>,
    pub exact_index: HashMap<String, Vec<usize>>,
    pub trie: GrammarTrie,
    hit_clock: u64,
}

impl InstantCommandPlane {
    pub fn lint(&self) -> Vec<LintIssue> {
        let entries: Vec<LintEntry> = self
            .rows
            .iter()
            .map(|r| LintEntry {
                id: r.id.clone(),
                phrases: r.literal_phrases.clone(),
                scopes: r.scopes.clone(),
                prefix_safe: r.prefix_safe,
                allow_kernel_override: false,
                negatives: vec![],
            })
            .collect();
        lint_entries(&entries)
    }

    pub fn lookup(
        &mut self,
        raw_phrase: &str,
        ctx: &MatchContext<'_>,
        resolve_entity: &impl Fn(&str, &str) -> Option<String>,
    ) -> Option<ScopedCommandMatch> {
        let normalized = normalize(raw_phrase)?;
        let words: Vec<&str> = normalized.split_whitespace().collect();
        if words.is_empty() {
            return None;
        }

        // S0 exact hash lookup
        let mut candidates: Vec<(usize, &'static str, usize, BTreeMap<String, SlotValue>)> =
            Vec::new();
        if let Some(indices) = self.exact_index.get(&normalized) {
            for &idx in indices {
                candidates.push((idx, "exact", words.len(), BTreeMap::new()));
            }
        }

        // S1 grammar / typed-slot trie lookup
        if candidates.is_empty() {
            for hit in self.trie.lookup(&words, resolve_entity) {
                candidates.push((hit.row_index, "grammar", hit.matched_tokens, hit.slots));
            }
        }

        // S2 phonetic rescue (strictly Read / WriteReversible, <= 4 words, low-conf word)
        if candidates.is_empty() && !ctx.is_partial && ctx.has_low_conf_word && words.len() <= 4 {
            let mut pool = Vec::new();
            for (idx, row) in self.rows.iter().enumerate() {
                if !row.active
                    || !matches!(
                        row.side_effect,
                        SideEffectClass::Read | SideEffectClass::WriteReversible
                    )
                    || !row
                        .scopes
                        .iter()
                        .any(|s| ctx.active_scopes.iter().any(|a| a == s))
                {
                    continue;
                }
                for phones in &row.phone_phrases {
                    pool.push((idx, phones.as_slice()));
                }
            }
            if let Some(rescued) = select_phonetic_rescue(
                &normalized,
                pool,
                DEFAULT_PHONETIC_TAU,
                DEFAULT_PHONETIC_DELTA,
            ) {
                candidates.push((rescued.index, "phonetic", words.len(), BTreeMap::new()));
            }
        }

        struct BestCandidate {
            key: (u8, usize, u8, u64),
            idx: usize,
            matched_by: &'static str,
            scope: String,
            slots: BTreeMap<String, SlotValue>,
            shadow_only: bool,
        }
        let mut best: Option<BestCandidate> = None;

        for (idx, matched_by, matched_tokens, slots) in candidates {
            let row = &self.rows[idx];
            if let Some(conf) = ctx.asr_conf {
                if conf < row.asr_conf_min && matched_by != "phonetic" {
                    continue;
                }
            }
            if row.requires_owner && !ctx.owner_verified {
                continue;
            }
            // Partial firing safety gate (U1.3): never speculatively write;
            // only prefix-safe Read/WriteReversible early rows after >= 60 ms stability
            // when not a strict prefix of a longer pattern.
            let mut shadow_only = !row.active;
            if ctx.is_partial {
                if row.fire != FireMode::Early
                    || !row.prefix_safe
                    || ctx.stable_ms < 60
                    || self.trie.has_longer_extension(&words)
                {
                    continue;
                }
                if row.side_effect != SideEffectClass::Read {
                    shadow_only = true;
                }
            }

            let matching_scope = row
                .scopes
                .iter()
                .filter(|s| ctx.active_scopes.iter().any(|a| a == s))
                .max_by_key(|s| scope_specificity(s))?;

            let key = (
                scope_specificity(matching_scope),
                matched_tokens,
                row.origin.rank(),
                row.last_hit_seq,
            );
            let take = best.as_ref().is_none_or(|b| key > b.key);
            if take {
                best = Some(BestCandidate {
                    key,
                    idx,
                    matched_by,
                    scope: matching_scope.clone(),
                    slots,
                    shadow_only,
                });
            }
        }

        let BestCandidate {
            idx,
            matched_by,
            scope,
            slots,
            shadow_only,
            ..
        } = best?;
        self.hit_clock = self.hit_clock.saturating_add(1);
        self.rows[idx].last_hit_seq = self.hit_clock;
        let row = &self.rows[idx];
        let args = render_args(&row.arg_templates, &slots);
        let reply = match &row.reply {
            ReplySpec::Say(tpl) => match substitute_slot_value(tpl, &slots) {
                Value::String(s) => ReplySpec::Say(s),
                other => ReplySpec::Say(other.to_string()),
            },
            other => other.clone(),
        };
        let slot_map = slots.into_iter().map(|(k, v)| (k, v.canonical)).collect();
        let phase = if ctx.is_partial {
            "partial"
        } else if ctx.active_scopes.contains(&"speaking") {
            "speaking"
        } else {
            "endpoint"
        };
        Some(ScopedCommandMatch {
            command_id: row.id.clone(),
            action: ReflexAction {
                tool_name: row.tool.clone(),
                args,
                confidence: if matched_by == "phonetic" { 0.85 } else { 1.0 },
                matched_rule: match matched_by {
                    "exact" => "instant.literal",
                    "grammar" => "instant.grammar",
                    _ => "instant.phonetic",
                },
            },
            matched_by,
            phase,
            scope,
            reply,
            shadow_only,
            slots: slot_map,
        })
    }

    pub fn kws_phrases(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for row in &self.rows {
            if row.active && row.kws {
                for phrase in &row.literal_phrases {
                    out.push((row.id.clone(), phrase.clone()));
                }
            }
        }
        out
    }
}

impl Catalog {
    pub fn command(&self, phrase: &str) -> Option<ReflexAction> {
        if let Some(action) = self.commands.get(&normalize(phrase)?) {
            return Some(action.clone());
        }
        let mut plane = self.instant_plane.clone();
        plane
            .lookup(phrase, &MatchContext::default(), &|_, _| None)
            .filter(|m| !m.shadow_only)
            .map(|m| m.action)
    }

    pub fn match_command_scoped(
        &mut self,
        phrase: &str,
        ctx: &MatchContext<'_>,
        resolve_entity: &impl Fn(&str, &str) -> Option<String>,
    ) -> Option<ScopedCommandMatch> {
        self.instant_plane.lookup(phrase, ctx, resolve_entity)
    }

    pub fn instant_lint_issues(&self) -> Vec<LintIssue> {
        self.instant_plane.lint()
    }

    pub fn kws_phrases(&self) -> Vec<(String, String)> {
        self.instant_plane.kws_phrases()
    }

    pub(super) fn add_instant(&mut self, text: &str) -> Result<(), String> {
        let table: Table = toml::from_str(text).map_err(|e| e.message().to_owned())?;
        if table.schema != "isr.instant/v1"
            || !(1..=512).contains(&(table.command.len() + table.answer.len()))
        {
            return Err("invalid instant table".into());
        }
        let mut next = self.clone();
        for c in table.command {
            let origin = parse_origin(&c.origin)?;
            let active = match c.state.as_str() {
                "active" => true,
                "shadow" => false,
                "disabled" => continue,
                _ => return Err("invalid instant command state".into()),
            };
            let side_effect =
                tool_side_effect(&c.action.tool).ok_or("unsupported instant command tool")?;
            let fire = parse_fire_mode(&c.fire, side_effect)?;
            if fire == FireMode::Early && !c.prefix_safe {
                return Err("early fire requires prefix_safe = true".into());
            }
            if c.scope.is_empty()
                || !c.scope.iter().all(|s| scope_valid(s))
                || !(1..=64).contains(&c.phrases.len())
                || !router::safe_id(&c.id)
                || next.ids.contains_key(&c.id)
                || next.instant_plane.rows.iter().any(|r| r.id == c.id)
            {
                return Err("unsupported or duplicate instant command".into());
            }
            let reply = parse_reply(c.reply)?;
            let requires_owner = c
                .requires_owner
                .unwrap_or(!matches!(side_effect, SideEffectClass::Read));
            let asr_conf_min = c.asr_conf_min.unwrap_or(0.70).clamp(0.5, 1.0);
            let cooldown_ms = c.cooldown_ms.unwrap_or(0);

            let row_idx = next.instant_plane.rows.len();
            let mut literal_phrases = Vec::new();
            let mut phone_phrases = Vec::new();
            let mut patterns = Vec::new();
            for raw_phrase in &c.phrases {
                let compiled = parse_phrase_patterns(raw_phrase)?;
                for pat in compiled {
                    if !pat.has_slots {
                        let lit = pat
                            .tokens
                            .iter()
                            .map(|t| match t {
                                PatternToken::Literal(w) => w.as_str(),
                                PatternToken::Slot { .. } => unreachable!(),
                            })
                            .collect::<Vec<_>>()
                            .join(" ");
                        if router::reserved(&lit)
                            || crate::match_reflex(&lit).is_some()
                            || next.index.occupied(&lit)
                        {
                            return Err("command phrase collision".into());
                        }
                        if let Some(existing) = next.instant_plane.exact_index.get(&lit) {
                            if existing.iter().any(|&i| {
                                scopes_overlap(&next.instant_plane.rows[i].scopes, &c.scope)
                            }) {
                                return Err("command phrase collision".into());
                            }
                        }
                        phone_phrases.push(text_to_phones(&lit));
                        literal_phrases.push(lit);
                    }
                    patterns.push(pat);
                }
            }

            let is_simple_global_literal = active
                && c.scope == ["global"]
                && c.action.args.is_empty()
                && patterns.iter().all(|p| !p.has_slots);

            let row = InstantCommandRow {
                id: c.id.clone(),
                tool: c.action.tool.clone(),
                arg_templates: c.action.args,
                scopes: c.scope,
                fire,
                side_effect,
                prefix_safe: c.prefix_safe,
                kws: c.kws,
                requires_owner,
                asr_conf_min,
                cooldown_ms,
                origin,
                active,
                reply,
                literal_phrases: literal_phrases.clone(),
                phone_phrases,
                last_hit_seq: 0,
            };

            for lit in &literal_phrases {
                next.instant_plane
                    .exact_index
                    .entry(lit.clone())
                    .or_default()
                    .push(row_idx);
                if is_simple_global_literal {
                    let action = ReflexAction {
                        tool_name: row.tool.clone(),
                        args: json!({}),
                        confidence: 1.0,
                        matched_rule: "instant.literal",
                    };
                    if next.commands.insert(lit.clone(), action).is_some() {
                        return Err("command phrase collision".into());
                    }
                }
            }
            for pat in &patterns {
                next.instant_plane.trie.insert(&pat.tokens, row_idx);
            }
            next.instant_plane.rows.push(row);
        }

        // Run confusability lint before committing the catalog swap.
        let issues = next.instant_plane.lint();
        if let Some(first) = issues.first() {
            return Err(format!(
                "instant lint failed ({}): {}",
                first.code, first.detail
            ));
        }

        for a in table.answer {
            next.insert(a.compile()?)?;
        }
        *self = next;
        Ok(())
    }
}

impl AnswerSpec {
    fn compile(self) -> Result<Program, String> {
        if self.origin != "user"
            || !matches!(self.state.as_str(), "active" | "shadow")
            || !(1..=32).contains(&self.tests.len())
            || self.reads.len() != 1
            || self.id.starts_with("faq.mined.")
        {
            return Err("unsupported instant answer".into());
        }
        let read = &self.reads[0];
        let field = format!("{{{}}}", read.alias);
        if !router::safe_id(&read.alias)
            || !self.say.m.contains(&field)
            || self.say.m.replace(&field, "").contains(['{', '}'])
            || self.say.m.to_lowercase().contains("watt")
        {
            return Err("invalid instant answer field or unit".into());
        }
        let key = read.path.rsplit('/').next().ok_or("missing state key")?;
        let template = self.say.m.replace(&field, &format!("{{{{{key}}}}}"));
        let doc = json!({
            "schema": "isr.reflex/v1",
            "id": self.id,
            "tier": "read_only",
            "status": self.state,
            "match": { "exact": self.phrases, "hard_negatives": self.not },
            "state": { "reads": [read.path], "max_staleness_ms": read.max_age_ms },
            "render": { "variants": [template] }
        });
        let program = Program::compile(&toml::to_string(&doc).map_err(|e| e.to_string())?)?;
        let paths = program.paths(None);
        for example in self.tests {
            let output = program.render(&paths, |path| {
                example.state.get(path).cloned().map(|v| (v, 0))
            });
            if output.as_deref() != Some(&example.expect.m) {
                return Err("instant example failed".into());
            }
        }
        Ok(program)
    }
}
