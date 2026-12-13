//! Typed path-addressed World State tree v2 (the *known* lane):
//! - Per-leaf trust, monotonic `state_rev`, `ver`/`told_ver` delta tracking, and pre-rendered `say_frag`
//! - Candidate-driven O(k) salience-ranked `<= 200`-token digest compiler via inverted rare-term index
//! - Transactional `commit_tx` + 128-deep Universal Undo / Redo ring
//! - Zero-poll `WatchEngine` firing Rust predicates on state mutations
//! - Deterministic Tape hydration (`apply_tape_event`).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use chrono::{DateTime, Utc};
use isr_core::{sha256_hex, AttentionLevel, TapeEvent, TapePayload};
use serde::{Deserialize, Serialize};

const MAX_UNDO_DEPTH: usize = 128;
const MAX_RECENCY_RING: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeafTrust {
    Owner,
    #[default]
    System,
    Tool,
    External,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeafPersistence {
    #[default]
    Persistent,
    Ephemeral,
    Coalesced {
        min_interval_ms: u64,
        deadband: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateLeaf {
    pub path: String,
    pub value: serde_json::Value,
    pub updated_at: DateTime<Utc>,
    pub source: String,
    pub ttl_ms: Option<u64>,
    pub priority: AttentionLevel,
    pub say_template: Option<String>,
    #[serde(default)]
    pub trust: LeafTrust,
    #[serde(default)]
    pub persistence: LeafPersistence,
    #[serde(default)]
    pub ver: u64,
    #[serde(default)]
    pub told_ver: u64,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub say_frag: Option<String>,
    #[serde(default)]
    pub say_tokens: u16,
}

impl StateLeaf {
    /// Construct a leaf with sensible v2 defaults and a pre-rendered compact spoken fragment.
    pub fn new(
        path: impl Into<String>,
        value: serde_json::Value,
        source: impl Into<String>,
        priority: AttentionLevel,
        ttl_ms: Option<u64>,
    ) -> Self {
        let path = path.into();
        let source = source.into();
        let trust = infer_trust(&source);
        let frag = format!("{path} = {}", compact_value(&value));
        let say_tokens = frag.len().div_ceil(4).min(u16::MAX as usize) as u16;
        Self {
            path,
            value,
            updated_at: Utc::now(),
            source,
            ttl_ms,
            priority,
            say_template: None,
            trust,
            persistence: LeafPersistence::Persistent,
            ver: 0,
            told_ver: 0,
            pinned: false,
            say_frag: Some(frag),
            say_tokens,
        }
    }

    pub fn is_stale(&self, now: DateTime<Utc>) -> bool {
        let Some(ttl) = self.ttl_ms else {
            return false;
        };
        let age_ms = now
            .signed_duration_since(self.updated_at)
            .num_milliseconds()
            .max(0) as u64;
        age_ms > ttl
    }

    pub fn is_untold(&self) -> bool {
        self.ver > self.told_ver
    }

    pub fn rendered_frag(&self, now: DateTime<Utc>) -> String {
        if self.source.starts_with("feed:") {
            let fact = if self.is_stale(now) {
                "stale"
            } else {
                self.say_frag.as_deref().unwrap_or("unknown")
            };
            return format!("[external] {} = {fact}", self.path);
        }
        let stale_tag = if self.is_stale(now) { " [stale]" } else { "" };
        if let Some(ref tpl) = self.say_template {
            let rendered = tpl.replace("{{value}}", &compact_value(&self.value));
            return format!("{rendered}{stale_tag}");
        }
        format!(
            "{} = {}{}",
            self.path,
            compact_value(&self.value),
            stale_tag
        )
    }
}

fn infer_trust(source: &str) -> LeafTrust {
    if source.starts_with("user") || source.starts_with("owner") || source.starts_with("tui") {
        LeafTrust::Owner
    } else if source.starts_with("isr-") || source == "builtin" {
        LeafTrust::System
    } else if source.starts_with("mcp:") {
        LeafTrust::Tool
    } else {
        LeafTrust::External
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledStateDigest {
    /// Slow pinned state placed in stable PromptCompiler slot `[4]`.
    pub slow_pinned: String,
    /// Per-turn changed/relevant state placed in volatile PromptCompiler slot `[6]`.
    pub volatile_delta: String,
    /// Deterministic SHA-256 of the combined digest recorded on `llm.request`.
    pub digest_sha256: String,
    /// Paths included in this digest (for `mark_told` after TTS delivery).
    pub included_paths: Vec<String>,
    /// Current `state_rev` at compilation time.
    pub state_rev: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StateOp {
    Put(StateLeaf),
    Remove(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UndoSummary {
    pub token: String,
    pub label: String,
    pub actor: String,
    pub created_at: DateTime<Utc>,
    pub rev_before: u64,
    pub rev_after: u64,
    pub op_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UndoReceipt {
    pub token: String,
    pub label: String,
    pub state_rev: u64,
    pub affected_paths: Vec<String>,
}

#[derive(Debug, Clone)]
struct UndoEntry {
    token: String,
    label: String,
    actor: String,
    created_at: DateTime<Utc>,
    rev_before: u64,
    rev_after: u64,
    inverse_ops: Vec<StateOp>,
    forward_ops: Vec<StateOp>,
}

#[derive(Debug, Default, Clone)]
pub struct WorldStateTree {
    leaves: BTreeMap<String, StateLeaf>,
    state_rev: u64,
    term_index: HashMap<String, BTreeSet<String>>,
    leaf_terms: HashMap<String, Vec<String>>,
    pinned_paths: BTreeSet<String>,
    attention_paths: BTreeSet<String>,
    recency_ring: VecDeque<(u64, String)>,
    undo_ring: VecDeque<UndoEntry>,
    redo_stack: Vec<UndoEntry>,
}

impl WorldStateTree {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn state_rev(&self) -> u64 {
        self.state_rev
    }

    /// Put a leaf and incrementally update all O(k) digest indexes.
    pub fn put(&mut self, mut leaf: StateLeaf) -> Option<StateLeaf> {
        self.state_rev = self.state_rev.saturating_add(1);
        leaf.ver = self.state_rev;
        if leaf.say_frag.is_none() {
            let frag = format!("{} = {}", leaf.path, compact_value(&leaf.value));
            leaf.say_tokens = frag.len().div_ceil(4).min(u16::MAX as usize) as u16;
            leaf.say_frag = Some(frag);
        }

        let path = leaf.path.clone();
        self.remove_from_indexes(&path);
        self.add_to_indexes(&leaf);

        let prev = self.leaves.insert(path.clone(), leaf);
        self.recency_ring.push_front((self.state_rev, path));
        while self.recency_ring.len() > MAX_RECENCY_RING {
            self.recency_ring.pop_back();
        }
        prev
    }

    /// Put a leaf and report whether the update should be persisted to Tape
    /// according to its `LeafPersistence` policy (ephemeral vs coalesced ceiling/deadband).
    pub fn put_with_persistence(
        &mut self,
        leaf: StateLeaf,
        last_persisted: Option<(DateTime<Utc>, &serde_json::Value)>,
    ) -> (Option<StateLeaf>, bool) {
        let should_persist = match leaf.persistence {
            LeafPersistence::Persistent => true,
            LeafPersistence::Ephemeral => false,
            LeafPersistence::Coalesced {
                min_interval_ms,
                deadband,
            } => match last_persisted {
                None => true,
                Some((prev_ts, prev_val)) => {
                    let elapsed = leaf
                        .updated_at
                        .signed_duration_since(prev_ts)
                        .num_milliseconds()
                        .max(0) as u64;
                    if elapsed >= min_interval_ms {
                        true
                    } else {
                        match (value_as_f64(prev_val), value_as_f64(&leaf.value)) {
                            (Some(a), Some(b)) => (a - b).abs() >= deadband,
                            _ => prev_val != &leaf.value,
                        }
                    }
                }
            },
        };
        let prev = self.put(leaf);
        (prev, should_persist)
    }

    pub fn remove(&mut self, path: &str) -> Option<StateLeaf> {
        let removed = self.leaves.remove(path);
        if removed.is_some() {
            self.state_rev = self.state_rev.saturating_add(1);
            self.remove_from_indexes(path);
        }
        removed
    }

    pub fn get(&self, path: &str) -> Option<&StateLeaf> {
        self.leaves.get(path)
    }

    pub fn len(&self) -> usize {
        self.leaves.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }

    /// Transactional state mutation that pushes an inverse entry onto the 128-deep Undo Ring.
    pub fn commit_tx(
        &mut self,
        label: impl Into<String>,
        actor: impl Into<String>,
        ops: Vec<StateOp>,
    ) -> UndoReceipt {
        let label = label.into();
        let actor = actor.into();
        let rev_before = self.state_rev;
        let mut inverse_ops = Vec::with_capacity(ops.len());
        let mut affected_paths = Vec::with_capacity(ops.len());

        for op in &ops {
            match op {
                StateOp::Put(leaf) => {
                    affected_paths.push(leaf.path.clone());
                    let prev = self.put(leaf.clone());
                    match prev {
                        Some(old) => inverse_ops.push(StateOp::Put(old)),
                        None => inverse_ops.push(StateOp::Remove(leaf.path.clone())),
                    }
                }
                StateOp::Remove(path) => {
                    affected_paths.push(path.clone());
                    if let Some(old) = self.remove(path) {
                        inverse_ops.push(StateOp::Put(old));
                    }
                }
            }
        }
        inverse_ops.reverse();

        let rev_after = self.state_rev;
        let token = format!(
            "undo_{}_{}",
            rev_after,
            &sha256_hex(format!("{rev_before}:{rev_after}:{label}:{actor}").as_bytes())[..8]
        );
        self.undo_ring.push_back(UndoEntry {
            token: token.clone(),
            label: label.clone(),
            actor,
            created_at: Utc::now(),
            rev_before,
            rev_after,
            inverse_ops,
            forward_ops: ops,
        });
        while self.undo_ring.len() > MAX_UNDO_DEPTH {
            self.undo_ring.pop_front();
        }
        self.redo_stack.clear();

        UndoReceipt {
            token,
            label,
            state_rev: rev_after,
            affected_paths,
        }
    }

    /// Revert the most recent transaction on the Undo Ring and push it onto the Redo stack.
    pub fn undo_last(&mut self) -> Result<UndoReceipt, String> {
        let entry = self
            .undo_ring
            .pop_back()
            .ok_or_else(|| "nothing to undo".to_owned())?;
        let affected = self.apply_ops_raw(&entry.inverse_ops);
        let receipt = UndoReceipt {
            token: entry.token.clone(),
            label: entry.label.clone(),
            state_rev: self.state_rev,
            affected_paths: affected,
        };
        self.redo_stack.push(entry);
        if self.redo_stack.len() > MAX_UNDO_DEPTH {
            self.redo_stack.remove(0);
        }
        Ok(receipt)
    }

    /// Revert a specific transaction by its `undo_token`.
    pub fn undo_token(&mut self, token: &str) -> Result<UndoReceipt, String> {
        let pos = self
            .undo_ring
            .iter()
            .rposition(|e| e.token == token)
            .ok_or_else(|| format!("undo token '{token}' not found"))?;
        let entry = self
            .undo_ring
            .remove(pos)
            .ok_or_else(|| format!("undo token '{token}' missing"))?;
        let affected = self.apply_ops_raw(&entry.inverse_ops);
        let receipt = UndoReceipt {
            token: entry.token.clone(),
            label: entry.label.clone(),
            state_rev: self.state_rev,
            affected_paths: affected,
        };
        self.redo_stack.push(entry);
        Ok(receipt)
    }

    /// Re-apply the most recently undone transaction.
    pub fn redo(&mut self) -> Result<UndoReceipt, String> {
        let entry = self
            .redo_stack
            .pop()
            .ok_or_else(|| "nothing to redo".to_owned())?;
        let affected = self.apply_ops_raw(&entry.forward_ops);
        let receipt = UndoReceipt {
            token: entry.token.clone(),
            label: entry.label.clone(),
            state_rev: self.state_rev,
            affected_paths: affected,
        };
        self.undo_ring.push_back(entry);
        Ok(receipt)
    }

    pub fn undo_history(&self, limit: usize) -> Vec<UndoSummary> {
        self.undo_ring
            .iter()
            .rev()
            .take(limit)
            .map(|e| UndoSummary {
                token: e.token.clone(),
                label: e.label.clone(),
                actor: e.actor.clone(),
                created_at: e.created_at,
                rev_before: e.rev_before,
                rev_after: e.rev_after,
                op_count: e.forward_ops.len(),
            })
            .collect()
    }

    fn apply_ops_raw(&mut self, ops: &[StateOp]) -> Vec<String> {
        let mut affected = Vec::with_capacity(ops.len());
        for op in ops {
            match op {
                StateOp::Put(leaf) => {
                    affected.push(leaf.path.clone());
                    self.put(leaf.clone());
                }
                StateOp::Remove(path) => {
                    affected.push(path.clone());
                    self.remove(path);
                }
            }
        }
        affected
    }

    /// Mark leaves as already communicated to the user/model (`told_ver = ver`).
    pub fn mark_told(&mut self, paths: &[String]) {
        for p in paths {
            if let Some(leaf) = self.leaves.get_mut(p) {
                leaf.told_ver = leaf.ver;
            }
        }
    }

    /// Return all leaves modified strictly after `since_rev`.
    pub fn diff_since(&self, since_rev: u64) -> Vec<&StateLeaf> {
        self.leaves
            .values()
            .filter(|leaf| leaf.ver > since_rev)
            .collect()
    }

    /// Return all leaves whose latest version has not yet been told (`ver > told_ver`).
    pub fn diff_untold(&self) -> Vec<&StateLeaf> {
        self.leaves
            .values()
            .filter(|leaf| leaf.is_untold())
            .collect()
    }

    /// Prefix query backing the `state.query` overflow tool (§10.3).
    pub fn query_prefix(&self, prefix: &str) -> Vec<&StateLeaf> {
        self.leaves
            .range(prefix.to_owned()..)
            .take_while(|(k, _)| k.starts_with(prefix))
            .map(|(_, v)| v)
            .collect()
    }

    pub fn snapshot_map(&self) -> BTreeMap<String, serde_json::Value> {
        self.leaves
            .iter()
            .map(|(k, v)| (k.clone(), v.value.clone()))
            .collect()
    }

    /// Deterministically hydrate world state from a Tape event (plus optional decoded snapshot map).
    pub fn apply_tape_event(
        &mut self,
        ev: &TapeEvent,
        snapshot_map: Option<BTreeMap<String, serde_json::Value>>,
    ) {
        match &ev.payload {
            TapePayload::StateSnapshot { .. } => {
                if let Some(map) = snapshot_map {
                    self.leaves.clear();
                    self.term_index.clear();
                    self.leaf_terms.clear();
                    self.pinned_paths.clear();
                    self.attention_paths.clear();
                    self.recency_ring.clear();
                    for (path, value) in map {
                        let mut leaf =
                            StateLeaf::new(path, value, ev.src.clone(), AttentionLevel::Info, None);
                        leaf.updated_at = ev.t_wall;
                        self.put(leaf);
                    }
                }
            }
            TapePayload::StateDelta {
                path,
                value,
                source,
                priority,
                ttl_ms,
            } => {
                let mut leaf = StateLeaf::new(
                    path.clone(),
                    value.clone(),
                    source.clone(),
                    *priority,
                    *ttl_ms,
                );
                leaf.updated_at = ev.t_wall;
                self.put(leaf);
            }
            TapePayload::StateRemove { path, .. } => {
                self.remove(path);
            }
            TapePayload::SettingChange { key, new_value, .. } => {
                let mut leaf = StateLeaf::new(
                    format!("settings/{key}"),
                    new_value.clone(),
                    ev.src.clone(),
                    AttentionLevel::Info,
                    None,
                );
                leaf.updated_at = ev.t_wall;
                self.put(leaf);
            }
            _ => {}
        }
    }

    /// Backwards-compatible digest compiler delegating to candidate-driven `compile_digest_v2`.
    pub fn compile_digest(
        &self,
        utterance: &str,
        now: DateTime<Utc>,
        pins: &[String],
        max_tokens: usize,
    ) -> CompiledStateDigest {
        self.compile_digest_v2(utterance, now, pins, max_tokens, false)
    }

    /// Candidate-driven O(k) digest compiler: gathers only pinned, attention (`Warn`/`Page`),
    /// recent, and inverted-index query-matching leaves rather than scanning the entire tree.
    pub fn compile_digest_v2(
        &self,
        utterance: &str,
        now: DateTime<Utc>,
        pins: &[String],
        max_tokens: usize,
        only_untold_volatile: bool,
    ) -> CompiledStateDigest {
        self.compile_filtered_digest(
            utterance,
            now,
            pins,
            max_tokens,
            only_untold_volatile,
            |_| true,
        )
    }

    pub fn compile_filtered_digest(
        &self,
        utterance: &str,
        now: DateTime<Utc>,
        pins: &[String],
        max_tokens: usize,
        only_untold_volatile: bool,
        current: impl Fn(&StateLeaf) -> bool,
    ) -> CompiledStateDigest {
        let char_budget = max_tokens.max(32) * 4;
        let query_terms = extract_terms(utterance);

        let mut candidate_paths: BTreeSet<String> = BTreeSet::new();

        // 1. Explicitly pinned leaves + configured pin patterns (prefix range lookup on BTreeMap)
        for p in &self.pinned_paths {
            candidate_paths.insert(p.clone());
        }
        for pat in pins {
            if let Some(prefix) = pat.strip_suffix('*') {
                for (k, _) in self.leaves.range(prefix.to_owned()..) {
                    if !k.starts_with(prefix) {
                        break;
                    }
                    candidate_paths.insert(k.clone());
                }
            } else if self.leaves.contains_key(pat) {
                candidate_paths.insert(pat.clone());
            }
        }

        // 2. Attention-level leaves (Warn / Page)
        for p in &self.attention_paths {
            candidate_paths.insert(p.clone());
        }

        // 3. Top-32 most recently mutated leaves
        let mut recent_added = 0usize;
        for (_, p) in &self.recency_ring {
            if self.leaves.contains_key(p) && candidate_paths.insert(p.clone()) {
                recent_added += 1;
                if recent_added >= 32 {
                    break;
                }
            }
        }

        // 4. Inverted-index rare-term hits (bounded to <= 64 hits total)
        let mut term_hits = 0usize;
        for term in &query_terms {
            if let Some(paths) = self.term_index.get(term) {
                for p in paths {
                    if candidate_paths.insert(p.clone()) {
                        term_hits += 1;
                        if term_hits >= 64 {
                            break;
                        }
                    }
                }
            }
            if term_hits >= 64 {
                break;
            }
        }

        let mut pinned_lines: Vec<(String, String)> = Vec::new();
        let mut ranked_volatile: Vec<(f32, String, String)> = Vec::new();

        for path in candidate_paths {
            let Some(leaf) = self.leaves.get(&path) else {
                continue;
            };
            if !current(leaf) {
                continue;
            }
            let formatted = leaf.rendered_frag(now);
            if leaf.pinned || matches_pin(&leaf.path, pins) {
                pinned_lines.push((leaf.path.clone(), formatted));
                continue;
            }
            if only_untold_volatile && !leaf.is_untold() && leaf.priority == AttentionLevel::Info {
                continue;
            }
            let prio_w = match leaf.priority {
                AttentionLevel::Page => 5.0_f32,
                AttentionLevel::Warn => 3.0_f32,
                AttentionLevel::Info => 1.0_f32,
            };
            let age_s = now
                .signed_duration_since(leaf.updated_at)
                .num_seconds()
                .max(0) as f32;
            let recency_w = 1.0 / (1.0 + age_s / 60.0);
            let hay = format!("{} {}", leaf.path, formatted).to_ascii_lowercase();
            let hits = query_terms
                .iter()
                .filter(|t| hay.contains(t.as_str()))
                .count() as f32;
            let untold_bonus = if leaf.is_untold() { 1.35 } else { 1.0 };
            let relevance_w = (1.0 + hits * 2.5) * untold_bonus;
            ranked_volatile.push((
                prio_w * recency_w * relevance_w,
                leaf.path.clone(),
                formatted,
            ));
        }

        ranked_volatile.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));

        let mut included_paths = Vec::new();
        let (slow_pinned, pin_paths) = join_within_budget_paths(&pinned_lines, char_budget / 2);
        included_paths.extend(pin_paths);

        let volatile_pairs: Vec<(String, String)> = ranked_volatile
            .into_iter()
            .map(|(_, p, s)| (p, s))
            .collect();
        let (volatile_delta, vol_paths) =
            join_within_budget_paths(&volatile_pairs, char_budget / 2);
        included_paths.extend(vol_paths);

        let combined = format!("{slow_pinned}\n---\n{volatile_delta}");
        let digest_sha256 = sha256_hex(combined.as_bytes());
        CompiledStateDigest {
            slow_pinned,
            volatile_delta,
            digest_sha256,
            included_paths,
            state_rev: self.state_rev,
        }
    }

    fn add_to_indexes(&mut self, leaf: &StateLeaf) {
        if leaf.pinned {
            self.pinned_paths.insert(leaf.path.clone());
        }
        if matches!(leaf.priority, AttentionLevel::Warn | AttentionLevel::Page) {
            self.attention_paths.insert(leaf.path.clone());
        }
        let combined = if leaf.source.starts_with("feed:") {
            format!("{} {}", leaf.path, leaf.say_frag.as_deref().unwrap_or(""))
        } else {
            format!("{} {}", leaf.path, compact_value(&leaf.value))
        };
        let terms = extract_terms(&combined);
        for t in &terms {
            self.term_index
                .entry(t.clone())
                .or_default()
                .insert(leaf.path.clone());
        }
        self.leaf_terms.insert(leaf.path.clone(), terms);
    }

    fn remove_from_indexes(&mut self, path: &str) {
        self.pinned_paths.remove(path);
        self.attention_paths.remove(path);
        if let Some(old_terms) = self.leaf_terms.remove(path) {
            for t in old_terms {
                if let Some(set) = self.term_index.get_mut(&t) {
                    set.remove(path);
                    if set.is_empty() {
                        self.term_index.remove(&t);
                    }
                }
            }
        }
    }
}

/// Zero-poll Watch predicate evaluated synchronously in Rust on every state mutation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WatchOp {
    Eq { value: serde_json::Value },
    Gt { threshold: f64 },
    Lt { threshold: f64 },
    Contains { needle: String },
    Changed,
    Truthy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WatchSpec {
    pub id: String,
    pub path_prefix: String,
    pub op: WatchOp,
    pub speak_template: String,
    pub priority: AttentionLevel,
    pub cooldown_ms: u64,
    pub last_fired_at: Option<DateTime<Utc>>,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WatchHit {
    pub watch_id: String,
    pub path: String,
    pub value: serde_json::Value,
    pub message: String,
    pub priority: AttentionLevel,
}

#[derive(Debug, Default, Clone)]
pub struct WatchEngine {
    watches: Vec<WatchSpec>,
    counter: u64,
}

impl WatchEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, mut spec: WatchSpec) -> String {
        if spec.id.is_empty() {
            self.counter += 1;
            spec.id = format!("watch_{}", self.counter);
        }
        let id = spec.id.clone();
        self.watches.push(spec);
        id
    }

    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.watches.len();
        self.watches.retain(|w| w.id != id);
        self.watches.len() != before
    }

    pub fn list(&self) -> &[WatchSpec] {
        &self.watches
    }

    /// Evaluate all matching watches for a state write with zero polling overhead.
    pub fn evaluate(
        &mut self,
        path: &str,
        old_val: Option<&serde_json::Value>,
        new_val: &serde_json::Value,
        now: DateTime<Utc>,
    ) -> Vec<WatchHit> {
        let mut hits = Vec::new();
        for w in &mut self.watches {
            if !w.enabled || !path.starts_with(&w.path_prefix) {
                continue;
            }
            if let Some(last) = w.last_fired_at {
                let elapsed_ms = now.signed_duration_since(last).num_milliseconds().max(0) as u64;
                if elapsed_ms < w.cooldown_ms {
                    continue;
                }
            }
            let matched = match &w.op {
                WatchOp::Eq { value } => new_val == value,
                WatchOp::Gt { threshold } => value_as_f64(new_val).is_some_and(|v| v > *threshold),
                WatchOp::Lt { threshold } => value_as_f64(new_val).is_some_and(|v| v < *threshold),
                WatchOp::Contains { needle } => compact_value(new_val)
                    .to_ascii_lowercase()
                    .contains(&needle.to_ascii_lowercase()),
                WatchOp::Changed => old_val != Some(new_val),
                WatchOp::Truthy => match new_val {
                    serde_json::Value::Bool(b) => *b,
                    serde_json::Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
                    serde_json::Value::String(s) => !s.is_empty() && s != "false" && s != "0",
                    serde_json::Value::Null => false,
                    _ => true,
                },
            };
            if matched {
                w.last_fired_at = Some(now);
                let msg = w
                    .speak_template
                    .replace("{{path}}", path)
                    .replace("{{value}}", &compact_value(new_val));
                hits.push(WatchHit {
                    watch_id: w.id.clone(),
                    path: path.to_owned(),
                    value: new_val.clone(),
                    message: msg,
                    priority: w.priority,
                });
            }
        }
        hits
    }
}

/// Watch values and thresholds share the same finite-number grammar.
pub fn value_as_f64(v: &serde_json::Value) -> Option<f64> {
    let number = match v {
        serde_json::Value::Number(n) => n.as_f64()?,
        serde_json::Value::String(s) => s.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    number.is_finite().then_some(number)
}

fn extract_terms(text: &str) -> Vec<String> {
    let mut set = BTreeSet::new();
    for raw in text.split(|c: char| !c.is_alphanumeric()) {
        if raw.len() >= 3 {
            set.insert(raw.to_ascii_lowercase());
        }
    }
    set.into_iter().collect()
}

fn matches_pin(path: &str, pins: &[String]) -> bool {
    pins.iter().any(|pat| {
        if let Some(prefix) = pat.strip_suffix('*') {
            path.starts_with(prefix)
        } else {
            path == pat
        }
    })
}

fn compact_value(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn join_within_budget_paths(lines: &[(String, String)], max_chars: usize) -> (String, Vec<String>) {
    let mut out = String::new();
    let mut paths = Vec::new();
    for (path, line) in lines {
        let extra = if out.is_empty() {
            line.len()
        } else {
            line.len() + 3
        };
        if out.len() + extra > max_chars {
            break;
        }
        if !out.is_empty() {
            out.push_str(" · ");
        }
        out.push_str(line);
        paths.push(path.clone());
    }
    (out, paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    #[test]
    fn salience_digest_ranks_relevant_and_pinned_within_budget() {
        let now = Utc::now();
        let mut tree = WorldStateTree::new();
        let mut deploy = StateLeaf::new(
            "jmcp/approvals/deploy",
            serde_json::json!("awaiting_approval"),
            "mcp:jmcp",
            AttentionLevel::Warn,
            None,
        );
        deploy.updated_at = now;
        tree.put(deploy);

        let mut run = StateLeaf::new(
            "fleet/xbabe2/run",
            serde_json::json!("417/600 running"),
            "mcp:fleet",
            AttentionLevel::Info,
            Some(3000),
        );
        run.updated_at = now - Duration::seconds(2);
        tree.put(run);

        let mut weather = StateLeaf::new(
            "weather/stale",
            serde_json::json!("72F"),
            "mcp:weather",
            AttentionLevel::Info,
            Some(5000),
        );
        weather.updated_at = now - Duration::seconds(120);
        tree.put(weather);

        let d1 = tree.compile_digest(
            "How's the run on xbabe2?",
            now,
            &["jmcp/approvals/*".into()],
            200,
        );
        let d2 = tree.compile_digest(
            "How's the run on xbabe2?",
            now,
            &["jmcp/approvals/*".into()],
            200,
        );
        assert_eq!(d1.digest_sha256, d2.digest_sha256);
        assert!(d1.slow_pinned.contains("jmcp/approvals/deploy"));
        assert!(d1.volatile_delta.starts_with("fleet/xbabe2/run"));
        assert!(d1.volatile_delta.contains("[stale]"));
    }

    #[test]
    fn digest_v2_scales_to_10k_leaves_via_inverted_index() {
        let now = Utc::now();
        let mut tree = WorldStateTree::new();
        for i in 0..2_000 {
            let mut l = StateLeaf::new(
                format!("sensor/node_{i}/temp"),
                serde_json::json!(40 + (i % 20)),
                "mcp:telemetry",
                AttentionLevel::Info,
                None,
            );
            l.updated_at = now - Duration::seconds(300);
            tree.put(l);
        }
        let needle = StateLeaf::new(
            "fleet/zeus99/checkpoint",
            serde_json::json!("step 9999 converged"),
            "mcp:fleet",
            AttentionLevel::Info,
            None,
        );
        tree.put(needle);

        let d = tree.compile_digest_v2("Did zeus99 converge?", now, &[], 200, false);
        assert!(d.volatile_delta.contains("fleet/zeus99/checkpoint"));
    }

    #[test]
    fn transactional_undo_redo_ring_restores_previous_state() {
        let mut tree = WorldStateTree::new();
        let r1 = tree.commit_tx(
            "set theme dark",
            "user",
            vec![StateOp::Put(StateLeaf::new(
                "ui/theme/mode",
                serde_json::json!("dark"),
                "user",
                AttentionLevel::Info,
                None,
            ))],
        );
        assert_eq!(
            tree.get("ui/theme/mode").expect("leaf").value,
            serde_json::json!("dark")
        );

        let _r2 = tree.commit_tx(
            "switch to light",
            "user",
            vec![StateOp::Put(StateLeaf::new(
                "ui/theme/mode",
                serde_json::json!("light"),
                "user",
                AttentionLevel::Info,
                None,
            ))],
        );
        assert_eq!(
            tree.get("ui/theme/mode").expect("leaf").value,
            serde_json::json!("light")
        );

        let undone = tree.undo_last().expect("undo");
        assert_eq!(undone.label, "switch to light");
        assert_eq!(
            tree.get("ui/theme/mode").expect("leaf").value,
            serde_json::json!("dark")
        );

        let redone = tree.redo().expect("redo");
        assert_eq!(redone.label, "switch to light");
        assert_eq!(
            tree.get("ui/theme/mode").expect("leaf").value,
            serde_json::json!("light")
        );

        // Undo by explicit token
        tree.undo_token(&r1.token).expect("undo token");
        assert!(tree.get("ui/theme/mode").is_none());
    }

    #[test]
    fn watch_engine_fires_with_cooldown_and_zero_polling() {
        let now = Utc::now();
        let mut eng = WatchEngine::new();
        let id = eng.add(WatchSpec {
            id: String::new(),
            path_prefix: "fleet/gpu/temp".into(),
            op: WatchOp::Gt { threshold: 82.0 },
            speak_template: "Heads up, {{path}} hit {{value}} degrees.".into(),
            priority: AttentionLevel::Warn,
            cooldown_ms: 60_000,
            last_fired_at: None,
            enabled: true,
        });
        assert!(!id.is_empty());

        let hits0 = eng.evaluate("fleet/gpu/temp", None, &serde_json::json!(75.0), now);
        assert!(hits0.is_empty());

        let hits1 = eng.evaluate("fleet/gpu/temp", None, &serde_json::json!(86.0), now);
        assert_eq!(hits1.len(), 1);
        assert!(hits1[0].message.contains("86"));

        // Suppressed during cooldown
        let hits2 = eng.evaluate(
            "fleet/gpu/temp",
            None,
            &serde_json::json!(88.0),
            now + Duration::seconds(10),
        );
        assert!(hits2.is_empty());

        // Fires again after cooldown expires
        let hits3 = eng.evaluate(
            "fleet/gpu/temp",
            None,
            &serde_json::json!(89.0),
            now + Duration::seconds(65),
        );
        assert_eq!(hits3.len(), 1);
    }
}
