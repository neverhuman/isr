//! Resolve source identities before committing one bounded frame to Tape and World State.
use super::*;
use isr_core::feed::{self, Batch, Delta, Entity, Op, Snapshot};
use std::collections::BTreeSet;
use std::time::Instant;

pub(super) fn stale_audit(value: &Value) -> bool {
    value
        .get("score_freshness")
        .is_some_and(|s| !matches!(s.as_str(), Some("current" | "fresh")))
        || value.get("current_head_sha").is_some_and(|h| {
            !h.as_str().is_some_and(|sha| !sha.trim().is_empty()) || h != &value["head_sha"]
        })
}

#[derive(Default)]
struct Link {
    generation: String,
    seq: u64,
    seen: Option<Instant>,
    paths: BTreeSet<String>,
    projects: BTreeMap<String, (String, Entity)>,
    violations: u64,
    durable: bool,
    visible_us: u64,
    failed: bool,
    actions: BTreeMap<String, Vec<feed::Action>>,
}

#[derive(Default, Deserialize)]
struct Overlay {
    #[serde(default)]
    project: BTreeMap<String, Names>,
}
#[derive(Default, Deserialize)]
struct Names {
    #[serde(default)]
    aliases: Vec<String>,
    say: Option<String>,
    #[serde(default)]
    refs: BTreeMap<String, String>,
}

#[derive(Default)]
pub(super) struct Hub {
    links: BTreeMap<String, Link>,
    overlay: Overlay,
    aliases: BTreeMap<String, BTreeSet<String>>,
    spoken: BTreeMap<String, String>,
    focus: Option<String>,
    choices: Vec<String>,
    position: Option<usize>,
    briefs: BTreeMap<String, Vec<String>>,
}
fn external_text(s: &str) -> String {
    s.chars()
        .filter(|c| {
            !c.is_control()
                && !matches!(c,'['|']'|'<'|'>'|'|'|'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}')
        })
        .take(300)
        .collect()
}
fn normalize(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}
fn phone_key(s: &str) -> String {
    let s = normalize(s)
        .replace("ph", "f")
        .replace("ck", "k")
        .replace('y', "i");
    let mut out = String::new();
    for c in s.chars() {
        if out.is_empty() || (!"aeiou".contains(c) && !out.ends_with(c)) {
            out.push(c);
        }
    }
    out
}
fn matches_ref(a: &BTreeMap<String, String>, b: &BTreeMap<String, String>) -> bool {
    ["forge", "path", "origin"].iter().any(|k| {
        a.get(*k)
            .is_some_and(|v| !v.is_empty() && b.get(*k) == Some(v))
    })
}
fn key(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect()
}
impl Hub {
    pub(super) fn hydrate(
        tape: &TapeStore,
        world: &mut WorldStateTree,
        dir: &Path,
    ) -> Result<Self, String> {
        let mut hub = Hub::default();
        let path = dir.join("universe.toml");
        if path.try_exists().map_err(|e| e.to_string())? {
            hub.overlay =
                toml::from_str(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
        }
        for event in tape.feed_events()? {
            if let TapePayload::StateBatch { blob_sha256, .. } = event.payload {
                hub.commit(tape.feed_batch(&blob_sha256)?, world, false);
            }
        }
        Ok(hub)
    }
    fn canonical(&self, source: &str, e: &Entity) -> Result<String, String> {
        let mut refs = BTreeSet::new();
        let mut names = BTreeSet::new();
        for (id, n) in &self.overlay.project {
            if key(id) != *id || matches!(id.as_str(), "" | "." | "..") {
                return Err("invalid universe id".into());
            }
            if matches_ref(&n.refs, &e.refs) {
                refs.insert(id.clone());
            }
        }
        for link in self.links.values() {
            for (id, p) in link.projects.values() {
                if matches_ref(&p.refs, &e.refs) {
                    refs.insert(id.clone());
                } else if p.name.eq_ignore_ascii_case(&e.name)
                    && !(p.refs.contains_key("forge") && e.refs.contains_key("forge"))
                {
                    names.insert(id.clone());
                }
            }
        }
        if refs.len() > 1 || (refs.is_empty() && names.len() > 1) {
            return Err("ambiguous project identity".into());
        }
        if let Some(id) = refs.first().or(names.first()) {
            return Ok(id.clone());
        }
        let id = key(&e.id);
        if matches!(id.as_str(), "" | "." | "..") || e.name.trim().is_empty() {
            return Err("invalid project".into());
        }
        if self
            .links
            .iter()
            .any(|(s, l)| s != source && l.projects.values().any(|(k, _)| k == &id))
        {
            return Ok(format!("{source}-{id}"));
        }
        Ok(id)
    }
    fn prepare(
        &self,
        source: &str,
        generation: &str,
        data: &[u8],
        snapshot: bool,
    ) -> Result<Batch, String> {
        if data.len() > feed::MAX_FRAME
            || generation.is_empty()
            || generation.len() > 128
            || generation.contains([':', '\r', '\n'])
            || !matches!(source, "admiralty" | "jeryu" | "jankurai")
        {
            return Err("invalid feed envelope".into());
        }
        let prior = self.links.get(source);
        let (seq, projects, ops) = if snapshot {
            let s: Snapshot = serde_json::from_slice(data).map_err(|e| e.to_string())?;
            if s.schema != "isr.feed/v1"
                || s.source != source
                || s.generation != generation
                || s.leaves.len() > feed::MAX_LEAVES
                || s.entities.len() > feed::MAX_LEAVES
            {
                return Err("invalid snapshot".into());
            }
            let seq = feed::sequence(&s.seq)?;
            if prior.is_some_and(|l| l.generation == generation && seq < l.seq) {
                return Err("snapshot cursor regressed".into());
            }
            let mut projects = BTreeMap::new();
            let mut ids = BTreeSet::new();
            for e in s.entities.into_iter().filter(|e| e.kind == "project") {
                let id = self.canonical(source, &e)?;
                if !ids.insert(id.clone())
                    || projects
                        .insert(format!("project:{}", e.id), (id, e))
                        .is_some()
                {
                    return Err("duplicate project".into());
                }
            }
            (
                seq,
                Some(projects),
                s.leaves
                    .into_iter()
                    .map(|leaf| Op::Put {
                        leaf: Box::new(leaf),
                    })
                    .collect(),
            )
        } else {
            let d: Delta = serde_json::from_slice(data).map_err(|e| e.to_string())?;
            let seq = feed::sequence(&d.seq)?;
            if prior.is_some_and(|l| l.failed)
                || d.ops.len() > 256
                || !prior.is_some_and(|l| {
                    l.generation == generation && l.seq.checked_add(1) == Some(seq)
                })
            {
                return Err("cursor gap, resnapshot required".into());
            }
            (seq, None, d.ops)
        };
        let registry = projects
            .as_ref()
            .or_else(|| prior.map(|l| &l.projects))
            .ok_or("snapshot required")?;
        let mut removed = BTreeSet::new();
        let mut puts = BTreeMap::new();
        for op in ops {
            let (entity, path) = match &op {
                Op::Put { leaf } => {
                    leaf.validate(source)?;
                    (&leaf.entity, &leaf.path)
                }
                Op::Del { entity, path } => {
                    feed::authorize(source, entity.as_deref(), path)?;
                    (entity, path)
                }
            };
            let address = match entity {
                Some(k) => format!(
                    "proj/{}/{}",
                    registry.get(k).ok_or("unregistered project")?.0,
                    path
                ),
                None => path.clone(),
            };
            match op {
                Op::Put { leaf } => {
                    removed.remove(&address);
                    if puts.insert(address, *leaf).is_some() && snapshot {
                        return Err("duplicate leaf".into());
                    }
                }
                Op::Del { .. } => {
                    puts.remove(&address);
                    removed.insert(address);
                }
            }
        }
        if let Some(l) = prior {
            if snapshot {
                removed.extend(l.paths.iter().filter(|p| !puts.contains_key(*p)).cloned());
            } else if l.paths.len() + puts.keys().filter(|p| !l.paths.contains(*p)).count()
                > feed::MAX_LEAVES + removed.intersection(&l.paths).count()
            {
                return Err("source capacity exceeded".into());
            }
        }
        Ok(Batch {
            source: source.into(),
            generation: generation.into(),
            seq,
            projects,
            removed: removed.into_iter().collect(),
            puts,
        })
    }

    fn commit(&mut self, b: Batch, world: &mut WorldStateTree, live: bool) {
        let link = self.links.entry(b.source.clone()).or_default();
        link.generation = b.generation;
        link.seq = b.seq;
        link.seen = live.then(Instant::now);
        let mut touched = BTreeSet::new();
        for path in b.removed.iter().chain(b.puts.keys()) {
            if let Some(id) = path.strip_prefix("proj/").and_then(|p| p.split('/').next()) {
                touched.insert(id.to_owned());
            }
        }
        for path in b.removed {
            link.actions.remove(&path);
            link.paths.remove(&path);
            world.remove(&path);
        }
        for (path, l) in b.puts {
            let stale_evidence = stale_audit(&l.value);
            if l.actions.is_empty() || l.unknown || stale_evidence {
                link.actions.remove(&path);
            } else {
                link.actions.insert(path.clone(), l.actions);
            }
            link.paths.insert(path.clone());
            let mut leaf = StateLeaf::new(
                path,
                l.value,
                format!("feed:{}", b.source),
                l.level,
                l.ttl_ms,
            );
            leaf.updated_at = l.observed_at;
            leaf.say_frag = Some(if l.unknown {
                format!("{} unknown", l.path)
            } else {
                if stale_evidence {
                    format!("{} audit is stale or unverified", l.path)
                } else {
                    l.summary.unwrap_or_else(|| match &leaf.value {
                        Value::Object(_) | Value::Array(_) => {
                            format!("{} details available", l.path)
                        }
                        v => format!("{} {v}", l.path),
                    })
                }
            });
            leaf.say_frag = leaf.say_frag.as_deref().map(external_text);
            leaf.say_tokens = leaf
                .say_frag
                .as_ref()
                .map_or(0, |s| s.len().div_ceil(4) as u16);
            world.put(leaf);
        }
        if let Some(p) = b.projects {
            link.projects = p;
            self.aliases.clear();
            self.spoken.clear();
            for l in self.links.values() {
                for (id, e) in l.projects.values() {
                    let overlay = self.overlay.project.get(id);
                    let say = overlay
                        .and_then(|n| n.say.as_ref())
                        .or(e.say.as_ref())
                        .unwrap_or(&e.name);
                    self.spoken.insert(id.clone(), external_text(say));
                    for a in [&e.name, id, say, &e.id]
                        .into_iter()
                        .chain(&e.aliases)
                        .chain(overlay.into_iter().flat_map(|n| &n.aliases))
                    {
                        let a = normalize(a);
                        if !a.is_empty() {
                            self.aliases.entry(a).or_default().insert(id.clone());
                        }
                    }
                }
            }
        }
        for id in touched {
            let mut paths = world.query_prefix(&format!("proj/{id}/"));
            paths.retain(|l| l.source.starts_with("feed:"));
            paths.sort_by_key(|l| {
                let risk = l
                    .value
                    .get("state")
                    .and_then(Value::as_str)
                    .is_some_and(|s| matches!(s, "blocked" | "failed"));
                (
                    std::cmp::Reverse(l.priority),
                    !risk,
                    l.value.is_null(),
                    if l.path.contains("/quality/gate") {
                        0
                    } else if l.path.contains("/local/") {
                        2
                    } else {
                        1
                    },
                )
            });
            self.briefs
                .insert(id, paths.iter().map(|l| l.path.clone()).collect());
        }
    }
    pub(super) fn exact_project(&self, name: &str) -> Option<String> {
        let ids = self.aliases.get(&normalize(name))?;
        (ids.len() == 1).then(|| ids.first().cloned()).flatten()
    }
    pub(super) fn focus_paths(&self) -> Vec<String> {
        self.focus
            .as_ref()
            .and_then(|id| self.briefs.get(id))
            .into_iter()
            .flatten()
            .take(48)
            .cloned()
            .collect()
    }
    pub(super) fn disconnect(&mut self, source: &str) {
        self.links.entry(source.into()).or_default().seen = None;
    }
    pub(super) fn status(&self, source: &str) -> &'static str {
        match self
            .links
            .get(source)
            .and_then(|l| l.seen)
            .map(|t| t.elapsed().as_secs())
        {
            Some(0..=14) => "live",
            Some(15..=59) => "lagging",
            _ => "down",
        }
    }
    fn answer(&mut self, world: &WorldStateTree, text: &str) -> Option<String> {
        let q = text.trim().trim_end_matches(['?', '.', '!']).to_lowercase();
        if matches!(
            q.as_str(),
            "what needs me"
                | "what needs my attention"
                | "fleet status"
                | "list projects"
                | "blockers"
        ) {
            let missing: Vec<_> = ["admiralty", "jeryu"]
                .into_iter()
                .filter(|s| self.status(s) != "live")
                .collect();
            if missing.len() == 2 {
                return Some("I'm not connected to Admiralty or Jeryu yet.".into());
            }
            self.choices.clear();
            self.position = None;
            self.focus = None;
            let mut parts = Vec::new();
            let now = Utc::now();
            if q == "list projects" {
                for (id, name) in self.spoken.iter().take(8) {
                    self.choices.push(id.clone());
                    parts.push(name.clone());
                }
            } else {
                for (id, paths) in &self.briefs {
                    let Some(name) = self.spoken.get(id) else {
                        continue;
                    };
                    let Some(summary) = paths
                        .iter()
                        .filter_map(|p| world.get(p))
                        .find(|l| {
                            self.status(l.source.trim_start_matches("feed:")) == "live"
                                && !l.is_stale(now)
                                && (q == "fleet status"
                                    || l.priority >= AttentionLevel::Warn
                                    || matches!(
                                        l.value["state"].as_str(),
                                        Some("blocked" | "failed")
                                    ))
                        })
                        .and_then(|l| l.say_frag.as_ref())
                    else {
                        continue;
                    };
                    parts.push(format!("{name}. {summary}"));
                    self.choices.push(id.clone());
                    if parts.len() == 3 {
                        break;
                    }
                }
                if parts.is_empty() {
                    // Global attention has no project identity. Never bind its ordinals to an unrelated project.
                    parts.extend(
                        world
                            .query_prefix("attn/")
                            .into_iter()
                            .filter(|l| {
                                self.status(l.source.trim_start_matches("feed:")) == "live"
                                    && !l.is_stale(now)
                            })
                            .filter_map(|l| l.say_frag.clone())
                            .take(3),
                    );
                }
            }
            if parts.is_empty() {
                parts.push("No matching observations available".into());
            }
            for name in missing {
                parts.push(format!("{name} unavailable"));
            }
            return Some(parts.join(". "));
        }
        let ordinal = [
            "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
        ]
        .iter()
        .position(|n| q == *n || q == format!("the {n} one"));
        let id = if ordinal.is_some() || matches!(q.as_str(), "next" | "previous") {
            let index = match q.as_str() {
                "next" => Some(self.position.map_or(0, |i| i + 1)),
                "previous" => self.position.and_then(|i| i.checked_sub(1)),
                _ => ordinal,
            };
            let Some(i) = index.filter(|&i| i < self.choices.len()) else {
                return Some("No such project in that list.".into());
            };
            self.position = Some(i);
            self.choices.get(i).cloned()
        } else if matches!(
            q.as_str(),
            "more" | "go deeper" | "details" | "why" | "what about it" | "evidence"
        ) {
            self.focus.clone()
        } else {
            let slot = [
                "status on ",
                "status of ",
                "how is ",
                "how's ",
                "tell me about ",
                "what's blocking ",
                "details on ",
            ]
            .iter()
            .find_map(|p| q.strip_prefix(p))?;
            let name = normalize(slot);
            let found = self.aliases.get(&name).cloned().unwrap_or_else(|| {
                let k = phone_key(&name);
                self.aliases
                    .iter()
                    .filter(|(a, _)| k.len() >= 3 && phone_key(a) == k)
                    .flat_map(|(_, v)| v.iter().cloned())
                    .collect()
            });
            if found.len() != 1 {
                self.position = None;
                self.choices = found.into_iter().take(8).collect();
                self.focus = None;
                return Some(if self.choices.is_empty() {
                    "I don't have a matching project.".into()
                } else {
                    format!("Which project, {}?", self.choices.join(" or "))
                });
            }
            self.choices.clear();
            self.position = None;
            found.into_iter().next()
        };
        let Some(id) = id else {
            return Some("Which project?".into());
        };
        let Some(name) = self.spoken.get(&id) else {
            return Some("Project no longer available.".into());
        };
        self.focus = Some(id.clone());
        let mut parts = vec![name.clone()];
        let mut down = BTreeSet::new();
        let deep =
            q.starts_with("details") || matches!(q.as_str(), "go deeper" | "why" | "evidence");
        for path in self.briefs.get(&id).into_iter().flatten().take(16) {
            let Some(l) = world.get(path) else { continue };
            let src = l.source.trim_start_matches("feed:");
            if self.status(src) != "live" || l.is_stale(Utc::now()) {
                down.insert(src);
                continue;
            }
            if let Some(s) = &l.say_frag {
                parts.push(if deep {
                    format!("{s} ({path})")
                } else {
                    s.clone()
                });
            }
            if parts.len() >= if deep { 6 } else { 3 } {
                break;
            }
        }
        if parts.len() == 1 {
            parts.push("no current facts".into());
        }
        for src in down {
            parts.insert(1, format!("{src} stale or unavailable"));
        }
        Some(
            parts
                .join(". ")
                .split_whitespace()
                .take(if deep {
                    60
                } else if q.starts_with("status") {
                    25
                } else {
                    8
                })
                .collect::<Vec<_>>()
                .join(" "),
        )
    }
}

impl RuntimeHandle {
    pub fn apply_feed(
        &self,
        source: &str,
        generation: &str,
        bytes: &[u8],
        snapshot: bool,
    ) -> Result<(), String> {
        let began = Instant::now();
        let _writer = self
            .feed_writer
            .lock()
            .map_err(|_| "feed writer poisoned")?;
        let mut g = self.state.lock().map_err(|_| "runtime mutex poisoned")?;
        let batch = g
            .hub
            .prepare(source, generation, bytes, snapshot)
            .inspect_err(|_| {
                g.hub.links.entry(source.into()).or_default().violations += 1;
            })?;
        if g.private_mode {
            return Err("feed paused during private mode".into());
        }
        let bytes = serde_json::to_vec(&batch).map_err(|e| e.to_string())?;
        let cursor = format!("{generation}:{}", batch.seq);
        let counts = (batch.puts.len(), batch.removed.len());
        let ids = (
            g.session_id.clone(),
            g.conversation_id.clone(),
            g.generation_id,
        );
        // Visibility is independent of storage latency. While pending, no offer can authorize a write.
        let RuntimeState { hub, world, .. } = &mut *g;
        hub.commit(batch, world, true);
        let link = hub.links.get_mut(source).ok_or("missing link")?;
        link.durable = false;
        link.visible_us = began.elapsed().as_micros() as u64;
        drop(g);
        let result = (|| {
            let blob_sha256 = self.tape.put_blob(&bytes)?;
            self.tape.append(
                ids.0,
                ids.1,
                None,
                ids.2,
                new_trace_id(),
                "isr-link",
                TapePayload::StateBatch {
                    source: source.into(),
                    cursor,
                    put_count: counts.0,
                    del_count: counts.1,
                    blob_sha256: blob_sha256.clone(),
                },
            )?;
            self.tape.sync_feed(&blob_sha256)
        })();
        let mut g = self.state.lock().map_err(|_| "runtime mutex poisoned")?;
        let link = g.hub.links.get_mut(source).ok_or("missing link")?;
        link.durable = result.is_ok();
        link.failed = result.is_err();
        if !link.durable {
            link.seen = None;
        }
        result
    }
    pub fn project_vocabulary(&self) -> Vec<String> {
        self.state
            .lock()
            .map(|g| {
                g.hub
                    .spoken
                    .values()
                    .chain(g.hub.aliases.keys())
                    .filter(|s| s.len() <= 80)
                    .take(512)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }
    pub fn recall(&self, text: &str) -> Option<String> {
        let q = text.trim().trim_end_matches(['?', '.', '!']).to_lowercase();
        if matches!(
            q.as_str(),
            "yesterday"
                | "as known yesterday"
                | "what did we know yesterday"
                | "what changed since yesterday"
        ) {
            return Some(self.yesterday(&q).unwrap_or_else(|| {
                "I don't have a verified observation for that project yesterday.".into()
            }));
        }
        let mut g = self.state.lock().ok()?;
        let RuntimeState { hub, world, .. } = &mut *g;
        hub.answer(world, text)
    }
    fn yesterday(&self, q: &str) -> Option<String> {
        let (path, source, current, value) = {
            let state = self.state.lock().ok()?;
            let path = state.hub.focus_paths().into_iter().next()?;
            let leaf = state.world.get(&path)?;
            let source = leaf.source.strip_prefix("feed:")?;
            if state.hub.status(source) != "live" || leaf.is_stale(Utc::now()) {
                return None;
            }
            (
                path,
                source.to_owned(),
                leaf.say_frag.clone()?,
                leaf.value.clone(),
            )
        };
        let at = chrono::Local::now()
            .checked_sub_days(chrono::Days::new(1))?
            .with_timezone(&Utc);
        let cut = if q.contains("know") {
            self.tape.knowledge_cut(at).ok()?
        } else {
            u64::MAX
        };
        let fact = self.tape.historical_fact(&source, &path, at, cut).ok()??;
        let then = external_text(&fact.summary?);
        let mut reply = format!(
            "{source} observed {then} at {} UTC.",
            fact.observed_at.format("%Y-%m-%d %H:%M")
        );
        if q.starts_with("what changed") {
            if fact.value == value {
                reply.push_str(" The current reading matches.");
            } else {
                reply.push_str(&format!(" Current reading. {current}"));
            }
        }
        Some(reply)
    }
    pub fn feed_status(&self) -> Result<Value, String> {
        let g = self.state.lock().map_err(|_| "runtime mutex poisoned")?;
        Ok(Value::Object(g.hub.links.iter().map(|(k,l)|(k.clone(),json!({"status":g.hub.status(k),"generation":l.generation,"seq":l.seq.to_string(),"visible_us":l.visible_us,"durable":l.durable,"violations":l.violations,"age_ms":l.seen.map(|t|t.elapsed().as_millis())}))).collect()))
    }
}
impl RuntimeHandle {
    pub(super) fn heartbeat(&self, name: &str) -> Result<(), String> {
        let mut g = self.state.lock().map_err(|_| "runtime mutex poisoned")?;
        g.hub.links.get_mut(name).ok_or("unknown link")?.seen = Some(Instant::now());
        Ok(())
    }
}

impl Hub {
    // Drafting accepts only a literal request and an unambiguous exact project alias.
    pub(super) fn draft(&self, utterance: &str) -> Result<Value, String> {
        let prefix = "draft work for ";
        let (name, request) = utterance
            .get(prefix.len()..)
            .filter(|_| utterance.to_ascii_lowercase().starts_with(prefix))
            .and_then(|s| s.split_once(" to "))
            .ok_or("say draft work for PROJECT to REQUEST")?;
        let request = request.trim();
        if request.is_empty() || request.len() > 2048 || request.contains(char::is_control) {
            return Err("invalid draft text".into());
        }
        let aliases = self
            .aliases
            .get(&normalize(name))
            .filter(|a| a.len() == 1)
            .ok_or("unclear project")?;
        let link = self
            .links
            .get("admiralty")
            .filter(|l| l.durable && self.status("admiralty") == "live")
            .ok_or("Admiralty not current")?;
        let (_, e) = link
            .projects
            .values()
            .find(|(k, _)| aliases.contains(k))
            .ok_or("not enrolled in Admiralty")?;
        Ok(
            json!({"project_id":e.id,"title":request.chars().take(96).collect::<String>(),"request_text":request}),
        )
    }

    pub(super) fn offer(
        &self,
        world: &WorldStateTree,
        source: &str,
        tool: &str,
        args: &Value,
    ) -> Result<String, String> {
        let link = self.links.get(source).ok_or("no feed")?;
        if !link.durable || self.status(source) != "live" {
            return Err("source not current".into());
        }
        let mut expected = args.as_object().ok_or("expected object arguments")?.clone();
        let digest = expected.remove("subject_digest");
        if !["head_sha", "expected_head_sha", "expected_revision"]
            .iter()
            .any(|k| {
                expected
                    .get(*k)
                    .is_some_and(|v| v.as_str().is_some_and(|s| !s.is_empty()) || v.is_u64())
            })
        {
            return Err("expected revision required".into());
        }
        let mut offers = link
            .actions
            .iter()
            .filter(|(path, _)| {
                world.get(path).is_some_and(|l| {
                    !l.is_stale(Utc::now()) && l.source == format!("feed:{source}")
                })
            })
            .flat_map(|(_, offers)| offers)
            .filter(|a| {
                a.tool == tool
                    && a.effect != isr_core::SideEffectClass::Read
                    && json!(a.args) == Value::Object(expected.clone())
            });
        let a = offers.next().ok_or("no matching current offer")?;
        if offers.any(|other| other.digest != a.digest) || digest.is_some_and(|d| d != a.digest) {
            return Err("ambiguous or changed subject".into());
        }
        Ok(a.digest.clone())
    }
}

#[cfg(test)]
mod audit_tests {
    use super::*;

    #[test]
    fn stale_heads_and_malformed_scores_never_authorize_a_shortcut_or_action() {
        for invalid in [
            json!({"head_sha":"a","current_head_sha":"b","score_freshness":"current"}),
            json!({"score_freshness":null}),
            json!({"head_sha":"","current_head_sha":""}),
            json!({"score_freshness":"expired"}),
        ] {
            assert!(stale_audit(&invalid));
        }
        assert!(!stale_audit(
            &json!({"head_sha":"a","current_head_sha":"a","score_freshness":"fresh"})
        ));
    }
}
