//! Read-only, state-bound FAQ routing. Build a replacement catalog off the
//! speech thread, then swap only a successful load. No response is cached.
pub mod clips;
pub mod grammar;
mod instant;
pub mod lint;
pub mod phonetic;
mod program;
mod review;
mod router;
#[cfg(test)]
mod tests;

pub use instant::{
    FireMode, InstantCommandPlane, InstantCommandRow, MatchContext, ReplySpec, RowOrigin,
    ScopedCommandMatch,
};
pub use review::{ReviewLedger, ReviewRecord};

use std::{collections::HashMap, fs, path::Path};

use program::Program;
use router::{normalize, Index};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Hit {
        id: String,
        text: String,
        score: f32,
        margin: f32,
        paths: Vec<String>,
    },
    Assist {
        id: String,
        paths: Vec<String>,
        reason: String,
    },
    Miss,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    #[default]
    Shadow,
    Active,
    Quarantined,
}

#[derive(Debug, Clone)]
pub struct Catalog {
    programs: Vec<Program>,
    ids: HashMap<String, usize>,
    index: Index,
    commands: HashMap<String, crate::ReflexAction>,
    instant_plane: InstantCommandPlane,
}

impl Default for Catalog {
    fn default() -> Self {
        let mut catalog = Self::empty();
        catalog
            .add_toml(POWER)
            .expect("built-in power FAQ must compile");
        catalog
    }
}

impl Catalog {
    pub fn empty() -> Self {
        Self {
            programs: Vec::new(),
            ids: HashMap::new(),
            index: Index::default(),
            commands: HashMap::new(),
            instant_plane: InstantCommandPlane::default(),
        }
    }

    /// Deterministic SHA-256 digest of the active instant command & answer catalog.
    pub fn digest_sha256(&self) -> String {
        let mut items: Vec<String> = self
            .programs
            .iter()
            .map(|p| format!("p:{}:{:?}:{:?}", p.id, p.status, p.exact))
            .collect();
        for (phrase, action) in &self.commands {
            items.push(format!("c:{phrase}:{}", action.tool_name));
        }
        for row in &self.instant_plane.rows {
            items.push(format!("r:{}:{}:{:?}", row.id, row.tool, row.scopes));
        }
        items.sort();
        isr_core::sha256_hex(items.join("\n").as_bytes())
    }

    /// Files in this directory must be owner-controlled. No discovery of
    /// executable tools or plugins occurs on the read path.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let mut catalog = Self::empty();
        let mut files = Vec::new();
        if dir.try_exists().map_err(|e| e.to_string())? {
            for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
                let file = entry.map_err(|e| e.to_string())?;
                if file.path().extension().is_some_and(|ext| ext == "toml") {
                    if !file.file_type().map_err(|e| e.to_string())?.is_file()
                        || file.metadata().map_err(|e| e.to_string())?.len() > 65536
                        || files.len() >= 16384
                    {
                        return Err("invalid reflex file or catalog limit".into());
                    }
                    files.push(file.path());
                }
            }
        }
        files.sort();
        for file in files {
            let text = fs::read_to_string(&file).map_err(|e| e.to_string())?;
            catalog.add_toml(&text).map_err(|reason| {
                isr_core::IsrDiagnosticError::new(
                    "INVALID_INSTANT_TABLE",
                    "Load read-only shortcuts",
                    reason,
                    vec![
                        "Remove ambiguous phrases".into(),
                        "Verify the recorded example".into(),
                    ],
                    "docs/testing.md#instant-tables",
                    format!("Check {} before reload", file.display()),
                )
                .to_string()
            })?;
        }
        if !catalog.ids.contains_key("faq.system.power_draw") {
            catalog.add_toml(POWER)?;
        }
        Ok(catalog)
    }

    pub fn add_toml(&mut self, text: &str) -> Result<(), String> {
        if text.len() > 65536 {
            return Err("instant file too large".into());
        }
        if toml::from_str::<toml::Table>(text)
            .map_err(|e| e.message().to_owned())?
            .get("schema")
            .and_then(toml::Value::as_str)
            == Some("isr.instant/v1")
        {
            return self.add_instant(text);
        }
        self.insert(Program::compile(text)?)
    }

    fn insert(&mut self, program: Program) -> Result<(), String> {
        let n = self.programs.len();
        if n >= 16384
            || self.commands.values().any(|a| a.tool_name == program.id)
            || self.ids.contains_key(&program.id)
        {
            return Err(format!("duplicate or excessive reflex: {}", program.id));
        }
        if program
            .exact
            .iter()
            .chain(&program.examples)
            .chain(&program.negatives)
            .any(|p| self.commands.contains_key(p))
            || program.slots.iter().any(|prefix| {
                self.commands
                    .keys()
                    .any(|phrase| phrase == prefix || phrase.starts_with(&format!("{prefix} ")))
            })
        {
            return Err("answer collides with command".into());
        }
        self.index.insert(&self.programs, &program, n)?;
        self.ids.insert(program.id.clone(), n);
        self.programs.push(program);
        Ok(())
    }

    pub fn status(&self, id: &str) -> Option<Status> {
        self.ids.get(id).map(|i| self.programs[*i].status)
    }

    /// A minimum evidence count is never permission to activate. Independent
    /// replay, mutation, near misses and owner review remain separate gates.
    pub fn shadow_sample_complete(&self, id: &str) -> bool {
        self.ids.get(id).is_some_and(|index| {
            let card = &self.programs[*index];
            card.status == Status::Shadow && card.clean >= 20 && card.readings.len() >= 3
        })
    }

    /// Only an evaluated shadow suggestion or an actual bypass can receive
    /// feedback. Consume the observation once. Callers must filter out echo.
    pub fn feedback(&mut self, id: &str, utterance: &str, agree: bool) -> bool {
        let Some(index) = self.ids.get(id) else {
            return false;
        };
        let Some(input) = normalize(utterance) else {
            return false;
        };
        let card = &mut self.programs[*index];
        if card.pending.as_ref().map(|p| &p.0) != Some(&input) {
            return false;
        }
        let Some((_, reading)) = card.pending.take() else {
            return false;
        };
        if agree {
            card.clean = card.clean.saturating_add(1);
            if card.readings.len() < 3 && !card.readings.contains(&reading) {
                card.readings.push(reading);
            }
        } else {
            card.comparisons = Default::default();
            card.clean = 0;
            card.readings.clear();
            card.negatives.push(input);
            card.status = if card.negatives.len() >= card.initial_negatives + 2 {
                Status::Quarantined
            } else {
                Status::Shadow
            };
        }
        true
    }

    pub fn route(
        &mut self,
        input: &str,
        resolve_project: impl Fn(&str) -> Option<String>,
        read: impl Fn(&str) -> Option<(Value, u64)>,
    ) -> Decision {
        let Some(query) = normalize(input) else {
            return Decision::Miss;
        };
        if crate::match_reflex(&query).is_some() || router::reserved(&query) {
            return Decision::Miss;
        }
        let Some(found) = self.index.lookup(&self.programs, &query, resolve_project) else {
            return Decision::Miss;
        };
        let card = &mut self.programs[found.index];
        card.pending = None;
        if card.status == Status::Quarantined {
            return Decision::Miss;
        }
        let paths = card.paths(found.project.as_deref());
        let assist = |reason: &str| Decision::Assist {
            id: card.id.clone(),
            paths: paths.clone(),
            reason: reason.to_owned(),
        };
        if let Some(reason) = found.abstain {
            return assist(reason);
        }
        let readings = std::cell::RefCell::new(Vec::new());
        let Some(text) = card.render(&paths, |path| {
            let result = read(path);
            if card.status == Status::Shadow {
                readings
                    .borrow_mut()
                    .push(result.as_ref().map(|(v, _)| v.clone()));
            }
            result
        }) else {
            card.misses = card.misses.saturating_add(1);
            if card.misses >= 3 {
                card.status = Status::Shadow;
                card.comparisons = Default::default();
                card.clean = 0;
                card.readings.clear();
            }
            return assist("missing, stale or anomalous evidence");
        };
        card.misses = 0;
        let digest = if card.status == Status::Shadow {
            let Ok(bytes) = serde_json::to_vec(&readings.into_inner()) else {
                return assist("unable to encode shadow evidence");
            };
            isr_core::sha256_hex(&bytes)
        } else {
            String::new()
        };
        card.pending = Some((query, digest));
        if card.status == Status::Shadow {
            return assist("shadow");
        }
        card.variant = card.variant.wrapping_add(1);
        Decision::Hit {
            id: card.id.clone(),
            text,
            score: found.score,
            margin: found.margin,
            paths,
        }
    }
}

const POWER: &str = r#"
schema = "isr.reflex/v1"
id = "faq.system.power_draw"
tier = "read_only"
status = "active"
[match]
exact = ["how much power are you consuming","how much power are you using","whats your power draw","power consumption","power draw","whats your wattage","how many watts are you using"]
semantic_exemplars = ["how many watts are you pulling right now","how much power are you drawing","how many watts are you pulling"]
hard_negatives = ["power off","shut down power","why is power so high","compare power to yesterday","why are you using so much power","how much power did you use yesterday","reduce your power consumption"]
[state]
reads = ["host/power/process_watts","host/power/provenance","host/power/cpu_pct","host/power/rss_mb","host/power/sleep_duty_pct"]
max_staleness_ms = 2000
[escape_to_llm]
when_any = ["host/power/process_watts > 35.0","host/power/cpu_pct > 65.0"]
[render]
variants = ["{{process_watts:.1}} watts, {{cpu_pct:.0}} percent CPU and {{rss_mb:.0}} megabytes of memory.","About {{process_watts:.1}} watts right now, using {{cpu_pct:.0}} percent CPU."]
"#;
