//! Literal endpoint rows share the existing policy gate and answer renderer.
//! Reject unsupported grammar and effects at load time, before swapping catalogs.
use super::{normalize, router, Catalog, Program};
use crate::ReflexAction;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    schema: String,
    #[serde(default)]
    command: Vec<Command>,
    #[serde(default)]
    answer: Vec<Answer>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Command {
    id: String,
    phrases: Vec<String>,
    scope: Vec<String>,
    fire: String,
    action: Action,
    origin: String,
    state: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Action {
    tool: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    id: String,
    phrases: Vec<String>,
    #[serde(default)]
    not: Vec<String>,
    reads: Vec<Read>,
    say: Speech,
    origin: String,
    state: String,
    tests: Vec<Example>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    #[serde(rename = "as")]
    alias: String,
    path: String,
    max_age_ms: u64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Speech {
    m: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Example {
    state: HashMap<String, Value>,
    expect: Speech,
}

impl Catalog {
    pub fn command(&self, phrase: &str) -> Option<ReflexAction> {
        self.commands.get(&normalize(phrase)?).cloned()
    }

    pub(super) fn add_instant(&mut self, text: &str) -> Result<(), String> {
        let table: Table = toml::from_str(text).map_err(|e| e.message().to_owned())?;
        if table.schema != "isr.instant/v1"
            || !(1..=128).contains(&(table.command.len() + table.answer.len()))
        {
            return Err("invalid instant table".into());
        }
        let mut next = self.clone();
        for c in table.command {
            if c.origin != "user"
                || c.state != "active"
                || c.fire != "endpoint"
                || c.scope != ["global"]
                || !matches!(c.id.as_str(), "time.now" | "timer.list" | "hub.health")
                || c.id != c.action.tool
                || !(1..=64).contains(&c.phrases.len())
                || next.ids.contains_key(&c.id)
                || next.commands.values().any(|a| a.tool_name == c.id)
            {
                return Err("unsupported or duplicate instant command".into());
            }
            let action = ReflexAction {
                tool_name: c.id,
                args: json!({}),
                confidence: 1.,
                matched_rule: "instant.literal",
            };
            for phrase in c.phrases {
                let phrase = normalize(&phrase).ok_or("invalid command phrase")?;
                if router::reserved(&phrase)
                    || crate::match_reflex(&phrase).is_some()
                    || next.index.occupied(&phrase)
                    || next.commands.insert(phrase, action.clone()).is_some()
                {
                    return Err("command phrase collision".into());
                }
            }
        }
        for a in table.answer {
            next.insert(a.compile()?)?;
        }
        *self = next;
        Ok(())
    }
}

impl Answer {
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
        let doc = json!({"schema":"isr.reflex/v1","id":self.id,"tier":"read_only","status":self.state,
            "match":{"exact":self.phrases,"hard_negatives":self.not},
            "state":{"reads":[read.path],"max_staleness_ms":read.max_age_ms},
            "render":{"variants":[template]}});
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
