//! Bounded, passive state lane. An action descriptor is data, never an instruction.
use crate::{AttentionLevel, SideEffectClass};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const MAX_FRAME: usize = 4 * 1024 * 1024;
pub const MAX_LEAVES: usize = 20_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entity {
    #[serde(rename = "type")]
    pub kind: String,
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub say: Option<String>,
    #[serde(default)]
    pub refs: BTreeMap<String, String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Action {
    pub id: String,
    pub label: String,
    pub tool: String,
    pub args: BTreeMap<String, Value>,
    pub effect: SideEffectClass,
    pub digest: String,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    State,
    Count,
    Progress,
    Percent,
    DurationS,
    MoneyUsd,
    Timestamp,
    Ref,
    Text,
    List,
    Bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Leaf {
    pub entity: Option<String>,
    pub path: String,
    #[serde(default)]
    pub about: Vec<String>,
    pub kind: Kind,
    pub value: Value,
    pub level: AttentionLevel,
    pub observed_at: DateTime<Utc>,
    pub ttl_ms: Option<u64>,
    pub unknown: bool,
    pub summary: Option<String>,
    pub href: Option<String>,
    #[serde(default)]
    pub actions: Vec<Action>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Snapshot {
    pub schema: String,
    pub source: String,
    pub generation: String,
    pub seq: String,
    pub observed_at: DateTime<Utc>,
    pub entities: Vec<Entity>,
    pub leaves: Vec<Leaf>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Delta {
    pub seq: String,
    pub observed_at: DateTime<Utc>,
    pub ops: Vec<Op>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    Put {
        leaf: Box<Leaf>,
    },
    Del {
        entity: Option<String>,
        path: String,
    },
}

pub fn sequence(raw: &str) -> Result<u64, String> {
    let n = raw.parse::<u64>().map_err(|_| "invalid sequence")?;
    if n.to_string() != raw {
        return Err("noncanonical sequence".into());
    }
    Ok(n)
}

pub fn authorize(source: &str, entity: Option<&str>, path: &str) -> Result<(), String> {
    let valid = path.split('/').all(|s| {
        !matches!(s, "" | "." | "..")
            && !s.contains(['\\', '%', '[', ']', '<', '>', '|'])
            && !s.contains(char::is_control)
    });
    let prefixes: &[&str] = match (source, entity.is_some()) {
        ("admiralty", true) => &["work/", "observed/"],
        ("admiralty", false) => &["fleet/", "attn/admiralty/", "admiralty/_meta/"],
        ("jeryu", true) => &["code/", "quality/"],
        ("jeryu", false) => &["forge/", "attn/jeryu/", "jeryu/_meta/"],
        ("jankurai", true) => &["local/"],
        ("jankurai", false) => &["jankurai/_meta/"],
        _ => return Err("unknown source".into()),
    };
    if valid
        && (prefixes.iter().any(|p| path.starts_with(p))
            || (entity.is_none() && path == format!("{source}/_meta")))
    {
        Ok(())
    } else {
        Err("feed authority violation".into())
    }
}
impl Leaf {
    pub fn validate(&self, source: &str) -> Result<(), String> {
        authorize(source, self.entity.as_deref(), &self.path)?;
        if self.value.is_null() != self.unknown
            || self
                .summary
                .as_ref()
                .is_some_and(|s| s.chars().count() > 300 || s.contains(char::is_control))
            || self
                .actions
                .iter()
                .any(|a| !a.tool.starts_with(&format!("{source}.")) || a.digest.is_empty())
            || serde_json::to_vec(self).map_err(|e| e.to_string())?.len() > 4096
        {
            return Err("invalid or oversized feed leaf".into());
        }
        Ok(())
    }
}

pub fn schema() -> Value {
    let string = json!({"type":"string"});
    let timestamp = json!({"type":"string","format":"date-time"});
    let seq = json!({"type":"string","pattern":"^(0|[1-9][0-9]*)$"});
    let entity = json!({"type":["string","null"]});
    let action = json!({"type":"object","required":["id","label","tool","args","effect","digest"],"properties":{
        "id":string,"label":string,"tool":string,"args":{"type":"object"},"effect":{"enum":["read","write_reversible","write_irreversible","external_comms","spend"]},"digest":string}});
    let leaf = json!({"type":"object","required":["path","kind","level","observed_at","unknown","value"],
        "properties":{"entity":entity,"path":string,"kind":{"enum":["state","count","progress","percent","duration_s","money_usd","timestamp","ref","text","list","bool"]},
        "level":{"enum":["info","warn","page"]},"observed_at":timestamp,"ttl_ms":{"type":["integer","null"],"minimum":0},"unknown":{"type":"boolean"},
        "summary":{"type":["string","null"],"maxLength":300},"href":entity,"about":{"type":"array","items":string},"actions":{"type":"array","items":action}},
        "if":{"properties":{"unknown":{"const":true}}},"then":{"properties":{"value":{"type":"null"}}},"else":{"properties":{"value":{"not":{"type":"null"}}}}});
    let project = json!({"type":"object","required":["type","id","name"],"properties":{"type":string,"id":string,"name":string,"aliases":{"type":"array","items":string},"say":entity,"refs":{"type":"object","additionalProperties":string}}});
    let op = json!({"type":"object","oneOf":[{"required":["op","leaf"],"properties":{"op":{"const":"put"},"leaf":{"$ref":"#/$defs/leaf"}}},{"required":["op","path"],"properties":{"op":{"const":"del"},"entity":entity,"path":string}}]});
    json!({"$schema":"https://json-schema.org/draft/2020-12/schema","$id":"https://neverhuman.dev/schemas/isr.feed.v1.schema.json",
        "$defs":{"leaf":leaf},"type":"object","required":["seq","observed_at"],"properties":{"seq":seq,"observed_at":timestamp},
        "oneOf":[{"required":["schema","source","generation","entities","leaves"],"properties":{"schema":{"const":"isr.feed/v1"},"source":{"enum":["admiralty","jeryu","jankurai"]},"generation":{"type":"string","minLength":1},"entities":{"type":"array","items":project},"leaves":{"type":"array","maxItems":MAX_LEAVES,"items":{"$ref":"#/$defs/leaf"}}}},
        {"required":["ops"],"properties":{"ops":{"type":"array","maxItems":256,"items":op}}}]})
}

/// Resolved paths make historical playback independent of later registry changes.
#[derive(Debug, Serialize, Deserialize)]
pub struct Batch {
    pub source: String,
    pub generation: String,
    pub seq: u64,
    pub projects: Option<BTreeMap<String, (String, Entity)>>,
    pub removed: Vec<String>,
    pub puts: BTreeMap<String, Leaf>,
}
impl Batch {
    pub fn project(&self, map: &mut BTreeMap<String, Value>) {
        for path in &self.removed {
            map.remove(path);
        }
        for (path, leaf) in &self.puts {
            map.insert(path.clone(), leaf.value.clone());
        }
    }
}
