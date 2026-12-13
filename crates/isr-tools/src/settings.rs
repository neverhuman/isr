//! Typed Settings Registry (`isr-tools::settings`):
//! Single source of truth for voice/TUI/Studio-modifiable product settings with strict validation,
//! speakable aliases, diff-from-defaults, explainability, and atomic reset.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SettingKind {
    Bool,
    Float { min: f64, max: f64 },
    Int { min: i64, max: i64 },
    Enum { allowed: Vec<String> },
    String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettingSpec {
    pub key: String,
    pub description: String,
    pub aliases: Vec<String>,
    pub kind: SettingKind,
    pub default_value: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettingDiffEntry {
    pub key: String,
    pub current: Value,
    pub default: Value,
    pub description: String,
}

#[derive(Debug, Clone)]
pub struct SettingsRegistry {
    specs: BTreeMap<String, SettingSpec>,
    values: BTreeMap<String, Value>,
}

impl Default for SettingsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SettingsRegistry {
    pub fn new() -> Self {
        let mut reg = Self {
            specs: BTreeMap::new(),
            values: BTreeMap::new(),
        };
        for spec in builtin_setting_specs() {
            reg.values
                .insert(spec.key.clone(), spec.default_value.clone());
            reg.specs.insert(spec.key.clone(), spec);
        }
        reg
    }

    pub fn resolve_key(&self, key_or_alias: &str) -> Option<String> {
        let q = key_or_alias.trim().to_ascii_lowercase();
        if self.specs.contains_key(&q) {
            return Some(q);
        }
        for spec in self.specs.values() {
            if spec.aliases.iter().any(|a| a.eq_ignore_ascii_case(&q)) {
                return Some(spec.key.clone());
            }
        }
        None
    }

    pub fn get(&self, key_or_alias: &str) -> Option<&Value> {
        let key = self.resolve_key(key_or_alias)?;
        self.values.get(&key)
    }

    pub fn spec(&self, key_or_alias: &str) -> Option<&SettingSpec> {
        let key = self.resolve_key(key_or_alias)?;
        self.specs.get(&key)
    }

    pub fn list_specs(&self) -> Vec<&SettingSpec> {
        self.specs.values().collect()
    }

    pub fn all_values(&self) -> &BTreeMap<String, Value> {
        &self.values
    }

    /// Validate and set a typed setting, returning `(canonical_key, old_value, new_value)`.
    pub fn set(
        &mut self,
        key_or_alias: &str,
        value: Value,
    ) -> Result<(String, Value, Value), String> {
        let key = self
            .resolve_key(key_or_alias)
            .ok_or_else(|| format!("unknown setting '{key_or_alias}'"))?;
        let spec = self
            .specs
            .get(&key)
            .ok_or_else(|| format!("missing spec for '{key}'"))?;
        let coerced = validate_and_coerce(&spec.kind, value, &key)?;
        let old = self
            .values
            .insert(key.clone(), coerced.clone())
            .unwrap_or_else(|| spec.default_value.clone());
        Ok((key, old, coerced))
    }

    /// Reset a single setting (or all settings if `key_or_alias` is `None`) to defaults.
    pub fn reset(
        &mut self,
        key_or_alias: Option<&str>,
    ) -> Result<Vec<(String, Value, Value)>, String> {
        match key_or_alias {
            Some(k) => {
                let key = self
                    .resolve_key(k)
                    .ok_or_else(|| format!("unknown setting '{k}'"))?;
                let default_val = self
                    .specs
                    .get(&key)
                    .ok_or_else(|| format!("missing spec for '{key}'"))?
                    .default_value
                    .clone();
                let old = self
                    .values
                    .insert(key.clone(), default_val.clone())
                    .unwrap_or_else(|| default_val.clone());
                Ok(vec![(key, old, default_val)])
            }
            None => {
                let mut changes = Vec::new();
                for (k, spec) in &self.specs {
                    let old = self
                        .values
                        .insert(k.clone(), spec.default_value.clone())
                        .unwrap_or_else(|| spec.default_value.clone());
                    if old != spec.default_value {
                        changes.push((k.clone(), old, spec.default_value.clone()));
                    }
                }
                Ok(changes)
            }
        }
    }

    pub fn diff_from_defaults(&self) -> Vec<SettingDiffEntry> {
        let mut diffs = Vec::new();
        for (k, spec) in &self.specs {
            let cur = self
                .values
                .get(k)
                .cloned()
                .unwrap_or_else(|| spec.default_value.clone());
            if cur != spec.default_value {
                diffs.push(SettingDiffEntry {
                    key: k.clone(),
                    current: cur,
                    default: spec.default_value.clone(),
                    description: spec.description.clone(),
                });
            }
        }
        diffs
    }

    pub fn explain(&self, key_or_alias: &str) -> Result<String, String> {
        let spec = self
            .spec(key_or_alias)
            .ok_or_else(|| format!("unknown setting '{key_or_alias}'"))?;
        let cur = self.values.get(&spec.key).unwrap_or(&spec.default_value);
        Ok(format!(
            "{}: {} (current: {}, default: {}).",
            spec.key, spec.description, cur, spec.default_value
        ))
    }
}

fn validate_and_coerce(kind: &SettingKind, val: Value, key: &str) -> Result<Value, String> {
    match kind {
        SettingKind::Bool => match val {
            Value::Bool(b) => Ok(Value::Bool(b)),
            Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "on" | "yes" | "1" => Ok(Value::Bool(true)),
                "false" | "off" | "no" | "0" => Ok(Value::Bool(false)),
                _ => Err(format!("setting '{key}' expects boolean, got '{s}'")),
            },
            _ => Err(format!("setting '{key}' expects boolean")),
        },
        SettingKind::Float { min, max } => {
            let num = match &val {
                Value::Number(n) => n.as_f64(),
                Value::String(s) => s.trim().parse::<f64>().ok(),
                _ => None,
            }
            .ok_or_else(|| format!("setting '{key}' expects a number"))?;
            if !num.is_finite() || num < *min || num > *max {
                return Err(format!(
                    "setting '{key}' value {num} out of range [{min}, {max}]"
                ));
            }
            Ok(json!(num))
        }
        SettingKind::Int { min, max } => {
            let num = match &val {
                Value::Number(n) => n.as_i64(),
                Value::String(s) => s.trim().parse::<i64>().ok(),
                _ => None,
            }
            .ok_or_else(|| format!("setting '{key}' expects an integer"))?;
            if num < *min || num > *max {
                return Err(format!(
                    "setting '{key}' value {num} out of range [{min}, {max}]"
                ));
            }
            Ok(json!(num))
        }
        SettingKind::Enum { allowed } => {
            let s = val
                .as_str()
                .ok_or_else(|| format!("setting '{key}' expects string enum"))?
                .trim()
                .to_ascii_lowercase();
            if allowed.iter().any(|a| a == &s) {
                Ok(Value::String(s))
            } else {
                Err(format!(
                    "setting '{key}' must be one of [{}], got '{s}'",
                    allowed.join(", ")
                ))
            }
        }
        SettingKind::String => match val {
            Value::String(s) => Ok(Value::String(s)),
            other => Ok(Value::String(other.to_string())),
        },
    }
}

pub fn builtin_setting_specs() -> Vec<SettingSpec> {
    vec![
        SettingSpec {
            key: "ui.mode".into(),
            description: "Theme polarity (dark, light, or auto terminal detection).".into(),
            aliases: vec!["theme.mode".into(), "mode".into()],
            kind: SettingKind::Enum {
                allowed: vec!["dark".into(), "light".into(), "auto".into()],
            },
            default_value: json!("dark"),
        },
        SettingSpec {
            key: "ui.preset".into(),
            description: "Active OKLCH theme preset.".into(),
            aliases: vec!["theme.preset".into(), "theme".into()],
            kind: SettingKind::Enum {
                allowed: vec![
                    "obsidian".into(),
                    "paper".into(),
                    "ember".into(),
                    "solar".into(),
                    "phosphor".into(),
                    "nord".into(),
                    "slate-light".into(),
                    "oled".into(),
                ],
            },
            default_value: json!("obsidian"),
        },
        SettingSpec {
            key: "ui.layout".into(),
            description: "TUI layout density (zen, normal, studio).".into(),
            aliases: vec!["layout".into(), "density".into()],
            kind: SettingKind::Enum {
                allowed: vec!["zen".into(), "normal".into(), "studio".into()],
            },
            default_value: json!("normal"),
        },
        SettingSpec {
            key: "ui.cvd".into(),
            description: "Color-vision-deficiency safety mode.".into(),
            aliases: vec!["colorblind".into(), "cvd".into()],
            kind: SettingKind::Enum {
                allowed: vec![
                    "none".into(),
                    "deuteranopia".into(),
                    "protanopia".into(),
                    "tritanopia".into(),
                ],
            },
            default_value: json!("none"),
        },
        SettingSpec {
            key: "voice.speed".into(),
            description: "XSR speech synthesis speed multiplier.".into(),
            aliases: vec!["speed".into(), "speaking_speed".into()],
            kind: SettingKind::Float { min: 0.5, max: 2.0 },
            default_value: json!(1.5),
        },
        SettingSpec {
            key: "voice.speaker".into(),
            description: "XSR speaker voice index.".into(),
            aliases: vec!["speaker".into(), "voice".into()],
            kind: SettingKind::Int { min: 0, max: 32 },
            default_value: json!(0),
        },
        SettingSpec {
            key: "audio.muted".into(),
            description: "Mute live microphone capture.".into(),
            aliases: vec!["muted".into(), "mic_muted".into()],
            kind: SettingKind::Bool,
            default_value: json!(false),
        },
        SettingSpec {
            key: "audio.barge_in".into(),
            description: "Allow full-duplex voice barge-in interruption while ISR speaks.".into(),
            aliases: vec!["barge_in".into(), "interruptible".into()],
            kind: SettingKind::Bool,
            default_value: json!(true),
        },
        SettingSpec {
            key: "initiative.dnd".into(),
            description: "Do Not Disturb: suppress proactive notifications below Page priority."
                .into(),
            aliases: vec!["dnd".into(), "do_not_disturb".into()],
            kind: SettingKind::Bool,
            default_value: json!(false),
        },
        SettingSpec {
            key: "initiative.budget_per_hour".into(),
            description: "Maximum proactive spoken interruptions per hour.".into(),
            aliases: vec!["initiative_budget".into()],
            kind: SettingKind::Int { min: 0, max: 60 },
            default_value: json!(6),
        },
        SettingSpec {
            key: "privacy.private_mode".into(),
            description: "Zero-leak Private Mode: strip speech/prompts from durable Tape.".into(),
            aliases: vec!["private_mode".into(), "private".into()],
            kind: SettingKind::Bool,
            default_value: json!(false),
        },
        SettingSpec {
            key: "safety.read_only".into(),
            description: "Hands-off Read-Only lock: block all write/external-comms/spend tools."
                .into(),
            aliases: vec!["read_only".into(), "hands_off".into()],
            kind: SettingKind::Bool,
            default_value: json!(false),
        },
        SettingSpec {
            key: "mind.persona".into(),
            description: "Active voice persona identifier.".into(),
            aliases: vec!["persona".into()],
            kind: SettingKind::String,
            default_value: json!("Jarvis"),
        },
        SettingSpec {
            key: "mind.verbosity".into(),
            description: "Spoken response verbosity preset (terse, concise, detailed).".into(),
            aliases: vec!["verbosity".into(), "brevity".into()],
            kind: SettingKind::Enum {
                allowed: vec!["terse".into(), "concise".into(), "detailed".into()],
            },
            default_value: json!("concise"),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_registry_validates_aliases_diffs_and_resets() {
        let mut reg = SettingsRegistry::new();
        assert!(reg.diff_from_defaults().is_empty());

        let (k, old, new) = reg.set("speed", json!(1.75)).expect("set speed");
        assert_eq!(k, "voice.speed");
        assert_eq!(old, json!(1.5));
        assert_eq!(new, json!(1.75));
        assert_eq!(reg.diff_from_defaults().len(), 1);

        // Out-of-range rejected
        assert!(reg.set("voice.speed", json!(5.0)).is_err());
        // Invalid enum rejected
        assert!(reg.set("ui.mode", json!("neon")).is_err());

        let explanation = reg.explain("voice.speed").expect("explain");
        assert!(explanation.contains("1.75"));

        let reset = reg.reset(Some("voice.speed")).expect("reset");
        assert_eq!(reset.len(), 1);
        assert!(reg.diff_from_defaults().is_empty());
    }
}
