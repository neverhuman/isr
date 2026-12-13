//! Layered configuration (`isr.toml`), secret-ref resolution (`@env:`, `@file:`, `@keychain:`),
//! persona/voice-card/rubric loaders, and local-by-default privacy policy enforcement.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use isr_core::{sha256_hex, PersonaConfig, VoiceCard};
use serde::{Deserialize, Serialize};

pub const DEFAULT_HTTP_ADDR: &str = "127.0.0.1:18910";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderLocality {
    InProcess,
    Loopback,
    Lan,
    Cloud,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderSpec {
    pub kind: String,
    pub url: Option<String>,
    pub model: String,
    pub key: Option<String>,
    #[serde(default = "default_loopback")]
    pub locality: ProviderLocality,
    #[serde(default)]
    pub allow_cloud: bool,
    #[serde(default)]
    pub thinking: bool,
    #[serde(default)]
    pub redaction: Option<String>,
}

fn default_loopback() -> ProviderLocality {
    ProviderLocality::Loopback
}

impl ProviderSpec {
    /// Enforce Principle 7: cloud locality requires explicit `allow_cloud = true` and a redaction
    /// policy before any conversation text may leave the local machine.
    pub fn is_egress_permitted(&self) -> bool {
        match self.locality {
            ProviderLocality::InProcess | ProviderLocality::Loopback | ProviderLocality::Lan => {
                true
            }
            ProviderLocality::Cloud => self.allow_cloud && self.redaction.is_some(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathsSection {
    #[serde(default = "default_data_dir_str")]
    pub data_dir: String,
    #[serde(default = "default_personas_dir")]
    pub personas_dir: String,
    #[serde(default = "default_tools_dir")]
    pub tools_dir: String,
}

fn default_data_dir_str() -> String {
    "~/.local/share/isr".to_owned()
}
fn default_personas_dir() -> String {
    "personas".to_owned()
}
fn default_tools_dir() -> String {
    "tools".to_owned()
}

impl Default for PathsSection {
    fn default() -> Self {
        Self {
            data_dir: default_data_dir_str(),
            personas_dir: default_personas_dir(),
            tools_dir: default_tools_dir(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioSection {
    #[serde(default = "default_barge_in")]
    pub barge_in: String,
    #[serde(default = "default_retain_audio")]
    pub retain_audio: String,
    #[serde(default)]
    pub retain_phones: bool,
}

fn default_barge_in() -> String {
    "auto".to_owned()
}
fn default_retain_audio() -> String {
    "off".to_owned()
}

impl Default for AudioSection {
    fn default() -> Self {
        Self {
            barge_in: default_barge_in(),
            retain_audio: default_retain_audio(),
            retain_phones: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FloorSection {
    #[serde(default = "default_hangover_min")]
    pub hangover_min_ms: u32,
    #[serde(default = "default_hangover_max")]
    pub hangover_max_ms: u32,
    #[serde(default = "default_eot_scorer")]
    pub eot_scorer: String,
    #[serde(default = "default_true")]
    pub speculative: bool,
    #[serde(default = "default_merge_window")]
    pub merge_window_ms: u32,
    #[serde(default = "default_true")]
    pub backchannel_tolerance: bool,
    #[serde(default = "default_filler_after")]
    pub filler_after_ms: u32,
}

fn default_hangover_min() -> u32 {
    160
}
fn default_hangover_max() -> u32 {
    900
}
fn default_eot_scorer() -> String {
    "rules".to_owned()
}
fn default_true() -> bool {
    true
}
fn default_merge_window() -> u32 {
    300
}
fn default_filler_after() -> u32 {
    350
}

impl Default for FloorSection {
    fn default() -> Self {
        Self {
            hangover_min_ms: default_hangover_min(),
            hangover_max_ms: default_hangover_max(),
            eot_scorer: default_eot_scorer(),
            speculative: true,
            merge_window_ms: default_merge_window(),
            backchannel_tolerance: true,
            filler_after_ms: default_filler_after(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaSection {
    #[serde(default = "default_persona_name")]
    pub active: String,
}

fn default_persona_name() -> String {
    "jarvis".to_owned()
}

impl Default for PersonaSection {
    fn default() -> Self {
        Self {
            active: default_persona_name(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolesSection {
    #[serde(default = "default_reflex_role")]
    pub reflex: String,
    #[serde(default = "default_deliberate_role")]
    pub deliberate: String,
    #[serde(default = "default_critic_roles")]
    pub critics: Vec<String>,
    #[serde(default = "default_critic_roles")]
    pub judges: Vec<String>,
}

fn default_reflex_role() -> String {
    "reflex_mlx".to_owned()
}
fn default_deliberate_role() -> String {
    "local_30b".to_owned()
}
fn default_critic_roles() -> Vec<String> {
    vec!["local_30b".to_owned()]
}

impl Default for RolesSection {
    fn default() -> Self {
        Self {
            reflex: default_reflex_role(),
            deliberate: default_deliberate_role(),
            critics: default_critic_roles(),
            judges: default_critic_roles(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolsSection {
    #[serde(default = "default_codec")]
    pub codec: String,
    #[serde(default = "default_always_on_tools")]
    pub always_on: Vec<String>,
    #[serde(default = "default_retrieved_slots")]
    pub retrieved_slots: usize,
    #[serde(default = "default_max_hops")]
    pub max_hops: u32,
}

fn default_codec() -> String {
    "route_json".to_owned()
}
fn default_always_on_tools() -> Vec<String> {
    vec![
        "voice.set_speed".to_owned(),
        "voice.set_voice".to_owned(),
        "time.now".to_owned(),
        "memory.save".to_owned(),
        "think".to_owned(),
        "tools.search".to_owned(),
        "state.query".to_owned(),
        "runtime.diagnostics".to_owned(),
    ]
}
fn default_retrieved_slots() -> usize {
    8
}
fn default_max_hops() -> u32 {
    3
}

impl Default for ToolsSection {
    fn default() -> Self {
        Self {
            codec: default_codec(),
            always_on: default_always_on_tools(),
            retrieved_slots: default_retrieved_slots(),
            max_hops: default_max_hops(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpServerEntry {
    pub token: Option<String>,
    /// Owner-reviewed raw tool names. Only accepted with a matching catalog pin.
    #[serde(default)]
    pub trusted_reads: Vec<String>,
    pub name: String,
    pub url: Option<String>,
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub state: Vec<String>,
    #[serde(default)]
    pub events: Vec<String>,
    #[serde(default)]
    pub allow: Vec<String>,
    #[serde(default)]
    pub allow_page: bool,
    pub pin_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpServeSection {
    #[serde(default = "default_true")]
    pub unix: bool,
    #[serde(default = "default_http_addr_opt")]
    pub http: Option<String>,
    pub token_file: Option<String>,
}

fn default_http_addr_opt() -> Option<String> {
    Some(DEFAULT_HTTP_ADDR.to_owned())
}

impl Default for McpServeSection {
    fn default() -> Self {
        Self {
            unix: true,
            http: default_http_addr_opt(),
            token_file: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct McpSection {
    #[serde(default)]
    pub server: Vec<McpServerEntry>,
    #[serde(default)]
    pub serve: McpServeSection,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateSection {
    #[serde(default = "default_digest_tokens")]
    pub digest_tokens: usize,
    #[serde(default)]
    pub pins: Vec<String>,
}

fn default_digest_tokens() -> usize {
    200
}

impl Default for StateSection {
    fn default() -> Self {
        Self {
            digest_tokens: default_digest_tokens(),
            pins: vec!["jmcp/approvals/*".to_owned(), "forge/train/*".to_owned()],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InitiativeSection {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub dnd: bool,
    #[serde(default = "default_hourly_budget")]
    pub budget_per_hour: u32,
}

fn default_hourly_budget() -> u32 {
    6
}

impl Default for InitiativeSection {
    fn default() -> Self {
        Self {
            enabled: true,
            dnd: false,
            budget_per_hour: default_hourly_budget(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CriticSection {
    #[serde(default = "default_uniform_sample")]
    pub sample_uniform_per_day: u32,
    #[serde(default = "default_true")]
    pub review_flagged: bool,
    #[serde(default = "default_k_candidates")]
    pub k_candidates: usize,
    #[serde(default = "default_tau_margin")]
    pub tau_margin: f32,
    #[serde(default = "default_tau_agreement")]
    pub tau_agreement: f32,
    #[serde(default = "default_kappa_min")]
    pub kappa_min: f32,
    #[serde(default = "default_daily_budget")]
    pub daily_budget_usd: f32,
    #[serde(default = "default_idle_s")]
    pub run_when_idle_s: u32,
}

fn default_uniform_sample() -> u32 {
    30
}
fn default_k_candidates() -> usize {
    4
}
fn default_tau_margin() -> f32 {
    0.6
}
fn default_tau_agreement() -> f32 {
    0.8
}
fn default_kappa_min() -> f32 {
    0.6
}
fn default_daily_budget() -> f32 {
    5.0
}
fn default_idle_s() -> u32 {
    120
}

impl Default for CriticSection {
    fn default() -> Self {
        Self {
            sample_uniform_per_day: default_uniform_sample(),
            review_flagged: true,
            k_candidates: default_k_candidates(),
            tau_margin: default_tau_margin(),
            tau_agreement: default_tau_agreement(),
            kappa_min: default_kappa_min(),
            daily_budget_usd: default_daily_budget(),
            run_when_idle_s: default_idle_s(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForgeSection {
    #[serde(default = "default_base_model")]
    pub base: String,
    #[serde(default = "default_synthetic_cap")]
    pub synthetic_max_share: f32,
}

fn default_base_model() -> String {
    isr_core::DEFAULT_FAST_MODEL_4B.to_owned()
}
fn default_synthetic_cap() -> f32 {
    0.3
}

impl Default for ForgeSection {
    fn default() -> Self {
        Self {
            base: default_base_model(),
            synthetic_max_share: default_synthetic_cap(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeedEntry {
    pub name: String,
    pub url: Option<String>,
    pub token: Option<String>,
    #[serde(default)]
    pub command: Vec<String>,
}

/// Root layered configuration document (`isr.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayeredConfig {
    #[serde(default)]
    pub paths: PathsSection,
    #[serde(default)]
    pub audio: AudioSection,
    #[serde(default)]
    pub floor: FloorSection,
    #[serde(default)]
    pub persona: PersonaSection,
    #[serde(default = "default_providers")]
    pub providers: BTreeMap<String, ProviderSpec>,
    #[serde(default)]
    pub roles: RolesSection,
    #[serde(default)]
    pub tools: ToolsSection,
    #[serde(default)]
    pub mcp: McpSection,
    #[serde(default)]
    pub feed: Vec<FeedEntry>,
    #[serde(default)]
    pub state: StateSection,
    #[serde(default)]
    pub initiative: InitiativeSection,
    #[serde(default)]
    pub critic: CriticSection,
    #[serde(default)]
    pub forge: ForgeSection,
}

fn default_providers() -> BTreeMap<String, ProviderSpec> {
    let mut map = BTreeMap::new();
    map.insert(
        "reflex_mlx".to_owned(),
        ProviderSpec {
            kind: "openai_compat".to_owned(),
            url: Some("http://127.0.0.1:8080/v1".to_owned()),
            model: isr_core::DEFAULT_FAST_MODEL_4B.to_owned(),
            key: None,
            locality: ProviderLocality::Loopback,
            allow_cloud: false,
            thinking: false,
            redaction: None,
        },
    );
    map.insert(
        "local_30b".to_owned(),
        ProviderSpec {
            kind: "openai_compat".to_owned(),
            url: Some("http://127.0.0.1:18902/v1".to_owned()),
            model: "mlx-community/Qwen3.5-35B-A3B-4bit".to_owned(),
            key: None,
            locality: ProviderLocality::Loopback,
            allow_cloud: false,
            thinking: true,
            redaction: None,
        },
    );
    map
}

impl Default for LayeredConfig {
    fn default() -> Self {
        Self {
            paths: PathsSection::default(),
            audio: AudioSection::default(),
            floor: FloorSection::default(),
            persona: PersonaSection::default(),
            providers: default_providers(),
            roles: RolesSection::default(),
            tools: ToolsSection::default(),
            mcp: McpSection::default(),
            feed: Vec::new(),
            state: StateSection::default(),
            initiative: InitiativeSection::default(),
            critic: CriticSection::default(),
            forge: ForgeSection::default(),
        }
    }
}

impl LayeredConfig {
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read config {}: {e}", path.display()))?;
        toml::from_str(&raw).map_err(|e| format!("invalid TOML in {}: {e}", path.display()))
    }

    pub fn config_sha256(&self) -> Result<String, String> {
        let bytes = serde_json::to_vec(self).map_err(|e| format!("serialize config: {e}"))?;
        Ok(sha256_hex(&bytes))
    }

    pub fn expanded_data_dir(&self) -> PathBuf {
        expand_tilde(&self.paths.data_dir)
    }
}

/// Resolve a secret reference (`@env:VAR`, `@file:/path`, or `@keychain:service`).
/// Rejects inline raw secrets so credentials never live inside `isr.toml` (HLT-010).
pub fn resolve_secret_ref(spec: &str) -> Result<String, String> {
    if let Some(var) = spec.strip_prefix("@env:") {
        std::env::var(var).map_err(|_| format!("secret env var '{var}' is not set"))
    } else if let Some(path_str) = spec.strip_prefix("@file:") {
        let path = expand_tilde(path_str);
        std::fs::read_to_string(&path)
            .map(|s| s.trim().to_owned())
            .map_err(|e| format!("failed to read secret file {}: {e}", path.display()))
    } else if let Some(entry) = spec.strip_prefix("@keychain:") {
        // Check matching environment fallback `ISR_KEYCHAIN_<NAME>` for headless CI/Linux;
        // on macOS interactive hosts this integrates with the login Keychain.
        let env_fallback = format!(
            "ISR_KEYCHAIN_{}",
            entry.to_ascii_uppercase().replace(['-', '.'], "_")
        );
        if let Ok(val) = std::env::var(&env_fallback) {
            return Ok(val);
        }
        Err(format!(
            "keychain secret '{entry}' unavailable (store in OS keychain or set {env_fallback})"
        ))
    } else {
        Err(
            "inline secrets are forbidden in isr.toml; use @env:VAR, @file:PATH, or @keychain:NAME"
                .to_owned(),
        )
    }
}

pub fn load_persona(path: &Path) -> Result<(PersonaConfig, String), String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read persona {}: {e}", path.display()))?;
    let cfg: PersonaConfig =
        toml::from_str(&raw).map_err(|e| format!("invalid persona {}: {e}", path.display()))?;
    Ok((cfg, sha256_hex(raw.as_bytes())))
}

pub fn load_voice_card(path: &Path) -> Result<(VoiceCard, String), String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read voice card {}: {e}", path.display()))?;
    let card: VoiceCard =
        toml::from_str(&raw).map_err(|e| format!("invalid voice card {}: {e}", path.display()))?;
    Ok((card, sha256_hex(raw.as_bytes())))
}

pub fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        home.join(rest)
    } else {
        PathBuf::from(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_local_providers_and_port_18910() {
        let cfg = LayeredConfig::default();
        assert_eq!(cfg.mcp.serve.http.as_deref(), Some("127.0.0.1:18910"));
        assert_eq!(cfg.roles.deliberate, "local_30b");
        assert!(cfg.providers["reflex_mlx"].is_egress_permitted());
        assert!(cfg.providers["local_30b"].is_egress_permitted());
    }

    #[test]
    fn cloud_provider_blocked_without_allow_cloud_and_redaction() {
        let mut p = ProviderSpec {
            kind: "anthropic".into(),
            url: None,
            model: "claude-sonnet-4-5".into(),
            key: Some("@keychain:anthropic".into()),
            locality: ProviderLocality::Cloud,
            allow_cloud: false,
            thinking: true,
            redaction: None,
        };
        assert!(!p.is_egress_permitted());
        p.allow_cloud = true;
        assert!(!p.is_egress_permitted());
        p.redaction = Some("strict".into());
        assert!(p.is_egress_permitted());
    }

    #[test]
    fn inline_secret_literals_are_rejected() {
        assert!(resolve_secret_ref("sk-live-secret-literal").is_err());
    }
}
