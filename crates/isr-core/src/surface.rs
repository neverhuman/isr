//! Pure unified Surface Protocol (`isr.surface/v1`, N2 / U5).
//!
//! One revisioned panel JSON drives both the ratatui TUI (`crates/isr-cli/src/tui/panels/`)
//! and Web Studio (`packages/isr-studio/src/panels.ts`), guaranteeing action parity
//! across voice (`say`), keyboard (`key`), and pointer clicks.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::docs::{DocPatch, DocPatchOp, IdeaStatus};

pub const SURFACE_SCHEMA_VERSION: &str = "isr.surface/v1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceAction {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub say: Option<String>,
    pub tool: String,
    #[serde(default)]
    pub args: Value,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub destructive: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffRow {
    pub kind: String, // "add" | "remove" | "change" | "conflict"
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioAbRow {
    pub prompt: String,
    pub before: String,
    pub after: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListRow {
    pub id: String,
    pub title: String,
    pub detail: String,
    #[serde(default)]
    pub badge: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SurfaceRegion {
    Ideas {
        title: String,
        items: Vec<IdeaRow>,
        listening: bool,
    },
    Diff {
        title: String,
        rows: Vec<DiffRow>,
    },
    Impact {
        token_delta: i32,
        checks_status: String,
        notes: Vec<String>,
    },
    AudioAb {
        title: String,
        rows: Vec<AudioAbRow>,
    },
    List {
        title: String,
        rows: Vec<ListRow>,
    },
    Timeline {
        title: String,
        entries: Vec<ListRow>,
    },
    Confirm {
        question: String,
        detail: String,
    },
    Text {
        title: String,
        body: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeaRow {
    pub id: String,
    pub text: String,
    pub state: String, // "applied" | "refused" | "pending"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfacePanel {
    #[serde(default = "default_surface_schema")]
    pub schema: String,
    pub panel_id: String,
    pub kind: String,
    pub title: String,
    pub revision: String,
    pub phase: String,
    #[serde(default)]
    pub badges: Vec<String>,
    pub token_delta: i32,
    pub checks_status: String,
    pub regions: Vec<SurfaceRegion>,
    pub actions: Vec<SurfaceAction>,
}

fn default_surface_schema() -> String {
    SURFACE_SCHEMA_VERSION.to_owned()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum UiEvent {
    PanelOpen {
        panel: SurfacePanel,
    },
    PanelPatch {
        panel_id: String,
        revision: String,
        panel: SurfacePanel,
    },
    PanelClose {
        panel_id: String,
    },
    ActionDispatch {
        panel_id: String,
        action_id: String,
        actor: String,
        tool: String,
        args: Value,
    },
}

impl SurfacePanel {
    /// Build the canonical `doc_edit` surface panel shared across TUI and Web Studio.
    pub fn doc_edit(
        panel_id: impl Into<String>,
        patch: &DocPatch,
        review_open: bool,
        preview_before: Option<&str>,
        preview_after: Option<&str>,
    ) -> Self {
        let phase = if review_open {
            "REVIEWING"
        } else {
            "DICTATING"
        };
        let idea_rows: Vec<IdeaRow> = patch
            .ideas
            .iter()
            .map(|idea| match &idea.status {
                IdeaStatus::Applied { .. } => IdeaRow {
                    id: idea.id.clone(),
                    text: idea.text.clone(),
                    state: "applied".into(),
                    note: None,
                },
                IdeaStatus::Refused { reason } => IdeaRow {
                    id: idea.id.clone(),
                    text: idea.text.clone(),
                    state: "refused".into(),
                    note: Some(reason.clone()),
                },
                IdeaStatus::Pending => IdeaRow {
                    id: idea.id.clone(),
                    text: idea.text.clone(),
                    state: "pending".into(),
                    note: None,
                },
            })
            .collect();

        let mut diff_rows = Vec::new();
        for op in &patch.ops {
            let (kind, text) = match op {
                DocPatchOp::SetField {
                    field,
                    before,
                    after,
                } => ("change", format!("{field}: {before} -> {after}")),
                DocPatchOp::AddRule { rule } => ("add", format!("+ rules: {rule}")),
                DocPatchOp::RemoveRule { rule } => ("remove", format!("- rules: {rule}")),
                DocPatchOp::ReplaceRule { before, after } => {
                    ("change", format!("~ rules: {before} -> {after}"))
                }
                DocPatchOp::AddAvoid { phrase } => ("remove", format!("- avoid: {phrase}")),
                DocPatchOp::RemoveAvoid { phrase } => ("add", format!("+ allow: {phrase}")),
                DocPatchOp::AppendNote { text } => ("add", format!("+ note: {text}")),
            };
            diff_rows.push(DiffRow {
                kind: kind.into(),
                text,
            });
        }
        for idea in &patch.ideas {
            if let IdeaStatus::Refused { reason } = &idea.status {
                diff_rows.push(DiffRow {
                    kind: "conflict".into(),
                    text: format!("? {} — {reason}", idea.id),
                });
            }
        }

        let mut regions = vec![
            SurfaceRegion::Ideas {
                title: "IDEAS".into(),
                items: idea_rows,
                listening: !review_open,
            },
            SurfaceRegion::Diff {
                title: patch.doc_kind.label().to_ascii_uppercase(),
                rows: diff_rows,
            },
            SurfaceRegion::Impact {
                token_delta: patch.token_delta,
                checks_status: if patch
                    .ideas
                    .iter()
                    .any(|i| matches!(i.status, IdeaStatus::Refused { .. }))
                {
                    "charter_refusal".into()
                } else {
                    "passed".into()
                },
                notes: vec![patch.spoken_summary.clone()],
            },
        ];

        if let (Some(before), Some(after)) = (preview_before, preview_after) {
            regions.push(SurfaceRegion::AudioAb {
                title: "AUDITION (FROZEN STATE)".into(),
                rows: vec![AudioAbRow {
                    prompt: "Status on blockers?".into(),
                    before: before.into(),
                    after: after.into(),
                }],
            });
        }

        let actions = vec![
            SurfaceAction {
                id: "save".into(),
                label: "Save".into(),
                key: Some("S".into()),
                say: Some("save".into()),
                tool: "doc.edit.command".into(),
                args: json!({"command": "save", "revision": patch.base_revision}),
                enabled: review_open,
                destructive: false,
            },
            SurfaceAction {
                id: "hear".into(),
                label: "Hear differences".into(),
                key: Some("H".into()),
                say: Some("differences".into()),
                tool: "doc.edit.command".into(),
                args: json!({"command": "review changes", "revision": patch.base_revision}),
                enabled: !patch.ideas.is_empty(),
                destructive: false,
            },
            SurfaceAction {
                id: "try".into(),
                label: "Try it".into(),
                key: Some("T".into()),
                say: Some("try it".into()),
                tool: "doc.edit.command".into(),
                args: json!({"command": "try it", "revision": patch.base_revision}),
                enabled: review_open,
                destructive: false,
            },
            SurfaceAction {
                id: "add".into(),
                label: "Keep editing".into(),
                key: Some("A".into()),
                say: Some("keep editing".into()),
                tool: "doc.edit.command".into(),
                args: json!({"command": "keep editing", "revision": patch.base_revision}),
                enabled: review_open,
                destructive: false,
            },
            SurfaceAction {
                id: "discard".into(),
                label: "Discard".into(),
                key: Some("D".into()),
                say: Some("discard".into()),
                tool: "doc.edit.command".into(),
                args: json!({"command": "discard", "revision": patch.base_revision}),
                enabled: true,
                destructive: true,
            },
        ];

        Self {
            schema: SURFACE_SCHEMA_VERSION.to_owned(),
            panel_id: panel_id.into(),
            kind: "doc_edit".into(),
            title: format!("EDITING {}", patch.doc_kind.label().to_ascii_uppercase()),
            revision: patch.base_revision.clone(),
            phase: phase.into(),
            badges: vec![format!("+{} tokens", patch.token_delta), phase.into()],
            token_delta: patch.token_delta,
            checks_status: "passed".into(),
            regions,
            actions,
        }
    }

    /// Resolve a keyboard hotkey, click action ID, or spoken phrase to the exact
    /// identical `SurfaceAction` (U5-b parity).
    pub fn resolve_action(
        &self,
        key: Option<&str>,
        action_id: Option<&str>,
        say: Option<&str>,
    ) -> Option<&SurfaceAction> {
        self.actions.iter().find(|a| {
            a.enabled
                && (action_id.is_some_and(|id| a.id.eq_ignore_ascii_case(id))
                    || key.is_some_and(|k| {
                        a.key
                            .as_deref()
                            .is_some_and(|ak| ak.eq_ignore_ascii_case(k))
                    })
                    || say.is_some_and(|s| {
                        a.say
                            .as_deref()
                            .is_some_and(|asay| asay.eq_ignore_ascii_case(s.trim()))
                    }))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::docs::{compile_doc_patch, DocKind};

    #[test]
    fn surface_panel_resolves_key_click_and_voice_to_identical_tool_call() {
        let patch = compile_doc_patch(
            DocKind::Personality,
            "rev_abc123",
            "",
            &["Lead with the blocker".into()],
        );
        let panel = SurfacePanel::doc_edit("doc_edit_1", &patch, true, None, None);
        let by_key = panel.resolve_action(Some("S"), None, None).expect("key");
        let by_click = panel
            .resolve_action(None, Some("save"), None)
            .expect("click");
        let by_say = panel.resolve_action(None, None, Some("save")).expect("say");
        assert_eq!(by_key.tool, by_click.tool);
        assert_eq!(by_click.tool, by_say.tool);
        assert_eq!(by_key.args, by_say.args);
    }
}
