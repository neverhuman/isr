//! Agent-friendly structured diagnostic errors with local repair hints (HLT-017).

use serde::{Deserialize, Serialize};
use std::fmt;

/// Typed diagnostic error carrying remediation context for operators and coding agents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsrDiagnosticError {
    pub code: String,
    pub purpose: String,
    pub reason: String,
    pub common_fixes: Vec<String>,
    pub docs_url: String,
    pub repair_hint: String,
}

impl IsrDiagnosticError {
    pub fn new(
        code: impl Into<String>,
        purpose: impl Into<String>,
        reason: impl Into<String>,
        common_fixes: Vec<String>,
        docs_url: impl Into<String>,
        repair_hint: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            purpose: purpose.into(),
            reason: reason.into(),
            common_fixes,
            docs_url: docs_url.into(),
            repair_hint: repair_hint.into(),
        }
    }
}

impl fmt::Display for IsrDiagnosticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} — {} (repair: {}; docs: {})",
            self.code, self.purpose, self.reason, self.repair_hint, self.docs_url
        )
    }
}

impl std::error::Error for IsrDiagnosticError {}
