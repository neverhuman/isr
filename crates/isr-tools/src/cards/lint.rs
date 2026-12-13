//! Confusability & collision linter for `isr.instant/v1` tables (U1.7).
//!
//! Catches at load time:
//! - duplicate literal phrases in overlapping scopes
//! - collisions with immutable kernel reflexes
//! - prefix shadowing where a `prefix_safe = false` command is a strict prefix
//!   of another phrase in an overlapping scope
//! - clashes with declared `not` negative phrases

use std::collections::HashSet;

use super::router;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintIssue {
    pub code: &'static str,
    pub row_id: String,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct LintEntry {
    pub id: String,
    pub phrases: Vec<String>,
    pub scopes: Vec<String>,
    pub prefix_safe: bool,
    pub allow_kernel_override: bool,
    pub negatives: Vec<String>,
}

pub fn scopes_overlap(a: &[String], b: &[String]) -> bool {
    a.iter().any(|sa| b.iter().any(|sb| sb == sa))
}

pub fn lint_entries(entries: &[LintEntry]) -> Vec<LintIssue> {
    let mut issues = Vec::new();
    let mut all_negatives: HashSet<&str> = HashSet::new();
    for entry in entries {
        for neg in &entry.negatives {
            all_negatives.insert(neg.as_str());
        }
    }

    for (i, a) in entries.iter().enumerate() {
        for phrase in &a.phrases {
            if !a.allow_kernel_override
                && (router::reserved(phrase) || crate::match_reflex(phrase).is_some())
            {
                issues.push(LintIssue {
                    code: "KERNEL_COLLISION",
                    row_id: a.id.clone(),
                    detail: format!("phrase '{phrase}' collides with immutable kernel reflex"),
                });
            }
            if all_negatives.contains(phrase.as_str()) {
                issues.push(LintIssue {
                    code: "NEGATIVE_CLASH",
                    row_id: a.id.clone(),
                    detail: format!("phrase '{phrase}' also appears in hard negatives"),
                });
            }
        }
        for b in &entries[i + 1..] {
            if !scopes_overlap(&a.scopes, &b.scopes) {
                continue;
            }
            for pa in &a.phrases {
                for pb in &b.phrases {
                    if pa == pb {
                        issues.push(LintIssue {
                            code: "DUPLICATE_PHRASE",
                            row_id: b.id.clone(),
                            detail: format!("duplicate phrase '{pb}' with '{}'", a.id),
                        });
                    } else if !a.prefix_safe && is_token_prefix(pa, pb) {
                        issues.push(LintIssue {
                            code: "PREFIX_SHADOW",
                            row_id: a.id.clone(),
                            detail: format!(
                                "non-prefix-safe '{pa}' shadows longer phrase '{pb}' in '{}'",
                                b.id
                            ),
                        });
                    } else if !b.prefix_safe && is_token_prefix(pb, pa) {
                        issues.push(LintIssue {
                            code: "PREFIX_SHADOW",
                            row_id: b.id.clone(),
                            detail: format!(
                                "non-prefix-safe '{pb}' shadows longer phrase '{pa}' in '{}'",
                                a.id
                            ),
                        });
                    }
                }
            }
        }
    }
    issues
}

fn is_token_prefix(short: &str, long: &str) -> bool {
    long.len() > short.len()
        && long.starts_with(short)
        && long.as_bytes().get(short.len()) == Some(&b' ')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_prefix_shadow_and_allows_disjoint_scopes() {
        let entries = vec![
            LintEntry {
                id: "cmd.one".into(),
                phrases: vec!["fleet".into()],
                scopes: vec!["global".into()],
                prefix_safe: false,
                allow_kernel_override: false,
                negatives: vec![],
            },
            LintEntry {
                id: "cmd.two".into(),
                phrases: vec!["fleet status".into()],
                scopes: vec!["global".into()],
                prefix_safe: true,
                allow_kernel_override: false,
                negatives: vec![],
            },
        ];
        let issues = lint_entries(&entries);
        assert!(issues.iter().any(|i| i.code == "PREFIX_SHADOW"));

        let disjoint = vec![
            LintEntry {
                id: "session.save".into(),
                phrases: vec!["next".into()],
                scopes: vec!["list".into()],
                prefix_safe: true,
                allow_kernel_override: true,
                negatives: vec![],
            },
            LintEntry {
                id: "approval.next".into(),
                phrases: vec!["next".into()],
                scopes: vec!["approval".into()],
                prefix_safe: true,
                allow_kernel_override: true,
                negatives: vec![],
            },
        ];
        assert!(lint_entries(&disjoint).is_empty());
    }
}
