#!/usr/bin/env bash
# Require a complete decision from the pinned auditor, even on an advisory PR.
set -euo pipefail
test -s "${REPORT_JSON:?missing audit JSON}"
test -s "${REPORT_MD:?missing audit Markdown}"
node <<'NODE'
const fs = require('node:fs');
const {score, decision} = JSON.parse(fs.readFileSync(process.env.REPORT_JSON, 'utf8'));
const {minimum_score: floor, hard_findings: blockers, passed, status} = decision;
if (status !== 'advisory' || ![score, floor, blockers].every(Number.isInteger) ||
    floor < 85 || score < 0 || score > 100 || blockers < 0 || typeof passed !== 'boolean') {
  throw new Error('Invalid audit decision');
}
const summary = 'Jankurai advisory score ' + score + '/' + floor + ', ' + blockers + ' hard findings.';
fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, summary + '\n');
if (!passed || score < floor || blockers > 0) {
  console.log('::warning::' + summary + ' Release blocked.');
} else if (process.env.AUDIT_OUTCOME !== 'success') {
  throw new Error('Auditor failed despite a passing decision');
}
NODE
