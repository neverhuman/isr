# Release Process & Rollback Guide

## Version Sources
- Rust workspace version: `Cargo.toml` (`[workspace.package].version`)
- TypeScript workspace version: `package.json` (`version`)
- Speech model pins: `pins.toml` (`JSR v6.2.0` @ `00b38c75`, `XSR v6.1.0` "Kestrel" on `main@f2357ba0` `v6.2.0` `W1440`-ready engine)
- Release history: `CHANGELOG.md`

## Pre-Release Verification
1. Run `bash ops/ci/security.sh` and `bash ops/ci/quality-gates.sh` locally and verify exit code `0`.
2. Build release binaries via `./ops/demo/build-local.sh` and verify SHA-256 model manifests (`target/release/isr verify-pins`).
3. Confirm GitHub Actions `Security & Supply-Chain Gate` and `Local-Parity Verification (ubuntu-latest, macos-15)` pass on the release commit.

## Rollback Guidance
- **Runtime binaries:** Restore a verified artifact or revert the merge commit on `main` (`git revert <sha>`) and rebuild with `./ops/demo/build-local.sh`.
- **Fine-tuned LoRA adapters:** Roll back atomically with `isr adapter rollback` (switches the active adapter pointer without mutating prior snapshots).
- **Tape SQLite index:** If the read index ever diverges from the immutable hash-chained JSONL segments, rebuild deterministically via `isr tape rebuild-index && isr tape verify`.

## Release gate evidence

Keep a private manifest for the candidate commit with run IDs, platform,
toolchain, exit status and SHA-256 of each report. Missing evidence blocks
promotion. Record each of the following checks.

- Run the security and quality commands above, `just audit` and
  `bash ops/ci/replay.sh`. Require 85 points and zero hard findings.
  Retain native macOS 15 and Linux job receipts separately.
- Back up a synthetic tape and its journal with the runtime stopped. Restore
  the backup into an isolated profile, rebuild its index and compare the
  event chain and operation IDs before and after restart.
- For monitoring, capture stream gaps, freshness and operation reconciliation
  from the replay run. Test abuse controls with a stale head, a revoked
  permission and duplicate submissions. Require zero unauthorized effects.
- Exercise rollback in the isolated profile with the previous verified
  binary and adapter. Verify the restored tape and check that no completed
  operation runs again. Retain the original artifacts and immutable tags.
