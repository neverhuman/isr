# Ops & CI Agent Guidance

- **Owns:** `ops/ci/` local-parity lanes, `ops/git-hooks/`, `ops/demo/` speech showcase scripts, and `.github/workflows/ci.yml`.
- **Forbidden:** Never inline unversioned shell commands in workflows when an `ops/ci/*.sh` lane exists; never use mutable GitHub Action refs (`@main`, `@v4`); never put secrets in URLs or logs.
- **Proof lane:** `bash ops/ci/security.sh && bash ops/ci/quality-gates.sh`
