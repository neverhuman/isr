import test from "node:test";
import assert from "node:assert/strict";
import { resolveScopedPath, buildDevWorkspaceServer } from "./index.js";

test("resolveScopedPath blocks directory traversal outside root", () => {
  assert.throws(() => resolveScopedPath("/tmp/safe-root", "../../etc/passwd"));
  assert.equal(resolveScopedPath("/tmp/safe-root", "src/main.rs"), "/tmp/safe-root/src/main.rs");
});

test("mcp-dev-workspace rejects traversal and non-allowlisted checks, and serves repo_pulse", async () => {
  const srv = buildDevWorkspaceServer(process.cwd());
  const trav = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 1,
    method: "tools/call",
    params: { name: "read_file_lines", arguments: { path: "../../../etc/passwd" } }
  });
  assert.equal((trav?.["result"] as Record<string, unknown>)["isError"], true);

  const badCheck = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 2,
    method: "tools/call",
    params: { name: "run_allowlisted_check", arguments: { check: "rm -rf /" } }
  });
  assert.equal((badCheck?.["result"] as Record<string, unknown>)["isError"], true);

  const pulse = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 3,
    method: "tools/call",
    params: { name: "repo_pulse", arguments: {} }
  });
  const pulseRes = pulse?.["result"] as Record<string, unknown>;
  assert.equal(pulseRes["isError"], false);
  const sc = pulseRes["structuredContent"] as Record<string, unknown>;
  assert.ok(typeof sc["spoken"] === "string" && sc["spoken"].length > 5);
});
