import test from "node:test";
import assert from "node:assert/strict";
import { resolveScopedPath, buildDevWorkspaceServer } from "./index.js";

test("resolveScopedPath blocks directory traversal outside root", () => {
  assert.throws(() => resolveScopedPath("/tmp/safe-root", "../../etc/passwd"));
  assert.equal(resolveScopedPath("/tmp/safe-root", "src/main.rs"), "/tmp/safe-root/src/main.rs");
});

test("mcp-dev-workspace rejects traversal via read_file_lines tool", async () => {
  const srv = buildDevWorkspaceServer(process.cwd());
  const res = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 1,
    method: "tools/call",
    params: { name: "read_file_lines", arguments: { path: "../../../etc/passwd" } }
  });
  const result = res?.["result"] as Record<string, unknown>;
  assert.equal(result["isError"], true);
});
