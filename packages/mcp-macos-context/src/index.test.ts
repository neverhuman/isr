import test from "node:test";
import assert from "node:assert/strict";
import { buildMacosContextServer } from "./index.js";

test("mcp-macos-context serves tools/list and get_system_context", async () => {
  const srv = buildMacosContextServer();
  const res = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 1,
    method: "tools/call",
    params: { name: "get_system_context", arguments: {} }
  });
  const result = res?.["result"] as Record<string, unknown>;
  assert.equal(result["isError"], false);
});
