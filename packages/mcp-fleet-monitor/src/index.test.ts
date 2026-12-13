import test from "node:test";
import assert from "node:assert/strict";
import { buildFleetMonitorServer } from "./index.js";

test("mcp-fleet-monitor returns observations and honest isError on missing nodes", async () => {
  const srv = buildFleetMonitorServer(new Map([["worker", {
    node: "worker", completed: 2, total: 5, run_id: "sample", phase: "running",
    revision: 1, updated_at: "2026-01-01T00:00:00Z"
  }]]));
  const ok = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 1,
    method: "tools/call",
    params: { name: "get_run_status", arguments: { node: "worker" } }
  });
  const okRes = ok?.["result"] as Record<string, unknown>;
  assert.equal(okRes["isError"], false);
  const sc = okRes["structuredContent"] as Record<string, unknown>;
  assert.equal(sc["completed"], 2);
  assert.equal(sc["total"], 5);

  const err = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 2,
    method: "tools/call",
    params: { name: "get_run_status", arguments: { node: "absent" } }
  });
  const errRes = err?.["result"] as Record<string, unknown>;
  assert.equal(errRes["isError"], true);
});
