import test from "node:test";
import assert from "node:assert/strict";
import { buildFleetMonitorServer, parseRuns } from "./index.js";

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

test("fleet observations reject ambiguous identities, invalid dates and impossible progress", () => {
  const run = { run_id: "r", node: "A", phase: "running", completed: 1, total: 3,
    revision: 7, updated_at: "2026-01-01T00:00:00Z" };
  assert.equal(parseRuns({ A: run })?.get("a")?.completed, 1);
  for (const invalid of [null, [], { A: run, a: run }, { b: run }, { A: { ...run, completed: 4 } },
    { A: { ...run, updated_at: "never" } }, { A: { ...run, revision: "1" } }]) {
    assert.equal(parseRuns(invalid), null);
  }
});
