import test from "node:test";
import assert from "node:assert/strict";
import { buildFleetMonitorServer } from "./index.js";

test("mcp-fleet-monitor returns xbabe2 run status and honest isError on offline Jeryu", async () => {
  const srv = buildFleetMonitorServer();
  const ok = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 1,
    method: "tools/call",
    params: { name: "get_run_status", arguments: { node: "xbabe2" } }
  });
  const okRes = ok?.["result"] as Record<string, unknown>;
  assert.equal(okRes["isError"], false);
  const sc = okRes["structuredContent"] as Record<string, unknown>;
  assert.equal(sc["completed"], 417);
  assert.equal(sc["total"], 600);

  const err = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 2,
    method: "tools/call",
    params: { name: "jeryu_workflow_status", arguments: { repo: "neverhuman/isr" } }
  });
  const errRes = err?.["result"] as Record<string, unknown>;
  assert.equal(errRes["isError"], true);
});
