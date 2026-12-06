import test from "node:test";
import assert from "node:assert/strict";
import { buildCalendarServer } from "./index.js";

test("mcp-calendar-reminders creates and lists events", async () => {
  const srv = buildCalendarServer();
  const created = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 1,
    method: "tools/call",
    params: { name: "create_event", arguments: { title: "Lunch with Sam", start: "Friday 12:00" } }
  });
  const res = created?.["result"] as Record<string, unknown>;
  assert.equal(res["isError"], false);

  const list = await srv.handleRequest({
    jsonrpc: "2.0",
    id: 2,
    method: "tools/call",
    params: { name: "list_schedule", arguments: {} }
  });
  const listRes = (list?.["result"] as Record<string, unknown>)["structuredContent"] as Record<
    string,
    unknown
  >;
  assert.equal(listRes["count"], 1);
});
