import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { buildCalendarServer } from "./index.js";

test("mcp-calendar-reminders persists events & reminders durably and supports update/cancel", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "isr-cal-test-"));
  const storePath = path.join(dir, "calendar.json");
  try {
    const srv = buildCalendarServer(storePath);
    const created = await srv.handleRequest({
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: { name: "create_event", arguments: { title: "Lunch with Sam", start: "Friday 12:00" } }
    });
    const res = created?.["result"] as Record<string, unknown>;
    assert.equal(res["isError"], false);
    const evt = res["structuredContent"] as Record<string, unknown>;
    const id = String(evt["id"]);

    await srv.handleRequest({
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: { name: "create_reminder", arguments: { text: "Review ISR v1.0 release notes" } }
    });

    // Reload from disk in a fresh server instance to verify persistence!
    const srv2 = buildCalendarServer(storePath);
    const list = await srv2.handleRequest({
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: { name: "list_schedule", arguments: {} }
    });
    const listRes = (list?.["result"] as Record<string, unknown>)["structuredContent"] as Record<
      string,
      unknown
    >;
    assert.equal(listRes["count"], 1);

    const rems = await srv2.handleRequest({
      jsonrpc: "2.0",
      id: 4,
      method: "tools/call",
      params: { name: "list_reminders", arguments: {} }
    });
    const remRes = (rems?.["result"] as Record<string, unknown>)["structuredContent"] as Record<
      string,
      unknown
    >;
    assert.equal(remRes["count"], 1);

    await srv2.handleRequest({
      jsonrpc: "2.0",
      id: 5,
      method: "tools/call",
      params: { name: "cancel_event", arguments: { id } }
    });
    const listAfter = await srv2.handleRequest({
      jsonrpc: "2.0",
      id: 6,
      method: "tools/call",
      params: { name: "list_schedule", arguments: {} }
    });
    const afterRes = (listAfter?.["result"] as Record<string, unknown>)[
      "structuredContent"
    ] as Record<string, unknown>;
    assert.equal(afterRes["count"], 0);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("a corrupt or ambiguous calendar is never replaced by empty state", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "isr-calendar-invalid-"));
  const store = path.join(dir, "calendar.json");
  const event = { id: "same", title: "Lunch", start: "noon" };
  try {
    for (const data of ["{", "null", JSON.stringify({ events: [event, event], reminders: [] }),
      JSON.stringify({ events: [null], reminders: [] }),
      JSON.stringify({ events: [], reminders: [{ id: "a", text: "call", done: 0 }] })]) {
      fs.writeFileSync(store, data);
      assert.throws(() => buildCalendarServer(store));
      assert.equal(fs.readFileSync(store, "utf8"), data);
    }
  } finally {
    fs.rmSync(dir, { recursive: true });
  }
});
