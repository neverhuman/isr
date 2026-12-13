import test from "node:test";
import assert from "node:assert/strict";
import { renderStudioHtml, createStudioServer } from "./server.js";
import type { AddressInfo } from "node:net";

test("Studio HTML renders semantic landmarks, ARIA labels, SSE subscription, and test console (HLT-013/014)", () => {
  const html = renderStudioHtml("http://127.0.0.1:18910");
  assert.ok(html.includes("<header role=\"banner\">"));
  assert.ok(html.includes("<main role=\"main\">"));
  assert.ok(html.includes("aria-label=\"Blind A/B voting\""));
  assert.ok(html.includes("aria-label=\"Speak or inject state\""));
  assert.ok(html.includes("new EventSource("));
  assert.ok(html.includes("lang=\"en\""));
  assert.ok(!renderStudioHtml("http://127.0.0.1:18910\"><script>").includes("<script></script>"));
});

test("Studio HTTP server responds with 200 HTML and health JSON", async () => {
  const srv = createStudioServer({ isrdUrl: "http://127.0.0.1:18910" });
  await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", resolve));
  try {
    const { port } = srv.address() as AddressInfo;
    const htmlResp = await fetch(`http://127.0.0.1:${port}/`);
    assert.equal(htmlResp.status, 200);
    assert.ok((await htmlResp.text()).includes("Interactive Live Test Console"));

    const healthResp = await fetch(`http://127.0.0.1:${port}/health`);
    assert.equal(healthResp.status, 200);
    const health = (await healthResp.json()) as { ok: boolean };
    assert.equal(health.ok, true);
  } finally {
    await new Promise<void>((resolve) => srv.close(() => resolve()));
  }
});

test("owner proxy scopes credentials and forwards one conditional command without retries", async (t) => {
  const { createServer } = await import("node:http");
  const token = "Bearer " + "z".repeat(32);
  const seen: string[] = [];
  const daemon = createServer(async (req, res) => {
    assert.equal(req.headers.authorization, token);
    assert.equal(req.headers.origin, undefined);
    assert.equal(req.headers.cookie, undefined);
    let body = "";
    for await (const chunk of req) body += String(chunk);
    seen.push(req.method + " " + req.url + " " + body);
    if (req.method === "POST") res.writeHead(409).end("private conflict details");
    else res.writeHead(200).end(JSON.stringify({ revision: "r1" }));
  });
  const listen = async (server: import("node:http").Server) => {
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    t.after(() => { server.close(); });
    return "http://127.0.0.1:" + (server.address() as AddressInfo).port;
  };
  const origin = await listen(createStudioServer({ isrdUrl: await listen(daemon) }));
  const endpoint = origin + "/owner/editor";
  const headers = { Authorization: token, "X-ISR-Editor": "1", Origin: origin, "Content-Type": "application/json", Cookie: "never=send" };
  const body = JSON.stringify({ revision: "r1", text: "save" });
  const page = await (await fetch(origin + "/docs/persona")).text();
  assert.ok(page.includes('data-edit="save"') && page.includes('data-edit="edit mission"'));
  assert.ok(!page.includes(token) && !page.includes("localStorage") && !page.includes("sessionStorage"));
  assert.throws(() => createStudioServer({ isrdUrl: "http://127.0.0.1/?key=test" }));
  assert.equal((await fetch(endpoint + "?token=invalid", { headers })).status, 404);
  assert.equal((await fetch(endpoint, { headers: { "X-ISR-Editor": "1" } })).status, 401);
  assert.equal((await fetch(endpoint, { method: "POST", headers: { ...headers, Origin: "http://localhost" }, body })).status, 403);
  assert.deepEqual(seen, []);
  const view = await fetch(endpoint, { headers });
  assert.equal(view.headers.get("cache-control"), "no-store");
  assert.deepEqual(await view.json(), { revision: "r1" });
  const conflict = await fetch(endpoint, { method: "POST", headers, body });
  assert.equal(conflict.status, 409);
  assert.equal(await conflict.text(), "");
  assert.deepEqual(seen, ["GET /owner/editor ", "POST /owner/editor " + body]);
});

test("another surface cannot re-arm Save or move an unsent idea into another draft", async () => {
  const { runInNewContext } = await import("node:vm");
  const { mountEditor } = await import("./panels.js");
  const nodes = new Map<string, ReturnType<typeof makeNode>>();
  function makeNode(id: string) {
    return {
      hidden: false, disabled: false, value: "", textContent: "", dataset: { edit: id },
      onclick: () => {}, querySelectorAll: () => [element("review changes"), element("save")]
    };
  }
  function element(id: string): ReturnType<typeof makeNode> {
    if (!nodes.has(id)) nodes.set(id, makeNode(id));
    return nodes.get(id)!;
  }
  const commands: string[] = [];
  const view = { revision: "one", document: "mission.md", current: "current", additions: "note", review: true };
  let poll = () => {};
  const lock = runInNewContext("(" + mountEditor.toString() + ")()", {
    AbortController,
    document: { getElementById: element, addEventListener: () => {} },
    window: { confirm: () => true, addEventListener: () => {}, setInterval: (fn: () => void) => { poll = fn; } },
    fetch: (_url: string, init: {body?: string}) => {
      if (init.body) {
        commands.push((JSON.parse(init.body) as {text: string}).text);
        view.revision = "two";
      }
      return Response.json(view);
    }
  }) as () => void;
  const flush = () => new Promise<void>((resolve) => setImmediate(resolve));
  element("owner-key").value = "x".repeat(32);
  element("unlock").onclick();
  await flush();
  assert.equal(element("save").disabled, true);
  element("review changes").onclick();
  await flush();
  assert.equal(element("save").disabled, false);
  view.revision = "three";
  poll();
  await flush();
  assert.equal(element("save").disabled, true);
  element("save").onclick();
  view.document = "personality.md";
  view.review = false;
  view.revision = "four";
  poll();
  await flush();
  element("idea").value = "keep this local";
  view.document = "mission.md";
  view.revision = "five";
  poll();
  await flush();
  assert.equal(element("actions").disabled, true);
  element("reload").onclick();
  await flush();
  assert.equal(element("idea").value, "");
  assert.equal(element("unsent").textContent, "keep this local");
  assert.deepEqual(commands, ["review changes"]);
  view.document = "unregistered.md";
  view.revision = "six";
  poll();
  await flush();
  assert.equal(element("editor-session").hidden, true);
  assert.equal(element("save").disabled, true);
  lock();
  await flush();
  assert.equal(element("editor-session").hidden, true);
  for (const id of ["current", "additions", "unsent"]) assert.equal(element(id).textContent, "");
});

test("Studio renders shared isr.surface/v1 fixtures with full action and SSE patch parity (U5-a/b)", async () => {
  const { readFileSync } = await import("node:fs");
  const { resolve, dirname } = await import("node:path");
  const { fileURLToPath } = await import("node:url");
  const { renderSurfacePanelHtml } = await import("./panels.js");
  const { SurfacePanelStore } = await import("./stream.js");

  const here = dirname(fileURLToPath(import.meta.url));
  const fixtureDir = resolve(here, "../../../fixtures/surface");
  const store = new SurfacePanelStore();

  for (const file of ["doc_edit_persona.json", "doc_edit_mission.json"]) {
    const panel = JSON.parse(readFileSync(resolve(fixtureDir, file), "utf8"));
    store.apply({ event: "panel_open", panel });
    const rendered = renderSurfacePanelHtml(store.get(panel.panel_id)!);
    assert.ok(rendered.includes(panel.title), `${file}: missing title`);
    for (const action of panel.actions) {
      assert.ok(rendered.includes(`data-surface-action="${action.id}"`), `${file}: missing action ${action.id}`);
      assert.ok(rendered.includes(`data-tool="${action.tool}"`), `${file}: missing tool ${action.tool}`);
      if (action.key) assert.ok(rendered.includes(`data-key="${action.key}"`), `${file}: missing key`);
      if (action.say) assert.ok(rendered.includes(`data-say="${action.say}"`), `${file}: missing say`);
    }
  }

  store.apply({ event: "panel_close", panel_id: "doc_edit_mission" });
  assert.equal(store.get("doc_edit_mission"), undefined);
  assert.equal(store.list().length, 1);
});

test("Studio /ui/events route proxies loopback SSE stream cleanly", async (t) => {
  const { createServer } = await import("node:http");
  const daemon = createServer((req, res) => {
    if (req.url === "/ui/events") {
      res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-store" });
      res.end('data: {"event":"panel_close","panel_id":"hub_status"}\n\n');
      return;
    }
    res.writeHead(404).end();
  });
  await new Promise<void>((resolve) => daemon.listen(0, "127.0.0.1", resolve));
  t.after(() => { daemon.close(); });
  const daemonPort = (daemon.address() as AddressInfo).port;
  const studio = createStudioServer({ isrdUrl: `http://127.0.0.1:${daemonPort}` });
  await new Promise<void>((resolve) => studio.listen(0, "127.0.0.1", resolve));
  t.after(() => { studio.close(); });
  const studioPort = (studio.address() as AddressInfo).port;
  const resp = await fetch(`http://127.0.0.1:${studioPort}/ui/events`);
  assert.equal(resp.status, 200);
  assert.ok((resp.headers.get("content-type") ?? "").includes("text/event-stream"));
  const body = await resp.text();
  assert.ok(body.includes('"event":"panel_close"'));
});

test("Studio serves the live status module and validates updates before display", async (t) => {
  const studio = createStudioServer();
  await new Promise<void>(resolve => studio.listen(0, "127.0.0.1", resolve));
  t.after(() => { studio.close(); });
  const base = "http://127.0.0.1:" + (studio.address() as AddressInfo).port;
  const html = await (await fetch(base)).text();
  assert.match(html, /import \{ mountHubStatus \} from "\/ui\/stream.js"/);
  assert.match(html, /mountHubStatus\(container\)/);
  const module = await fetch(base + "/ui/stream.js");
  assert.match(module.headers.get("content-type") ?? "", /javascript/);
  assert.match(await module.text(), /export function mountHubStatus/);

  const { mountHubStatus } = await import("./stream.js");
  let receive: (frame: string) => void = () => assert.fail("no stream");
  let disconnect: () => void = () => assert.fail("no disconnect handler");
  let closed = false;
  class FakeSource {
    onerror?: () => void;
    onmessage?: (msg: { data: string }) => void;
    constructor(url: string) {
      assert.equal(url, "/ui/events");
      receive = data => this.onmessage?.({ data });
      disconnect = () => this.onerror?.();
    }
    close() { closed = true; }
  }
  const original = Object.getOwnPropertyDescriptor(globalThis, "EventSource");
  Object.defineProperty(globalThis, "EventSource", { configurable: true, value: FakeSource });
  t.after(() => {
    if (original) Object.defineProperty(globalThis, "EventSource", original);
    else Reflect.deleteProperty(globalThis, "EventSource");
  });
  const element = { textContent: "", hidden: true };
  const stop = mountHubStatus(element);
  const panel = { schema: "isr.surface/v1", panel_id: "hub_status", kind: "status", title: "ISR HUB",
    phase: "READY", revision: "1", badges: [], token_delta: 0, checks_status: "passed", actions: [], regions: [] };
  const patch = { event: "panel_patch", panel_id: panel.panel_id, revision: "2",
    panel: { ...panel, revision: "2", phase: "UPDATED", badges: ["ui.change"] } };
  receive(JSON.stringify({ event: "panel_open", panel }));
  assert.equal(element.hidden, false);
  assert.equal(element.textContent, "ISR HUB · READY");
  receive("{");
  receive(JSON.stringify({ event: "panel_open", panel: { panel_id: "hub_status" } }));
  receive(JSON.stringify({ ...patch, panel_id: "other" }));
  receive(JSON.stringify({ ...patch, revision: "3" }));
  receive(JSON.stringify({ ...patch, panel: { ...patch.panel, token_delta: "invalid" } }));
  assert.equal(element.textContent, "ISR HUB · READY");
  receive(JSON.stringify(patch));
  assert.equal(element.textContent, "ISR HUB · UPDATED · ui.change");
  receive(JSON.stringify({ event: "panel_close", panel_id: panel.panel_id }));
  receive(JSON.stringify(patch));
  assert.equal(element.hidden, true);
  assert.equal(element.textContent, "");
  receive(JSON.stringify({ event: "panel_open", panel }));
  disconnect();
  assert.equal(element.hidden, true);
  receive(JSON.stringify({ event: "panel_open", panel }));
  assert.equal(element.hidden, false);
  stop();
  assert.equal(element.hidden, true);
  assert.equal(closed, true);
});
