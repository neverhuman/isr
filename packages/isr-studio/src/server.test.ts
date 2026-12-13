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
