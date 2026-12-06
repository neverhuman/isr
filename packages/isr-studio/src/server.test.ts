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
