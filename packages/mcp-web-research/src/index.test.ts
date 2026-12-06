import test from "node:test";
import assert from "node:assert/strict";
import { validatePublicHttpsUrl, stripHtmlToSpokenSummary } from "./index.js";

test("validatePublicHttpsUrl blocks SSRF to loopback and non-HTTPS", () => {
  assert.throws(() => validatePublicHttpsUrl("http://example.com"));
  assert.throws(() => validatePublicHttpsUrl("https://127.0.0.1:18910/mcp"));
  assert.throws(() => validatePublicHttpsUrl("https://localhost/secret"));
  assert.equal(validatePublicHttpsUrl("https://example.com/docs").hostname, "example.com");
});

test("stripHtmlToSpokenSummary strips scripts and tags cleanly", () => {
  const html = "<html><script>alert(1)</script><body><h1>Status</h1><p>All green.</p></body></html>";
  assert.equal(stripHtmlToSpokenSummary(html), "Status All green.");
});
