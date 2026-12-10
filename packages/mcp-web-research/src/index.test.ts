import test from "node:test";
import assert from "node:assert/strict";
import {
  validatePublicHttpsUrl,
  isPrivateOrLoopbackIp,
  stripHtmlToSpokenSummary,
  extractHtmlLinks
} from "./index.js";

test("validatePublicHttpsUrl blocks SSRF to loopback, RFC1918 172.16-31, IPv6 ULA/link-local, and non-HTTPS", () => {
  assert.throws(() => validatePublicHttpsUrl("http://example.com"));
  assert.throws(() => validatePublicHttpsUrl("https://127.0.0.1:18910/mcp"));
  assert.throws(() => validatePublicHttpsUrl("https://localhost/secret"));
  assert.throws(() => validatePublicHttpsUrl("https://172.16.0.5/internal"));
  assert.throws(() => validatePublicHttpsUrl("https://172.31.255.1/admin"));
  assert.throws(() => validatePublicHttpsUrl("https://[fc00::1]/ula"));
  assert.throws(() => validatePublicHttpsUrl("https://[fe80::1]/link"));
  assert.equal(isPrivateOrLoopbackIp("100.64.1.2"), true);
  assert.equal(isPrivateOrLoopbackIp("::ffff:127.0.0.1"), true);
  assert.equal(isPrivateOrLoopbackIp("8.8.8.8"), false);
  assert.equal(validatePublicHttpsUrl("https://example.com/docs").hostname, "example.com");
});

test("stripHtmlToSpokenSummary and extractHtmlLinks parse HTML safely", () => {
  const html =
    '<html><script>alert(1)</script><body><h1>Status</h1><p>All green.</p><a href="https://example.com/a">A</a><a href="/b">B</a></body></html>';
  assert.equal(stripHtmlToSpokenSummary(html), "Status All green. A B");
  const links = extractHtmlLinks(html, "https://example.com");
  assert.deepEqual(links, ["https://example.com/a", "https://example.com/b"]);
});
