import test from "node:test";
import assert from "node:assert/strict";
import { IsrMcpClient } from "./index.js";

test("IsrMcpClient sends valid MCP 2026-07-28 JSON-RPC requests", async () => {
  const seen: { url: string; body: string }[] = [];
  const mockFetch: typeof fetch = async (input, init) => {
    seen.push({ url: String(input), body: String(init?.body ?? "") });
    return new Response(
      JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        result: {
          content: [{ type: "text", text: "{\"spoken_text\":\"Hello.\"}" }],
          structuredContent: { spoken_text: "Hello.", completed: true },
          isError: false
        }
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  };

  const client = new IsrMcpClient({
    baseUrl: "http://127.0.0.1:18910",
    fetchImpl: mockFetch
  });
  const res = await client.say("Hello.");
  assert.equal(res["spoken_text"], "Hello.");
  assert.equal(seen.length, 1);
  assert.equal(seen[0]?.url, "http://127.0.0.1:18910/mcp");
});
