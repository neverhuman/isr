import { fileURLToPath } from "node:url";
import { createStdioMcpServer, type StdioMcpServer } from "@isr/ts-sdk";

/** Reject non-HTTPS, loopback, or private-LAN URLs to prevent SSRF (HLT-023 / HLT-039). */
export function validatePublicHttpsUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== "https:") {
    throw new Error("Only https:// URLs are permitted");
  }
  const host = parsed.hostname.toLowerCase();
  if (
    host === "localhost" ||
    host === "127.0.0.1" ||
    host === "::1" ||
    host.startsWith("10.") ||
    host.startsWith("192.168.") ||
    host.startsWith("169.254.")
  ) {
    throw new Error(`Private or loopback host blocked: ${host}`);
  }
  return parsed;
}

export function stripHtmlToSpokenSummary(html: string, maxChars = 400): string {
  const clean = html
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return clean.slice(0, maxChars);
}

export function buildWebResearchServer(fetchFn: typeof fetch = globalThis.fetch): StdioMcpServer {
  return createStdioMcpServer({
    name: "@isr/mcp-web-research",
    version: "0.2.0",
    resources: [],
    tools: [
      {
        name: "fetch_page_summary",
        description: "Fetch a public HTTPS page and return a boilerplate-stripped spoken summary.",
        inputSchema: {
          type: "object",
          properties: { url: { type: "string" } },
          required: ["url"]
        },
        handler: async (args) => {
          const urlStr = typeof args["url"] === "string" ? args["url"] : "";
          const safeUrl = validatePublicHttpsUrl(urlStr);
          const resp = await fetchFn(safeUrl.toString());
          if (!resp.ok) {
            throw new Error(`HTTP ${resp.status} fetching ${safeUrl.hostname}`);
          }
          const html = await resp.text();
          return {
            url: safeUrl.toString(),
            summary: stripHtmlToSpokenSummary(html)
          };
        }
      }
    ]
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  buildWebResearchServer().runStdio();
}
