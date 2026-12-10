import dns from "node:dns/promises";
import net from "node:net";
import { fileURLToPath } from "node:url";
import { createStdioMcpServer, type StdioMcpServer } from "@isr/ts-sdk";

/** Check if an IPv4 or IPv6 address belongs to loopback, link-local, CGNAT, or RFC1918/ULA ranges. */
export function isPrivateOrLoopbackIp(ip: string): boolean {
  const trimmed = ip.trim().toLowerCase().replace(/^\[|\]$/g, "");
  if (trimmed.startsWith("::ffff:")) {
    return isPrivateOrLoopbackIp(trimmed.slice("::ffff:".length));
  }
  const family = net.isIP(trimmed);
  if (family === 4) {
    const parts = trimmed.split(".").map((p) => Number.parseInt(p, 10));
    const [a = 0, b = 0] = parts;
    if (a === 0 || a === 10 || a === 127) return true;
    if (a === 169 && b === 254) return true;
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a === 100 && b >= 64 && b <= 127) return true; // CGNAT
    return false;
  }
  if (family === 6) {
    if (trimmed === "::1" || trimmed === "::") return true;
    if (trimmed.startsWith("fc") || trimmed.startsWith("fd")) return true; // ULA fc00::/7
    if (
      trimmed.startsWith("fe8") ||
      trimmed.startsWith("fe9") ||
      trimmed.startsWith("fea") ||
      trimmed.startsWith("feb")
    ) {
      return true; // Link-local fe80::/10
    }
    return false;
  }
  return false;
}

/** Reject non-HTTPS, loopback, or private-LAN URLs to prevent SSRF (HLT-023 / HLT-039). */
export function validatePublicHttpsUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== "https:") {
    throw new Error("Only https:// URLs are permitted");
  }
  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
  if (
    host === "localhost" ||
    host.endsWith(".localhost") ||
    host.endsWith(".local") ||
    host.endsWith(".internal") ||
    isPrivateOrLoopbackIp(host)
  ) {
    throw new Error(`Private or loopback host blocked: ${host}`);
  }
  return parsed;
}

async function validateResolvedDns(url: URL): Promise<void> {
  const host = url.hostname.replace(/^\[|\]$/g, "");
  if (net.isIP(host) !== 0) {
    if (isPrivateOrLoopbackIp(host)) {
      throw new Error(`Private or loopback IP blocked: ${host}`);
    }
    return;
  }
  const records = await dns.lookup(host, { all: true });
  if (records.length === 0) {
    throw new Error(`DNS resolution returned no addresses for ${host}`);
  }
  for (const rec of records) {
    if (isPrivateOrLoopbackIp(rec.address)) {
      throw new Error(`Host ${host} resolved to private/loopback IP ${rec.address}`);
    }
  }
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

export function extractHtmlLinks(html: string, baseUrl: string, limit = 15): readonly string[] {
  const links: string[] = [];
  const regex = /href\s*=\s*["'](https?:\/\/[^"'#\s]+|\/[^"'#\s]+)["']/gi;
  let match: RegExpExecArray | null = regex.exec(html);
  while (match !== null && links.length < limit) {
    const rawHref = match[1];
    if (rawHref !== undefined) {
      try {
        const resolved = new URL(rawHref, baseUrl);
        if (resolved.protocol === "https:" && !links.includes(resolved.toString())) {
          links.push(resolved.toString());
        }
      } catch {
        // Ignore malformed links
      }
    }
    match = regex.exec(html);
  }
  return links;
}

export function buildWebResearchServer(
  fetchFn: typeof fetch = globalThis.fetch,
  resolveDns = fetchFn === globalThis.fetch
): StdioMcpServer {
  const safeFetch = async (initialUrl: string): Promise<{ url: string; html: string }> => {
    let current = validatePublicHttpsUrl(initialUrl);
    for (let hop = 0; hop < 4; hop++) {
      if (resolveDns) {
        await validateResolvedDns(current);
      }
      const resp = await fetchFn(current.toString(), { redirect: "manual" });
      if (resp.status >= 300 && resp.status < 400) {
        const loc = resp.headers.get("location");
        if (loc === null) throw new Error(`Redirect without Location header from ${current.hostname}`);
        current = validatePublicHttpsUrl(new URL(loc, current).toString());
        continue;
      }
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} fetching ${current.hostname}`);
      }
      const html = await resp.text();
      return { url: current.toString(), html };
    }
    throw new Error("Too many redirects");
  };

  return createStdioMcpServer({
    name: "@isr/mcp-web-research",
    version: "1.0.0",
    resources: [],
    tools: [
      {
        name: "fetch_page_summary",
        description: "Fetch a public HTTPS page (SSRF-hardened) and return a boilerplate-stripped spoken summary.",
        inputSchema: {
          type: "object",
          properties: { url: { type: "string" } },
          required: ["url"]
        },
        handler: async (args) => {
          const urlStr = typeof args["url"] === "string" ? args["url"] : "";
          const { url, html } = await safeFetch(urlStr);
          return {
            url,
            summary: stripHtmlToSpokenSummary(html)
          };
        }
      },
      {
        name: "extract_links",
        description: "Fetch a public HTTPS page and extract up to 15 outgoing HTTPS links.",
        inputSchema: {
          type: "object",
          properties: { url: { type: "string" }, limit: { type: "integer" } },
          required: ["url"]
        },
        handler: async (args) => {
          const urlStr = typeof args["url"] === "string" ? args["url"] : "";
          const limit = Math.max(1, Math.min(30, Number(args["limit"] ?? 15)));
          const { url, html } = await safeFetch(urlStr);
          const links = extractHtmlLinks(html, url, limit);
          return { url, count: links.length, links };
        }
      }
    ]
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  buildWebResearchServer().runStdio();
}
