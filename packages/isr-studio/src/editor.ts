import { request, type IncomingMessage, type ServerResponse } from "node:http";

// Forward exactly one endpoint. Never put credentials in URLs or follow redirects.
export async function proxyEditor(req: IncomingMessage, res: ServerResponse, daemon: string): Promise<void> {
  const reject = (code: number) => { res.writeHead(code).end(); };
  const { authorization, origin } = req.headers;
  const post = req.method === "POST";
  if (req.socket.remoteAddress !== "127.0.0.1" || req.socket.localAddress !== "127.0.0.1" ||
      req.headers.host !== "127.0.0.1:" + req.socket.localPort ||
      ((origin !== undefined || post) && origin !== "http://" + req.headers.host) ||
      req.headers["x-isr-editor"] !== "1") return reject(403);
  if (req.headersDistinct.authorization?.length !== 1 || !authorization || !/^Bearer [!-~]{32,256}$/.test(authorization)) return reject(401);
  if (!post && req.method !== "GET") return reject(405);
  if (post && req.headers["content-type"] !== "application/json") return reject(415);
  const upstream = new URL(daemon);
  if (upstream.protocol !== "http:" || upstream.hostname !== "127.0.0.1") return reject(403);
  const length = Number(req.headers["content-length"] ?? 0);
  if (req.headers["transfer-encoding"] || length > 20480 || post !== (length > 0)) return reject(400);
  try {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(chunk as Buffer);
    // A dedicated socket avoids ambient proxy settings and automatic redirects.
    const outgoing = request(new URL("/owner/editor", upstream), {
      method: post ? "POST" : "GET", agent: false,
      headers: { Authorization: authorization, "Content-Type": "application/json", "Content-Length": length },
      signal: AbortSignal.timeout(5000)
    }, (response) => {
      if (response.statusCode !== 200) {
        response.resume();
        return reject(response.statusCode && response.statusCode >= 400 ? response.statusCode : 502);
      }
      res.writeHead(200, { "Content-Type": "application/json", "X-Content-Type-Options": "nosniff" });
      response.on("error", () => res.destroy()).pipe(res);
    });
    outgoing.on("error", () => res.headersSent ? res.destroy() : reject(502));
    outgoing.end(Buffer.concat(chunks));
  } catch {
    reject(502);
  }
}
