// Pictures from given places; used by pipeline/preview.py. The program comes from dist, the models from public/world
// as they are now; tiles in OUT/near replace the street tiles.
import { existsSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { extname, join, normalize } from "node:path";
import { chromium } from "playwright-core";
import { NOON, openAt } from "./moment.ts";

const [out, ...views] = process.argv.slice(2);
const dist = new URL("../dist/", import.meta.url).pathname;
const models = new URL("../public/world/", import.meta.url).pathname;
const types: Record<string, string> = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm" };
const server = createServer((request, response) => {
  const path = normalize(decodeURIComponent(new URL(request.url!, "http://x").pathname));
  const model = path.startsWith("/world/") ? path.slice(7).replace(/\.gz$/, "") : "";
  const own = join(out, model);
  const file = model.startsWith("near/") && existsSync(own) ? own : model ? join(models, model) : join(dist, path === "/" ? "index.html" : path);
  if (!existsSync(file)) return void response.writeHead(404).end();
  response.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" }).end(readFileSync(file));
});
await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
const browser = await chromium.launch({ channel: "chrome", args: ["--use-angle=gl", "--ignore-gpu-blocklist", "--enable-gpu"] });
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 900 } });
  page.on("pageerror", (e) => console.log("error:", e.message));
  page.on("console", (m) => m.type() === "error" && !m.text().includes("404") && console.log("error:", m.text()));
  await openAt(page, NOON);
  await page.goto(`http://127.0.0.1:${(server.address() as AddressInfo).port}/`);
  await page.waitForFunction(() => "cusco" in window, null, { timeout: 60000 });
  await page.addStyleTag({ content: "body > :not(canvas) { display: none !important }" });
  for (const view of views) {
    const [name, rest] = [view.slice(0, view.indexOf("=")), view.slice(view.indexOf("=") + 1)];
    const [x, n, yaw, pitch, fov] = rest.split(",").map(Number);
    await page.evaluate(`cusco.stand(${x},${n},${yaw},${pitch}); cusco.scene.activeCamera.fov=${fov}`);
    await page.waitForFunction("cusco.waiting(60) === 0", null, { timeout: 30000 });
    await page.waitForTimeout(2000); // the shadows follow
    await page.screenshot({ path: join(out, `${name}.png`) });
  }
} finally {
  await browser.close();
  server.close();
}
