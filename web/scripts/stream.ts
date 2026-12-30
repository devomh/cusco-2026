// Runs along streets on a 20 Mbit/s connection and reports plain houses close by and slow frames.
// Needs `pnpm build` first. `node scripts/stream.ts 0` runs one route; give several to run them side by side
// (then only the loading counts, because the pages compete for the graphics card).
import { chromium } from "playwright-core";
import { preview } from "vite";
import { NOON, openAt } from "./moment.ts";

const CLOSE = 60; // metres within which every house has to be detailed
const SPEED = 6;
const SECONDS = 50;
// Where each run starts and the places it heads for.
const ROUTES: [number, number][][] = [
  [[-24, -24], [230, 80], [160, 240]],
  [[-24, -24], [-60, 280], [100, 270]],
  [[-24, -24], [-280, -60], [-200, 200]],
  [[-24, -24], [120, -260], [280, -60]],
];
const picked = process.argv.slice(2).map(Number);
const routes = picked.length ? picked : [0, 1, 2, 3];
const port = 4190 + routes[0];
const server = await preview({ preview: { port, strictPort: true } });
const browser = await chromium.launch({ channel: "chrome", args: ["--use-angle=gl", "--ignore-gpu-blocklist", "--enable-gpu"] });

async function run(route: number) {
  const context = await browser.newContext({ viewport: { width: 1600, height: 900 } });
  const page = await context.newPage();
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  await openAt(page, NOON);
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => "cusco" in window, null, { timeout: 60000 });
  await page.waitForFunction("cusco.waiting(125) === 0", null, { timeout: 60000 });
  await page.waitForTimeout(2500);
  const network = await context.newCDPSession(page);
  await network.send("Network.emulateNetworkConditions", { offline: false, latency: 60, downloadThroughput: 20e6 / 8, uploadThroughput: 5e6 / 8 });
  const result = await page.evaluate(
    async ({ stops, seconds, speed, close }) => {
      const { stand, waiting, detailed, walker } = (window as any).cusco;
      const { world } = walker;
      // Shortest way through the street network.
      const key = (p: number[]) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`;
      const spots = new Map<string, number[]>();
      const links = new Map<string, Map<string, number>>();
      for (const street of world.streets) {
        if (street.kind === "corridor") continue;
        for (let i = 1; i < street.points.length; i++) {
          const [a, b] = [street.points[i - 1], street.points[i]];
          if (Math.hypot(a[0], a[1]) > 298 || Math.hypot(b[0], b[1]) > 298) continue;
          for (const [p, q] of [[a, b], [b, a]]) {
            spots.set(key(p), p);
            if (!links.has(key(p))) links.set(key(p), new Map());
            links.get(key(p))!.set(key(q), Math.hypot(a[0] - b[0], a[1] - b[1]));
          }
        }
      }
      const reach = (from: string) => {
        const far = new Map([[from, 0]]);
        const back = new Map<string, string>();
        const open = new Set([from]);
        while (open.size) {
          const here = [...open].reduce((a, b) => (far.get(a)! <= far.get(b)! ? a : b));
          open.delete(here);
          for (const [next, length] of links.get(here)!) {
            const total = far.get(here)! + length;
            if (total < (far.get(next) ?? Infinity)) {
              far.set(next, total);
              back.set(next, here);
              open.add(next);
            }
          }
        }
        return { far, back };
      };
      const nearest = (p: number[], among: Iterable<string>) => [...among].reduce((a, b) => (Math.hypot(spots.get(a)![0] - p[0], spots.get(a)![1] - p[1]) <= Math.hypot(spots.get(b)![0] - p[0], spots.get(b)![1] - p[1]) ? a : b));
      // Start in the largest connected part.
      let here = [...links.keys()].filter((k) => Math.hypot(spots.get(k)![0] - stops[0][0], spots.get(k)![1] - stops[0][1]) < 60).reduce((a, b) => (reach(a).far.size >= reach(b).far.size ? a : b));
      const path = [spots.get(here)!];
      for (const stop of stops.slice(1)) {
        const { far, back } = reach(here);
        const goal = nearest(stop, far.keys());
        const leg: number[][] = [];
        for (let k = goal; k !== here; k = back.get(k)!) leg.push(spots.get(k)!);
        path.push(...leg.reverse());
        here = goal;
      }
      const slow: string[] = [];
      const gaps: number[] = [];
      let [at, along, plain, worst, frames] = [1, 0, 0, 0, 0];
      let p = path[0];
      const start = performance.now();
      let last = start;
      await new Promise<void>((done) => {
        const step = (now: number) => {
          const gap = now - last;
          last = now;
          frames++;
          gaps.push(gap);
          if (gap > 50) slow.push(`${gap.toFixed(0)} ms at ${p.map((v) => v.toFixed(0))}`);
          let left = speed * Math.min(gap / 1000, 0.25);
          along += left;
          let yaw = 0;
          while (left > 0 && at < path.length) {
            const [dx, dn] = [path[at][0] - p[0], path[at][1] - p[1]];
            const d = Math.hypot(dx, dn);
            yaw = Math.atan2(dx, dn);
            const go = Math.min(d, left);
            if (d > 0) p = [p[0] + (dx / d) * go, p[1] + (dn / d) * go];
            left -= go;
            if (go === d) at++;
          }
          if (at >= path.length || now - start > seconds * 1000) return done();
          stand(p[0], p[1], yaw);
          const missing = waiting(close);
          if (missing) plain++;
          worst = Math.max(worst, missing);
          requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      });
      gaps.sort((a, b) => a - b);
      return { end: p.map(Math.round), street: walker.streetAt(p[0], p[1]), metres: Math.round(along), fps: Math.round((frames * 1000) / (last - start)), usual: gaps[Math.floor(gaps.length / 2)].toFixed(1), slowest: gaps.at(-1)!.toFixed(0), slow, plain, worst, detailed: detailed() };
    },
    { stops: ROUTES[route], seconds: SECONDS, speed: SPEED, close: CLOSE },
  );
  console.log(`route ${route}: ${result.metres} m to ${result.end} (${result.street}), ${result.fps} fps, frame ${result.usual} ms, slowest ${result.slowest} ms; plain houses within ${CLOSE} m in ${result.plain} frames (at most ${result.worst} tiles); ${result.detailed} tiles detailed; ${errors.length} errors`);
  if (routes.length === 1) console.log(`  ${result.slow.length} frames over 50 ms: ${result.slow.slice(0, 20).join("; ")}`);
  if (errors.length) console.log(errors.slice(0, 5));
  if (errors.length || result.plain) process.exitCode = 1;
  await context.close();
}

try {
  await Promise.all(routes.map(run));
} finally {
  await browser.close();
  await server.close();
}
