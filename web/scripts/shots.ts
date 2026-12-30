// Fixed viewpoints, a real keyboard walk and a frame-rate reading. Needs `pnpm build` first.
import { mkdirSync } from "node:fs";
import { chromium } from "playwright-core";
import { preview } from "vite";
import { NOON, openAt } from "./moment.ts";

const out = new URL("../shots/", import.meta.url).pathname;
mkdirSync(out, { recursive: true });
const server = await preview({ preview: { port: 4179, strictPort: true } });
const browser = await chromium.launch({ channel: "chrome", args: ["--use-angle=gl", "--ignore-gpu-blocklist", "--enable-gpu"] });
try {
  const page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("requestfailed", (r) => errors.push(`failed: ${r.url()}`));
  await openAt(page, NOON);
  await page.goto("http://localhost:4179/");
  await page.waitForFunction(() => "cusco" in window, null, { timeout: 60000 });

  const megabytes = async () => (((await page.evaluate("performance.getEntriesByType('resource').reduce((sum, r) => sum + r.encodedBodySize, 0)")) as number) / 1e6).toFixed(1);
  const first = await megabytes();

  const views: Record<string, string> = {
    corner: "stand(-12, -14, 0.75, -0.06)",
    cathedral: "stand(28, -48, 0.55, -0.22)",
    portal: "stand(38, -14, 0.9, -0.12)",
    carnes: "stand(-14, 22, 0.45, -0.1)",
    balcony: "stand(-3, 27, 0.35, -0.3)",
    walkway: "stand(-10, 41.5, 2.17, 0)",
    sunward: "stand(0, 0, 0.876, -1.1)",
    aerial: "fly(-40, 75, -80, 0.75, 0.5)",
    compania: "stand(3, -58, 2.3, -0.3)",
    fountain: "stand(-22, -42, 2.2, -0.12)",
    lawn: "stand(-28, -28, 0.2, -0.02)",
    comercio: "stand(-48, -55, 3.7, -0.12)",
    panes: "stand(-50, 0, 5.5, -0.12)",
    confituria: "stand(-66, -28, 4.6, -0.12)",
    skyline: "stand(-10, -30, 3.1, -0.12)",
    family: "stand(26, -22, 0.4, 0.02)",
    steps: "stand(60, -66, 0.0, -0.05)",
    north: "stand(10, -60, 5.9, -0.12)",
    above: "fly(70, 80, 60, 3.9, 0.55)",
    lane: "stand(27, 15, 0.6, 0)",
    triunfo: "stand(117, -42, 1.1, 0)",
    sol: "stand(10, -195, 2.43, 0)",
    regocijo: "stand(-122, -100, 3.3, -0.05)",
    streets: "fly(170, 90, 150, 3.9, 0.45)",
  };
  const cover = (display: string) => page.evaluate(`document.querySelector('#cover').style.display = '${display}'`);
  await cover("none");
  const speeds: string[] = [];
  await page.waitForTimeout(3000); // shaders compile and the shadow map is drawn during the first seconds
  for (const [name, call] of Object.entries(views)) {
    await page.evaluate(`cusco.${call}`);
    if (call.startsWith("stand")) await page.waitForFunction("cusco.waiting(125) === 0", null, { timeout: 30000 });
    await page.waitForTimeout(call.startsWith("fly") ? 5000 : 1200); // after a leap through the air much is drawn for the first time
    const fps = await page.evaluate(
      () =>
        new Promise<number>((done) => {
          let frames = 0;
          const from = performance.now();
          const count = (now: number) => (now - from < 1000 ? (frames++, requestAnimationFrame(count)) : done((frames * 1000) / (now - from)));
          requestAnimationFrame(count);
        }),
    );
    speeds.push(`${name} ${fps.toFixed(0)}`);
    await page.screenshot({ path: `${out}${name}.png` });
  }

  await page.evaluate("cusco.night(true)");
  for (const name of ["corner", "cathedral", "compania", "fountain", "triunfo", "sol"]) {
    await page.evaluate(`cusco.${views[name]}`);
    await page.waitForFunction("cusco.waiting(125) === 0", null, { timeout: 30000 });
    await page.waitForTimeout(1500);
    speeds.push(`${name} at night ${((await page.evaluate("cusco.engine.getFps()")) as number).toFixed(0)}`);
    await page.screenshot({ path: `${out}night-${name}.png` });
  }
  await page.evaluate("cusco.night(false)");

  console.log("fps by view:", speeds.join(", "));
  await cover("");

  const at = () => page.evaluate("cusco.getPosition()") as Promise<[number, number]>;
  await page.evaluate("cusco.stand(0, 0, 0)");
  const from = await at();
  await page.keyboard.down("KeyW");
  await page.waitForTimeout(2000);
  await page.keyboard.up("KeyW");
  const to = await at();
  console.log("W for 2 s, facing north:", from, "->", to);
  if (to[1] - from[1] < 2) throw new Error("keyboard walking did not move the player north");

  await page.click("#start");
  await page.waitForTimeout(500);
  console.log("mouse captured, cover hidden:", await page.evaluate("document.pointerLockElement !== null && document.querySelector('#cover').hidden"));
  await page.waitForTimeout(2000);
  console.log("fps", await page.evaluate("Math.round(cusco.engine.getFps())"), "|", await page.evaluate("cusco.engine.getGlInfo().renderer"));
  console.log(`downloaded before the first picture ${first} MB, with the houses of every place visited ${await megabytes()} MB`);
  await page.close();

  // How the page opens at other times.
  for (const [name, moment, night, festive] of [
    ["evening", "2026-12-30T18:00:30-05:00", true, false],
    ["new-year", "2026-12-31T23:59:00-05:00", true, true],
    ["morning", "2027-01-01T06:00:30-05:00", false, false],
  ] as const) {
    const visit = await browser.newPage({ viewport: { width: 1600, height: 900 } });
    visit.on("pageerror", (e) => errors.push(`${name}: ${e.message}`));
    visit.on("console", (m) => m.type() === "error" && errors.push(`${name}: ${m.text()}`));
    await openAt(visit, moment);
    await visit.goto("http://localhost:4179/");
    await visit.screenshot({ path: `${out}open-${name}-loading.png` });
    await visit.waitForFunction("document.querySelector('#cover').className === 'ready'", null, { timeout: 90000 });
    const early = await visit.evaluate("cusco.show()");
    await visit.waitForTimeout(1000);
    await visit.screenshot({ path: `${out}open-${name}.png` });
    await visit.click("#start");
    await visit.waitForTimeout(6000);
    await visit.screenshot({ path: `${out}open-${name}-started.png` });
    const found = [await visit.evaluate("document.documentElement.classList.contains('night')"), await visit.evaluate("cusco.show()")];
    console.log(`opened in the ${name}: night ${found[0]}, show ${found[1]}`);
    if (early || found[0] !== night || found[1] !== festive) errors.push(`${name}: expected night ${night}, show ${festive} (before the click: ${early})`);
    await visit.close();
  }
  console.log("errors", errors);
  if (errors.length) process.exitCode = 1;
} finally {
  await browser.close();
  await server.close();
}
