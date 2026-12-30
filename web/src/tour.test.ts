import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { allPlaces } from "./places.ts";
import { STOPS, spotOf } from "./tour-stops.ts";
import { Walker, type Point } from "./walk.ts";

const walker = new Walker(JSON.parse(readFileSync(new URL("../public/world/world.json", import.meta.url), "utf8")));
const legs = JSON.parse(readFileSync(new URL("./route.json", import.meta.url), "utf8")) as Point[][];
const places = allPlaces(walker).flatMap((g) => g.places);
const stops = STOPS.filter((s) => s.route);

test("every note is told in both languages and names its sources", () => {
  assert.equal(new Set(STOPS.map((s) => s.place)).size, STOPS.length);
  for (const { place, text, sources } of STOPS) {
    for (const said of [text.en, text.es]) assert.ok(said.length > 200 && said.length < 700, `${place}: ${said.length} characters`);
    assert.notEqual(text.en, text.es, place);
    assert.ok(sources.length && sources.every((s) => s.startsWith("https://")), place);
  }
});

test("the route leads from stop to stop and can be walked", () => {
  assert.equal(legs.length, stops.length - 1, "run node scripts/route.ts");
  legs.forEach((leg, i) => {
    const name = `${stops[i].place} to ${stops[i + 1].place}`;
    for (const [end, stop] of [[leg[0], stops[i]], [leg.at(-1)!, stops[i + 1]]] as const) {
      const { at } = spotOf(stop, places);
      assert.ok(Math.hypot(end[0] - at[0], end[1] - at[1]) < 0.2, `${name}: run node scripts/route.ts`);
    }
    let p = leg[0];
    for (const goal of leg.slice(1)) {
      const steps = (Math.hypot(goal[0] - p[0], goal[1] - p[1]) / 0.05) * 1.5 + 40;
      for (let k = 0; k < steps; k++) {
        const d = Math.hypot(goal[0] - p[0], goal[1] - p[1]);
        if (d < 0.3) break;
        p = walker.move(p, ((goal[0] - p[0]) / d) * 0.05, ((goal[1] - p[1]) / d) * 0.05);
      }
      assert.ok(Math.hypot(goal[0] - p[0], goal[1] - p[1]) < 0.3, `${name}: stuck at ${p.map((c) => c.toFixed(1))}, going to ${goal}`);
    }
  });
});
