import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { allPlaces } from "./places.ts";
import { draw, FIRST, OTHERS, POSTERS, spotAt, tell, trails } from "./posters.ts";
import { Walker } from "./walk.ts";

const walker = new Walker(JSON.parse(readFileSync(new URL("../public/world/world.json", import.meta.url), "utf8")));

test("somebody can stand before every poster", () => {
  for (const { at, out } of [...FIRST, ...OTHERS])
    assert.ok([1.2, 1.8, 2.4].some((far) => {
      const [x, n] = [at[0] + out[0] * far, at[2] + out[1] * far];
      return !walker.insideBuilding(x, n) && walker.clearance(x, n) > 0.35 && Math.abs(at[1] - walker.heightAt(x, n) - 1.65) < 0.4 && [0.2, -0.2].some((step) => walker.move([x, n], step, 0)[0] !== x); // also inside the bounds of the walk
    }), `poster at ${at}`);
});

test("the way leads from the plaza to two more places, a walk apart, whatever the lot", () => {
  const seen = new Set<number>();
  for (let k = 0; k < 2000; k++) {
    const spots: number[] = [];
    for (let i = 0; i < POSTERS; i++) spots.push(draw(spots));
    assert.equal(new Set(spots).size, POSTERS);
    assert.ok(FIRST.includes(spotAt(spots[0])) && spots.slice(1).every((n) => OTHERS.includes(spotAt(n))));
    spots.forEach((n) => seen.add(n));
  }
  assert.equal(seen.size, FIRST.length + OTHERS.length);
});

test("the posters say where to go on, and the last one how to begin", () => {
  for (const next of OTHERS) for (const poster of [0, 1]) for (const language of ["en", "es"] as const) assert.ok(next.hint[language] && tell(poster, next, false).text[language].includes(next.hint[language]));
  assert.match(tell(2, undefined, false).text.en, /press the F key/);
  assert.match(tell(2, undefined, true).text.es, /cinco veces/);
});

test("the hints call places by their names in the menu", () => {
  const places = allPlaces(walker).flatMap((group) => group.places);
  for (const { name, hint } of [...FIRST, ...OTHERS]) {
    const place = places.find((p) => p.name === name.en);
    assert.ok(place, `${name.en} is not in the menu`);
    assert.equal(place.es ?? place.name, name.es);
    if (hint.en) assert.ok(hint.en.includes(name.en) && hint.es.includes(name.es), hint.es);
  }
  assert.ok(places.some((p) => p.name === "City Hall" && p.es === "Municipalidad del Cusco"));
});

test("prints of paws lead to every poster over open ground", () => {
  for (const spot of [...FIRST, ...OTHERS]) {
    const ways = trails(spot, walker);
    const long = ways.map((way) => (way.length - 1) * 0.25);
    assert.ok(long.length && Math.max(...long) > 6, `${spot.name.en}: ${long}`);
    for (const p of ways.flatMap((way) => way.filter((_, k) => k % 8 === 0))) assert.ok(!walker.insideBuilding(...p), spot.name.en);
  }
});
