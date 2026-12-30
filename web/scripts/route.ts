// Finds the walking route of the guided tour, from stop to stop, and writes src/route.json.
// Run it again when stops, streets or walls change: node scripts/route.ts
import { readFileSync, writeFileSync } from "node:fs";
import { STOPS, spotOf } from "../src/tour-stops.ts";
import { allPlaces } from "../src/places.ts";
import { Walker, type Point } from "../src/walk.ts";

const world = new URL("../public/world/", import.meta.url);
const walker = new Walker(JSON.parse(readFileSync(new URL("world.json", world), "utf8")));
const places = allPlaces(walker).flatMap((g) => g.places);
const HALF = 300;
const SIZE = 2 * HALF + 1;
const ROOM = 0.6; // metres to the next wall; two spots a metre apart then never have a wall between them
const key = (x: number, n: number) => (n + HALF) * SIZE + x + HALF;

// Walking on mapped ways is cheap, everything else (lawns, forecourts) costs more.
const paved = new Set<number>();
for (const { points } of walker.world.streets) {
  for (let i = 1; i < points.length; i++) {
    const [a, b] = [points[i - 1], points[i]];
    const parts = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) * 2) || 1;
    for (let k = 0; k <= parts; k++) {
      const [x, n] = [0, 1].map((c) => Math.round(a[c] + ((b[c] - a[c]) * k) / parts));
      for (const [dx, dn] of [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) paved.add(key(x + dx, n + dn));
    }
  }
}
const open = (x: number, n: number) => Math.hypot(x, n) < walker.world.walkRadius - 1 && walker.clearance(x, n) >= ROOM;

function way(from: Point, to: Point): Point[] {
  const [start, end] = [from, to].map((p) => {
    const near = [-2, -1, 0, 1, 2].flatMap((dx) => [-2, -1, 0, 1, 2].map((dn) => [Math.round(p[0]) + dx, Math.round(p[1]) + dn] as Point));
    return near.filter((q) => open(...q)).sort((a, b) => Math.hypot(a[0] - p[0], a[1] - p[1]) - Math.hypot(b[0] - p[0], b[1] - p[1]))[0];
  });
  const cost = new Map([[key(...start), 0]]);
  const back = new Map<number, number>();
  const buckets: Point[][] = [[start]]; // by cost plus the straight distance left, in half metres
  for (let b = 0; b < buckets.length; b++) {
    for (const [x, n] of buckets[b] ?? []) {
      const here = key(x, n);
      if (x === end[0] && n === end[1]) {
        const path: Point[] = [];
        for (let k: number | undefined = here; k !== undefined; k = back.get(k)) path.push([(k % SIZE) - HALF, Math.floor(k / SIZE) - HALF]);
        return [from, ...path.reverse().slice(1, -1), to];
      }
      for (const [dx, dn] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]]) {
        const [u, v] = [x + dx, n + dn];
        if (!open(u, v) || (dx && dn && !open(x + dx / 2, n + dn / 2))) continue;
        const next = key(u, v);
        const total = cost.get(here)! + Math.hypot(dx, dn) * (paved.has(next) ? 1 : 2.5);
        if (total >= (cost.get(next) ?? Infinity) - 1e-9) continue;
        cost.set(next, total);
        back.set(next, here);
        const bucket = Math.max(b, Math.floor((total + Math.hypot(end[0] - u, end[1] - v)) * 2));
        (buckets[bucket] ??= []).push([u, v]);
      }
    }
  }
  throw new Error(`no way from ${from} to ${to}`);
}

/** Leaves out corners that make less than half a metre of difference, as long as the shortcut is free. */
function straighten(path: Point[]): Point[] {
  if (path.length < 3) return path;
  const [a, b] = [path[0], path.at(-1)!];
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  const off = path.map(([x, n]) => Math.abs((b[0] - a[0]) * (a[1] - n) - (a[0] - x) * (b[1] - a[1])) / length);
  const free = Array.from({ length: Math.ceil(length * 2) }, (_, k) => k / Math.ceil(length * 2)).every((t) => walker.clearance(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) > 0.45);
  const worst = off.indexOf(Math.max(...off));
  if (free && off[worst] < 0.8) return [a, b];
  const cut = worst > 0 && worst < path.length - 1 ? worst : Math.floor(path.length / 2);
  return [...straighten(path.slice(0, cut + 1)), ...straighten(path.slice(cut)).slice(1)];
}

const tour = STOPS.filter((s) => s.route).map((s) => spotOf(s, places).at);
const legs = tour.slice(1).map((to, i) => straighten(way(tour[i], to)).map((p) => p.map((v) => Math.round(v * 10) / 10)));
writeFileSync(new URL("../src/route.json", import.meta.url), `[\n${legs.map((leg) => `  ${JSON.stringify(leg)}`).join(",\n")}\n]\n`);
const length = (leg: number[][]) => leg.slice(1).reduce((sum, p, i) => sum + Math.hypot(p[0] - leg[i][0], p[1] - leg[i][1]), 0);
console.log(legs.map((leg) => Math.round(length(leg))).join(" + "), "=", Math.round(legs.reduce((sum, leg) => sum + length(leg), 0)), "m");
