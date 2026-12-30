// The light of all street lamps, worked out once and kept in one picture seen from above. Every surface then needs a
// single look at that picture, so hundreds of lamps cost no more than one. Free of any rendering, so Node can test it.
import type { Point } from "./walk.ts";

export type Lamp = { x: number; y: number; n: number; power: number };

const REACH = 17; // metres
const POST = 3.5; // walls narrower than this are posts and benches, which hold no light back

/** Four numbers per square: the direction towards the light (east, north), its strength, and strength times lamp height. */
export function lamplight(lamps: Lamp[], walls: Point[][], size: number, half: number): Float32Array {
  const light = new Float32Array(size * size * 4);
  const cell = (2 * half) / size;
  const solid = walls
    .map((ring) => {
      const [xs, ns] = [0, 1].map((k) => ring.map((p) => p[k]));
      return { ring, box: [Math.min(...xs), Math.min(...ns), Math.max(...xs), Math.max(...ns)] };
    })
    .filter(({ box: [x0, n0, x1, n1] }) => Math.max(x1 - x0, n1 - n0) > POST);

  for (const { x, y, n, power } of lamps) {
    const near: number[] = [];
    for (const { ring, box } of solid) {
      if (box[0] > x + REACH || box[2] < x - REACH || box[1] > n + REACH || box[3] < n - REACH) continue;
      for (let i = 1; i < ring.length; i++) {
        const [[ax, an], [bx, bn]] = [ring[i - 1], ring[i]];
        if (Math.min(ax, bx) > x + REACH || Math.max(ax, bx) < x - REACH || Math.min(an, bn) > n + REACH || Math.max(an, bn) < n - REACH) continue;
        near.push(ax - x, an - n, bx - x, bn - n);
      }
    }
    /** Does a wall stand between the lamp and a point so far from it? */
    const hidden = (dx: number, dn: number) => {
      for (let i = 0; i < near.length; i += 4) {
        const [ax, an, bx, bn] = [near[i], near[i + 1], near[i + 2], near[i + 3]];
        const a = dx * an - dn * ax;
        const b = dx * bn - dn * bx;
        if (a > 0 === b > 0) continue;
        const t = a / (a - b);
        const along = ((ax + (bx - ax) * t) * dx + (an + (bn - an) * t) * dn) / (dx * dx + dn * dn);
        if (along > 0 && along < 1) return true;
      }
      return false;
    };
    const from = (v: number) => Math.max(0, Math.floor((v - REACH + half) / cell));
    const to = (v: number) => Math.min(size - 1, Math.ceil((v + REACH + half) / cell));
    for (let j = from(n); j <= to(n); j++) {
      for (let i = from(x); i <= to(x); i++) {
        const dx = (i + 0.5) * cell - half - x;
        const dn = (j + 0.5) * cell - half - n;
        const d2 = dx * dx + dn * dn;
        if (d2 >= REACH * REACH || hidden(dx, dn)) continue;
        const strength = ((power * (1 - d2 / (REACH * REACH)) ** 2) / (1 + d2 / 14)); // brightest under the lamp
        const away = Math.sqrt(d2 + 1.5);
        const k = (j * size + i) * 4;
        light[k] -= (strength * dx) / away;
        light[k + 1] -= (strength * dn) / away;
        light[k + 2] += strength;
        light[k + 3] += strength * y;
      }
    }
  }
  return spread(light, size);
}

/** Squares inside walls take the light of the lit ones beside them, or the feet of all walls would be dark. */
function spread(light: Float32Array, size: number) {
  let from = light;
  for (let round = 0; round < 2; round++) {
    const next = from.slice();
    for (let j = 1; j < size - 1; j++) {
      for (let i = 1; i < size - 1; i++) {
        const k = (j * size + i) * 4;
        if (from[k + 2] > 0) continue;
        let count = 0;
        for (const o of [-4, 4, -size * 4, size * 4]) {
          if (from[k + o + 2] <= 0) continue;
          count++;
          for (let c = 0; c < 4; c++) next[k + c] += from[k + o + c];
        }
        if (count > 1) for (let c = 0; c < 4; c++) next[k + c] /= count;
      }
    }
    from = next;
  }
  return from;
}
