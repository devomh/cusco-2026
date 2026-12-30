import assert from "node:assert/strict";
import { test } from "node:test";
import { BEATS, FALLS, moves } from "./dance.ts";

/** An ankle on the ground of the dance. */
function ankle(b: number, side: 0 | 1) {
  const { at: [x, z, turn], feet, lift } = moves(b);
  const [fx, fy, fz] = feet[side];
  const [px, pz] = [fx + (side ? -0.215 : 0.215), fz - 0.055];
  return { x: x + px * Math.cos(turn) + pz * Math.sin(turn), z: z - px * Math.sin(turn) + pz * Math.cos(turn), y: fy + lift };
}

test("no foot slides while it stands", () => {
  let worst = 0;
  for (const side of [0, 1] as const)
    for (let b = 0; b < 36; b += 0.01) {
      const [p, q] = [ankle(b, side), ankle(b + 0.01, side)];
      if (p.y < 1e-6 && q.y < 1e-6) worst = Math.max(worst, Math.hypot(p.x - q.x, p.z - q.z));
    }
  assert.ok(worst < 2e-3, `${worst} m in a hundredth of a beat`);
});

test("the legs are long enough for every step", () => {
  let far = 0, at = 0;
  for (let b = 0; b < BEATS; b += 0.01) for (const [x, , z] of moves(b).feet) if (Math.hypot(x, z) > far) [far, at] = [Math.hypot(x, z), b];
  assert.ok(far < 0.125, `${far} m at beat ${at}`);
});

test("it moves without a jerk and ends where it began", () => {
  let worst = 0, at = 0;
  const flat = (b: number) => { const m = moves(b); return [...m.at.slice(0, 2), ...m.feet.flat(), m.lift, m.sway, m.dip, m.twist, m.tilt, m.lean, m.raise, m.stick]; };
  for (let b = 0; b < BEATS; b += 0.01) {
    const [p, q] = [flat(b), flat(b + 0.01)];
    p.forEach((v, i) => Math.abs(v - q[i]) > worst && ([worst, at] = [Math.abs(v - q[i]), b]));
  }
  assert.ok(worst < 0.05, `${worst} at beat ${at}`);
  assert.deepEqual(moves(BEATS).at.map((v) => Math.round(v * 1e6) + 0), [0, 0, 0]);
});

test("the feet take turns", () => {
  const all = FALLS.flatMap((falls, side) => falls.filter((b) => b > 0 && b < 90).map((b) => [b, side])).sort((a, b) => a[0] - b[0]);
  for (let k = 1; k < all.length; k++) assert.notEqual(all[k][1], all[k - 1][1], `beat ${all[k][0]}`);
});
