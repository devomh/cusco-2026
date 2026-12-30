import assert from "node:assert/strict";
import { test } from "node:test";
import { lamplight } from "./lamplight.ts";

test("a lamp lights the ground around it, but not behind a wall", () => {
  const wall: [number, number][] = [[4, -10], [5, -10], [5, 10], [4, 10], [4, -10]];
  const post: [number, number][] = [[-2, -0.3], [-1.5, -0.3], [-1.5, 0.3], [-2, 0.3], [-2, -0.3]];
  const size = 80;
  const light = lamplight([{ x: 0, y: 4, n: 0, power: 1 }], [wall, post], size, 20);
  const at = (x: number, n: number) => light.slice((Math.floor((n + 20) * 2) * size + Math.floor((x + 20) * 2)) * 4).slice(0, 4);
  assert.ok(at(0, 0)[2] > 0.9, "bright under the lamp");
  assert.ok(at(3, 0)[2] > at(-6, 0)[2] && at(-6, 0)[2] > 0, "weaker further away, and a post does not matter");
  assert.equal(at(8, 0)[2], 0, "dark behind the wall");
  assert.equal(at(-19, 0)[2], 0, "nothing beyond its reach");
  assert.ok(at(3, 0)[0] < 0 && at(-6, 0)[0] > 0, "the direction leads to the lamp");
  assert.ok(Math.abs(at(3, 0)[3] / at(3, 0)[2] - 4) < 1e-4, "its height is kept");
});
