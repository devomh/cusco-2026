import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { codeAt, pointOf, viewOf } from "./cells.ts";
import { allPlaces, matches } from "./places.ts";
import { BODY_RADIUS, Walker, type Point, type World } from "./walk.ts";

const dir = new URL("../public/world/", import.meta.url);
const world: World = JSON.parse(readFileSync(new URL("world.json", dir), "utf8"));
const walker = new Walker(world);
const free = (p: Point) => !walker.insideBuilding(...p) && walker.clearance(...p) >= BODY_RADIUS;

/** Positions of a mesh in a published GLB, decoded the way the browser does it. */
async function vertices(file: string, name: string): Promise<Float32Array> {
  await MeshoptDecoder.ready;
  const glb = readFileSync(new URL(file, dir));
  const jsonLength = glb.readUInt32LE(12);
  const gltf = JSON.parse(glb.subarray(20, 20 + jsonLength).toString());
  const node = gltf.nodes.find((n: { name: string }) => n.name === name);
  const accessor = gltf.accessors[gltf.meshes[node.mesh].primitives[0].attributes.POSITION];
  const packed = gltf.bufferViews[accessor.bufferView].extensions.EXT_meshopt_compression;
  assert.deepEqual([accessor.componentType, accessor.normalized, packed.byteStride], [5122, true, 8]);
  const bytes = new Uint8Array(packed.count * 8);
  const start = 28 + jsonLength + (packed.byteOffset ?? 0);
  MeshoptDecoder.decodeGltfBuffer(bytes, packed.count, 8, glb.subarray(start, start + packed.byteLength), packed.mode, packed.filter);
  const short = new Int16Array(bytes.buffer);
  return Float32Array.from({ length: accessor.count * 3 }, (_, i) => {
    const axis = i % 3;
    return (short[(accessor.byteOffset ?? 0) / 2 + Math.floor(i / 3) * 4 + axis] / 32767) * node.scale[axis] + node.translation[axis];
  });
}

test("feet follow the visible ground", async () => {
  const near = (x: number, n: number) => [-0.1, 0, 0.1].some((a) => [-0.1, 0, 0.1].some((b) => walker.onTerrace(x + a, n + b)));
  let checked = 0;
  for (const [file, name] of [["world.glb", "terrain"], ["plaza.glb", "ground_road"], ["plaza.glb", "ground_plaza"], ["plaza.glb", "ground_grass"], ["plaza.glb", "ground_paving"], ["plaza.glb", "ground_flags"], ["plaza.glb", "ground_cobble"], ["plaza.glb", "ground_broken"]]) {
    const v = await vertices(file, name);
    for (let i = 0; i < v.length; i += 3) {
      if (Math.max(Math.abs(v[i]), Math.abs(v[i + 2])) >= world.terrain.half - 0.1) continue;
      if (near(v[i], -v[i + 2])) continue; // terraces have their own floors, checked below
      checked++;
      const gap = walker.heightAt(v[i], -v[i + 2]) - v[i + 1];
      assert.ok(Math.abs(gap) < 0.04, `${name} is ${gap.toFixed(3)} m off at ${v[i]}, ${-v[i + 2]}`);
    }
  }
  assert.ok(checked > 60000);
  let onCobbles = 0;
  const v = await vertices("plaza.glb", "ground_cobble");
  for (let i = 0; i < v.length; i += 3) {
    if (![-0.4, 0.4].every((a) => [-0.4, 0.4].every((b) => walker.onTerrace(v[i] + a, -v[i + 2] + b)))) continue;
    if (walker.insideBuilding(v[i], -v[i + 2])) continue; // the ground behind the terrace runs in under the walls
    // The street's own paving reaches 0.3 m in under the edge.
    onCobbles++;
    const gap = walker.heightAt(v[i], -v[i + 2]) - v[i + 1];
    assert.ok(Math.abs(gap) < 0.04, `cobbles are ${gap.toFixed(3)} m off at ${v[i]}, ${-v[i + 2]}`);
  }
  assert.ok(onCobbles > 2000);
});

test("Kusipata has a level floor, walkable flights and solid cheeks", async () => {
  // The walking ramp crosses each tread in the middle. Its two edges differ by a riser.
  for (const [name, tolerance] of [["kusipata_flags", 0.08], ["kusipata_grass", 0.08], ["kusipata_smooth", 0.15]] as const) {
    const v = await vertices("plaza.glb", name);
    for (let i = 0; i < v.length; i += 3) {
      const x = v[i], n = -v[i + 2];
      if (name === "kusipata_smooth" && v[i + 1] < 1.6) continue; // buried bases of the lawn kerbs
      if (walker.clearance(x, n) < BODY_RADIUS) continue;
      assert.ok(Math.abs(walker.heightAt(x, n) - v[i + 1]) < tolerance, `${name} at ${x}, ${n}`);
    }
  }
  const flights: [Point, Point][] = [
    [[-164.26, -115.64], [-168.64, -118.06]], // six steps
    [[-174.97, -94.15], [-180.23, -97.04]],
    [[-183.18, -79.26], [-188.44, -82.16]],
    [[-185.8, -73.7], [-195.2, -69.9]], // diagonal at the high corner
    [[-169.84, -66.19], [-173.22, -60.06]], // City Hall
  ];
  for (const [foot, top] of flights) {
    let p = foot;
    assert.ok(Math.abs(walker.heightAt(...p) - 1.65) < 0.02);
    for (let i = 0; i < 80; i++) {
      const q = walker.move(p, (top[0] - foot[0]) / 80, (top[1] - foot[1]) / 80);
      assert.ok(Math.abs(walker.heightAt(...q) - walker.heightAt(...p)) < 0.08);
      p = q;
    }
    assert.ok(Math.hypot(p[0] - top[0], p[1] - top[1]) < 0.1);
    assert.ok(walker.heightAt(...p) > 2.2);
  }
  for (const [x, n] of [[-184.37, -84.14], [-180.17, -91.76], [-171.19, -108.05], [-167.9, -114]]) {
    for (const side of [-1, 1]) {
      const p: Point = [x + side * 0.483, n - side * 0.876];
      const q = walker.move(p, -side * 0.966, side * 1.752);
      assert.ok(Math.hypot(q[0] - p[0], q[1] - p[1]) < 0.7);
    }
  }
});

test("random running never enters a building or leaves the circle", () => {
  let seed = 7;
  const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  let walks = 0;
  while (walks < 600) {
    let p: Point = [random() * 600 - 300, random() * 600 - 300];
    if (Math.hypot(...p) > 299 || !free(p)) continue;
    walks++;
    for (let leg = 0; leg < 8; leg++) {
      const angle = random() * Math.PI * 2;
      for (let i = 0; i < 60; i++) {
        p = walker.move(p, Math.sin(angle) * 0.6, Math.cos(angle) * 0.6); // 0.6 m is running at 10 FPS
        const edge = Math.min(...world.beyond.flatMap((ring) => ring.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1]))));
        assert.ok(walker.inReach(...p) || Math.hypot(...p) <= world.walkRadius + BODY_RADIUS || edge < 15);
      }
      assert.ok(!walker.insideBuilding(...p), `inside a building at ${p}`);
    }
  }
});

test("streets inside the circle can be walked end to end", () => {
  const blocked: string[] = [];
  let metres = 0;
  let stuck = 0;
  for (const street of world.streets) {
    if (street.kind === "corridor") continue;
    for (let i = 1; i < street.points.length; i++) {
      const [a, b] = [street.points[i - 1], street.points[i]];
      if (Math.hypot(...a) > 295 || Math.hypot(...b) > 295) continue;
      const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
      metres += length;
      let p = a;
      for (let step = 0; step < (length / 0.03) * 1.5 + 60; step++) {
        const d = Math.hypot(b[0] - p[0], b[1] - p[1]);
        if (d < 0.6) break;
        p = walker.move(p, ((b[0] - p[0]) / d) * 0.03, ((b[1] - p[1]) / d) * 0.03);
      }
      if (Math.hypot(b[0] - p[0], b[1] - p[1]) >= 0.6) {
        stuck += length;
        blocked.push(`${street.name ?? street.kind}${street.covered ? " (covered)" : ""} ${length.toFixed(0)} m, stuck at ${p.map((c) => c.toFixed(1))}`);
      }
    }
  }
  console.log(`walked ${metres.toFixed(0)} m of streets, blocked ${stuck.toFixed(0)} m\n${blocked.join("\n")}`);
  assert.ok(stuck / metres < 0.03, "more than 3% of street length is blocked");
});

test("Calle Marqués can be walked to its end, but no further", () => {
  let p: Point = [-150, -247];
  for (let i = 0; i < 300; i++) p = walker.move(p, -0.341, -0.209);
  assert.ok(Math.hypot(p[0] + 219, p[1] + 289.6) < 3, `got to ${p}`);
  let top = 0;
  for (let k = 0; k < 24; k++) {
    let q = p;
    for (let i = 0; i < 200; i++) q = walker.move(q, Math.sin((k * Math.PI) / 12) * 0.4, Math.cos((k * Math.PI) / 12) * 0.4);
    assert.ok(!walker.insideBuilding(...q), `inside a building at ${q}`);
    top = Math.max(top, Math.hypot(...q));
  }
  assert.ok(top < 370, `${top.toFixed(1)} m out`);
});

test("every place in the menu can be stood on and left on foot", () => {
  const groups = allPlaces(walker);
  const places = groups.flatMap((g) => g.places);
  assert.ok(groups.every((g) => g.places.length > 0) && places.length > 60, `${places.length} places`);
  for (const { name, at, yaw } of places) {
    assert.ok(free(at) && walker.inReach(...at), name);
    const steps = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => walker.move(at, Math.sin(yaw + (k * Math.PI) / 4) * 6, Math.cos(yaw + (k * Math.PI) / 4) * 6));
    assert.ok(steps.some((to) => Math.hypot(to[0] - at[0], to[1] - at[1]) > 5), `${name}: no way out`);
  }
});

test("the search ignores accents, capitals and word order", () => {
  const place = { name: "Church of the Society of Jesus", es: "Iglesia de la Compañía de Jesús", at: [0, 0] as Point, yaw: 0, pitch: 0 };
  for (const text of ["", "compania", "JESÚS igl", " society "]) assert.ok(matches(place, text), text);
  for (const text of ["pania", "merced", "jesus merced"]) assert.ok(!matches(place, text), text);
});

test("codes of the grid lead back to where they were read", () => {
  assert.equal(codeAt(-324, 324), "A1");
  assert.equal(codeAt(324, -324, true), "Z26-99");
  assert.equal(codeAt(400, 0), "outside");
  for (const p of [[142.3, -21.5], [-24, -24], [299, 3], [0, 0]] as Point[]) {
    const back = pointOf(codeAt(...p, true).toLowerCase())!;
    assert.ok(Math.max(Math.abs(back[0] - p[0]), Math.abs(back[1] - p[1])) <= 1.26, `${p} -> ${back}`);
  }
  for (const text of ["", "A0", "A27", "AB3", "Loreto", "B1-2"]) assert.equal(pointOf(text), null, text);
  for (let x = -290; x <= 290; x += 40) {
    for (let n = -290; n <= 290; n += 40) {
      if (Math.hypot(x, n) < world.walkRadius) assert.ok(free(viewOf(walker, [x, n])!.at), codeAt(x, n));
    }
  }
});
