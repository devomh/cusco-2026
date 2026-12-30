// The layer for reporting flaws: the chessboard on the ground, a crosshair that names what it points at, and pins.
import type { Ray } from "@babylonjs/core/Culling/ray";
import "@babylonjs/core/Culling/ray";
import { VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import type { Camera } from "@babylonjs/core/Cameras/camera";
import { DynamicTexture } from "@babylonjs/core/Materials/Textures/dynamicTexture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import { CreatePlane } from "@babylonjs/core/Meshes/Builders/planeBuilder";
import { CreateSphere } from "@babylonjs/core/Meshes/Builders/sphereBuilder";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { CELL, CELLS, EDGE, codeAt } from "./cells.ts";
import { say, type Both } from "./language.ts";
import { paint, shape, sign } from "./marks.ts";
import type { Point, Walker } from "./walk.ts";

const STEP = 0.4; // metres between the corners of a line, so that it follows kerbs and steps
const WIDTH = 0.08;
const SEEN = 90; // metres up to which the codes are drawn

type Aim = { at: Vector3; height: number; what: string };

export class Grid {
  on = false;
  private readonly root: Mesh;
  private pins: Mesh[] = [];
  private lines: string[] = [];
  private aim: Aim | null = null;
  private next = 0;
  private seen = "";
  private stale = 0;
  private readonly scene: Scene;
  private readonly camera: Camera & { rotation: Vector3 };
  private readonly walker: Walker;
  private readonly readout: HTMLElement;

  constructor(scene: Scene, camera: Camera & { rotation: Vector3 }, walker: Walker, readout: HTMLElement) {
    this.scene = scene;
    this.camera = camera;
    this.walker = walker;
    this.readout = readout;
    this.root = new Mesh("grid", scene);
    this.drawLines();
    this.drawCodes();
    this.root.setEnabled(false);
  }

  toggle() {
    this.on = !this.on;
    this.root.setEnabled(this.on);
    document.documentElement.classList.toggle("grid", this.on);
    this.next = this.stale = 0;
    if (this.on) return;
    for (const pin of this.pins) pin.dispose(false, true);
    this.pins = [];
    this.lines = [];
  }

  private drawLines() {
    const positions: number[] = [];
    const indices: number[] = [];
    for (let k = 0; k <= CELLS; k++) {
      const off = k * CELL - EDGE;
      for (const eastward of [true, false]) {
        let last = -Infinity;
        for (let along = -EDGE; along <= EDGE; along += STEP) {
          if (!this.walker.inReach(...((eastward ? [along, off] : [off, along]) as Point))) continue;
          for (const side of [-WIDTH / 2, WIDTH / 2]) {
            const [x, n] = eastward ? [along, off + side] : [off + side, along];
            positions.push(x, this.walker.heightAt(x, n) + 0.05, n);
          }
          const c = positions.length / 3;
          if (along - last < STEP * 1.5) indices.push(c - 4, c - 3, c - 2, c - 3, c - 1, c - 2);
          last = along;
        }
      }
    }
    const mesh = shape(this.scene, "grid_lines", positions, indices, new Color3(1, 0.85, 0.1));
    mesh.parent = this.root;
  }

  /** One code per square, in the street if there is one. All are parts of a single picture. */
  private drawCodes() {
    const [w, h] = [96, 48];
    const picture = new DynamicTexture("grid_codes", { width: w * CELLS, height: h * CELLS }, this.scene, true);
    const pen = picture.getContext() as CanvasRenderingContext2D;
    pen.font = "bold 38px system-ui, sans-serif";
    pen.textAlign = "center";
    pen.textBaseline = "middle";
    const material = paint(this.scene, "grid_codes", Color3.Black());
    material.emissiveTexture = picture;

    const spots = new Map<string, { at: Point; off: number }>();
    for (const { points, covered } of this.walker.world.streets) {
      if (covered) continue;
      for (let i = 1; i < points.length; i++) {
        const [a, b] = [points[i - 1], points[i]];
        const parts = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 2);
        for (let k = 0; k <= parts; k++) {
          const at: Point = [a[0] + ((b[0] - a[0]) * k) / parts, a[1] + ((b[1] - a[1]) * k) / parts];
          const code = codeAt(...at);
          const off = Math.max(...at.map((v) => Math.abs(((v + EDGE) % CELL) - CELL / 2)));
          if (off < (spots.get(code)?.off ?? Infinity)) spots.set(code, { at, off });
        }
      }
    }
    for (let row = 0; row < CELLS; row++) {
      for (let column = 0; column < CELLS; column++) {
        const middle: Point = [(column + 0.5) * CELL - EDGE, EDGE - (row + 0.5) * CELL];
        const code = codeAt(...middle);
        const at = spots.get(code)?.at ?? (this.walker.insideBuilding(...middle) ? null : middle);
        if (!at || !this.walker.inReach(...at)) continue;
        pen.fillStyle = "#222";
        pen.fillRect(column * w, row * h, w, h);
        pen.fillStyle = "#ffd91a";
        pen.fillText(code, (column + 0.5) * w, (row + 0.54) * h);
        const [left, right, low, high] = [column / CELLS, (column + 1) / CELLS, 1 - (row + 1) / CELLS, 1 - row / CELLS];
        const post = CreatePlane(`grid_${code}`, { width: 1.5, height: 0.75 }, this.scene);
        post.setVerticesData(VertexBuffer.UVKind, [left, low, right, low, right, high, left, high]);
        post.position.set(at[0], this.walker.heightAt(...at) + 2.6, at[1]);
        post.billboardMode = Mesh.BILLBOARDMODE_Y;
        post.material = material;
        post.parent = this.root;
        post.addLODLevel(SEEN, null);
      }
    }
    picture.update();
  }

  /** What stands in the middle of the view. */
  private look(): Aim | null {
    const real = (m: AbstractMesh) => m.isEnabled() && m.isVisible && m.getTotalVertices() > 0 && !/^(sky|grid|pin)|~/.test(m.name);
    // Walls are drawn from outside only, so their backs do not count either.
    let culled = false;
    const outside = (a: Vector3, b: Vector3, c: Vector3, ray: Ray) => !culled || Vector3.Dot(Vector3.Cross(b.subtract(a), c.subtract(a)), ray.direction) < 0;
    const hit = this.scene.pickWithRay(this.camera.getForwardRay(2000), (m) => real(m) && ((culled = m.material?.backFaceCulling ?? true), true), false, outside);
    if (!hit?.pickedPoint) return null;
    const at = hit.pickedPoint;
    return { at, height: at.y - this.walker.heightAt(at.x, at.z), what: `${hit.pickedMesh!.name}:${hit.pickedMesh!.material?.name}` };
  }

  private describe(): Both {
    if (!this.aim) return { en: "sky", es: "cielo" };
    const { at, height } = this.aim;
    const code = codeAt(at.x, at.z, true);
    if (Math.abs(height) < 0.05) return { en: `${code}, on the ground`, es: `${code}, en el suelo` };
    return { en: `${code}, ${height.toFixed(1)} m up`, es: `${code}, a ${height.toFixed(1)} m de altura` };
  }

  private show(note?: Both) {
    const { x, z } = this.camera.position;
    this.readout.querySelector("b")!.textContent = say(this.describe());
    this.readout.querySelector("span")!.textContent = say(note ?? { en: `You are in ${codeAt(x, z, true)}`, es: `Estás en ${codeAt(x, z, true)}` });
  }

  /** Called for every picture; looking takes a while, so it is done a few times a second. */
  update() {
    const now = performance.now();
    if (!this.on || now < this.next) return;
    const { position: p, rotation: r } = this.camera;
    const view = [p.x, p.y, p.z, r.x, r.y].map((v) => v.toFixed(3)).join();
    if (view === this.seen && now < this.stale) return;
    this.seen = view;
    this.stale = now + 3000; // houses may have arrived meanwhile
    this.aim = this.look();
    this.show();
    this.next = performance.now() + Math.max(200, (performance.now() - now) * 12);
  }

  /** Puts a numbered pin where the view points and copies the list of all pins. */
  async mark() {
    this.aim = this.look();
    const { x, z } = this.camera.position;
    const { x: pitch, y: yaw } = this.camera.rotation;
    const turn = Math.atan2(Math.sin(yaw), Math.cos(yaw));
    const exact = this.aim ? ` | point ${this.aim.at.x.toFixed(2)},${this.aim.at.z.toFixed(2)} on ${this.aim.what}` : "";
    const number = this.lines.length + 1;
    this.lines.push(`${number}. ${this.describe().en}${exact} | view ${x.toFixed(2)},${z.toFixed(2)},${turn.toFixed(3)},${pitch.toFixed(3)}`);
    if (this.aim) this.pin(number, this.aim.at);
    const text = this.lines.join("\n");
    const copied = await navigator.clipboard?.writeText(text).then(() => true, () => false);
    this.show(
      copied
        ? { en: `Pin ${number} copied${number > 1 ? ", with the ones before" : ""}`, es: `Marca ${number} copiada${number > 1 ? ", con las anteriores" : ""}` }
        : { en: `Pin ${number} set, but not copied: send a screenshot`, es: `Marca ${number} puesta, pero sin copiar: envía una captura` },
    );
    this.next = performance.now() + 2500;
    this.stale = 0;
    return text;
  }

  private pin(number: number, at: Vector3) {
    const size = Math.max(1, Vector3.Distance(at, this.camera.position) / 5); // readable from here
    const pin = CreateSphere(`pin_${number}`, { diameter: 0.08 * size, segments: 8 }, this.scene);
    pin.position.copyFrom(at);
    pin.material = paint(this.scene, `pin_${number}`, new Color3(1, 0.1, 0.1));
    const label = sign(this.scene, `pin_sign_${number}`, String(number), 0.25 * size, "#fff", "#c22");
    label.position.copyFrom(at.add(at.subtract(this.camera.position).normalize().scale(-0.2)));
    label.position.y += 0.2 * size;
    label.setParent(pin);
    this.pins.push(pin);
  }
}
