// A white handkerchief with a red border, held by one corner; a few threads that fall, fly and hold together.
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { PBRMaterial as Material } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { TransformNode } from "@babylonjs/core/Meshes/transformNode";
import type { Scene } from "@babylonjs/core/scene";

const N = 9; // points along an edge
const SIDE = 0.3; // metres
const GRIP = new Vector3(0.03, -0.045, 0.09); // between the fingers, from the wrist
const STEP = 1 / 120; // seconds

export class Hanky {
  private readonly mesh: Mesh;
  private readonly now = new Float32Array(N * N * 3);
  private readonly before = new Float32Array(N * N * 3);
  private readonly normals = new Float32Array(N * N * 3);
  private readonly faces: number[] = [];
  private readonly links: [number, number, number][] = [];
  private readonly held = new Vector3();
  private size = 0;
  private left = 0; // seconds not yet reckoned with

  constructor(scene: Scene, dress: (material: PBRMaterial) => void) {
    this.mesh = new Mesh("hanky", scene);
    const at = (i: number, j: number) => i * N + j;
    const cell = SIDE / (N - 1);
    const colours: number[] = [];
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        colours.push(...(Math.min(i, j, N - 1 - i, N - 1 - j) ? [0.86, 0.84, 0.8] : [0.5, 0.02, 0.035]), 1);
        for (const [di, dj] of [[0, 1], [1, 0], [1, 1], [1, -1], [0, 2], [2, 0]]) if (i + di < N && j + dj < N && j + dj >= 0) this.links.push([at(i, j), at(i + di, j + dj), cell * Math.hypot(di, dj)]);
        if (i && j) this.faces.push(at(i - 1, j - 1), at(i, j - 1), at(i, j), at(i - 1, j - 1), at(i, j), at(i - 1, j));
      }
    const data = new VertexData();
    Object.assign(data, { positions: this.now, normals: this.normals, indices: this.faces, colors: colours });
    data.applyToMesh(this.mesh, true);
    const material = new Material("hanky", scene);
    material.metallic = 0;
    material.roughness = 0.9;
    material.albedoColor = Color3.White();
    material.backFaceCulling = false;
    material.twoSidedLighting = true;
    dress(material);
    this.mesh.material = material;
    this.mesh.isPickable = false;
    this.mesh.alwaysSelectAsActiveMesh = true;
    this.mesh.setEnabled(false);
  }

  /** It comes out of the hand, and goes back into it. */
  update(seconds: number, out: boolean, hand: TransformNode, scale: number) {
    const { now, before, mesh, held } = this;
    const grip = Vector3.TransformCoordinates(GRIP, hand.computeWorldMatrix(true));
    if (this.size <= 0.02 || Vector3.DistanceSquared(grip, held) > 1) {
      held.copyFrom(grip);
      for (let i = 0; i < now.length; i += 3) for (let c = 0; c < 3; c++) now[i + c] = before[i + c] = grip.asArray()[c] - (c === 1 ? i * 1e-4 : (i % 7) * 1e-4);
    }
    this.size += Math.max(-seconds * 2.5, Math.min(seconds * 2.5, (out ? 1 : 0) - this.size));
    mesh.setEnabled(this.size > 0.02);
    if (this.size <= 0.02) return;
    const size = this.size * Math.min(1, scale);
    this.left = Math.min(this.left + seconds, 0.08);
    const steps = Math.floor(this.left / STEP);
    this.left -= steps * STEP;
    const from = held.clone();
    for (let step = 1; step <= steps; step++) {
      Vector3.LerpToRef(from, grip, step / steps, held);
      for (let i = 0; i < now.length; i++) {
        const v = (now[i] - before[i]) * 0.985; // air
        before[i] = now[i];
        now[i] += v - (i % 3 === 1 ? 9.81 * STEP * STEP : 0);
      }
      for (let k = 0; k < 5; k++) {
        now[0] = held.x;
        now[1] = held.y;
        now[2] = held.z;
        for (const [a, b, long] of this.links) {
          const [p, q] = [a * 3, b * 3];
          const [x, y, z] = [now[q] - now[p], now[q + 1] - now[p + 1], now[q + 2] - now[p + 2]];
          const pull = (1 - (long * size) / (Math.hypot(x, y, z) || 1)) * 0.5;
          const [pa, pb] = [a ? pull : 0, a ? pull : 2 * pull];
          now[p] += x * pa;
          now[p + 1] += y * pa;
          now[p + 2] += z * pa;
          now[q] -= x * pb;
          now[q + 1] -= y * pb;
          now[q + 2] -= z * pb;
        }
      }
    }
    VertexData.ComputeNormals(now, this.faces, this.normals);
    mesh.updateVerticesData("position", now);
    mesh.updateVerticesData("normal", this.normals);
  }
}
