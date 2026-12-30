import { VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Order, Result } from "./simplify.ts";

// So many metres from its middle, plus part of its size, a mesh may be off by so much: about a pixel at the most.
const LEVELS = [
  { away: 40, error: 0.02 },
  { away: 110, error: 0.07 },
];
const FEWEST = 600; // triangles; below that it is not worth it
const FLAT = /^(sky|terrain|hills|town|woods|ground|sample|far_)|leaves|petals|jet|water|shallow/; // coarse already, or cut-out pictures

const worker = new Worker(new URL("./simplify.ts", import.meta.url), { type: "module" });
const waiting = new Map<number, Mesh>();
let count = 0;

/** Give these meshes thinner versions for seeing them from afar. They share the corners, only the triangles differ. */
export function thin(meshes: AbstractMesh[]) {
  for (const mesh of meshes) {
    if (!(mesh instanceof Mesh) || FLAT.test(mesh.name) || mesh.getTotalIndices() < FEWEST * 3) continue;
    const scale = Math.cbrt(Math.abs(mesh.computeWorldMatrix(true).determinant()));
    const order: Order = {
      id: count++,
      positions: new Float32Array(mesh.getVerticesData(VertexBuffer.PositionKind)!),
      indices: new Uint32Array(mesh.getIndices()!),
      errors: LEVELS.map((l) => l.error / scale),
    };
    waiting.set(order.id, mesh);
    worker.postMessage(order, [order.positions.buffer as ArrayBuffer, order.indices.buffer as ArrayBuffer]);
  }
}

worker.onmessage = ({ data }: MessageEvent<Result>) => {
  const mesh = waiting.get(data.id)!;
  waiting.delete(data.id);
  if (mesh.isDisposed()) return;
  let before = mesh.getTotalIndices();
  data.levels.forEach((indices, k) => {
    if (indices.length > before * 0.75) return;
    before = indices.length;
    const level = new Mesh(`${mesh.name}~${k + 1}`, mesh.getScene());
    for (const kind of mesh.getVerticesDataKinds()) level.setVerticesBuffer(mesh.getVertexBuffer(kind)!, false);
    level.setIndices(indices, mesh.getTotalVertices());
    level.material = mesh.material;
    level.receiveShadows = mesh.receiveShadows;
    level.isPickable = false;
    level.sideOrientation = mesh.sideOrientation;
    // Drawn where the original stands; its own place only tells that the world is mirrored.
    level.parent = mesh.parent;
    level.position.copyFrom(mesh.position);
    level.rotationQuaternion = mesh.rotationQuaternion?.clone() ?? null;
    level.scaling.copyFrom(mesh.scaling);
    level.freezeWorldMatrix();
    mesh.addLODLevel(LEVELS[k].away + mesh.getBoundingInfo().boundingSphere.radiusWorld * 0.4, level);
  });
};

export function forget(meshes: AbstractMesh[]) {
  for (const mesh of meshes) if (mesh instanceof Mesh) for (const level of mesh.getLODLevels()) level.mesh?.dispose(true, false);
}
export const thinning = () => waiting.size;
