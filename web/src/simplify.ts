// A worker: leaves out the triangles of a mesh that cannot be seen from a distance.
import { MeshoptSimplifier } from "meshoptimizer/simplifier";

export type Order = { id: number; positions: Float32Array; indices: Uint32Array; errors: number[] };
export type Result = { id: number; levels: Uint32Array[] };

onmessage = async ({ data }: MessageEvent<Order>) => {
  await MeshoptSimplifier.ready;
  const levels = data.errors.map((error) => MeshoptSimplifier.simplify(data.indices, data.positions, 3, 0, error, ["ErrorAbsolute", "Prune"])[0]);
  postMessage({ id: data.id, levels } satisfies Result, { transfer: levels.map((l) => l.buffer as ArrayBuffer) });
};
