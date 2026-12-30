// Merges the triangles of nearly flat ground: node flatten.ts IN.glb OUT.glb. The outlines stay as they are, so no gaps open.
import { NodeIO } from "@gltf-transform/core";
import { ALL_EXTENSIONS } from "@gltf-transform/extensions";
import { weld } from "@gltf-transform/functions";
import { MeshoptSimplifier } from "meshoptimizer/simplifier";

const [from, to] = process.argv.slice(2);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
const document = await io.read(from);
await MeshoptSimplifier.ready;
await document.transform(weld());
for (const mesh of document.getRoot().listMeshes()) {
  const error = /^ground_(?!petals|leaves)/.test(mesh.getName()) ? 0.005 : mesh.getName() === "terrain" ? 0.03 : 0;
  if (!error) continue;
  for (const primitive of mesh.listPrimitives()) {
    const indices = primitive.getIndices()!;
    const before = new Uint32Array(indices.getArray()!);
    const [after] = MeshoptSimplifier.simplify(before, primitive.getAttribute("POSITION")!.getArray() as Float32Array, 3, 0, error, ["ErrorAbsolute", "LockBorder"]);
    indices.setArray(new Uint32Array(after));
    console.log(mesh.getName(), before.length / 3, "->", after.length / 3);
  }
}
await io.write(to, document);
