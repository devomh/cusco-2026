// Plain, bright things that do not belong to the city: signs, lines and arrows for the grid and the tour.
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import { DynamicTexture } from "@babylonjs/core/Materials/Textures/dynamicTexture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { CreatePlane } from "@babylonjs/core/Meshes/Builders/planeBuilder";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { Scene } from "@babylonjs/core/scene";

export function paint(scene: Scene, name: string, colour: Color3) {
  const material = new StandardMaterial(name, scene);
  material.emissiveColor = colour;
  material.disableLighting = true;
  material.backFaceCulling = false;
  material.fogEnabled = false;
  return material;
}

export function shape(scene: Scene, name: string, positions: number[], indices: number[], colour: Color3) {
  const data = new VertexData();
  data.positions = positions;
  data.indices = indices;
  const mesh = new Mesh(name, scene);
  data.applyToMesh(mesh);
  mesh.material = paint(scene, name, colour);
  return mesh;
}

/** A small square sign with a few characters that always faces the player. */
export function sign(scene: Scene, name: string, text: string, size: number, ink: string, ground: string) {
  const picture = new DynamicTexture(name, { width: 64, height: 64 }, scene, true);
  picture.drawText(text, null, 46, `bold ${text.length > 1 ? 36 : 44}px system-ui, sans-serif`, ink, ground, true);
  const plane = CreatePlane(name, { size }, scene);
  const material = paint(scene, name, Color3.Black());
  material.emissiveTexture = picture;
  plane.material = material;
  plane.billboardMode = Mesh.BILLBOARDMODE_ALL;
  return plane;
}
