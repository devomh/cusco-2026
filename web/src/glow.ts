// Soft points of light that always face the player: stars, lamps, far-away windows and the sparks of fireworks.
import { Constants } from "@babylonjs/core/Engines/constants";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { Scene } from "@babylonjs/core/scene";

export type Glow = { at: [number, number, number]; colour: [number, number, number]; size: number; pixels?: number; tail?: number };

/** One square per light. `size` is in metres; further away it never gets smaller than `pixels`. */
export function glowMesh(scene: Scene, name: string, glows: Glow[]) {
  const data = new VertexData();
  data.positions = glows.flatMap(({ at }) => [...at, ...at, ...at, ...at]);
  data.colors = glows.flatMap(({ colour, tail = 0 }) => [0, 1, 2, 3].flatMap(() => [...colour, tail]));
  data.uvs = glows.flatMap(() => [-1, -1, 1, -1, 1, 1, -1, 1]);
  data.uvs2 = glows.flatMap(({ size, pixels = 0 }) => [0, 1, 2, 3].flatMap(() => [size / 2, pixels / 2]));
  data.indices = glows.flatMap((_, i) => [0, 1, 2, 0, 2, 3].map((k) => i * 4 + k));
  const mesh = new Mesh(name, scene);
  data.applyToMesh(mesh);
  mesh.isPickable = false;
  mesh.alwaysSelectAsActiveMesh = true;
  return mesh;
}

/** `move` is a line of GLSL that may change `p`, the place of the light, and `c`, its colour. */
export function glowMaterial(scene: Scene, name: string, move = "", uniforms: string[] = []) {
  const vertexSource = `precision highp float;
    attribute vec3 position; attribute vec4 color; attribute vec2 uv; attribute vec2 uv2;
    uniform mat4 world; uniform mat4 view; uniform mat4 projection; uniform float height; uniform float power;
    ${uniforms.map((u) => `uniform ${u};`).join(" ")}
    varying vec2 vUV; varying vec3 vColour;
    void main() {
      vec3 p = position; vec3 c = color.rgb; float tail = color.a; float size = uv2.x;
      ${move}
      vec4 seen = view * world * vec4(p, 1.0);
      float pixel = seen.z / (projection[1][1] * height * 0.5);
      float wide = max(size, uv2.y * pixel);
      seen.xyz *= max(0.0, 1.0 - 0.35 / max(seen.z, 0.7)); // a little towards the player, clear of the lamp itself
      seen.xy += uv * wide;
      gl_Position = projection * seen;
      vUV = uv; vColour = c * power;
    }`;
  const fragmentSource = `precision highp float; varying vec2 vUV; varying vec3 vColour;
    void main() { float r = 1.0 - min(1.0, length(vUV)); gl_FragColor = vec4(vColour * (r * r * 0.55 + smoothstep(0.55, 0.9, r)), 1.0); }`;
  const material = new ShaderMaterial(
    name,
    scene,
    { vertexSource, fragmentSource },
    { attributes: ["position", "color", "uv", "uv2"], uniforms: ["world", "view", "projection", "height", "power", ...uniforms.map((u) => u.split(" ")[1])], needAlphaBlending: true },
  );
  material.alphaMode = Constants.ALPHA_ONEONE;
  material.backFaceCulling = false;
  material.disableDepthWrite = true;
  material.setFloat("power", 1);
  material.onBindObservable.add(() => material.getEffect()?.setFloat("height", scene.getEngine().getRenderHeight()));
  return material;
}
