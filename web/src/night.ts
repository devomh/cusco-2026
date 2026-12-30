// Night over the same city: moon, stars, street lamps, lit windows and floodlit churches. Fetched when first asked for.
import { Constants } from "@babylonjs/core/Engines/constants";
import type { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import type { HemisphericLight } from "@babylonjs/core/Lights/hemisphericLight";
import type { Material } from "@babylonjs/core/Materials/material";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { DynamicTexture } from "@babylonjs/core/Materials/Textures/dynamicTexture";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import { Color3, Color4 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import { CreateBox } from "@babylonjs/core/Meshes/Builders/boxBuilder";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { ToHalfFloat } from "@babylonjs/core/Misc/textureTools";
import type { Scene } from "@babylonjs/core/scene";
import { glowMaterial, glowMesh, type Glow } from "./glow.ts";
import { lamplight, type Lamp } from "./lamplight.ts";
import type { Point, Walker } from "./walk.ts";

const HALF = 330; // the picture of the lamps' light covers so many metres each way
const WARM: [number, number, number] = [1, 0.66, 0.34]; // sodium-coloured, as the old town is lit
const MOON = new Color3(0.6, 0.74, 1);

/** Lights from below at the churches and the fountain: east, metres above the ground, north, reach, strength. */
const FLOODS: [number, number, number, number, number][] = [
  [22, 1, -2, 34, 1.5],
  [36, 1, -19, 38, 2.2],
  [50, 1, -36, 38, 2.2],
  [68, 1, -54, 34, 1.5],
  [48, 1, -95.5, 36, 2.1],
  [36, 1, -108.5, 36, 2.1],
  [-2, 0.6, -46, 14, 1.0],
  [-17, 0.6, -57, 14, 1.0],
];

/** What every surface has to know at night. One object for the whole city. */
class Sky {
  on = false;
  map?: BaseTexture;
  floods = new Float32Array(FLOODS.length * 4);
  flash = new Vector3();
  flashColour = new Color3(0, 0, 0);
}

// Here the outline of a house has no wall at the height of a lantern: a gate, a roof below the street, a front set back.
// Measured on the model, see data/reference/cuy/lanterns.ts.
const GAPS: Point[] = [[-94.6, 163.9], [202.3, -0.9], [-21.6, 278.3], [6.9, 73.5], [53.5, 65.2], [-129.4, -120.1], [179.8, -169.7], [-40.3, 266], [-265.2, -72.8], [36.6, 53.6], [165.9, -134.2], [-59.7, 105.1], [-72.1, 118.1], [33.2, -126.8], [167.6, -136.7], [-23.2, 277.5], [19.6, 65.9], [-151.5, -84.7], [199.7, -2.3], [-74.1, 120.4], [34.1, 55.3], [-126.8, -118.4], [28.4, -129.6], [29.3, 58.9], [14.7, 69.4], [-154.3, -83.3], [-25.9, 276.2], [170.3, -140.8], [38.7, -124.3], [175.8, -163.6], [9.7, 72.2], [24.4, 62.4]];
const GLOW: Record<string, number> = { glass: 1, shop: 2, lamp: 3 };

class NightPlugin extends MaterialPluginBase {
  private readonly sky: Sky;
  private readonly kind: number;

  constructor(material: Material, sky: Sky, kind = GLOW[material.name] ?? 0) {
    super(material, "Night", 200, { NIGHT: false, NIGHTKIND: 0 });
    this.sky = sky;
    this.kind = kind;
    this._enable(true);
  }
  override getClassName() {
    return "NightPlugin";
  }
  override prepareDefines(defines: MaterialDefines) {
    defines["NIGHT"] = this.sky.on;
    defines["NIGHTKIND"] = this.kind;
  }
  override getSamplers(samplers: string[]) {
    samplers.push("nightMap");
  }
  override getUniforms() {
    return {
      ubo: [
        { name: "nightFloods", size: 4, type: "vec4", arraySize: FLOODS.length },
        { name: "nightFlash", size: 3, type: "vec3" },
        { name: "nightFlashColour", size: 3, type: "vec3" },
      ],
    };
  }
  override bindForSubMesh(uniforms: UniformBuffer) {
    if (!this.sky.map) return; // also by day: a surface may be drawn once more before its daytime version is ready
    uniforms.updateFloatArray("nightFloods", this.sky.floods);
    uniforms.updateVector3("nightFlash", this.sky.flash);
    uniforms.updateColor3("nightFlashColour", this.sky.flashColour);
    uniforms.setTexture("nightMap", this.sky.map!);
  }
  override hasTexture(texture: BaseTexture) {
    return texture === this.sky.map;
  }
  override getCustomCode(shaderType: string) {
    if (shaderType !== "fragment") return null;
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: `
#ifdef NIGHT
        uniform sampler2D nightMap;
        float nightChance(vec3 p) { return fract(sin(dot(floor(p), vec3(127.1, 311.7, 74.7))) * 43758.5453); }
#endif`,
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: `
#ifdef NIGHT
        {
          vec3 p = vPositionW;
          vec3 toEye = vEyePosition.xyz - p;
          #ifdef UNLIT
            vec3 n = normalize(cross(dFdx(p), dFdy(p)));
            n *= dot(n, toEye) < 0.0 ? -1.0 : 1.0;
            vec3 own = surfaceAlbedo;
            finalDiffuse *= vec3(0.022, 0.030, 0.048); // the scan by moonlight
          #else
            vec3 n = normalW;
            vec3 own = surfaceAlbedo;
          #endif
          vec3 warm = vec3(${WARM.join(", ")});
          vec3 light = vec3(0.0);

          // Street lamps. Walls look a little way out for their light, since their own feet stand in the dark.
          vec2 spot = (p.xz + n.xz * 0.6) / ${(2 * HALF).toFixed(1)} + 0.5;
          if (abs(spot.x - 0.5) < 0.5 && abs(spot.y - 0.5) < 0.5) {
            vec4 lamps = texture2D(nightMap, spot);
            if (lamps.z > 0.0005) {
              float up = lamps.w / lamps.z - p.y;
              float fade = up > 0.0 ? 1.0 / (1.0 + up * up / 30.0) : 1.0 / (1.0 + up * up / 5.0);
              float level = max(n.y, 0.0) * smoothstep(-0.6, 0.6, up);
              light += warm * fade * (lamps.z * (level * 1.3 + 0.10) + 1.5 * max(0.0, dot(n.xz, lamps.xy)));
            }
          }
          for (int i = 0; i < ${FLOODS.length}; i++) {
            vec3 to = nightFloods[i].xyz - p;
            float reach = floor(nightFloods[i].w);
            float d2 = dot(to, to) / (reach * reach);
            if (d2 < 1.0) light += vec3(1.0, 0.76, 0.46) * fract(nightFloods[i].w) * 10.0 * (1.0 - d2) * (1.0 - d2) * (0.15 + 0.85 * max(0.0, dot(n, normalize(to))));
          }
          vec3 toFlash = nightFlash - p;
          light += nightFlashColour * (0.25 + 0.75 * max(0.0, dot(n, normalize(toFlash)))) / (1.0 + dot(toFlash, toFlash) / 9000.0);
          finalEmissive += own * light;

          #if NIGHTKIND == 1
            // Behind about a third of the windows somebody is still up.
            float chance = nightChance(vec3(p.xz / 2.6, p.y / 3.1).xzy);
            if (chance > 0.64) finalEmissive += mix(vec3(0.85, 0.44, 0.16), vec3(0.8, 0.62, 0.4), fract(chance * 37.0)) * (0.18 + 0.4 * fract(chance * 91.0));
          #elif NIGHTKIND == 2
            finalEmissive += (surfaceAlbedo + 0.04) * vec3(1.5, 1.05, 0.6) * (nightChance(vec3(p.xz / 5.0, 1.0)) > 0.35 ? 1.3 : 0.1);
          #elif NIGHTKIND == 3
            finalEmissive += vec3(1.7, 1.25, 0.75);
          #elif NIGHTKIND == 4
            finalEmissive += own * vec3(0.34, 0.27, 0.2) * (0.6 + 0.4 * n.y); // a little extra, so that it can be seen
          #endif
        }
#endif`,
    };
  }
}

type Parts = { scene: Scene; walker: Walker; sun: DirectionalLight; bounce: HemisphericLight; fill: DirectionalLight; dome: Mesh; surfaces: Iterable<Material>; phone: boolean };

export class Night {
  readonly sky = new Sky();
  private readonly surfaces: Material[];
  private readonly parts: Parts;
  private readonly lights: Mesh[] = [];
  private readonly day: { sun: number; bounce: number; fill: number; colours: Color3[]; ground: Color3; environment: number; fog: Color3; clear: Color4; texture: BaseTexture };
  private readonly dark: DynamicTexture;

  constructor(parts: Parts) {
    this.parts = parts;
    this.surfaces = [...parts.surfaces];
    const { scene, walker, sun, bounce, fill, dome, phone } = parts;
    const painted = dome.material as StandardMaterial;
    this.day = {
      sun: sun.intensity,
      bounce: bounce.intensity,
      fill: fill.intensity,
      colours: [sun.diffuse.clone(), bounce.diffuse.clone(), fill.diffuse.clone()],
      ground: bounce.groundColor.clone(),
      environment: scene.environmentIntensity,
      fog: scene.fogColor.clone(),
      clear: scene.clearColor.clone(),
      texture: painted.emissiveTexture!,
    };

    // The foam of the fountain is made of the lamps' white glass, but must not shine like it.
    const foam = scene.materials.find((m) => m.name === "lamp")?.clone("foam");
    for (const mesh of scene.meshes) if (foam && mesh.name.startsWith("plume_lamp")) mesh.material = foam;
    for (const material of new Set([...this.surfaces, ...scene.materials])) if (material instanceof PBRMaterial) new NightPlugin(material, this.sky);

    const lamps: Lamp[] = [];
    const halos: Glow[] = [];
    const lamp = (x: number, y: number, n: number, power: number, size: number) => {
      lamps.push({ x, y, n, power });
      if (size) halos.push({ at: [x, y, n], colour: [WARM[0] * 0.5, WARM[1] * 0.5, WARM[2] * 0.5], size, pixels: 3 });
    };
    for (const mesh of scene.meshes) {
      if (!/^(lamp|post|lamps)_lamp_/.test(mesh.name)) continue;
      const bulbs = bulbsOf(mesh);
      for (const { x, y, z } of bulbs) lamp(x, y, z, 1.5 / Math.sqrt(bulbs.length), 1.5);
    }
    for (const [x, y, n] of walker.world.lanterns) lamp(x, y, n, 0.7, 1.1);
    // The covered walks around the plaza are lit from their ceilings.
    for (const street of walker.world.streets) {
      if (!street.covered || !street.name) continue;
      for (let i = 1; i < street.points.length; i++) {
        const [[ax, an], [bx, bn]] = [street.points[i - 1], street.points[i]];
        const steps = Math.max(1, Math.round(Math.hypot(bx - ax, bn - an) / 7));
        for (let k = 0; k < steps; k++) {
          const t = (k + 0.5) / steps;
          const [x, n] = [ax + (bx - ax) * t, an + (bn - an) * t];
          lamp(x, walker.heightAt(x, n) + 3.4, n, 0.8, 0);
        }
      }
    }
    for (const [x, y, n] of this.moreLanterns(lamps)) lamp(x, y, n, 0.8, 1.1);
    const size = phone ? 640 : 1056;
    const light = lamplight(lamps, walker.world.walls, size, HALF);
    this.sky.map = new RawTexture(Uint16Array.from(light, ToHalfFloat), size, size, Constants.TEXTUREFORMAT_RGBA, scene, false, false, Constants.TEXTURE_BILINEAR_SAMPLINGMODE, Constants.TEXTURETYPE_HALF_FLOAT);
    this.sky.map.wrapU = this.sky.map.wrapV = Constants.TEXTURE_CLAMP_ADDRESSMODE;
    // Reach in whole metres, and the strength behind the point.
    this.sky.floods.set(FLOODS.flatMap(([x, up, n, reach, strength]) => [x, walker.heightAt(x, n) + up, n, reach + strength / 10]));

    const glow = glowMaterial(scene, "glow");
    const show = (name: string, glows: Glow[]) => {
      const mesh = glowMesh(scene, name, glows);
      mesh.material = glow;
      this.lights.push(mesh);
      return mesh;
    };
    show("lamplight", halos);
    show("hill lights", this.windowsFarAway());
    const stars = show("stars", this.stars());
    stars.infiniteDistance = true;
    this.dark = this.paintSky();
    for (const mesh of this.lights) mesh.setEnabled(false);
  }

  /** Lights somebody who came later. */
  welcome(material: Material) {
    new NightPlugin(material, this.sky, 4);
  }

  get on() {
    return this.sky.on;
  }

  set(on: boolean) {
    const { scene, sun, bounce, fill, dome } = this.parts;
    const { day } = this;
    this.sky.on = on;
    this.sky.flashColour.set(0, 0, 0);
    // The moon stands where the sun stood, so all shadows, also those in the photos of the scan, stay true.
    sun.intensity = on ? 0.26 : day.sun;
    bounce.intensity = on ? 0.075 : day.bounce;
    fill.intensity = on ? 0.03 : day.fill;
    [sun, bounce, fill].forEach((l, i) => l.diffuse.copyFrom(on ? MOON : day.colours[i]));
    bounce.groundColor.copyFrom(on ? new Color3(0.14, 0.19, 0.32) : day.ground);
    scene.environmentIntensity = on ? 0.004 : day.environment;
    scene.fogColor.copyFrom(on ? new Color3(0.012, 0.018, 0.036) : day.fog);
    scene.clearColor.copyFrom(on ? new Color4(0.012, 0.018, 0.036, 1) : day.clear);
    const material = dome.material as StandardMaterial;
    material.emissiveTexture = on ? this.dark : day.texture;
    for (const mesh of this.lights) mesh.setEnabled(on);
    scene.markAllMaterialsAsDirty(Constants.MATERIAL_AllDirtyFlag);
  }

  /** The model has no lanterns on the fronts drawn one by one; at night their streets get some, on the nearest wall. */
  private moreLanterns(lamps: Lamp[]): [number, number, number][] {
    const { scene, walker } = this.parts;
    const found: [number, number, number][] = [];
    const size = 440;
    const light = lamplight(lamps, walker.world.walls, size, HALF);
    const cell = (v: number) => Math.min(size - 1, Math.max(0, Math.floor(((v + HALF) / (2 * HALF)) * size)));
    const lit = (x: number, n: number) => light[(cell(n) * size + cell(x)) * 4 + 2] > 0.05;
    const pieces: Mesh[] = [];
    const piece = (width: number, height: number, depth: number, x: number, y: number, n: number, turn: number) => {
      const box = CreateBox("lantern", { width, height, depth }, scene);
      box.position.set(x, y, n);
      box.rotation.y = turn;
      return box;
    };
    const glass: Mesh[] = [];
    for (const { points, covered } of walker.world.streets) {
      if (covered) continue;
      for (let i = 1; i < points.length; i++) {
        const [[ax, an], [bx, bn]] = [points[i - 1], points[i]];
        const length = Math.hypot(bx - ax, bn - an);
        for (let s = 3; s < length; s += 3) {
          const [x, n] = [ax + ((bx - ax) * s) / length, an + ((bn - an) * s) / length];
          if (!walker.inReach(x, n) || lit(x, n) || found.some((l) => Math.hypot(l[0] - x, l[2] - n) < 16)) continue;
          const [wx, wn] = walker.wallFrom(x, n);
          const wide = Math.hypot(wx - x, wn - n);
          if (wide < 0.8 || wide > 9) continue;
          const [ox, on] = [(x - wx) / wide, (n - wn) / wide]; // away from the wall
          if (GAPS.some(([gx, gn]) => Math.hypot(gx - wx - ox * 0.5, gn - wn - on * 0.5) < 3)) continue;
          const y = walker.heightAt(wx + ox, wn + on) + 3.5;
          const turn = Math.atan2(ox, on);
          const out = 0.5;
          found.push([wx + ox * out, y, wn + on * out]);
          glass.push(piece(0.18, 0.28, 0.18, wx + ox * out, y, wn + on * out, turn));
          pieces.push(piece(0.26, 0.05, 0.26, wx + ox * out, y + 0.17, wn + on * out, turn), piece(0.035, 0.035, out + 0.1, wx + (ox * out) / 2, y + 0.23, wn + (on * out) / 2, turn));
        }
      }
    }
    for (const [parts, name] of [[glass, "lamp"], [pieces, "metal"]] as const) {
      const mesh = parts.length && Mesh.MergeMeshes(parts, true, true);
      if (!mesh) continue;
      mesh.material = [...this.surfaces].find((m) => m.name === name) ?? null;
      mesh.isPickable = false;
      this.lights.push(mesh);
    }
    return found;
  }

  /** Lit windows of the houses too far away to have any. */
  private windowsFarAway(): Glow[] {
    const glows: Glow[] = [];
    const random = dice(7);
    for (const [name, count] of [["town", 2600], ["far_outer", 1500]] as const) {
      const mesh = this.parts.scene.getMeshByName(name);
      const places = mesh?.getVerticesData("position");
      if (!mesh || !places) continue;
      const world = mesh.computeWorldMatrix(true);
      for (let k = 0; k < count; k++) {
        const i = Math.floor((random() * places.length) / 3) * 3;
        const p = Vector3.TransformCoordinates(new Vector3(places[i], places[i + 1], places[i + 2]), world);
        const bright = 0.25 + 0.75 * random() ** 2;
        const [r, g, b] = random() < 0.75 ? [1, 0.7, 0.36] : [0.9, 0.95, 1];
        glows.push({ at: [p.x, p.y + 0.4, p.z], colour: [r * bright, g * bright, b * bright], size: 1.4, pixels: 3.4 });
      }
    }
    return glows;
  }

  private stars(): Glow[] {
    const random = dice(3);
    const glows: Glow[] = [];
    const far = 14000;
    while (glows.length < 4200) {
      const v = new Vector3(random() * 2 - 1, random(), random() * 2 - 1);
      const length = v.length();
      if (length > 1 || length < 0.1) continue;
      v.scaleInPlace(far / length);
      if (v.y < far * 0.03) continue;
      const bright = 0.22 + 0.78 * random() ** 6;
      const tint = random();
      glows.push({ at: [v.x, v.y, v.z], colour: [bright * (0.8 + 0.2 * tint), bright * 0.9, bright * (1 - 0.25 * tint)], size: 0, pixels: 2.3 + 2.4 * bright });
    }
    const moon = this.parts.sun.direction.scale(-far);
    glows.push({ at: [moon.x, moon.y, moon.z], colour: [0.2, 0.24, 0.32], size: 4200 });
    for (let k = 0; k < 2; k++) glows.push({ at: [moon.x, moon.y, moon.z], colour: [0.95, 0.94, 0.86], size: 950 });
    return glows;
  }

  /** Deep blue overhead, and the shine of the town along the horizon. */
  private paintSky() {
    const texture = new DynamicTexture("night sky", { width: 16, height: 512 }, this.parts.scene, false);
    const context = texture.getContext();
    const blend = context.createLinearGradient(0, 0, 0, 512);
    for (const [at, colour] of [[0, "#04060f"], [0.3, "#070b1a"], [0.44, "#101831"], [0.5, "#2a2a3c"], [0.52, "#0c1020"], [1, "#05070e"]] as const) blend.addColorStop(at, colour);
    context.fillStyle = blend;
    context.fillRect(0, 0, 16, 512);
    texture.update((this.day.texture as DynamicTexture)._invertY);
    return texture;
  }
}

/** The middle of each lantern on a post; the arms keep them at least half a metre apart. */
function bulbsOf(mesh: AbstractMesh): Vector3[] {
  const places = mesh.getVerticesData("position")!;
  const world = mesh.computeWorldMatrix(true);
  const groups: Vector3[][] = [];
  for (let i = 0; i < places.length; i += 3) {
    const p = Vector3.TransformCoordinates(new Vector3(places[i], places[i + 1], places[i + 2]), world);
    const group = groups.find(([q]) => Math.hypot(q.x - p.x, q.z - p.z) < 0.6);
    group ? group.push(p) : groups.push([p]);
  }
  return groups.map((group) => group.reduce((sum, p) => sum.add(p), Vector3.Zero()).scale(1 / group.length));
}

/** Always the same row of random numbers. */
function dice(seed: number) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
