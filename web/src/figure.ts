// A body from pipeline/cuy.py that can stand, walk, run, jump, wave and cower. What it does and when is told by others (guest.ts).
import { LoadAssetContainerAsync } from "@babylonjs/core/Loading/sceneLoader";
import type { Material } from "@babylonjs/core/Materials/material";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Matrix, Quaternion, Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import { CreateDisc } from "@babylonjs/core/Meshes/Builders/discBuilder";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import { TransformNode } from "@babylonjs/core/Meshes/transformNode";
import type { Scene } from "@babylonjs/core/scene";
import type { Moves } from "./dance.ts";
import { Hanky } from "./hanky.ts";
import { Dangle, Rig } from "./rig.ts";
import type { Walker } from "./walk.ts";

const HAIR = 0.07; // metres
const DENSITY = 210; // hairs per metre
const EYES = 1.3; // metres above the ground
const REST = new Vector3(0.08, -0.1, 0.25).normalize(); // from the left elbow to the palm, and so when it waves; as in pipeline/cuy.py
const RAISED = new Vector3(0.12, 0.22, 0.13).normalize();
const BONE = "matricesIndices"; // what a soft part says of every point: the numbers of its joints, and how much they count
const SHARE = "matricesWeights";
const BALL = 0.2; // metres from the ankle to where a foot rolls off
const SHAKE = 0.86; // seconds; two and a half times to and fro
const GRAVITY = 9.81;
const LIFT = 0.9; // metres that the whole range of a colour of the poncho stands for

/** Cuts the layers of the fur into single hairs, thinner towards their tips. The colours' fourth number is the height. */
class FurPlugin extends MaterialPluginBase {
  constructor(material: Material) {
    super(material, "Fur", 150, { FUR: false });
    this._enable(true);
  }
  override getClassName() {
    return "FurPlugin";
  }
  override prepareDefinesBeforeAttributes(defines: MaterialDefines) {
    defines["FUR"] = true;
    defines["_needUVs"] = true;
  }
  override getCustomCode(shaderType: string): Record<string, string> {
    if (shaderType === "vertex")
      return {
        CUSTOM_VERTEX_DEFINITIONS: "varying vec3 furAt;",
        CUSTOM_VERTEX_MAIN_END: `
#if defined(VERTEXCOLOR) && defined(UV1)
          furAt = vec3(uv, color.a);
#else
          furAt = vec3(0.0);
#endif`,
      };
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: `
        varying vec3 furAt;
        float furRandom(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 17431.7); }
        float furTuft(vec2 p) { // smooth, for locks of hair
          vec2 i = floor(p), f = smoothstep(0.0, 1.0, fract(p));
          return mix(mix(furRandom(i), furRandom(i + vec2(1.0, 0.0)), f.x), mix(furRandom(i + vec2(0.0, 1.0)), furRandom(i + 1.0), f.x), f.y);
        }`,
      CUSTOM_FRAGMENT_MAIN_BEGIN: `
        vec2 furCell = vec2(furAt.x, furAt.y + 0.5 * mod(floor(furAt.x), 2.0));
        float furDice = fract(sin(dot(floor(furCell), vec2(12.9898, 78.233))) * 43758.5453);
        vec2 furMiddle = 0.5 + 0.45 * (vec2(fract(furDice * 57.3), fract(furDice * 91.7)) - 0.5);
        if (furAt.z > 0.01 && length(fract(furCell) - furMiddle) > 0.62 * (1.0 - furAt.z / (0.35 + 0.3 * furDice + 0.35 * furTuft(furAt.xy * vec2(0.3, 0.1))))) discard;`,
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: "surfaceAlbedo *= mix(1.0, 0.84 + 0.32 * fract(furDice * 33.1), step(0.001, furAt.z)) * (0.72 + 0.3 * furTuft(furAt.xy * vec2(0.6, 0.06)) + 0.26 * furAt.z + 0.14 * step(furAt.z, 0.001));",
    };
  }
}

/** Where a packed model has a mesh; its points are stored in a smaller measure. */
const packing = (mesh: Mesh) => Matrix.Compose(mesh.scaling, mesh.rotationQuaternion ?? mesh.rotation.toQuaternion(), mesh.position);
function unpack(mesh: Mesh) {
  mesh.bakeTransformIntoVertices(packing(mesh));
  mesh.position.setAll(0);
  mesh.scaling.setAll(1);
}

/** The hair itself: the skin once more, layer above layer. */
function grow(skin: Mesh, layers: number): Mesh {
  const local = packing(skin);
  const [at, up, tone, uv, joint, share] = ["position", "normal", "color", "uv", BONE, SHARE].map((kind) => skin.getVerticesData(kind)!);
  const faces = skin.getIndices()!;
  const count = at.length / 3;
  const data = { positions: [] as number[], normals: [] as number[], colors: [] as number[], uvs: [] as number[], indices: [] as number[], matricesIndices: [] as number[], matricesWeights: [] as number[] };
  const p = new Vector3();
  const n = new Vector3();
  for (let k = 0; k <= layers; k++) {
    const height = k / layers;
    for (let i = 0; i < count; i++) {
      Vector3.TransformCoordinatesFromFloatsToRef(at[i * 3], at[i * 3 + 1], at[i * 3 + 2], local, p);
      n.set(up[i * 3], up[i * 3 + 1], up[i * 3 + 2]).normalize();
      const long = HAIR * tone[i * 4 + 3];
      // Combed: on the head away from the nose, elsewhere down and a little back.
      const face = skin.name === "head_fur" ? 1 : 0;
      const far = Math.hypot(p.x, p.y - 1.22, p.z - 0.5) || 1;
      const x = (face * p.x) / far, y = -0.7 + face * (0.35 + (p.y - 1.22) / far), z = -0.25 + (face * (p.z - 0.5)) / far;
      const bend = height * (x * n.x + y * n.y + z * n.z);
      const rise = long * height * (0.72 - bend), lie = long * height * height;
      data.positions.push(p.x + n.x * rise + x * lie, p.y + n.y * rise + y * lie, p.z + n.z * rise + z * lie);
      data.normals.push(n.x, n.y, n.z);
      const shade = 1 - 0.42 * (1 - height) * Math.min(1, tone[i * 4 + 3] * 1.5); // it is dark between the hairs
      data.colors.push(tone[i * 4] * shade, tone[i * 4 + 1] * shade, tone[i * 4 + 2] * shade, height);
      data.uvs.push(uv[i * 2] * DENSITY * 1.6, uv[i * 2 + 1] * DENSITY * 0.9);
      for (let c = i * 4; c < i * 4 + 4; c++) {
        data.matricesIndices.push(joint[c]);
        data.matricesWeights.push(share[c]);
      }
    }
    for (let i = 0; i < faces.length; i += 3) {
      const long = Math.max(...[0, 1, 2].map((c) => tone[faces[i + c] * 4 + 3]));
      if (k && (long < 0.12 || (long < 0.31 && k % 3 !== layers % 3))) continue; // short hair needs fewer layers
      for (let c = 0; c < 3; c++) data.indices.push(faces[i + c] + k * count);
    }
  }
  const mesh = new Mesh(`${skin.name}_hair`, skin.getScene());
  Object.assign(new VertexData(), data).applyToMesh(mesh);
  mesh.hasVertexAlpha = false;
  mesh.material = skin.material;
  mesh.sideOrientation = skin.sideOrientation; // which side of its faces is the outer one
  mesh.parent = skin.parent;
  return mesh;
}

/** Cloth that follows the left arm: its colours say how far each point moves when that arm is raised. */
function moving(mesh: Mesh) {
  const local = packing(mesh);
  const colours = mesh.getVerticesData("color")!;
  const from = mesh.getVerticesData("position")!;
  const step = colours.length / (from.length / 3);
  const rest = new Float32Array(from.length);
  const way = new Float32Array(from.length);
  const p = new Vector3();
  for (let i = 0; i < from.length; i += 3) {
    Vector3.TransformCoordinatesFromFloatsToRef(from[i], from[i + 1], from[i + 2], local, p).toArray(rest, i);
    for (let c = 0; c < 3; c++) way[i + c] = (colours[(i / 3) * step + c] - 0.5) * LIFT;
  }
  mesh.removeVerticesData("color");
  mesh.position.setAll(0);
  mesh.scaling.setAll(1);
  const now = rest.slice();
  mesh.setVerticesData("position", now, true);
  let last = 0;
  return (share: number) => {
    if (Math.abs(share - last) < 0.003) return;
    last = share;
    for (let i = 0; i < now.length; i++) now[i] = rest[i] + way[i] * share;
    mesh.updateVerticesData("position", now);
  };
}

export type Mood = "happy" | "curious" | "surprised";
export type Land = Pick<Walker, "heightAt"> & { free(x: number, n: number): boolean };
type Jump = { time: number; ready: number; air: number; land: number; height: number; fright: boolean };
export const towards = (from: number, to: number, seconds: number, speed: number) => from + (to - from) * (1 - Math.exp(-seconds * speed));
export const between = (v: number, low: number, high: number) => Math.max(low, Math.min(high, v));
const smooth = (v: number) => v * v * (3 - 2 * v);
const ramp = (v: number, low: number, high: number) => smooth(between((v - low) / (high - low), 0, 1));
const SIDES = [["left", 1, 0], ["right", -1, 0.5]] as const;

export class Figure {
  // What it is told; it gets there by itself.
  mood: Mood = "happy";
  gaze?: Vector3; // looks there, or ahead
  waving = 0; // 0 to 1
  cowering = 0;
  peeking = 0; // leans over, -1 to 1
  shown = false;
  holding = false; // a handkerchief in its left hand
  dancing?: Moves; // from the place where it stood when this began

  readonly place: TransformNode;
  readonly rig: Rig;
  readonly joints: Record<string, TransformNode>;
  readonly raised = Quaternion.FromUnitVectorsToRef(REST, RAISED, new Quaternion());
  readonly eyes: AbstractMesh[] = [];
  readonly cloth: ((share: number) => void)[] = [];
  readonly dangles: Dangle[] = [];
  private readonly mouths: AbstractMesh[] = [];
  private readonly shadow: Mesh;
  private readonly land: Land;
  private readonly hanky: () => Hanky;
  private kerchief?: Hanky;
  private moves?: Moves;
  private danced = 0; // 0 to 1
  private floor?: { at: Vector3; turn: number };
  size = 0;
  private time = 0;
  private goal?: { at: Vector3; speed: number };
  private front?: Vector3; // turns towards it when standing
  private pace = 0; // metres per second
  private stepping = 0; // 0 to 1
  private stride = 0; // where in a pair of steps
  private jumps: Jump[] = [];
  private shaken = 0;
  private wave = 0;
  private cower = 0;
  private peek = 0;
  private blink = 2;

  static async fetch(scene: Scene, file: Uint8Array, land: Land, phone: boolean, dress: (material: PBRMaterial) => void) {
    const container = await LoadAssetContainerAsync(file, scene, { pluginExtension: ".glb" });
    for (const material of container.materials) {
      if (material.name === "cuy_fur") new FurPlugin(material);
      dress(material as PBRMaterial);
    }
    container.addAllToScene();
    return new Figure(scene, container.meshes, container.transformNodes, land, phone ? 7 : 14, () => new Hanky(scene, dress));
  }

  private constructor(scene: Scene, meshes: AbstractMesh[], nodes: TransformNode[], land: Land, layers: number, hanky: () => Hanky) {
    this.land = land;
    this.hanky = hanky;
    this.place = new TransformNode("guest", scene);
    const [root] = meshes;
    root.rotationQuaternion = null;
    root.rotation.setAll(0);
    root.scaling.set(1, 1, -1);
    root.parent = this.place;
    this.rig = new Rig(scene, nodes, nodes.find((node) => node.name === "cuy")!);
    this.joints = this.rig.joints;
    for (let k = 0; this.joints[`hem_${k}`]; k++) {
      const out = this.rig.rest[`hem_${k}`].multiplyByFloats(1, 0, 1).normalize();
      this.dangles.push(new Dangle(this.rig, `hem_${k}`, { speed: 1.5, damping: 0.3, loose: 1.1, plumb: 0.7, out }));
    }
    const tassel = { speed: 1.9, damping: 0.12, loose: 4, plumb: 0.9 };
    const ear = { speed: 4.5, damping: 0.2, loose: 0.7, plumb: 0 };
    const others = { tip_1: { speed: 2.6, damping: 0.25, loose: 1, plumb: 0.1 }, tip_2: { speed: 2.1, damping: 0.2, loose: 2, plumb: 0.3 }, tassel_left: tassel, tassel_right: tassel, ear_left: ear, ear_right: ear };
    for (const [name, hang] of Object.entries(others)) this.dangles.push(new Dangle(this.rig, name, hang));
    for (const mesh of [...meshes]) {
      mesh.isPickable = false;
      if (mesh.name.startsWith("eye_")) this.eyes.push(mesh);
      if (mesh.name.startsWith("mouth_")) this.mouths.push(mesh);
      if (mesh.name.endsWith("_fur")) {
        const hair = grow(mesh as Mesh, layers);
        hair.isPickable = false;
        this.rig.wear(hair);
        mesh.dispose();
      } else if (mesh.isVerticesDataPresent(BONE)) {
        if (mesh.name === "poncho" || mesh.name === "fringe") this.cloth.push(moving(mesh as Mesh));
        else unpack(mesh as Mesh);
        this.rig.wear(mesh);
      }
    }
    // A soft dark patch under the feet; the city's shadows are not drawn anew for one that moves.
    const patch = CreateDisc("guest_shadow", { radius: 0.5, tessellation: 32 }, scene);
    const shades = [0.6, ...Array<number>(patch.getTotalVertices() - 1).fill(0)].flatMap((a) => [0, 0, 0, a]);
    patch.setVerticesData("color", shades);
    patch.hasVertexAlpha = true;
    const dark = new StandardMaterial("guest_shadow", scene);
    dark.diffuseColor = dark.specularColor = Color3.Black();
    dark.disableLighting = true;
    dark.zOffset = -2;
    patch.material = dark;
    patch.rotation.x = Math.PI / 2;
    patch.position.y = 0.012;
    patch.isPickable = false;
    patch.parent = this.place;
    this.shadow = patch;
    this.place.setEnabled(false);
  }

  get there() {
    return !this.goal;
  }
  get jumping() {
    return this.jumps.length > 0;
  }

  /** Stands at a place, all at once. */
  put(at: Vector3, front: Vector3) {
    this.place.position.copyFrom(at);
    this.place.rotation.y = Math.atan2(at.x - front.x, at.z - front.z);
    this.front = front.clone();
    this.goal = undefined;
    this.pace = 0;
  }
  go(at: Vector3, speed: number) {
    this.goal = { at: at.clone(), speed };
  }
  turnTo(front: Vector3) {
    this.front = front.clone();
  }
  /** Metres high, over and over; from fright without a run-up and with its legs apart. */
  jump(height: number, times = 1, fright = false) {
    const air = Math.sqrt((8 * height) / GRAVITY);
    const [ready, land] = fright ? [0.05, 0.16] : [0.08 + 0.6 * height, 0.12 + 0.75 * height];
    this.jumps = Array.from({ length: times }, () => ({ time: 0, ready, air, land, height, fright }));
  }
  /** Comes down from above, deep into its knees, and gets up slowly. */
  drop() {
    const height = 0.6;
    const air = Math.sqrt((8 * height) / GRAVITY);
    this.size = 1;
    this.jumps = [{ time: air / 2, ready: 0, air, land: 1.5, height, fright: false }];
  }
  /** As a wet dog does. */
  shake() {
    this.shaken = SHAKE;
  }

  /** Is the way free, for one as wide as this? */
  open(from: Vector3, to: Vector3) {
    const steps = Math.ceil(Vector3.Distance(from, to) / 0.25);
    for (let k = 1; k <= steps; k++) {
      const p = Vector3.Lerp(from, to, k / steps);
      for (const [x, z] of [[0, 0], [0.3, 0], [-0.3, 0], [0, 0.3], [0, -0.3]]) if (!this.land.free(p.x + x, p.z + z)) return false;
    }
    return true;
  }

  /** Walks and turns; gives back how fast it turns. */
  private travel(seconds: number) {
    const { place, goal } = this;
    const way = goal?.at.subtract(place.position) ?? Vector3.Zero();
    way.y = 0;
    const far = way.length();
    const front = goal && far > 0.1 ? goal.at : this.front;
    let spin = 0;
    let off = 0;
    if (front && (!goal || far > 0.1)) {
      off = Math.atan2(place.position.x - front.x, place.position.z - front.z) - place.rotation.y;
      off = Math.atan2(Math.sin(off), Math.cos(off));
      spin = between(off * Math.min(9, 1 / seconds), -7, 7);
      place.rotation.y += spin * seconds;
    }
    if (goal) {
      way.normalize();
      const next = place.position.add(way.scale(Math.min(far, 0.6)));
      const wanted = this.land.free(next.x, next.z) ? Math.min(goal.speed, Math.sqrt(7 * far) + 0.05) * Math.max(0, Math.cos(between(off * 1.3, -1.6, 1.6))) : 0;
      this.pace += between(wanted - this.pace, -14 * seconds, 7 * seconds);
      const step = Math.min(far, this.pace * seconds);
      place.position.addInPlace(way.scale(step));
      if (far - step < 0.015) this.goal = undefined;
    } else this.pace = Math.max(0, this.pace - 14 * seconds);
    if (this.pace > 0) place.position.y = towards(place.position.y, this.land.heightAt(place.position.x, place.position.z), seconds, 14);
    return spin;
  }

  /** Puts it where the dance has it; gives back how fast it turns. */
  private step(moves: Moves, seconds: number) {
    const { place } = this;
    this.floor ??= { at: place.position.clone(), turn: place.rotation.y };
    const { at, turn } = this.floor;
    const [x, z, turned] = moves.at;
    const [cos, sin] = [Math.cos(turn), Math.sin(turn)];
    place.position.x = at.x + x * cos - z * sin;
    place.position.z = at.z - x * sin - z * cos;
    place.position.y = towards(place.position.y, this.land.heightAt(place.position.x, place.position.z), seconds, 14);
    const before = place.rotation.y;
    place.rotation.y = turn - turned;
    return (place.rotation.y - before) / Math.max(seconds, 1e-3);
  }

  /** Where it is in its jump: metres above the ground, how deep in its knees, how far its legs are drawn up. */
  private leap(seconds: number) {
    const jump = this.jumps[0];
    if (!jump) return { lift: 0, crouch: 0, tuck: 0, apart: 0 };
    jump.time += seconds;
    const { time, ready, air, land, height, fright } = jump;
    const deep = between(height / 0.2, 0.7, 1.4);
    if (time < ready) return { lift: 0, crouch: fright ? 0 : deep * Math.sin((time / ready) * Math.PI) ** 0.8, tuck: 0, apart: 0 };
    const u = (time - ready) / air;
    const high = Math.sin(Math.PI * Math.min(1, u)) * between(height / 0.3, 0.3, 1);
    if (u < 1) return { lift: 4 * height * u * (1 - u), crouch: 0, tuck: fright ? 0.2 * high : high, apart: fright ? 2 * high : 0 };
    const v = (time - ready - air) / land;
    if (v >= 1) this.jumps.shift();
    return { lift: 0, crouch: v < 1 ? deep * Math.sin(Math.PI * Math.sqrt(v)) : 0, tuck: 0, apart: 0 };
  }

  /** One foot in a pair of steps: metres ahead and up, and how far its toes point down. It never slides while it stands. */
  private foot(when: number, share: number, reach: number, high: number) {
    const u = when - Math.floor(when);
    const v = (u - share) / (1 - share);
    const toes = u < share ? 4.5 * reach * ramp(u / share, 0.55, 1) : 4.5 * reach * (1 - ramp(v, 0.1, 0.75)) - 2 * reach * Math.sin(Math.PI * v) * v;
    const heel = BALL * Math.sin(Math.max(0, toes)); // it rolls off over its toes
    if (u < share) return [reach * (1 - (2 * u) / share), heel, toes] as const;
    return [reach * (2 * smooth(v) - 1), heel + high * Math.sin(Math.PI * v), toes] as const;
  }

  /** false once it has shrunk to nothing. */
  update(seconds: number) {
    this.time += seconds;
    const { time, place, rig } = this;
    const { cuy, hips, spine, chest, head, upper_left: shoulder, arm_left: arm, hand_left: hand } = this.joints;
    this.size = this.shown ? towards(this.size, 1, seconds, 6) : this.size - seconds * 2.5;
    place.setEnabled(this.size > 0);
    if (this.size <= 0) {
      this.size = 0;
      return false;
    }
    if (this.dancing) this.moves = this.dancing;
    else this.floor = undefined;
    const spin = this.dancing ? this.step(this.dancing, seconds) : this.travel(seconds);
    this.danced = towards(this.danced, this.dancing ? 1 : 0, seconds, 9);
    const d = this.danced;
    const m = this.moves;
    const { lift, crouch, tuck, apart } = this.leap(seconds);
    this.cower = towards(this.cower, this.cowering, seconds, 9);
    this.peek = towards(this.peek, this.peeking, seconds, 5);
    this.shaken = Math.max(0, this.shaken - seconds);
    const { pace, cower, peek } = this;

    // Short legs, many steps. How long one is follows from pace and rhythm.
    const moving = this.dancing ? 0 : Math.max(pace, Math.abs(spin) * 0.25);
    this.stepping = towards(this.stepping, moving > 0.12 && !lift ? 1 : 0, seconds, 22);
    const gait = this.stepping;
    const run = ramp(pace, 0.9, 2.2);
    const rhythm = 1.9 + 0.75 * pace;
    const share = 0.62 - 0.27 * run; // of the time that a foot stands on the ground
    if (gait > 0.02) this.stride = (this.stride + rhythm * seconds) % 1;
    const reach = (pace * share) / (2 * rhythm);
    const turn = 2 * Math.PI * this.stride;
    const going = gait * Math.min(1, pace / 0.8);
    const bounce = Math.cos(2 * turn - Math.PI * 2 * (share + 0.5));
    const trot = Math.sin(turn + 0.6);

    // The weight goes from one leg to the other, and the knees give before a jump and after it.
    const calm = (1 - gait) * (1 - cower) * (1 - d);
    const sway = Math.sin(time * 1.7) * calm;
    const shiver = 0.52 * Math.sin((Math.PI * this.shaken) / SHAKE) * Math.sin((5 * Math.PI * this.shaken) / SHAKE) + 0.012 * cower * Math.sin(time * 60);
    const air = m ? d * m.lift : 0;
    cuy.position.y = lift + air;
    hips.position.copyFrom(rig.rest["hips"]).addInPlaceFromFloats(
      0.016 * sway + gait * 0.012 * trot + 0.05 * peek,
      -0.004 * sway * sway - 0.05 * crouch - 0.034 * going - 0.055 * cower + 0.014 * going * bounce,
      -0.015 * crouch - 0.02 * cower,
    );
    const lean = [0.1 * crouch + 0.07 * run + 0.05 * cower, 0.09 * crouch + 0.08 * run + 0.2 * cower - 0.06 * tuck, 0.05 * run + 0.12 * cower - 0.07 * crouch - 0.05 * tuck];
    const greet = this.wave * calm;
    hips.rotation.set(lean[0], gait * 0.13 * trot + 0.12 * shiver, 0.02 * sway - 0.05 * gait * trot + 0.03 * greet);
    spine.rotation.set(lean[1], -gait * 0.1 * trot + 0.2 * shiver, -0.012 * sway - 0.16 * peek + 0.03 * greet);
    chest.rotation.set(lean[2], 0.015 * calm * Math.sin(time * 0.9) - gait * 0.12 * trot + 0.25 * shiver, -0.015 * sway + 0.04 * gait * trot - 0.12 * peek + 0.02 * greet * Math.sin(time * 9 + 1));
    if (m && d > 0.001) {
      hips.position.addInPlaceFromFloats(d * m.sway, -d * m.dip, -0.3 * d * m.dip);
      hips.rotation.addInPlaceFromFloats(0.35 * d * m.lean, d * m.twist, 0.3 * d * m.tilt);
      spine.rotation.addInPlaceFromFloats(0.4 * d * m.lean, -0.8 * d * m.twist, 0.5 * d * m.tilt);
      chest.rotation.addInPlaceFromFloats(0.25 * d * m.lean, -0.9 * d * m.twist, 0.4 * d * m.tilt);
      lean[2] += d * m.lean;
    }
    const breath = 1 + 0.008 * Math.sin(time * 2.2) - 0.03 * crouch + 0.02 * tuck;
    place.scaling.set(this.size / Math.sqrt(breath), this.size * breath, this.size / Math.sqrt(breath));

    let [yaw, up] = [0, 0];
    if (this.gaze) {
      const look = Vector3.TransformCoordinates(this.gaze, cuy.getWorldMatrix().clone().invert());
      yaw = between(Math.atan2(look.x, look.z), -0.75, 0.75);
      up = between(Math.atan2(look.y - EYES, Math.hypot(look.x, look.z)), -0.25, 0.46);
    }
    head.rotation.y = towards(head.rotation.y, yaw - 0.3 * shiver, seconds, 5);
    head.rotation.x = towards(head.rotation.x, -up - 0.8 * (lean[0] + lean[1] + lean[2]), seconds, 7);
    head.rotation.z = 0.05 * calm * Math.sin(time * 1.3) + 0.09 * greet * Math.sin(time * 4.5) + 0.12 * peek + (this.jumping && !apart ? 0.07 * Math.sin(time * 9) : 0);
    if (m) {
      head.rotation.x += d * m.nod * Math.min(1, seconds * 7); // it is drawn back at that speed
      head.rotation.z -= 0.9 * d * m.tilt;
    }

    // The left arm waves from the elbow, and the hand comes after it.
    this.wave = towards(this.wave, m && this.dancing ? m.raise : Math.max(this.waving, this.jumping ? 0.75 : 0, 0.3 * run), seconds, this.jumping || this.dancing ? 11 : 6);
    const beat = time * 9;
    const swing = Quaternion.RotationAxis(new Vector3(0, 0, 1), this.wave * (1 - gait) * (1 - d) * 0.24 * Math.sin(beat));
    if (m && d > 0.001) swing.multiplyInPlace(Quaternion.RotationAxis(new Vector3(0, 0, 1), d * m.ring[0]).multiply(Quaternion.RotationAxis(new Vector3(1, 0, 0), d * m.ring[1])));
    arm.rotationQuaternion = swing.multiply(Quaternion.Slerp(Quaternion.Identity(), this.raised, this.wave));
    hand.rotationQuaternion = null;
    hand.rotation.set(-0.25 * greet + (m ? d * m.ring[1] : 0), 0, this.wave * (1 - gait) * (1 - d) * 0.45 * Math.sin(beat - 1.1) + (m ? 1.2 * d * m.ring[0] : 0));
    shoulder.rotation.set(-0.12 * going * trot, 0, 0.1 * greet + 0.12 * tuck);
    for (const move of this.cloth) move(Math.sqrt(this.wave)); // ahead of the arm, which would cut the corner otherwise

    // The stick stays where it stands, unless it is carried or lifted for joy.
    const carried = going;
    const held = rig.rest["hand_right"].add(new Vector3(0.02 * carried, 0.09 * carried + 0.02 * going * bounce + 0.13 * tuck + (m ? d * (m.stick - 0.5 * m.dip) : 0), -0.05 * carried + 0.03 * going * trot));
    rig.reach("arm", "right", held, Quaternion.RotationAxis(new Vector3(1, 0, 0), (0.25 + 0.2 * run) * carried - 0.25 * tuck));
    for (const [side, s, late] of SIDES) {
      const [ahead, high, toes] = this.foot(this.stride + late, share, reach, (0.035 + 0.03 * run) * gait);
      const [x, y, z, turn, tip] = m?.feet[s > 0 ? 0 : 1] ?? [0, 0, 0, 0, 0];
      const at = rig.rest[`foot_${side}`].add(new Vector3(s * 0.03 * apart + d * x, high + 0.07 * tuck + d * y, gait * ahead + 0.02 * tuck + d * z));
      const facing = Quaternion.RotationAxis(new Vector3(1, 0, 0), gait * toes + 0.75 * tuck + 0.3 * apart + d * tip);
      rig.reach("leg", side, at, d * turn ? Quaternion.RotationAxis(new Vector3(0, 1, 0), d * turn).multiply(facing) : facing);
    }

    place.computeWorldMatrix(true);
    const here = cuy.computeWorldMatrix(true);
    // Where it bends, belly and back come out and hold off the poncho.
    const push = [0.2 * run + 0.06 * going + 0.2 * cower + 0.06 * crouch, 0.16 * crouch + 0.14 * tuck + 0.07 * apart + 0.05 * cower];
    if (m) push.forEach((_, k) => (push[k] += d * (0.45 * Math.max(0, m.lean) + 1.2 * m.dip + 0.25 * Math.abs(m.twist) + 0.03)));
    for (const part of this.dangles) part.step(seconds, here, spin, push);
    this.shadow.scaling.setAll(1 - Math.min(0.5, (lift + air) * 1.4));
    if (this.holding) this.kerchief ??= this.hanky();
    this.kerchief?.update(seconds, this.holding && this.shown, hand, this.size);

    for (const mouth of this.mouths) mouth.setEnabled(mouth.name === `mouth_${this.mood}`);
    this.blink -= seconds;
    if (this.blink < -0.13) this.blink = 1.5 + Math.random() * 4;
    for (const eye of this.eyes) eye.scaling.y = Math.abs(eye.scaling.x) * (this.blink < 0 && !apart ? 0.12 : 1);
    return true;
  }
}
