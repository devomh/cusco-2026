// The bones of a figure from pipeline/cuy.py: they move its soft parts, make arms and legs reach for a point, and let cloth and tassels swing.
import { Bone } from "@babylonjs/core/Bones/bone";
import { Skeleton } from "@babylonjs/core/Bones/skeleton";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Matrix, Quaternion, Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { TransformNode } from "@babylonjs/core/Meshes/transformNode";
import type { Scene } from "@babylonjs/core/scene";

const ROOM = 0.4; // metres that a bent part may reach beyond its box at rest
const DRAG = 7; // how much the wind of running takes with it
const NONE = Quaternion.Identity();

const turned = (v: Vector3, q: Quaternion) => v.applyRotationQuaternion(q);
const back = (q: Quaternion) => Quaternion.Inverse(q);
/** The shortest turn from one direction to another. */
const swung = (from: Vector3, to: Vector3) => Quaternion.FromUnitVectorsToRef(from.normalizeToNew(), to.normalizeToNew(), new Quaternion());

/** Everything here is told in the space of the whole figure: metres, its feet at 0, looking along +z, its left at +x. */
export class Rig {
  readonly joints: Record<string, TransformNode> = {};
  /** Where each joint is while the figure stands still. */
  readonly rest: Record<string, Vector3> = {};
  private readonly figure: TransformNode;
  private readonly skeleton: Skeleton;

  constructor(scene: Scene, nodes: TransformNode[], figure: TransformNode) {
    this.figure = figure;
    this.skeleton = new Skeleton(figure.name, `${figure.name}_bones`, scene);
    const bones = nodes.filter((node) => node !== figure);
    const numbers = bones.map((node) => node.name).sort(); // as in cuy.py
    for (const node of nodes) {
      node.rotationQuaternion = null;
      node.rotation.setAll(0);
      this.joints[node.name] = node;
    }
    const made = new Map<TransformNode, Bone>();
    const make = (node: TransformNode): Bone => {
      const known = made.get(node);
      if (known) return known;
      const parent = node.parent === figure ? null : make(node.parent as TransformNode);
      const at = Matrix.Translation(node.position.x, node.position.y, node.position.z);
      const bone = new Bone(node.name, this.skeleton, parent, at, null, null, numbers.indexOf(node.name));
      bone.linkTransformNode(node);
      made.set(node, bone);
      return bone;
    };
    bones.forEach(make);
    for (const node of bones) this.rest[node.name] = this.pose(node).at;
  }

  /** Lets the bones move a mesh, whose points must be in metres. */
  wear(mesh: AbstractMesh) {
    mesh.skeleton = this.skeleton;
    const { minimum, maximum } = mesh.getBoundingInfo().boundingBox;
    mesh.setBoundingInfo(new BoundingInfo(minimum.subtractFromFloats(ROOM, ROOM, ROOM), maximum.add(new Vector3(ROOM, ROOM, ROOM))));
  }

  /** Place and turn of a joint now. */
  pose(node: TransformNode): { at: Vector3; turn: Quaternion } {
    const own = node.rotationQuaternion ?? node.rotation.toQuaternion();
    if (node.parent === this.figure) return { at: node.position.clone(), turn: own.clone() };
    const { at, turn } = this.pose(node.parent as TransformNode);
    return { at: turned(node.position, turn).addInPlace(at), turn: turn.multiply(own) };
  }

  /** Bends an arm or a leg so that its hand or foot comes to a point, turned as told. At rest it stands as it was modelled. */
  reach(limb: "arm" | "leg", side: "left" | "right", goal: Vector3, facing = NONE) {
    const [upper, lower, end] = (limb === "arm" ? ["upper", "arm", "hand"] : ["thigh", "shin", "foot"]).map((part) => this.joints[`${part}_${side}`]);
    const [first, second] = [lower.position, end.position];
    const { at, turn } = this.pose(upper.parent as TransformNode);
    const root = turned(upper.position, turn).addInPlace(at);
    const [a, b] = [first.length(), second.length()];
    const way = goal.subtract(root);
    const far = Math.max(Math.abs(a - b) + 1e-3, Math.min(a + b - 1e-4, way.length()));
    way.normalize();
    // Knee and elbow stay on the side of the line where they are at rest.
    const whole = first.add(second).normalize();
    const out = turned(first.subtract(whole.scale(Vector3.Dot(first, whole))), turn);
    out.subtractInPlace(way.scale(Vector3.Dot(out, way))).normalize();
    const along = (a * a + far * far - b * b) / (2 * far);
    const joint = way.scale(along).addInPlace(out.scale(Math.sqrt(Math.max(0, a * a - along * along))));
    upper.rotationQuaternion = swung(first, turned(joint, back(turn)));
    const above = turn.multiply(upper.rotationQuaternion);
    lower.rotationQuaternion = swung(second, turned(way.scale(far).subtractInPlace(joint), back(above)));
    end.rotationQuaternion = back(above.multiply(lower.rotationQuaternion)).multiply(facing);
  }
}

export interface Hang {
  /** Swings per second, how soon they die down (0 to 1), and how far it is thrown. */
  speed: number;
  damping: number;
  loose: number;
  /** How far it keeps hanging straight down when what it hangs from is turned, 0 to 1. */
  plumb: number;
  /** For cloth around a body: which way is out. It cannot swing far in, and air and turning lift it. */
  out?: Vector3;
}

/** Something that hangs from a joint and lags behind it. */
export class Dangle {
  private readonly rig: Rig;
  private readonly node: TransformNode;
  private readonly hang: Hang;
  private readonly lean = new Vector3(); // sideways, per metre of its length
  private readonly speed = new Vector3();
  private before?: Vector3;
  private readonly moving = new Vector3();

  constructor(rig: Rig, joint: string, hang: Hang) {
    this.rig = rig;
    this.node = rig.joints[joint];
    this.hang = hang;
  }

  /** place: where the figure stands and how it is turned, for the wind of running and turning; push: how far belly and back hold cloth off. */
  step(seconds: number, place: Matrix, spin: number, push = [0, 0]) {
    if (seconds <= 0) return;
    const { hang, lean, speed, moving } = this;
    const { at } = this.rig.pose(this.node);
    const { turn } = this.rig.pose(this.node.parent as TransformNode);
    const now = Vector3.TransformCoordinates(at, place);
    const motion = this.before ? now.subtract(this.before).scaleInPlace(1 / seconds) : Vector3.Zero();
    this.before = now;
    if (motion.length() > 12) motion.setAll(0); // it was put somewhere else
    const inside = Matrix.Invert(place);
    const jerk = Vector3.TransformNormal(motion.subtract(moving), inside).scaleInPlace(hang.loose);
    const wind = Vector3.TransformNormal(motion, inside).scaleInPlace(-DRAG * hang.loose);
    moving.copyFrom(motion);
    speed.subtractInPlace(jerk.multiplyByFloats(1, 0, 1));
    const w = hang.speed * 2 * Math.PI;
    const rise = Math.max(0, -motion.y) * 9 + spin * spin * 0.7;
    wind.y = 0;
    if (hang.out) wind.addInPlace(hang.out.scale(rise));
    // In short steps, or slow frames would shake it.
    const steps = Math.min(8, Math.ceil(seconds * 90));
    const t = Math.min(seconds / steps, 1 / 60);
    for (let k = 0; k < steps; k++) {
      speed.subtractInPlace(lean.scale(w * w * t)).scaleInPlace(Math.exp(-2 * hang.damping * w * t));
      speed.addInPlace(wind.scale(t));
      lean.addInPlace(speed.scale(t));
    }
    const far = lean.length();
    if (far > 0.9) lean.scaleInPlace(0.9 / far);
    // As what it hangs from sees it. There a body is in the way of cloth: the back of the poncho lies on the back that bends.
    const way = turned(new Vector3(lean.x, -1, lean.z), Quaternion.Slerp(NONE, back(turn), hang.plumb));
    if (hang.out) {
      const inward = (push[0] * Math.max(0, hang.out.z) + push[1] * Math.max(0, -hang.out.z) - 0.02) * Math.max(0.2, -way.y) - Vector3.Dot(way, hang.out);
      if (inward > 0) {
        way.addInPlace(hang.out.scale(inward));
        speed.subtractInPlace(hang.out.scale(Math.min(0, Vector3.Dot(speed, hang.out))));
      }
    }
    this.node.rotationQuaternion = swung(new Vector3(0, -1, 0), way);
  }
}
