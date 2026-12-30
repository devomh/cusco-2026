// The guided tour: arrows on the ground lead from stop to stop, and notes tell about the place. The notes also turn up,
// folded, for people who walk around on their own.
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { Scene } from "@babylonjs/core/scene";
import { onLanguage, say } from "./language.ts";
import { shape, sign } from "./marks.ts";
import { namesOf, type Place } from "./places.ts";
import route from "./route.json" with { type: "json" };
import { STOPS, spotOf, type Stop } from "./tour-stops.ts";
import type { Point, Walker } from "./walk.ts";

const NEAR = 13; // metres from a viewpoint, or from what it looks at, within which its note is offered
const ARRIVED = 7;
const legs = route as Point[][];
const apart = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const find = <T extends HTMLElement>(selector: string) => document.querySelector<T>(selector)!;

export class Tour {
  private readonly all: { stop: Stop; place: Place; front: Point }[];
  private readonly path: { stop: Stop; place: Place }[];
  /** The stop the arrows lead to, or null when no tour is under way. */
  private next: number | null = null;
  private shown: Stop | null = null;
  private open = false;
  private marks: AbstractMesh[] = [];
  private later = 0;
  private readonly scene: Scene;
  private readonly walker: Walker;
  private readonly travel: (place: Place) => void;
  private readonly note = find("#note");
  private readonly bar = find("#tour");

  constructor(scene: Scene, walker: Walker, places: Place[], travel: (place: Place) => void) {
    this.scene = scene;
    this.walker = walker;
    this.travel = travel;
    this.all = STOPS.map((stop) => {
      const place = spotOf(stop, places);
      return { stop, place, front: [place.at[0] + Math.sin(place.yaw) * 14, place.at[1] + Math.cos(place.yaw) * 14] };
    });
    this.path = this.all.filter(({ stop }) => stop.route);
    find("#note .title").addEventListener("click", () => this.fold());
    find("#note .close").addEventListener("click", () => this.fold());
    find("#tour .jump").addEventListener("click", () => this.jump());
    find("#tour .end").addEventListener("click", () => this.end());
    onLanguage(() => this.write());
  }

  get on() {
    return this.next !== null;
  }

  /** The player has to be brought to this place for the tour to begin. */
  get first() {
    return this.path[0].place;
  }

  begin() {
    this.shown = null;
    this.lead(0);
  }

  end() {
    this.lead(null);
  }

  jump() {
    if (this.next !== null) this.travel(this.path[this.next].place);
  }

  /** Opens or folds the note at hand. */
  fold() {
    if (!this.shown) return;
    this.open = !this.open;
    this.write();
  }

  private lead(next: number | null) {
    this.next = next;
    for (const mark of this.marks) mark.dispose(false, true);
    this.marks = [];
    if (next !== null) {
      const { at } = this.path[next].place;
      const post = sign(this.scene, "tour_stop", String(next + 1), 0.9, "#222", "#f4c95d");
      post.position.set(at[0], this.walker.heightAt(...at) + 2.7, at[1]);
      this.marks = next > 0 ? [post, this.arrows(legs[next - 1])] : [post];
    }
    this.write();
  }

  private arrows(leg: Point[]) {
    const positions: number[] = [];
    const indices: number[] = [];
    let rest = 2;
    for (let i = 1; i < leg.length; i++) {
      const [a, b] = [leg[i - 1], leg[i]];
      const length = apart(a, b);
      const [x, n] = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
      for (; rest < length; rest += 2.4) {
        // A flat angle: tip, both ends, and the same again further back.
        for (const back of [0, 0.22]) {
          for (const [ahead, side] of [[0.3, 0], [0, 0.32], [0, -0.32]]) {
            const spot: Point = [a[0] + x * (rest + ahead - back) + n * side, a[1] + n * (rest + ahead - back) - x * side];
            positions.push(spot[0], this.walker.heightAt(...spot) + 0.05, spot[1]);
          }
        }
        const c = positions.length / 3 - 6;
        indices.push(c, c + 1, c + 4, c, c + 4, c + 3, c, c + 3, c + 5, c, c + 5, c + 2);
      }
      rest -= length;
    }
    return shape(this.scene, "tour_arrows", positions, indices, new Color3(0.96, 0.7, 0.15));
  }

  private write() {
    const { shown, open, next } = this;
    this.note.hidden = !shown;
    this.note.classList.toggle("open", open);
    if (shown) {
      const { place } = this.all.find((a) => a.stop === shown)!;
      const [name, others] = namesOf(place);
      find("#note .title b").textContent = name;
      find("#note h2").textContent = name;
      find("#note small").textContent = others;
      find("#note p").textContent = say(shown.text);
    }
    this.bar.hidden = next === null;
    if (next !== null) {
      find("#tour b").textContent = namesOf(this.path[next].place)[0];
      find("#tour .count").textContent = `${next + 1}/${this.path.length}`;
    }
  }

  /** Called for every picture. */
  update(position: Point, yaw: number) {
    const now = performance.now();
    if (now < this.later) return;
    this.later = now + 100;

    if (this.next !== null) {
      const { stop, place } = this.path[this.next];
      if (apart(position, place.at) < ARRIVED) {
        this.shown = stop;
        this.open = true;
        return this.lead(this.next + 1 < this.path.length ? this.next + 1 : null);
      }
      this.point(position, yaw);
    }

    const far = ({ place, front }: (typeof this.all)[number]) => Math.min(apart(position, place.at), apart(position, front));
    const best = this.all.reduce((a, b) => (far(a) <= far(b) ? a : b));
    // The note at hand stays a little longer, so that it does not flicker at the edge.
    const held = this.all.find((a) => a.stop === this.shown);
    if (held && far(held) < NEAR + (this.open ? 12 : 4)) return;
    const stop = far(best) < NEAR ? best.stop : null;
    if (stop === this.shown) return;
    this.shown = stop;
    this.open = false;
    this.write();
  }

  /** How far it still is, and in which direction the way goes on from here. */
  private point(position: Point, yaw: number) {
    const goal = this.path[this.next!].place.at;
    const leg = this.next ? legs[this.next - 1] : [position, goal];
    let best = { off: Infinity, left: 0, ahead: goal };
    let left = 0;
    for (let i = leg.length - 1; i > 0; i--) {
      const [a, b] = [leg[i - 1], leg[i]];
      const length = apart(a, b);
      const t = Math.min(1, Math.max(0, ((position[0] - a[0]) * (b[0] - a[0]) + (position[1] - a[1]) * (b[1] - a[1])) / (length * length || 1)));
      const on: Point = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
      const off = apart(position, on);
      if (off < best.off) {
        const step = Math.min(1, t + 5 / (length || 1)); // look a few metres on, or to the way itself when far from it
        const on2: Point = off > 6 ? on : step < 1 || i === leg.length - 1 ? [a[0] + (b[0] - a[0]) * step, a[1] + (b[1] - a[1]) * step] : leg[i + 1];
        best = { off, left: left + length * (1 - t), ahead: on2 };
      }
      left += length;
    }
    find("#tour .far").textContent = `${Math.round(best.off + best.left)} m`;
    const turn = Math.atan2(best.ahead[0] - position[0], best.ahead[1] - position[1]) - yaw;
    find("#tour .arrow").style.rotate = `${turn}rad`;
  }
}
