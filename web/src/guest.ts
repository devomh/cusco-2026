// Somebody who does not want to miss the show: a guinea pig in poncho and chullo (figure.ts). Fetched with it.
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Scene } from "@babylonjs/core/scene";
import { BEAT, BEATS, moves } from "./dance.ts";
import { Figure, towards, type Land } from "./figure.ts";
import { compose, Tune } from "./huayno.ts";

type Sight = { at: Vector3; colour: Color3 };
const PATIENCE = 15; // seconds that it waits for somebody to look before it dances
const AUDIENCE = 25; // metres from which the dance can be seen well
/** What it does, step by step; between two steps it waits for some seconds or until something is so. */
type Doing = Generator<number | (() => boolean), void>;

export class Guest {
  readonly body: Figure;
  private readonly scene: Scene;
  private readonly flash: Sight;
  private home = new Vector3();
  private front = new Vector3(); // what it faces there
  private origin?: Vector3; // where it comes from and goes to
  private doing?: Doing;
  private wait: number | (() => boolean) = 0;
  private staying = false;
  private greeting = false; // whatever else happens
  private amazed = 0; // seconds with an open mouth left
  private seen = 0; // brightness it is used to
  private gone?: () => void;
  private tune?: Tune;
  private danced = -1; // seconds of the dance so far
  private readonly tick = () => this.update(Math.min(0.05, this.scene.getEngine().getDeltaTime() / 1000));

  static async fetch(scene: Scene, file: Uint8Array, flash: Sight, land: Land, phone: boolean, dress: (material: PBRMaterial) => void) {
    return new Guest(scene, await Figure.fetch(scene, file, land, phone, dress), flash);
  }

  private constructor(scene: Scene, body: Figure, flash: Sight) {
    this.scene = scene;
    this.body = body;
    this.flash = flash;
  }

  get here() {
    return this.staying;
  }
  get at() {
    return this.body.place.position;
  }

  /** Comes to stand at a place, facing another; out of the sky, or running from where it will go to in the end. */
  arrive(at: Vector3, front: Vector3, from?: Vector3, falling = false) {
    const { body } = this;
    this.left(); // it was about to go, but there is another show
    this.home = at.clone();
    this.front = front.clone();
    this.staying = true;
    this.greeting = false;
    this.origin = from?.clone();
    const lands = falling && !body.size;
    if (!body.size) {
      falling ? body.put(at, front) : body.put(from ?? at, from ? at : front);
      this.scene.onBeforeRenderObservable.add(this.tick);
    }
    body.shown = true;
    this.start(lands ? this.land() : this.come());
  }

  /** Waves for some seconds and goes. */
  leave(gone?: () => void) {
    if (!this.staying) return;
    if (gone) this.gone = gone;
    this.start(this.bye());
  }

  /** Dances first. The sound is that of the show; without it the dance is a silent one. */
  finish(audio?: AudioContext, gone?: () => void) {
    if (!this.staying) return;
    this.gone = gone;
    this.start(this.dance(audio));
  }

  /** A bang: runs behind the first of these things that it can get to, as the visitor sees it, and dares to come back after a while. */
  startle(things: Vector3[]) {
    if (!this.staying || this.doing) return;
    const visitor = this.scene.activeCamera!.globalPosition;
    const hides = [0.95, 1.4].flatMap((behind) => things.map((thing) => thing.add(thing.subtract(visitor).multiplyByFloats(1, 0, 1).normalize().scale(behind))));
    this.start(this.flee(hides.find((hide) => this.body.open(this.at, hide))));
  }

  /** The finest of all. */
  cheer() {
    if (!this.staying || this.doing) return;
    this.start(this.rejoice());
  }

  private *land(): Doing {
    const { body } = this;
    body.mood = "happy";
    body.drop();
    yield () => !body.jumping;
    this.greeting = true; // here I am
    yield 1.5;
    this.greeting = false;
  }

  private *come(): Doing {
    const { body } = this;
    body.go(this.home, 2.1);
    yield () => body.there;
    body.turnTo(this.front);
    yield 0.5;
  }

  private *dance(audio?: AudioContext): Doing {
    const { body } = this;
    let tune: AudioBuffer | undefined;
    let ready = !audio;
    if (audio) compose(audio.sampleRate).then((made) => (tune = made), () => {}).finally(() => (ready = true));
    if (Vector3.Distance(this.at, this.home) > 0.3) {
      body.go(this.home, 2);
      yield () => body.there;
    }
    // It waves until somebody looks, but not for ever.
    this.greeting = true;
    const camera = this.scene.activeCamera!;
    const far = () => Vector3.Distance(camera.globalPosition, this.at);
    let seen = 0;
    for (let k = 0; k < PATIENCE * 4 && seen < 3; k++) {
      body.turnTo(far() < 40 ? camera.globalPosition : this.front);
      if (k % 20 === 12) body.jump(0.11, 2);
      yield 0.25;
      seen = far() < AUDIENCE && this.visible() ? seen + 1 : 0;
    }
    this.greeting = false;
    yield () => ready && !body.jumping;
    yield 0.4;
    if (audio && tune) this.tune = new Tune(audio, tune, far());
    this.danced = 0;
    yield () => this.danced >= 0.8 * BEAT;
    body.holding = true;
    yield () => this.danced >= (BEATS + 1.6) * BEAT;
    this.danced = -1;
    body.dancing = undefined;
    yield* this.bye();
  }

  /** Is it in the picture? What stands between is not asked. */
  private visible() {
    const camera = this.scene.activeCamera!;
    const middle = this.at.add(new Vector3(0, 1, 0));
    const { x, y } = Vector3.TransformCoordinates(middle, camera.getTransformationMatrix());
    return Vector3.TransformCoordinates(middle, camera.getViewMatrix()).z > 0 && Math.abs(x) < 0.9 && Math.abs(y) < 0.95;
  }

  private *bye(): Doing {
    const { body } = this;
    this.staying = false;
    body.go(this.at, 1);
    body.turnTo(this.scene.activeCamera!.globalPosition);
    this.greeting = true;
    yield 2.7;
    this.greeting = false;
    if (this.origin && body.open(this.at, this.origin)) {
      body.go(this.origin, 2.4);
      yield 1.8;
    } else yield 1;
    body.shown = false;
    yield () => false;
  }

  private *flee(hide?: Vector3): Doing {
    const { body } = this;
    body.mood = "surprised";
    body.jump(0.17, 1, true);
    yield 0.45;
    if (hide) {
      body.go(hide, 2.5);
      yield () => body.there;
    }
    if (hide) body.turnTo(this.scene.activeCamera!.globalPosition);
    body.cowering = 1;
    yield 1.4;
    body.mood = "curious";
    for (const side of [1, -1]) {
      body.peeking = side;
      yield 1;
    }
    body.peeking = 0;
    yield 0.35;
    body.cowering = 0;
    if (hide) {
      yield 0.3;
      body.go(this.home, 1);
      yield () => body.there;
      body.turnTo(this.front);
      yield 0.6;
    }
    body.mood = "happy";
    body.shake();
    yield 1;
  }

  private *rejoice(): Doing {
    this.body.mood = "happy";
    this.body.jump(0.34, 2);
    yield () => !this.body.jumping;
  }

  /** Something else instead of what it was doing. */
  private start(doing: Doing) {
    const { body } = this;
    body.cowering = body.peeking = 0;
    body.holding = false;
    body.dancing = undefined;
    this.danced = -1;
    this.tune?.stop();
    this.tune = undefined;
    this.doing = doing;
    this.wait = 0;
  }

  private update(seconds: number) {
    const { body, flash } = this;
    if (this.doing) {
      if (typeof this.wait === "number") this.wait -= seconds;
      if (typeof this.wait === "number" ? this.wait <= 0 : this.wait()) {
        const next = this.doing.next();
        if (next.done) this.doing = undefined;
        else this.wait = next.value;
      }
    }

    if (this.danced >= 0) {
      const heard = this.tune?.time;
      this.danced = heard === undefined ? this.danced + seconds : Math.max(this.danced, heard);
      body.dancing = moves(Math.min(BEATS, this.danced / BEAT));
      this.tune?.hear(Vector3.Distance(this.scene.activeCamera!.globalPosition, this.at));
    }

    // A new burst: look there, and now and then jump for joy.
    const bright = Math.max(flash.colour.r, flash.colour.g, flash.colour.b);
    const burst = bright > this.seen + 0.25;
    this.seen = burst ? 1 : towards(this.seen, bright, seconds, 3); // a burst takes some pictures to swell, and counts once
    if (burst) {
      this.amazed = 0.9;
      if (!this.doing && !body.jumping && Math.random() < 0.45) body.jump(0.11, 3);
    }
    this.amazed = Math.max(0, this.amazed - seconds);
    const visitor = this.scene.activeCamera!.globalPosition;
    const greets = this.greeting || (!this.doing && Vector3.Distance(visitor, this.at) < 5.5 && bright < 0.12);
    body.waving = greets ? 1 : 0;
    if (this.danced >= 0) body.gaze = undefined;
    else if (body.there) body.gaze = greets ? visitor : flash.at.lengthSquared() ? flash.at : this.front.add(new Vector3(0, 25, 0)); // where the rockets will go
    else body.gaze = undefined; // looks where it goes
    if (!this.doing || this.greeting) body.mood = greets || body.jumping ? "happy" : this.amazed > 0 ? "surprised" : bright < 0.05 ? "curious" : "happy";

    if (body.update(seconds)) return;
    this.doing = undefined;
    body.holding = false;
    this.scene.onBeforeRenderObservable.removeCallback(this.tick);
    this.left();
  }

  private left() {
    const { gone } = this;
    this.gone = undefined;
    gone?.();
  }
}
