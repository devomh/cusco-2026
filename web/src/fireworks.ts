// A hidden show above the fountain. The sparks are moved by the graphics card; the sounds are made here, not recorded.
import type { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { glowMaterial, glowMesh, type Glow } from "./glow.ts";

type Colour = [number, number, number];
const COLOURS: Colour[] = [[1, 0.25, 0.18], [1, 0.72, 0.25], [0.35, 1, 0.45], [0.35, 0.6, 1], [0.85, 0.4, 1], [1, 0.95, 0.85], [1, 0.4, 0.65]];
const TAIL = 9; // each spark is drawn a few times, a little later each time
const DRAG = 1.5;

/** Noise through a filter that moves: how loud, how many seconds, how fast it swells. */
const SOUNDS = {
  rise: { loud: 0.05, long: 1.1, swell: 0.2, filter: "bandpass", from: 1200, to: 2800 },
  burst: { loud: 0.75, long: 1.5, swell: 0.012, filter: "lowpass", from: 900, to: 70 },
  crack: { loud: 0.4, long: 0.5, swell: 0.004, filter: "bandpass", from: 3800, to: 500 },
  roll: { loud: 0.62, long: 2, swell: 0.3, filter: "lowpass", from: 230, to: 45 }, // thunder that comes back from façades and hills
  thunder: { loud: 1.5, long: 3.4, swell: 0.03, filter: "lowpass", from: 420, to: 45 },
} as const;

type Kind = "ball" | "ring" | "willow";
/** Two bursts have more to them than light: one is far too loud, the last one is the finest. */
export type Special = "bang" | "finest";
type Launch = { special?: Special; time: number; from: Vector3; to: Vector3; kind: Kind; size: number; colours: [Colour, Colour] };
/** A rocket carries the burst it turns into. */
type Shell = { mesh: Mesh; age: number; life: number; at: Vector3; colour?: Colour; next?: Launch };

type Parts = Omit<Shell, "mesh" | "age"> & { glows: Glow[]; material: ShaderMaterial };

/** Unit velocities; the shader does the rest. */
function sparks(kind: Kind, [inner, outer]: [Colour, Colour]): Glow[] {
  const glows: Glow[] = [];
  const count = kind === "ring" ? 90 : kind === "willow" ? 170 : 260;
  const tilt = new Vector3(Math.random() - 0.5, 1, Math.random() - 0.5).normalize();
  const across = Vector3.Cross(tilt, new Vector3(1, 0, 0.3)).normalize();
  const along = Vector3.Cross(tilt, across);
  for (let i = 0; i < count; i++) {
    const angle = i * 2.39996;
    const y = 1 - (2 * (i + 0.5)) / count;
    const flat = Math.sqrt(1 - y * y);
    const v = kind === "ring" ? across.scale(Math.cos((i / count) * 2 * Math.PI)).add(along.scale(Math.sin((i / count) * 2 * Math.PI))) : new Vector3(Math.cos(angle) * flat, y, Math.sin(angle) * flat);
    v.scaleInPlace((kind === "ball" && i % 3 === 0 ? 0.55 : 1) * (0.92 + Math.random() * 0.16));
    const colour = kind === "ball" && i % 3 === 0 ? inner : outer;
    for (let k = 0; k < TAIL; k++) {
      const dim = (1 - k / TAIL) ** 1.6;
      glows.push({ at: [v.x, v.y, v.z], colour: [colour[0] * dim, colour[1] * dim, colour[2] * dim], size: 0.95 * (1 - (0.55 * k) / TAIL), pixels: 3, tail: k });
    }
  }
  return glows;
}

/** A golden bolt out of the sky, 90 metres long: points close together along a jagged line, with branches. The tail is how far down they are. */
function lightning(): Glow[] {
  const glows: Glow[] = [];
  const line = (from: Vector3, to: Vector3, bend: number, thick: number, bright: number, begin: number, end: number) => {
    let points = [from, to];
    for (let wide = bend; Vector3.Distance(points[0], points[1]) > 1.2; wide *= 0.52)
      points = points.flatMap((p, i) => (i ? [Vector3.Lerp(points[i - 1], p, 0.5).add(new Vector3(Math.random() - 0.5, (Math.random() - 0.5) * 0.4, Math.random() - 0.5).scale(wide)), p] : [p]));
    points.forEach((p, i) => {
      if (!i) return;
      const steps = Math.ceil(Vector3.Distance(points[i - 1], p) / (thick * 0.4));
      for (let k = 0; k < steps; k++) {
        const share = (i - 1 + k / steps) / (points.length - 1);
        const at = Vector3.Lerp(points[i - 1], p, k / steps);
        const dim = bright * (begin ? 1 - 0.8 * share : 1);
        const tail = begin + (end - begin) * share;
        glows.push({ at: [at.x, at.y, at.z], colour: [dim, 0.93 * dim, 0.72 * dim], size: thick, pixels: 2.5, tail });
        if (k % 3 === 0) glows.push({ at: [at.x, at.y, at.z], colour: [0.2 * dim, 0.12 * dim, 0.025 * dim], size: thick * 9, pixels: 9, tail });
      }
    });
    return points;
  };
  const trunk = line(new Vector3(9, 90, 5), Vector3.Zero(), 15, 0.34, 1, 0, 1);
  for (let k = 0; k < 7; k++) {
    const i = Math.floor(trunk.length * (0.1 + 0.11 * k));
    const angle = Math.random() * 2 * Math.PI;
    const long = 9 + Math.random() * 13;
    line(trunk[i], trunk[i].add(new Vector3(Math.cos(angle) * long, -long * 0.8, Math.sin(angle) * long)), 5, 0.2, 0.55, i / trunk.length, Math.min(1, i / trunk.length + 0.25));
  }
  return glows;
}

/** What it throws up where it strikes: a ring of sparks along the ground, and some that fly. */
function splash(): Glow[] {
  return Array.from({ length: 260 }, (_, i) => {
    const angle = i * 2.39996;
    const flies = i % 3 === 0;
    const far = flies ? 0.25 + 0.5 * Math.random() : 0.8 + 0.3 * Math.random();
    const dim = 0.35 + 0.65 * Math.random();
    return { at: [Math.cos(angle) * far, flies ? 0.5 + 0.8 * Math.random() : 0.03, Math.sin(angle) * far], colour: [dim, 0.72 * dim, 0.3 * dim], size: flies ? 0.07 : 0.16, pixels: 1.5 };
  });
}

export class Fireworks {
  private readonly scene: Scene;
  private readonly flash: { at: Vector3; colour: Color3 };
  private readonly ground: Vector3;
  private readonly finished: (whole: boolean) => void;
  special?: (what: Special) => void;
  private readonly shells: Shell[] = [];
  private plan: Launch[] = [];
  private time = 0;
  on = false;
  private struck?: { at: Vector3; then: () => void; shells: Shell[]; plaza?: AudioNode };
  private landing?: () => void;
  audio?: AudioContext;
  private noise?: AudioBuffer;
  private readonly tick = () => this.update(Math.min(0.1, this.scene.getEngine().getDeltaTime() / 1000));

  constructor(scene: Scene, flash: { at: Vector3; colour: Color3 }, ground: Vector3, finished: (whole: boolean) => void) {
    this.scene = scene;
    this.flash = flash;
    this.ground = ground;
    this.finished = finished;
  }

  begin() {
    if (this.on) return;
    this.on = true;
    this.time = 0;
    try {
      this.audio ??= new AudioContext();
      this.audio.resume().catch(() => {});
      this.noise ??= this.makeNoise(this.audio);
    } catch {} // a show without sound is still a show
    const pick = <T>(list: T[]) => list[Math.floor(Math.random() * list.length)];
    const launch = (time: number, size = 1, special?: Special) => {
      const angle = Math.random() * 2 * Math.PI;
      const from = this.ground.add(new Vector3(Math.cos(angle) * 2, 0, Math.sin(angle) * 2));
      const to = this.ground.add(new Vector3(Math.cos(angle) * (4 + Math.random() * 16), 27 + Math.random() * 20, Math.sin(angle) * (4 + Math.random() * 16)));
      if (special === "bang") to.y = this.ground.y + 17;
      this.plan.push({ special, time, from, to, kind: pick<Kind>(["ball", "ball", "ring", "willow"]), size: size * (14 + Math.random() * 7), colours: [pick(COLOURS), pick(COLOURS)] });
    };
    let at = 3.6; // the guest comes first
    while (at < 30) {
      launch(at);
      if (Math.random() < 0.3) launch(at + 0.35);
      at += 1.5 + Math.random() * 1.2;
    }
    for (let k = 0; k < 11; k++) launch(32 + k * 0.42, 1.15);
    launch(38.5, 1.8, "finest");
    launch(12.5, 1.1, "bang");
    this.plan.sort((a, b) => a.time - b.time);
    this.scene.onBeforeRenderObservable.add(this.tick);
  }

  /** Lightning, once it has been dark for a moment. */
  strike(at: Vector3, then: () => void) {
    if (!this.on) return;
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0.35 : 1;
    // One flash that dies away; it must not flicker.
    const bolt = glowMaterial(this.scene, "bolt", "p += goal; c *= step(tail * 0.06, age) * exp(-age * 3.4) * calm; size *= 1.0 + 0.5 * exp(-age * 9.0);", ["float age", "vec3 goal", "float calm"]);
    bolt.setVector3("goal", at).setFloat("calm", calm);
    const shells = [this.make("bolt", { glows: lightning(), material: bolt, life: 1.5, at: at.add(new Vector3(0, 9, 0)), colour: [2.2 * calm, 1.8 * calm, 1.1 * calm] })];
    const sparks = glowMaterial(this.scene, "splash", `float t = max(0.0, age - 0.06); float slow = (1.0 - exp(-3.2 * t)) / 3.2;
      p = goal + vec3(p.x * 11.0 * slow, 0.06 + max(0.0, p.y * (5.0 * t - 5.5 * t * t)), p.z * 11.0 * slow); c *= step(0.001, t) * (1.0 - smoothstep(0.3, 1.5, t));`, ["float age", "vec3 goal"]);
    sparks.setVector3("goal", at);
    shells.push(this.make("splash", { glows: splash(), material: sparks, life: 1.6, at }));
    for (const { mesh } of shells) (mesh.material as ShaderMaterial).setFloat("age", -1); // unseen, but the graphics card gets ready
    this.struck = { at, then, shells, plaza: this.echo() }; // made ahead as well: it takes a moment
  }

  /** whole: it has come to its own end. The sound stays on until somebody calls quiet(). */
  end(whole = false) {
    if (!this.on) return;
    this.on = false;
    this.plan = [];
    for (const shell of [...this.shells.splice(0), ...(this.struck?.shells ?? [])]) this.drop(shell);
    this.struck = this.landing = undefined;
    this.flash.colour.set(0, 0, 0);
    this.scene.onBeforeRenderObservable.removeCallback(this.tick);
    this.finished(whole);
  }

  quiet() {
    this.audio?.close().catch(() => {});
    this.audio = undefined;
  }

  private update(seconds: number) {
    this.time += seconds;
    if (this.struck && this.time > 1 && this.struck.shells.every(({ mesh }) => mesh.material!.isReady(mesh))) {
      const { at, then, shells, plaza } = this.struck;
      this.struck = undefined;
      this.shells.push(...shells);
      this.sound("crack", at, 1, 0, plaza);
      this.sound("thunder", at, 1, 0, plaza);
      for (const [late, times] of [[0.85, 1], [1.75, 0.62], [2.9, 0.4]]) this.sound("roll", at, times, late, plaza);
      this.landing = then;
    }
    while (this.plan[0]?.time <= this.time) this.rise(this.plan.shift()!);
    this.flash.colour.set(0, 0, 0);
    let brightest = 0;
    for (const shell of [...this.shells]) {
      shell.age += seconds;
      (shell.mesh.material as ShaderMaterial).setFloat("age", shell.age);
      if (shell.colour) {
        const shine = 1.1 * Math.min(1, shell.age * 12) * Math.exp(-shell.age * 1.9); // swells and fades, never flickers
        this.flash.colour.r += shell.colour[0] * shine;
        this.flash.colour.g += shell.colour[1] * shine;
        this.flash.colour.b += shell.colour[2] * shine;
        if (shine > brightest) {
          brightest = shine;
          this.flash.at.copyFrom(shell.at);
        }
      }
      if (this.landing && shell.mesh.name === "bolt" && shell.age > 0.05) {
        this.landing(); // it has reached the ground
        this.landing = undefined;
      }
      if (shell.age < shell.life) continue;
      this.shells.splice(this.shells.indexOf(shell), 1);
      this.drop(shell);
      if (shell.next) this.burst(shell.next);
    }
    const most = Math.max(this.flash.colour.r, this.flash.colour.g, this.flash.colour.b);
    const bright = this.shells.some(({ mesh }) => mesh.name === "bolt") ? 2.2 : 1; // the most that any light may have
    if (most > bright) this.flash.colour.scaleToRef(bright / most, this.flash.colour);
    if (!this.plan.length && !this.shells.length) this.end(true);
  }

  private rise(launch: Launch) {
    const seconds = 1.5;
    const glows: Glow[] = Array.from({ length: 40 }, (_, k) => {
      const dim = (1 - k / 40) ** 2;
      return { at: [0, 0, 0], colour: [dim, 0.75 * dim, 0.4 * dim], size: 0.5, pixels: 2, tail: k };
    });
    const material = glowMaterial(this.scene, "rocket", "float t = clamp((age - tail * 0.009) / 1.5, 0.0, 1.0); p = mix(start, goal, 1.0 - (1.0 - t) * (1.0 - t)); p.xz += 0.12 * sin(tail * 2.0 + vec2(0.0, 1.5)) * min(1.0, tail * 0.2);", ["float age", "vec3 start", "vec3 goal"]);
    material.setVector3("start", launch.from).setVector3("goal", launch.to);
    this.add("rocket", { glows, material, life: seconds, at: launch.to, next: launch });
    this.sound("rise", launch.from);
  }

  private burst({ to, kind, size, colours, special }: Launch) {
    const life = kind === "willow" ? 4.2 : 2.9;
    const fall = kind === "willow" ? 5.5 : 3.2;
    const material = glowMaterial(
      this.scene,
      "burst",
      `float t = max(0.0, age - tail * 0.03); float slow = (1.0 - exp(-${DRAG.toFixed(1)} * t)) / ${DRAG.toFixed(1)};
       p = goal + position * reach * slow * ${DRAG.toFixed(1)} - vec3(0.0, ${fall.toFixed(1)} * (t - slow), 0.0);
       float left = 1.0 - age / ${life.toFixed(1)};
       c = mix(c, vec3(1.0, 0.9, 0.7) * dot(c, vec3(0.4)), exp(-age * 5.0)) * smoothstep(0.0, 0.55, left) * step(tail * 0.03, age);
       size *= 0.6 + 0.6 * left;`,
      ["float age", "vec3 goal", "float reach"],
    );
    const gold: [Colour, Colour] = [[1, 0.7, 0.3], [1, 0.62, 0.22]];
    material.setVector3("goal", to).setFloat("reach", size);
    const both = kind === "willow" ? gold : colours;
    this.add("burst", { glows: sparks(kind, both), material, life, at: to, colour: both[1] });
    this.sound("burst", to, special === "bang" ? 2.8 : 1);
    if (special) this.special?.(special);
  }

  private add(name: string, parts: Parts) {
    this.shells.push(this.make(name, parts));
  }

  private make(name: string, { glows, material, ...shell }: Parts): Shell {
    const mesh = glowMesh(this.scene, name, glows);
    mesh.material = material;
    material.setFloat("age", 0);
    return { mesh, age: 0, ...shell };
  }

  private drop({ mesh }: Shell) {
    mesh.dispose(false, true);
  }

  private makeNoise(audio: AudioContext) {
    const buffer = audio.createBuffer(1, audio.sampleRate * 2, audio.sampleRate);
    const samples = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    return buffer;
  }

  /** A long, dull reverberation for what is sent through it. */
  private echo() {
    const { audio } = this;
    if (!audio) return;
    const seconds = 5.5;
    const answer = audio.createBuffer(1, audio.sampleRate * seconds, audio.sampleRate);
    const samples = answer.getChannelData(0);
    let dull = 0;
    for (let i = 0; i < samples.length; i++) {
      const t = i / audio.sampleRate;
      dull += (Math.random() * 2 - 1 - dull) * (0.05 + 0.25 * Math.exp(-t * 1.5)); // the later, the duller
      samples[i] = t < 0.07 ? 0 : dull * Math.exp(-t * 0.95) * Math.min(1, (seconds - t) / 0.6);
    }
    const square = audio.createConvolver();
    square.buffer = answer;
    const gain = audio.createGain();
    gain.gain.value = 0.55;
    square.connect(gain).connect(audio.destination);
    return square;
  }

  /** Later and softer the further away, as sound is. late: seconds after it happened; echo: what throws it back. */
  private sound(kind: keyof typeof SOUNDS, at: Vector3, times = 1, late = 0, echo?: AudioNode) {
    const { audio, noise } = this;
    if (!audio || !noise || audio.state !== "running") return;
    const { loud, long, swell, filter: type, from, to } = SOUNDS[kind];
    const metres = Vector3.Distance(at, this.scene.activeCamera!.globalPosition);
    const start = audio.currentTime + metres / 343 + late;
    const strong = (times * loud) / (1 + metres / 70); // filtered noise stays well below its limit, the bang too
    const source = audio.createBufferSource();
    source.buffer = noise;
    source.loop = true;
    const filter = audio.createBiquadFilter();
    filter.type = type;
    filter.frequency.setValueAtTime(from, start);
    filter.frequency.exponentialRampToValueAtTime(to, start + long);
    const gain = audio.createGain();
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(strong, start + swell);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + long);
    source.connect(filter).connect(gain).connect(audio.destination);
    if (echo) gain.connect(echo);
    source.start(start, Math.random() * 0.4);
    source.stop(start + long + 0.05);
  }
}
