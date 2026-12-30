// A rumour goes around: three posters lead from one to the next, and the last one tells how to see the guest (guest.ts).
// Each hangs in one of several places, drawn by lot for every visitor and remembered; the next one is put up when the last is found.
import { Constants } from "@babylonjs/core/Engines/constants";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import { DynamicTexture } from "@babylonjs/core/Materials/Textures/dynamicTexture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { Scene } from "@babylonjs/core/scene";
import { type Both, onLanguage, say } from "./language.ts";
import { glowMaterial, glowMesh } from "./glow.ts";
import { draw, FIRST, POSTERS, spotAt, tell, trails } from "./posters.ts";
import type { Point, Walker } from "./walk.ts";

const READ = 3.4; // metres from which a poster can be read
const LEAVE = 8;
const [WIDE, HIGH] = [1, 1.5];
const PACE = 0.52; // metres between two prints
const PRINT = 0.17; // half the size of one

/** Light on the wall around a poster, and prints of paws on the way to it. The fourth number of a point is how far it is from the poster, in metres. */
const VERTEX = "precision highp float; attribute vec3 position; attribute vec2 uv; attribute vec2 uv2; uniform mat4 viewProjection; varying vec2 vUV; varying float far; void main() { vUV = uv; far = uv2.x; gl_Position = viewProjection * vec4(position, 1.0); gl_Position.z -= 0.0006 * gl_Position.w; }";
const HALO = `precision highp float; varying vec2 vUV; varying float far; uniform vec3 colour; uniform float time; uniform float power; uniform float veil; // how much of the wall it covers: light alone would only turn a sunlit wall white
  void main() { vec2 d = max(abs(vUV) - vec2(${(WIDE / 2).toFixed(2)}, ${(HIGH / 2).toFixed(2)}), 0.0); float r = length(d) / 0.95;
    float light = pow(max(0.0, 1.0 - r), 2.2) * (0.72 + 0.28 * sin(time * 1.9)); gl_FragColor = vec4(colour * light, light * veil) * power; }`;
const PAWS = `precision highp float; varying vec2 vUV; varying float far; uniform vec3 colour; uniform float time; uniform float power;
  float blot(vec2 at, vec2 wide) { return 1.0 - length((vUV - at) / wide); }
  void main() {
    float d = max(blot(vec2(0.0, -0.3), vec2(0.5, 0.42)), max(max(blot(vec2(-0.62, 0.12), vec2(0.2, 0.27)), blot(vec2(0.62, 0.12), vec2(0.2, 0.27))), max(blot(vec2(-0.24, 0.52), vec2(0.21, 0.29)), blot(vec2(0.24, 0.52), vec2(0.21, 0.29)))));
    float ink = smoothstep(0.0, 0.12, d), glow = smoothstep(-0.7, 0.1, d) * 0.4;
    float wave = 0.5 + 0.5 * sin(far * 0.9 + time * 2.6); // runs towards the poster
    float a = max(ink, glow) * (0.5 + 0.5 * wave) * (1.0 - smoothstep(11.0, 16.0, far));
    gl_FragColor = vec4(mix(colour, vec3(1.0), 0.35 * ink * wave) * power, a); }`;

const HEADLINES: { lines: Both[]; small: Both; sky: string; glow: string }[] = [
  { lines: [{ en: "THEY", es: "DICEN" }, { en: "SAY…", es: "QUE…" }], small: { en: "A SHOW ON NO PROGRAMME", es: "FUNCIÓN FUERA DE PROGRAMA" }, sky: "#d6107e", glow: "#19e3ff" },
  { lines: [{ en: "WHO", es: "¿QUIÉN" }, { en: "IS IT?", es: "SERÁ?" }], small: { en: "SMALL · ROUND · WITH CHULLO", es: "CHIQUITO · CON CHULLO" }, sky: "#1f6bff", glow: "#ff3fa4" },
  { lines: [{ en: "THE BIG", es: "¡GRAN" }, { en: "NIGHT!", es: "NOCHE!" }], small: { en: "WATCH FOR THE LIGHTNING", es: "¡ATENTOS AL RAYO!" }, sky: "#0da34e", glow: "#ffe21f" },
];

/** In the manner of the chicha posters that announce concerts all over Peru: glowing inks on black. */
function print(g: CanvasRenderingContext2D, poster: number) {
  const { lines, small, sky, glow } = HEADLINES[poster];
  const [w, h] = [g.canvas.width, g.canvas.height];
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.fillStyle = "#08060c";
  g.fillRect(0, 0, w, h);
  for (let k = 0; k < 24; k += 2) {
    const [a, b] = [k, k + 1].map((i) => (i / 24) * 2 * Math.PI + 0.1);
    g.beginPath();
    g.moveTo(w / 2, h * 0.63);
    g.lineTo(w / 2 + Math.cos(a) * h, h * 0.63 + Math.sin(a) * h);
    g.lineTo(w / 2 + Math.cos(b) * h, h * 0.63 + Math.sin(b) * h);
    const fade = g.createRadialGradient(w / 2, h * 0.63, 40, w / 2, h * 0.63, h * 0.62);
    fade.addColorStop(0, sky);
    fade.addColorStop(1, "#08060c");
    g.fillStyle = fade;
    g.fill();
  }
  // Somebody with round ears and a pointed cap, seen against the light.
  const [x, y] = [w / 2, h * 0.63];
  const blob = (dx: number, dy: number, rx: number, ry: number) => {
    g.moveTo(x + dx + rx, y + dy);
    g.ellipse(x + dx, y + dy, rx, ry, 0, 0, 2 * Math.PI);
  };
  const body = new Path2D();
  for (const [dx, dy, rx, ry] of [[0, 112, 118, 100], [0, 0, 88, 84], [-86, -46, 30, 32], [86, -46, 30, 32]]) {
    body.moveTo(x + dx + rx, y + dy);
    body.ellipse(x + dx, y + dy, rx, ry, 0, 0, 2 * Math.PI);
  }
  const cap = new Path2D(`M${x - 84} ${y - 36} Q${x - 62} ${y - 128} ${x} ${y - 150} Q${x + 52} ${y - 176} ${x + 82} ${y - 120} Q${x + 48} ${y - 140} ${x + 58} ${y - 104} Q${x + 80} ${y - 74} ${x + 84} ${y - 36} Z`);
  g.lineJoin = "round";
  for (const [shape, fill] of [[body, "#08060c"], [cap, "#ff5a1f"]] as const) {
    g.shadowColor = glow;
    g.shadowBlur = 26;
    g.lineWidth = 12;
    g.strokeStyle = glow;
    g.stroke(shape);
    g.shadowBlur = 0;
    g.fillStyle = fill;
    g.fill(shape);
  }
  g.fillStyle = "#ffe21f";
  g.beginPath();
  for (const side of [-1, 1]) blob(side * 36, 0, 10, 13);
  g.fill();

  const ink = g.createLinearGradient(0, -60, 0, 60);
  ink.addColorStop(0, "#ffe21f");
  ink.addColorStop(0.5, "#ff8a12");
  ink.addColorStop(1, "#ff1f7a");
  // One ink after the other over both lines, or the edge of one line hides the accents and tails of the other.
  for (const [wide, colour] of [[44, sky], [30, "#08060c"], [16, "#fff"], [0, ink]] as const)
    lines.forEach((line, i) => {
      const text = say(line);
      g.save();
      g.translate(w / 2, h * (0.155 + 0.178 * i));
      g.transform(1, -0.07, -0.1, 1, 0, 0);
      g.font = "900 136px 'Arial Black', Impact, system-ui, sans-serif";
      g.scale(Math.min(1.25, (w * 0.86) / g.measureText(text).width), 1);
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.lineWidth = wide;
      g.strokeStyle = g.fillStyle = colour;
      wide ? g.strokeText(text, 0, 0) : g.fillText(text, 0, 0);
      g.restore();
    });

  g.fillStyle = glow;
  g.fillRect(0, h - 92, w, 92);
  g.fillStyle = "#08060c";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.font = "900 34px 'Arial Black', Impact, system-ui, sans-serif";
  const line = say(small);
  g.save();
  g.translate(w / 2 - 34, h - 45);
  g.scale(Math.min(1, (w - 110) / g.measureText(line).width), 1);
  g.fillText(line, 0, 0);
  g.restore();
  // The print of a paw.
  g.beginPath();
  g.ellipse(w - 44, h - 34, 17, 14, 0, 0, 2 * Math.PI);
  for (const [dx, dy] of [[-21, -17], [-8, -27], [8, -27], [21, -17]]) {
    g.moveTo(w - 44 + dx + 7, h - 34 + dy);
    g.ellipse(w - 44 + dx, h - 34 + dy, 7, 9, 0, 0, 2 * Math.PI);
  }
  g.fill();
  g.strokeStyle = glow;
  g.lineWidth = 10;
  g.strokeRect(5, 5, w - 10, h - 10);
}

type State = { spots: number[]; found: number };
const STORE = "posters";

function recall(): State {
  try {
    const { spots, found } = JSON.parse(localStorage.getItem(STORE) ?? "");
    const whole = Array.isArray(spots) && spots.every((n) => spotAt(n)) && FIRST.includes(spotAt(spots[0])) && found >= 0 && found <= POSTERS && spots.length === Math.min(POSTERS, found + 1);
    if (whole) return { spots, found };
  } catch {} // nothing there yet, or a private window
  return { spots: [draw([])], found: 0 };
}

export class Hunt {
  private readonly scene: Scene;
  private readonly state = recall();
  private readonly sheets: { mesh: Mesh; picture: DynamicTexture }[] = [];
  private readonly card = document.querySelector<HTMLElement>("#clue")!;
  private shown = -1;
  private closed = -1; // this one was read and put away
  private later = 0;
  private lure?: { mesh: Mesh; material: ShaderMaterial; day: number; night: number }[]; // what draws people to the poster not yet found
  private star?: { mesh: Mesh; material: ShaderMaterial };
  private readonly walker: Walker;
  private readonly dark: () => boolean;
  private readonly touch: () => boolean;

  constructor(scene: Scene, walker: Walker, dark: () => boolean, touch: () => boolean) {
    this.scene = scene;
    this.walker = walker;
    this.dark = dark;
    this.touch = touch;
    this.keep();
    this.state.spots.forEach((_, poster) => this.hang(poster));
    this.call();
    this.card.querySelector("button")!.addEventListener("click", () => this.close());
    onLanguage(() => {
      this.sheets.forEach(({ picture }, poster) => this.ink(picture, poster));
      this.write();
    });
  }

  get open() {
    return this.shown >= 0;
  }

  close() {
    this.closed = this.shown;
    this.shown = -1;
    this.write();
  }

  private keep() {
    try {
      localStorage.setItem(STORE, JSON.stringify(this.state));
    } catch {}
  }

  private ink(picture: DynamicTexture, poster: number) {
    print(picture.getContext() as CanvasRenderingContext2D, poster);
    picture.update(true);
  }

  private hang(poster: number) {
    const { at: [x, y, n], out: [ox, on] } = spotAt(this.state.spots[poster]);
    const tilt = [0.02, -0.03, 0.015][poster]; // put up in a hurry
    const data = new VertexData();
    data.positions = [[-1, -1], [1, -1], [1, 1], [-1, 1]].flatMap(([a, b]) => {
      const [u, v] = [(a * WIDE) / 2 + (b * HIGH * tilt) / 2, (b * HIGH) / 2 - (a * WIDE * tilt) / 2];
      return [x + ox * 0.045 - on * u, y + v, n + on * 0.045 + ox * u];
    });
    data.indices = [0, 1, 2, 0, 2, 3];
    data.uvs = [0, 0, 1, 0, 1, 1, 0, 1];
    const mesh = new Mesh(`poster_${poster}`, this.scene);
    data.applyToMesh(mesh);
    const picture = new DynamicTexture(mesh.name, { width: 512, height: 768 }, this.scene, true);
    picture.anisotropicFilteringLevel = 8;
    this.ink(picture, poster);
    const material = new StandardMaterial(mesh.name, this.scene);
    material.disableLighting = true; // such inks shine by themselves
    material.emissiveColor = Color3.Black();
    material.emissiveTexture = picture;
    material.backFaceCulling = false;
    mesh.material = material;
    mesh.isPickable = false;
    this.sheets.push({ mesh, picture });
  }

  /** Halo and prints for the poster that is still to be found, in its colour. */
  private call() {
    for (const { mesh } of [...(this.lure ?? []), ...(this.star ? [this.star] : [])]) mesh.dispose(false, true);
    this.lure = this.star = undefined;
    const { spots, found } = this.state;
    if (found >= POSTERS) return;
    const spot = spotAt(spots[found]);
    const { at: [x, y, n], out: [ox, on] } = spot;
    const colour = Color3.FromHexString(HEADLINES[found].glow);
    const piece = (name: string, fragmentSource: string, mode: number, day: number, night: number, positions: number[], uvs: number[], far: number[]) => {
      const data = new VertexData();
      Object.assign(data, { positions, uvs, uvs2: far.flatMap((f) => [f, 0]), indices: Array.from({ length: positions.length / 12 }, (_, q) => [0, 1, 2, 0, 2, 3].map((i) => q * 4 + i)).flat() });
      const mesh = new Mesh(name, this.scene);
      data.applyToMesh(mesh);
      mesh.isPickable = false;
      const material = new ShaderMaterial(name, this.scene, { vertexSource: VERTEX, fragmentSource }, { attributes: ["position", "uv", "uv2"], uniforms: ["viewProjection", "colour", "time", "power", "veil"], needAlphaBlending: true });
      material.setColor3("colour", colour).setFloat("time", 0).setFloat("power", 1);
      material.alphaMode = mode;
      material.backFaceCulling = false;
      material.disableDepthWrite = true;
      mesh.material = material;
      return { mesh, material, day, night };
    };
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    const [w, h] = [WIDE / 2 + 0.95, HIGH / 2 + 0.95];
    const halo = piece("poster_halo", HALO, Constants.ALPHA_PREMULTIPLIED, 0.95, 0.95, corners.flatMap(([a, b]) => [x + ox * 0.03 - on * a * w, y + b * h, n + on * 0.03 + ox * a * w]), corners.flatMap(([a, b]) => [a * w, b * h]), [0, 0, 0, 0]);

    const [positions, uvs, far] = [[] as number[], [] as number[], [] as number[]];
    for (const way of trails(spot, this.walker)) {
      let [gone, next, left] = [0, 0.3, 1];
      for (let i = 1; i < way.length; i++) {
        const [a, b] = [way[i - 1], way[i]];
        const long = Math.hypot(b[0] - a[0], b[1] - a[1]);
        if (!long) continue;
        const [dx, dn] = [(a[0] - b[0]) / long, (a[1] - b[1]) / long]; // towards the poster
        for (; next < gone + long; next += PACE, left = -left) {
          const t = (next - gone) / long;
          const [px, pn] = [a[0] + (b[0] - a[0]) * t + dn * left * 0.13, a[1] + (b[1] - a[1]) * t - dx * left * 0.13];
          for (const [u, v] of corners) {
            const [cx, cn] = [px + (dn * u + dx * v) * PRINT * 1.25, pn + (-dx * u + dn * v) * PRINT * 1.25];
            positions.push(cx, this.walker.heightAt(cx, cn) + 0.025, cn);
            uvs.push(u * 1.25, v * 1.25);
            far.push(next);
          }
        }
        gone += long;
      }
    }
    this.lure = [halo, piece("poster_paws", PAWS, Constants.ALPHA_COMBINE, 1, 0.8, positions, uvs, far)];
    // From far away a soft light that never gets too small to be seen.
    const material = glowMaterial(this.scene, "poster_star");
    this.star = { mesh: glowMesh(this.scene, "poster_star", [{ at: [x + ox * 0.1, y, n + on * 0.1], colour: [colour.r, colour.g, colour.b], size: 3.6, pixels: 30 }]), material };
  }

  private write() {
    this.card.hidden = !this.open;
    if (!this.open) return;
    const next = this.state.spots[this.shown + 1];
    const { title, text } = tell(this.shown, next === undefined ? undefined : spotAt(next), this.touch());
    this.card.querySelector("h2")!.textContent = say(title);
    this.card.querySelector("small")!.textContent = `${this.shown + 1} / ${POSTERS}`;
    this.card.querySelector("p")!.textContent = say(text);
  }

  /** Called for every picture: where the visitor stands and looks. */
  update([x, n]: Point, yaw: number) {
    const now = performance.now();
    const night = this.dark();
    for (const { material, day, night: late } of this.lure ?? []) material.setFloat("time", (now / 1000) % 6000).setFloat("power", night ? late : day).setFloat("veil", night ? 0.2 : 0.95);
    if (this.star) {
      // Nearer by the poster itself is to be seen, not a light before it.
      const { at } = spotAt(this.state.spots[this.state.found]);
      const away = Math.min(1, Math.max(0, (Math.hypot(at[0] - x, at[2] - n) - 9) / 20));
      this.star.material.setFloat("power", away * (night ? 0.3 : 0.22) * (0.75 + 0.25 * Math.sin((now / 1000) * 1.9)));
    }
    if (now < this.later) return;
    this.later = now + 120;
    const { state } = this;
    for (const { picture } of this.sheets) picture.level = this.dark() ? 0.62 : 0.85;

    const away = (poster: number) => {
      const { at } = spotAt(state.spots[poster]);
      return Math.hypot(at[0] - x, at[2] - n);
    };
    if (this.closed >= 0 && away(this.closed) > LEAVE) this.closed = -1;
    if (this.open) {
      if (away(this.shown) <= LEAVE) return;
      this.shown = -1;
      return this.write();
    }
    const here = state.spots.findIndex((spot, poster) => {
      const { at, out } = spotAt(spot);
      const [dx, dn] = [at[0] - x, at[2] - n];
      const before = -(dx * out[0] + dn * out[1]) > 0.2; // on the right side of the wall
      return poster !== this.closed && before && away(poster) < READ && (dx * Math.sin(yaw) + dn * Math.cos(yaw)) / away(poster) > 0.75;
    });
    if (here < 0) return;
    if (here === state.found) {
      state.found++;
      if (state.spots.length < POSTERS) {
        state.spots.push(draw(state.spots));
        this.hang(state.spots.length - 1);
      }
      this.call();
      this.keep();
    }
    this.shown = here;
    this.write();
  }
}
