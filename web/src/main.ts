import "@babylonjs/loaders/glTF/2.0";
import { UniversalCamera } from "@babylonjs/core/Cameras/universalCamera";
import { Engine } from "@babylonjs/core/Engines/engine";
import { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import { HemisphericLight } from "@babylonjs/core/Lights/hemisphericLight";
import { ShadowGenerator } from "@babylonjs/core/Lights/Shadows/shadowGenerator";
import "@babylonjs/core/Lights/Shadows/shadowGeneratorSceneComponent";
import { ImportMeshAsync, LoadAssetContainerAsync } from "@babylonjs/core/Loading/sceneLoader";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { Material } from "@babylonjs/core/Materials/material";
import { MeshoptCompression } from "@babylonjs/core/Meshes/Compression/meshoptCompression";
import { ShaderStore } from "@babylonjs/core/Engines/shaderStore";
import { shadowsFragmentFunctions } from "@babylonjs/core/Shaders/ShadersInclude/shadowsFragmentFunctions";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { HDRCubeTexture } from "@babylonjs/core/Materials/Textures/hdrCubeTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Color3, Color4 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { CreateSphere } from "@babylonjs/core/Meshes/Builders/sphereBuilder";
import { Scene } from "@babylonjs/core/scene";
import { pointOf, viewOf } from "./cells.ts";
import { onLanguage, say, switchLanguage, type Both } from "./language.ts";
import { forget, thin, thinning } from "./distance.ts";
import { isNewYearsNight } from "./clock.ts";
import type { Fireworks } from "./fireworks.ts";
import type { Grid } from "./grid.ts";
import type { Guest } from "./guest.ts";
import type { Hunt } from "./hunt.ts";
import type { Night } from "./night.ts";
import { allPlaces, matches, namesOf, type Place } from "./places.ts";
import { Tour } from "./tour.ts";
import { Thumbs } from "./touch.ts";
import { Walker, type Point, type World } from "./walk.ts";

const EYE = 1.65;
const WALK = 1.8; // brisk walk, m/s
const RUN = 6;
const GRAIN = 110; // copies of the stone grain across one picture of the scan, about one per metre

// Safari 27 takes the table of points in Babylon's softest shadows (not used here) for 64 pictures, more than it
// allows, and then draws nothing at all. So everything from that table to the closing lines is left out.
const { name: shadowCode, shader } = shadowsFragmentFunctions;
const table = shader.indexOf("const vec3 PoissonSamplers32");
if (table > 0) ShaderStore.IncludesShadersStore[shadowCode] = `${shader.slice(0, table)}#endif\n#endif\n`;

const canvas = document.querySelector<HTMLCanvasElement>("#view")!;
const place = document.querySelector<HTMLElement>("#place")!;
const cover = document.querySelector<HTMLElement>("#cover")!;
const bar = document.querySelector<HTMLProgressElement>("#bar")!;
const start = document.querySelector<HTMLButtonElement>("#start")!;
const PHONE = matchMedia("(pointer: coarse)").matches; // or a tablet: less memory and a slower graphics chip

let shownLabel: Both = { en: "Loading…", es: "Cargando…" };
function label(text = shownLabel) {
  shownLabel = text;
  start.textContent = say(text);
}

type Progress = { size: number; got: number };

async function fetchOnce(name: string, progress?: Progress) {
  const response = await fetch(`world/${name}${import.meta.env.PROD ? ".gz" : ""}`);
  if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
  let body = response.body!;
  if (progress) {
    progress.size = Number(response.headers.get("content-length")) || 1e6;
    progress.got = 0;
    const count = (chunk: Uint8Array) => {
      progress.got = Math.min(progress.size, progress.got + chunk.length);
      showProgress();
    };
    body = body.pipeThrough(new TransformStream({ transform: (chunk, out) => (count(chunk), out.enqueue(chunk)) }));
  }
  const data = new Uint8Array(await new Response(body).arrayBuffer());
  if (data[0] !== 0x1f || data[1] !== 0x8b) return data;
  return new Uint8Array(await new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
}

/** A file of the world. The published ones are zipped (vite.config.ts); some servers unzip them on the way. */
async function get(name: string, progress?: Progress) {
  for (let wait = 1000; ; wait *= 2) {
    try {
      return await fetchOnce(name, progress);
    } catch (error) {
      if (wait > 4000) throw error; // mobile connections drop now and then: four tries
      await new Promise((done) => setTimeout(done, wait));
    }
  }
}

// What the first picture needs is fetched side by side, and the bar counts its bytes.
const progress: Progress[] = [];
const first = Object.fromEntries(
  ["sky.hdr", "world.json", "world.glb", "portals.glb", "plaza.glb", "compania.glb", "front.glb", "hills.glb", "cathedral.glb"].map((name) => {
    const one = { size: 0, got: 0 };
    progress.push(one);
    return [name, get(name, one)];
  }),
);
function showProgress() {
  if (progress.some((p) => !p.size)) return; // the total is not known yet
  const share = progress.reduce((sum, p) => sum + p.got, 0) / progress.reduce((sum, p) => sum + p.size, 0);
  bar.value = Math.max(bar.value, share);
  const percent = Math.floor(bar.value * 100);
  label(bar.value < 1 ? { en: `Loading ${percent} %`, es: `Cargando ${percent} %` } : { en: "Building the city…", es: "Construyendo la ciudad…" });
}

const engine = new Engine(canvas, true);
if (PHONE) {
  engine.getCaps().maxTextureSize = Math.min(2048, engine.getCaps().maxTextureSize); // the scan's pictures take a quarter of the memory
  engine.setHardwareScalingLevel(1 / Math.min(2, devicePixelRatio));
}
const scene = new Scene(engine);
const haze = new Color3(0.7, 0.79, 0.9);
scene.clearColor = Color4.FromColor3(haze);
// Thin mountain air: the hills 3 km away stay clear, the ridges at 10 km turn blue.
scene.fogMode = Scene.FOGMODE_EXP;
scene.fogColor = haze;
scene.fogDensity = 0.00006;

// The scan was flown with the sun behind the Cathedral, 65 degrees up; its shadows are in its photos.
const sun = new DirectionalLight("sun", new Vector3(-0.768 * 0.46, -1, -0.64 * 0.46).normalize(), scene);
sun.intensity = 5;
sun.diffuse = new Color3(1, 0.96, 0.9);
const SKY_TURN = 1.84; // brings the sun in the sky picture to the same compass direction
const light = new HDRCubeTexture(URL.createObjectURL(new Blob([await first["sky.hdr"]])), scene, 256, false, true, false, true);
light.rotationY = SKY_TURN;
scene.environmentTexture = light;
scene.environmentIntensity = 0.12; // the sky picture contains the sun, so more would wash out the shadows
// Sunlit paving and walls throw warm light back into the shade.
const bounce = new HemisphericLight("bounce", new Vector3(-0.35, -0.8, -0.35), scene);
bounce.intensity = 1;
bounce.diffuse = new Color3(1, 0.93, 0.82);
bounce.groundColor = new Color3(0.22, 0.26, 0.32);
bounce.specular = Color3.Black();
// A weak light from the open western sky keeps the relief of carved fronts that stand in shade.
const fill = new DirectionalLight("fill", new Vector3(0.95, -0.3, 0.1).normalize(), scene);
fill.intensity = 0.6;
fill.diffuse = new Color3(0.92, 0.95, 1);
fill.specular = Color3.Black();
const dome = CreateSphere("sky", { diameter: 30000, segments: 24, sideOrientation: 1 }, scene);
const domeMaterial = new StandardMaterial("sky", scene);
domeMaterial.emissiveTexture = new Texture("world/sky.webp", scene, false, false);
domeMaterial.emissiveTexture.level = 1.25; // photographs of the plaza show a lighter blue
domeMaterial.disableLighting = true;
domeMaterial.fogEnabled = false;
dome.material = domeMaterial;
dome.infiniteDistance = true;
dome.rotation.y = SKY_TURN;

const camera = new UniversalCamera("player", Vector3.Zero(), scene);
camera.fov = 1.1;
camera.minZ = 0.2;
camera.maxZ = 20000;
camera.inputs.clear(); // looking and walking are handled below

// Babylon would fetch the mesh decoder from its CDN; ours is bundled, so the script it asks for is empty.
Object.assign(globalThis, { MeshoptDecoder });
MeshoptCompression.Configuration.decoder.url = "data:text/javascript,";

/** glTF is right-handed with z = south. Undo the loader's half-turn so x = east, z = north. */
async function load(name: string) {
  const { meshes } = await ImportMeshAsync(await first[`${name}.glb`], scene, { pluginExtension: ".glb" });
  meshes[0].rotationQuaternion = null;
  meshes[0].rotation.setAll(0);
  meshes[0].scaling.set(1, 1, -1);
  for (const mesh of meshes) {
    mesh.freezeWorldMatrix();
    if (mesh.name.startsWith("sample")) mesh.setEnabled(false); // brings its material only
    if (mesh.material instanceof PBRMaterial) {
      for (const texture of mesh.material.getActiveTextures()) texture.anisotropicFilteringLevel = 8;
    }
  }
  return meshes;
}

const [world] = await Promise.all([
  first["world.json"].then((data) => JSON.parse(new TextDecoder().decode(data)) as World),
  load("world"),
  load("portals"),
  load("plaza"),
  load("compania"),
  load("front"),
  load("hills"),
  load("cathedral").then((meshes) => {
    // Its photos already contain light and shadow, so it is shown as photographed.
    for (const mesh of meshes) {
      if (!(mesh.material instanceof PBRMaterial)) continue;
      mesh.material.unlit = true;
      // Seen from the street the photos are soft, so a fine stone grain is laid over them.
      const grain = new Texture("world/grain.webp", scene);
      const photo = mesh.material.albedoTexture as Texture;
      grain.uScale = photo.uScale * GRAIN;
      grain.vScale = photo.vScale * GRAIN;
      grain.anisotropicFilteringLevel = 8;
      mesh.material.detailMap.texture = grain;
      mesh.material.detailMap.diffuseBlendLevel = 0.35;
      mesh.material.detailMap.bumpLevel = 0;
      mesh.material.detailMap.isEnabled = true;
    }
  }),
]);
const walker = new Walker(world);

// Each picture is stored in one file only; elsewhere its material is just a name.
const surfaces = new Map<string, Material>();
for (const m of scene.materials) {
  if (/^material\d*$/.test(m.name)) continue; // the loader's own name for a nameless one
  const { albedoTexture, albedoColor } = m as PBRMaterial;
  if (!surfaces.has(m.name) || albedoTexture || (albedoColor && !albedoColor.equals(Color3.White()))) surfaces.set(m.name, m);
}
for (const mesh of scene.meshes) {
  const shared = mesh.material && surfaces.get(mesh.material.name);
  if (shared && !mesh.isAnInstance) mesh.material = shared;
}

// Nothing moves, so the shadow map (8 cm per pixel, 16 on phones, 330 m across) is drawn only when the player has gone some way.
sun.autoUpdateExtends = false;
sun.shadowMinZ = 100; // otherwise the depth range follows the far-away hills
sun.shadowMaxZ = 500;
sun.orthoLeft = sun.orthoBottom = -165;
sun.orthoRight = sun.orthoTop = 165;
const SHADOW_PIXELS = PHONE ? 2048 : 4096;
const shadows = new ShadowGenerator(SHADOW_PIXELS, sun);
shadows.bias = 0.0005;
shadows.normalBias = 0.2;
shadows.usePercentageCloserFiltering = true;
for (const mesh of scene.meshes) {
  if (mesh === dome || !mesh.getTotalVertices()) continue;
  mesh.receiveShadows = true;
  if (!/^(terrain|hills|town|woods|ground|sample|far_outer)/.test(mesh.name)) shadows.addShadowCaster(mesh, false);
}
thin(scene.meshes);
const shadowMap = shadows.getShadowMap()!;
shadowMap.refreshRate = 0;
let shadowCentre: Point = [Infinity, Infinity];

let position: Point = [-24, -24];

function moveShadows(x: number, n: number) {
  const pixel = 330 / SHADOW_PIXELS;
  shadowCentre = [Math.round(x / pixel) * pixel, Math.round(n / pixel) * pixel]; // whole pixels, so edges do not shimmer
  sun.position = new Vector3(shadowCentre[0], walker.heightAt(...position), shadowCentre[1]).addInPlace(sun.direction.scale(-300));
  shadowMap.resetRefreshCounter();
}

// Streets away from the plaza have two versions. The plain one is always there; the detailed one is fetched
// well before the player gets close, and takes its place without a pause.
const NEAR = 125; // metres from the player to the edge of a tile
const FAR = 185;
type Tile = World["tiles"][number] & { plain: AbstractMesh; meshes?: AbstractMesh[]; state: "plain" | "loading" | "detailed" };
const tiles: Tile[] = world.tiles.map((t) => ({ ...t, plain: scene.getMeshByName(`far_${t.name}`)!, state: "plain" }));
const away = (t: Tile, [x, n]: Point) => Math.hypot(Math.max(t.box[0] - x, 0, x - t.box[2]), Math.max(t.box[1] - n, 0, n - t.box[3]));
let shadowsStale = false;

/** A model whose materials are only names. */
async function loadLater(name: string) {
  const container = await LoadAssetContainerAsync(await get(`${name}.glb`), scene, { pluginExtension: ".glb" });
  const root = container.meshes[0];
  root.rotationQuaternion = null;
  root.rotation.setAll(0);
  root.scaling.set(1, 1, -1);
  const own = new Set<Material>();
  for (const mesh of container.meshes) {
    if (!mesh.material) continue;
    own.add(mesh.material);
    const shared = surfaces.get(mesh.material.name);
    if (!shared) throw new Error(`no material ${mesh.material.name}`);
    mesh.material = shared;
    mesh.receiveShadows = true;
    mesh.isPickable = false;
  }
  for (const material of own) material.dispose();
  container.materials.length = 0;
  container.addAllToScene();
  for (const mesh of container.meshes) {
    mesh.freezeWorldMatrix();
    if (mesh.getTotalVertices()) shadows.addShadowCaster(mesh, false);
  }
  thin(container.meshes);
  shadowsStale = true;
  return container.meshes;
}

async function detail(tile: Tile) {
  tile.state = "loading";
  tile.meshes = await loadLater(`near/${tile.name}`);
  tile.plain.setEnabled(false);
  tile.state = "detailed";
}

function simplify(tile: Tile) {
  tile.plain.setEnabled(true);
  for (const mesh of tile.meshes!) shadows.removeShadowCaster(mesh, false);
  forget(tile.meshes!);
  tile.meshes![0].dispose(false, false);
  tile.meshes = undefined;
  tile.state = "plain";
  shadowsStale = true;
}

let lastShadows = 0;
function stream() {
  const loading = tiles.filter((t) => t.state === "loading").length;
  const next = tiles.filter((t) => t.state === "plain" && away(t, position) < NEAR).sort((a, b) => away(a, position) - away(b, position))[0];
  if (next && loading < 3) {
    detail(next).catch((error) => {
      console.error(`tile ${next.name}: ${error}`);
      setTimeout(() => (next.state = "plain"), 5000); // try again later
    });
  }
  const gone = tiles.find((t) => t.state === "detailed" && away(t, position) > FAR);
  if (gone) simplify(gone);
  // Redrawing shadows costs a frame, so it waits until the current tiles are in.
  const moved = Math.hypot(position[0] - shadowCentre[0], position[1] - shadowCentre[1]) > 45;
  if (moved || (shadowsStale && !next && !loading && performance.now() - lastShadows > 1500)) {
    moveShadows(...position);
    shadowsStale = false;
    lastShadows = performance.now();
  }
}
camera.rotation.y = 2.9;
const keys = new Set<string>();
const menu = document.querySelector<HTMLDialogElement>("#places")!;
addEventListener("keydown", (e) => {
  if (menu.open) return; // typing a name must not walk
  keys.add(e.code);
  if (e.code.startsWith("Arrow") || e.code === "Space") e.preventDefault();
});
addEventListener("keyup", (e) => keys.delete(e.code));
addEventListener("blur", () => keys.clear());

const look = (yaw: number, pitch: number) => {
  camera.rotation.y += yaw;
  camera.rotation.x = Math.min(1.5, Math.max(-1.5, camera.rotation.x + pitch));
};
const thumbs = new Thumbs(canvas, document.querySelector<HTMLElement>("#stick")!, look);

let ready = false;
let mouse = !PHONE; // what the player used last: a mouse is captured, fingers are not
addEventListener("pointerdown", (e) => {
  mouse = e.pointerType === "mouse";
  if (!mouse) document.documentElement.classList.add("touch");
}, true);
let greeted = false;
async function walk() {
  if (!ready) return;
  if (!greeted && !show?.on && isNewYearsNight(new Date())) fireworks(); // only now, because browsers allow no sound before the first click
  greeted = true;
  if (!mouse || !canvas.requestPointerLock) cover.hidden = true;
  else await Promise.resolve(canvas.requestPointerLock()).catch(() => (cover.hidden = false)); // refused for a second after Esc
}
start.addEventListener("click", walk);
canvas.addEventListener("click", () => {
  if (document.pointerLockElement !== canvas) walk();
  else if (grid?.on) grid.mark();
});

// The layer for reporting flaws, fetched when first asked for.
let grid: Grid | undefined;
const readout = document.querySelector<HTMLElement>("#readout")!;
async function toggleGrid() {
  if (!ready) return;
  grid ??= new (await import("./grid.ts")).Grid(scene, camera, walker, readout);
  grid.toggle();
}
readout.addEventListener("click", () => grid?.mark());
document.querySelector("#layer")!.addEventListener("click", () => {
  menu.close();
  toggleGrid();
});

// Night, and a show that is not mentioned anywhere on the page. Both are fetched when first needed.
let night: Night | undefined;
let hunt: Hunt | undefined; // posters that tell of it
let show: Fireworks | undefined;
let guest: Promise<Guest> | undefined;
let switching = false;
const GUEST: Point[] = [[20, -32], [24, -37]]; // on the paving in front of the Cathedral; the second if somebody stands there
const HIDES: Point[] = [[16, -31.6], [19.6, -36.7]]; // a lamp and a bench to hide behind
const ORIGINS: Point[] = [[27.5, -26.5], [12.5, -26.5]]; // where it comes running from
const freeForGuest = (x: number, n: number) => !walker.insideBuilding(x, n) && walker.clearance(x, n) > 0.15 && Math.hypot(x - position[0], n - position[1]) > 0.8;
const standing = ([x, n]: Point) => new Vector3(x, walker.heightAt(x, n), n);
async function turn(on: boolean) {
  const { Night } = await import("./night.ts");
  night ??= new Night({ scene, walker, sun, bounce, fill, dome, surfaces: surfaces.values(), phone: PHONE });
  if (!on) {
    show?.end();
    guest?.then((g) => g.leave()).catch(() => {});
  }
  night.set(on);
  document.documentElement.classList.toggle("night", on);
  await Promise.race([scene.whenReadyAsync(), pause(6000)]); // the surfaces are prepared anew
}
async function setNight(on: boolean) {
  if (!ready || switching || on === Boolean(night?.on)) return;
  switching = true;
  veil.classList.add("closed");
  try {
    await pause(260);
    await turn(on);
    await pause(100);
  } finally {
    veil.classList.remove("closed");
    switching = false;
  }
}
async function fireworks() {
  if (!ready || switching) return;
  if (show?.on) return show.end();
  const byDay = !night?.on;
  await setNight(true);
  const { Fireworks } = await import("./fireworks.ts");
  guest ??= Promise.all([import("./guest.ts"), get("cuy.glb")]).then(([{ Guest }, file]) => Guest.fetch(scene, file, { at: night!.sky.flash, colour: night!.sky.flashColour }, { heightAt: (x, n) => walker.heightAt(x, n), free: freeForGuest }, PHONE, (m) => night!.welcome(m)));
  guest.catch((error) => {
    console.error(`guest: ${error}`);
    guest = undefined; // next time, perhaps
  });
  const [x, , n] = scene.getMeshByName("fountain_metal")!.getBoundingInfo().boundingBox.centerWorld.asArray();
  const now: Fireworks = new Fireworks(scene, { at: night!.sky.flash, colour: night!.sky.flashColour }, new Vector3(x, walker.heightAt(x, n) + 5, n), async (whole) => {
    const last = await guest?.catch(() => undefined);
    // The guest dances and waves goodbye before it is day again.
    if (last?.here) await new Promise<void>((gone) => (whole ? last.finish(now.audio, gone) : last.leave(gone)));
    now.quiet();
    if (byDay && night!.on && !show?.on) setNight(false);
  });
  show = now;
  show.special = (what) => guest?.then((g) => (what === "bang" ? g.startle(HIDES.map(standing)) : g.cheer()));
  show.begin();
  const g = await guest.catch(() => undefined);
  if (!g || !now.on) return;
  const spot = standing(GUEST.find((p) => Math.hypot(p[0] - position[0], p[1] - position[1]) > 3)!);
  const come = () => g.arrive(spot, new Vector3(x, 0, n), ORIGINS.map(standing).find((from) => g.body.open(from, spot)), true);
  g.body.size ? come() : now.strike(spot, come);
}
document.querySelector("#dusk")!.addEventListener("click", () => {
  menu.close();
  setNight(!night?.on);
});
// On a phone: five quick taps in the corner where the names of streets appear.
let taps: number[] = [];
addEventListener("pointerdown", (e) => {
  if (e.pointerType === "mouse" || menu.open || e.clientY > 64 || e.clientX > innerWidth * 0.5) return;
  taps = [...taps.slice(-4), performance.now()];
  if (taps.length < 5 || taps[4] - taps[0] > 2000) return;
  taps = [];
  fireworks();
});
document.addEventListener("pointerlockchange", () => {
  cover.hidden = document.pointerLockElement === canvas || menu.open;
});
document.addEventListener("mousemove", (e) => {
  if (document.pointerLockElement === canvas) look(e.movementX * 0.0022, e.movementY * 0.0022);
});

// The menu of places.
const search = document.querySelector<HTMLInputElement>("#search")!;
const list = document.querySelector<HTMLElement>("#list")!;
const veil = document.querySelector<HTMLElement>("#veil")!;
const entries: { place: Place; button: HTMLButtonElement }[] = [];
let goal: Place | null = null;
const groups = allPlaces(walker);

function fillMenu() {
  list.replaceChildren();
  entries.length = 0;
  for (const { title, places } of groups) {
    const section = document.createElement("section");
    const heading = document.createElement("h2");
    heading.textContent = say(title);
    section.append(heading);
    for (const place of places) {
      const button = document.createElement("button");
      const [name, others] = namesOf(place);
      button.textContent = name;
      if (others) button.append(Object.assign(document.createElement("small"), { textContent: others }));
      button.addEventListener("click", () => choose(place));
      section.append(button);
      entries.push({ place, button });
    }
    list.append(section);
  }
  list.append(document.createElement("p"));
  filter();
}

function filter() {
  let first: HTMLButtonElement | undefined;
  for (const { place, button } of entries) {
    button.hidden = !matches(place, search.value);
    button.classList.toggle("first", !button.hidden && !first);
    if (!button.hidden) first ??= button;
  }
  for (const section of list.querySelectorAll("section")) section.hidden = !section.querySelector("button:not([hidden])");
  const none = list.querySelector("p")!;
  none.hidden = Boolean(first);
  none.textContent = say(pointOf(search.value) ? { en: "Enter goes to this square of the grid", es: "Intro lleva a este cuadro de la cuadrícula" } : { en: "Nothing found", es: "Sin resultados" });
  list.classList.toggle("searching", search.value.trim() !== "");
  list.scrollTop = 0;
}

function openMenu() {
  if (!ready || menu.open) return;
  keys.clear();
  goal = null;
  search.value = "";
  filter();
  menu.showModal();
  if (!mouse) search.blur(); // otherwise the keyboard of the phone covers the list
  document.exitPointerLock?.();
  cover.hidden = true;
}

function choose(place: Place) {
  goal = place;
  menu.close();
}

menu.addEventListener("close", () => {
  // Fingers go on walking. A mouse is captured again, unless nothing was chosen: then the cover offers it.
  if (goal) {
    if (mouse) walk();
    else cover.hidden = true;
    travel(goal);
    if (goal === tour.first && tourWanted) tour.begin();
    tourWanted = false;
  } else cover.hidden = !mouse;
});
menu.addEventListener("click", (e) => e.target === menu && menu.close()); // beside the menu
menu.querySelector("form button")!.addEventListener("click", () => menu.close());
menu.querySelector("form")!.addEventListener("submit", (e) => {
  e.preventDefault();
  const first = entries.find(({ button }) => !button.hidden);
  if (first) return choose(first.place);
  const point = pointOf(search.value);
  const view = point && viewOf(walker, point);
  if (view) choose({ name: search.value, pitch: 0, ...view });
});
search.addEventListener("input", filter);
for (const button of document.querySelectorAll(".choose")) button.addEventListener("click", openMenu);

const tour = new Tour(scene, walker, groups.flatMap((g) => g.places), travel);
let tourWanted = false;
/** The way in is the same as for any place of the menu. */
function guide() {
  if (!ready) return;
  if (menu.open) {
    tourWanted = true;
    return choose(tour.first);
  }
  if (cover.hidden === false) walk();
  travel(tour.first);
  tour.begin();
}
for (const button of document.querySelectorAll(".guide")) button.addEventListener("click", guide);

for (const button of document.querySelectorAll(".language")) button.addEventListener("click", switchLanguage);
onLanguage(() => {
  label();
  fillMenu();
  search.placeholder = say({ en: "Street or building", es: "Calle o edificio" });
  search.setAttribute("aria-label", search.placeholder);
  menu.setAttribute("aria-label", say({ en: "Go to a place", es: "Ir a un lugar" }));
  for (const button of document.querySelectorAll(".close")) button.setAttribute("aria-label", say({ en: "Close", es: "Cerrar" }));
});
addEventListener("keydown", (e) => {
  if (menu.open || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.code === "KeyC") toggleGrid();
  if (e.code === "KeyT") tour.on ? tour.end() : guide();
  if (e.code === "KeyN") tour.jump();
  if (e.code === "KeyE") hunt?.open ? hunt.close() : tour.fold();
  if (e.code === "KeyL") setNight(!night?.on);
  if (e.code === "KeyF") fireworks();
  if (e.code !== "KeyG") return;
  e.preventDefault(); // or the letter lands in the search field
  mouse = true;
  openMenu();
});

const pause = (ms: number) => new Promise((done) => setTimeout(done, ms));
/** Behind a short veil, which lifts when the houses around the new place are there, or after three seconds. */
async function travel({ at, yaw, pitch }: Place) {
  veil.classList.add("closed");
  await pause(260);
  position = [...at];
  camera.rotation.set(pitch, yaw, 0);
  const from = performance.now();
  do await pause(150);
  while (performance.now() - from < 3000 && waiting(60));
  veil.classList.remove("closed");
}

const pressed = (...codes: string[]) => (codes.some((c) => keys.has(c)) ? 1 : 0);

function placeCamera() {
  camera.position.set(position[0], walker.heightAt(...position) + EYE, position[1]);
}

// Ripples on the basin and falling water: only the textures move.
const material = (name: string) => scene.getMaterialByName(name) as PBRMaterial;
const ripples = ["water", "shallow"].flatMap((name) => [material(name).bumpTexture as Texture, material(name).albedoTexture as Texture]);
const drops = material("jet").albedoTexture as Texture;
scene.onBeforeRenderObservable.add(() => {
  const t = performance.now() / 1000;
  for (const ripple of ripples) {
    ripple.uOffset = (t * 0.05) % 1;
    ripple.vOffset = Math.sin(t * 0.7) * 0.04;
  }
  drops.vOffset = 1 - ((t * 1.6) % 1);
});

let free = false; // screenshots may put the camera anywhere
scene.onBeforeRenderObservable.add(() => {
  if (free) return;
  const seconds = Math.min(0.1, engine.getDeltaTime() / 1000);
  let forward = pressed("KeyW", "ArrowUp") - pressed("KeyS", "ArrowDown");
  let right = pressed("KeyD", "ArrowRight") - pressed("KeyA", "ArrowLeft");
  let speed = pressed("ShiftLeft", "ShiftRight") ? RUN : WALK;
  if (thumbs.push && ready) {
    ({ forward, right } = thumbs);
    speed = thumbs.push < 1 ? WALK * thumbs.push : WALK + (RUN - WALK) * (thumbs.push - 1);
  }
  if (forward || right) {
    const distance = (speed * seconds) / Math.hypot(forward, right);
    const s = Math.sin(camera.rotation.y);
    const c = Math.cos(camera.rotation.y);
    position = walker.move(position, (s * forward + c * right) * distance, (c * forward - s * right) * distance);
  }
  stream();
  placeCamera();
  grid?.update();
  if (cover.hidden) {
    tour.update(position, camera.rotation.y);
    hunt?.update(position, camera.rotation.y);
  }
  place.textContent = walker.streetAt(...position) ?? "";
});

placeCamera();
engine.runRenderLoop(() => scene.render());

// The fronts of the churches at the edge of the walk are not needed for the first picture.
let chapels = false;
(function fetchChapels() {
  loadLater("chapels").then(
    () => (chapels = true),
    (error) => {
      console.error(`chapels: ${error}`);
      setTimeout(fetchChapels, 5000);
    },
  );
})();
new ResizeObserver(() => {
  engine.resize();
  // Upright phones see higher and lower instead of through a slit: at least 46 degrees from left to right.
  camera.fov = Math.max(1.1, Math.min(1.55, 2 * Math.atan(Math.tan(0.4) / engine.getAspectRatio(camera))));
}).observe(canvas);

/** Tiles within so many metres of the player that still show their plain version, and the churches' fronts. */
function waiting(within: number) {
  return tiles.filter((t) => t.state !== "detailed" && away(t, position) < within).length + (chapels ? 0 : 1);
}

// Used by scripts/shots.ts and scripts/stream.ts.
Object.assign(window, {
  cusco: {
    walker,
    engine,
    scene,
    getPosition: () => position,
    waiting,
    places: () => groups.flatMap((g) => g.places),
    tour,
    grid: () => grid,
    night: setNight,
    fireworks,
    guest: () => guest,
    hunt: () => hunt,
    show: () => Boolean(show?.on),
    thinning,
    detailed: () => tiles.filter((t) => t.state === "detailed").length,
    stand(x: number, n: number, yaw: number, pitch = 0) {
      free = false;
      scene.fogEnabled = true;
      position = [x, n];
      camera.rotation.set(pitch, yaw, 0);
    },
    fly(x: number, up: number, n: number, yaw: number, pitch: number) {
      free = true;
      scene.fogEnabled = false;
      camera.position.set(x, up, n);
      camera.rotation.set(pitch, yaw, 0);
    },
  },
});

if (document.documentElement.classList.contains("late"))
  await turn(true).catch((error) => {
    console.error(`night: ${error}`);
    document.documentElement.classList.remove("night"); // then by day
  });

// The picture on the cover gives way once the real view has been drawn.
await Promise.race([scene.whenReadyAsync(), new Promise((done) => setTimeout(done, 15000))]);
await new Promise<void>((done) => scene.onAfterRenderObservable.addOnce(() => requestAnimationFrame(() => done())));
ready = true;
import("./hunt.ts").then(({ Hunt }) => (hunt = new Hunt(scene, walker, () => Boolean(night?.on), () => !mouse)));
cover.className = "ready";
label({ en: "Start walking", es: "Empezar a caminar" });
start.disabled = false;

// A phone that cannot keep up draws fewer pixels. (Phones saving power stop at 30 pictures a second.)
if (PHONE) {
  let slow = 0;
  setInterval(() => {
    slow = !document.hidden && engine.getFps() < 26 ? slow + 1 : 0; // twice in a row, so not just a hitch while houses arrive
    const level = engine.getHardwareScalingLevel();
    if (slow < 2 || level >= 1) return;
    engine.setHardwareScalingLevel(Math.min(1, level * 1.3));
    slow = 0;
  }, 4000);
}
