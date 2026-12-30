// A little dance after the manner of a huayno: long-short-short steps, a stamping part, turns with a handkerchief.
// All in beats; everything follows from where the body goes and when each foot comes down, so no foot slides.

export const BEAT = 0.55; // seconds
export const BEATS = 38; // of the tune (huayno.ts): four to begin with, eight for each of its four lines, two to end
export const STAMPING = [20, 28];
const TURNING = [28, 36];
const LEAP = [36.1, 37]; // the last leap, landing on the beat

/** What a figure does at one moment. Metres and radians, in the figure's own space: x to its left, z ahead. */
export interface Moves {
  /** Where it is and how it is turned, from where it began. */
  at: [x: number, z: number, turn: number];
  /** Left and right ankle against where they are at rest: x, y, z, turn, and how far the toes point down. */
  feet: [number, number, number, number, number][];
  lift: number;
  sway: number;
  dip: number;
  twist: number;
  tilt: number;
  lean: number;
  nod: number;
  /** The left arm: how high (0 to 1), and the circle that its hand draws. */
  raise: number;
  ring: [across: number, along: number];
  stick: number;
}

const smooth = (v: number) => v * v * (3 - 2 * v);
const ramp = (b: number, from: number, to: number) => smooth(Math.max(0, Math.min(1, (b - from) / (to - from))));
/** 1 between two beats, soft at both ends. */
const during = (b: number, from: number, to: number, soft = 0.8) => ramp(b, from - soft / 2, from + soft / 2) * (1 - ramp(b, to - soft / 2, to + soft / 2));

const PATH: [beat: number, x: number, z: number, turn: number][] = [
  [4, 0, 0, 0], [8, 0.5, 0, -0.25], [12, 0, 0, 0], // to its left and back
  [16, 0, 0.5, 0], [20, 0, 0, 0], // ahead for a bow, and back
  [28, 0, 0, 0], [32, 0, 0, 2 * Math.PI], [36, 0, 0, 0], // once around and back again
];
export function path(b: number): Moves["at"] {
  const k = PATH.findIndex(([beat]) => beat > b);
  if (k <= 0) return [0, 0, 0];
  const [from, to] = [PATH[k - 1], PATH[k]];
  // Even speed but for the first and the last quarter.
  const u = (b - from[0]) / (to[0] - from[0]);
  const t = u < 0.25 ? (u * u) / 0.375 : u > 0.75 ? 1 - ((1 - u) * (1 - u)) / 0.375 : (u - 0.125) / 0.75;
  return [1, 2, 3].map((i) => from[i] + (to[i] - from[i]) * t) as Moves["at"];
}

/** The beats on which each foot comes down. */
export const FALLS: [left: number[], right: number[]] = [[-9], [-9]];
for (let beat = 4; beat < STAMPING[0]; beat++) {
  FALLS[beat % 2].push(beat, beat + 0.75);
  FALLS[1 - (beat % 2)].push(beat + 0.5);
}
for (let k = STAMPING[0] * 4; k < TURNING[1] * 4; k++) {
  const beat = k / 4;
  if (beat < 26 ? k % 2 === 0 : true) FALLS[beat < 26 ? (k / 2) % 2 : k % 2].push(beat);
}
for (const falls of FALLS) falls.push(99);

const ANKLE = [0.215, -0.055]; // as in pipeline/cuy.py
function foot(b: number, side: 0 | 1): Moves["feet"][number] {
  const falls = FALLS[side];
  const k = falls.filter((beat) => beat <= b).length - 1;
  const home = side ? -ANKLE[0] : ANKLE[0];
  /** Where it stands from one fall to the next: under the body halfway. */
  const stand = (n: number) => {
    const [x, z, turn] = path(Math.max(0, Math.min(BEATS, (falls[n] + falls[n + 1]) / 2)));
    return [x + home * Math.cos(turn) + ANKLE[1] * Math.sin(turn), z - home * Math.sin(turn) + ANKLE[1] * Math.cos(turn), turn];
  };
  const now = stand(k);
  const gap = falls[k + 1] - falls[k];
  const t = k + 2 < falls.length ? Math.max(0, 1 - (falls[k + 1] - b) / Math.min(0.34, gap * 0.55)) : 0;
  const next = t > 0 ? stand(k + 1) : now;
  const [x, z, turn] = now.map((v, i) => v + (next[i] - v) * smooth(t));
  const high = 0.03 + 0.07 * during(b, ...(STAMPING as [number, number]), 0.5);
  // Back into the space of the body.
  const [bx, bz, bodyTurn] = path(b);
  const [cos, sin] = [Math.cos(bodyTurn), Math.sin(bodyTurn)];
  const [dx, dz] = [x - bx, z - bz];
  return [dx * cos - dz * sin - home, high * Math.sin(Math.PI * t), dx * sin + dz * cos - ANKLE[1], turn - bodyTurn, 0.35 * Math.sin(Math.PI * t) * (1 - t)];
}

export function moves(b: number): Moves {
  const { PI, sin, cos } = Math;
  const steps = during(b, 4, STAMPING[0]);
  const stamps = during(b, STAMPING[0], STAMPING[1]);
  const turns = during(b, TURNING[0], TURNING[1]);
  const begin = ramp(b, 0.5, 2) * (1 - ramp(b, 3.6, 4.4));
  const bow = during(b, 15.2, 16.8, 1.1);
  const going = steps + stamps + turns + begin;
  const u = (b - LEAP[0]) / (LEAP[1] - LEAP[0]);
  const air = u > 0 && u < 1 ? 4 * u * (1 - u) : 0;
  const landed = b > LEAP[1] ? Math.exp(-(b - LEAP[1]) * 3) * sin(Math.min(1, (b - LEAP[1]) * 4) * PI * 0.5) : 0;
  const ready = during(b, LEAP[0] - 0.5, LEAP[0] - 0.05, 0.3);
  const side = cos(PI * b); // over the foot that takes the strong beat
  const ring = 0.1 * begin + 0.26 * steps + 0.34 * turns + 0.3 * ramp(b, 37, 37.4);
  return {
    at: path(b),
    feet: air || b > LEAP[0] ? [0, 1].map(() => [0, 0.05 * air, 0, 0, 0.6 * air]) as Moves["feet"] : [foot(b, 0), foot(b, 1)],
    lift: 0.2 * air,
    sway: side * (0.02 * begin + 0.034 * steps + 0.038 * stamps),
    dip: going * 0.011 * (1 + cos(2 * PI * b)) + 0.012 * (steps + turns) + 0.022 * stamps + 0.05 * ready + 0.06 * landed + 0.012 * bow,
    twist: 0.16 * steps * sin(PI * b) + 0.12 * stamps * side,
    tilt: -side * (0.05 * begin + 0.075 * steps + 0.08 * stamps) - 0.05 * turns * Math.sign(32 - b) * during(b, 28.5, 31.5) + 0.05 * turns * during(b, 32.5, 35.5),
    lean: 0.4 * bow + 0.13 * stamps + 0.05 * ready - 0.07 * ramp(b, 36.8, 37.3),
    nod: 0.055 * going * cos(2 * PI * b),
    raise: Math.min(1, 0.55 * ramp(b, 0.8, 2.2) + 0.3 * ramp(b, 3.5, 4.5) - 0.6 * bow - 0.7 * stamps + 0.15 * ramp(b, 28, 29)),
    ring: [ring * cos(2 * PI * b), ring * sin(2 * PI * b)],
    stick: 0.05 * during(b, 4, 19.6) + 0.06 * turns + 0.055 * stamps * Math.abs(sin(PI * b)) + 0.1 * air, // it strikes the ground with the stamping
  };
}
