// The chessboard used to report flaws: squares of 25 m, A to Z from west to east and 1 to 26 from north to south.
// Two more digits divide a square into tenths, first eastwards, then southwards: P13-47 is a spot of 2.5 m.
import type { Point, Walker } from "./walk.ts";

export const CELL = 25;
export const CELLS = 26;
export const EDGE = (CELL * CELLS) / 2; // metres from the middle to the outer lines

export function codeAt(x: number, n: number, fine = false): string {
  const [east, south] = [(x + EDGE) / CELL, (EDGE - n) / CELL];
  const [column, row] = [Math.floor(east), Math.floor(south)];
  if (Math.min(column, row) < 0 || Math.max(column, row) >= CELLS) return "outside";
  const code = String.fromCharCode(65 + column) + (row + 1);
  return fine ? `${code}-${Math.floor((east - column) * 10)}${Math.floor((south - row) * 10)}` : code;
}

/** The middle of a square or spot, or null when the text is not a code. */
export function pointOf(text: string): Point | null {
  const found = /^\s*([a-z])\s*(\d\d?)(?:\s*-?\s*(\d)(\d))?\s*$/i.exec(text);
  if (!found) return null;
  const row = Number(found[2]) - 1;
  if (row < 0 || row >= CELLS) return null;
  const inside = (digit?: string) => (digit === undefined ? 0.5 : (Number(digit) + 0.5) / 10);
  const column = found[1].toUpperCase().charCodeAt(0) - 65;
  return [(column + inside(found[3])) * CELL - EDGE, EDGE - (row + inside(found[4])) * CELL];
}

/** A free spot some steps away from which the point can be seen, or else the nearest free one, and the direction to it. */
export function viewOf(walker: Walker, [x, n]: Point): { at: Point; yaw: number } | null {
  let nearest: { at: Point; yaw: number } | null = null;
  for (const far of [7, 6, 8, 5, 10, 4, 12, 3, 15, 18, 22, 27, 33, 40, 50, 60]) {
    for (let k = 0; k < 24; k++) {
      const yaw = (k * Math.PI) / 12;
      const [east, north] = [Math.sin(yaw), Math.cos(yaw)];
      const at: Point = [x - east * far, n - north * far];
      if (!walker.inReach(...at) || walker.clearance(...at) < 0.6) continue;
      if (far > 22 && nearest) return nearest;
      let seen = 0;
      while (seen < far && walker.clearance(at[0] + east * seen, at[1] + north * seen) > 0.35) seen += 0.5;
      const sees = far - seen < 2.5;
      if ((!sees && nearest) || walker.insideBuilding(...at)) continue;
      if (sees) return { at, yaw };
      nearest = { at, yaw };
    }
  }
  return nearest;
}
