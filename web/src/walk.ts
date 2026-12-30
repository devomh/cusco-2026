// Walking rules, free of any rendering so they can be tested in Node.
// Ground is a height grid and walls are 2D outlines: the player cannot fall through either.

export type Point = [number, number]; // [east, north] in metres

export interface World {
  origin: { lat: number; lon: number; elevation: number };
  walkRadius: number;
  /** Outlines of streets that may be walked beyond that circle. */
  beyond: Point[][];
  terrain: { half: number; step: number; size: number; heights: number[] };
  /** Finer heights on terraces, inside each outline. */
  terraces: { x: number; n: number; step: number; columns: number; outline: Point[]; heights: (number | null)[] }[];
  walls: Point[][];
  /** Parts of the streets that have a detailed version: west, south, east, north. */
  tiles: { name: string; box: [number, number, number, number] }[];
  /** Lanterns on the house fronts: east, up, north. */
  lanterns: [number, number, number][];
  streets: { name: string | null; kind: string; covered: boolean; points: Point[] }[];
}

export const BODY_RADIUS = 0.3;
const SUBSTEP = 0.15;
const CELL = 4;

type Segment = [number, number, number, number];

function nearestOnSegment(x: number, n: number, [ax, an, bx, bn]: Segment): Point {
  const dx = bx - ax;
  const dn = bn - an;
  const length2 = dx * dx + dn * dn;
  const t = length2 ? Math.min(1, Math.max(0, ((x - ax) * dx + (n - an) * dn) / length2)) : 0;
  return [ax + dx * t, an + dn * t];
}

function crosses(x: number, n: number, nx: number, nn: number, [ax, an, bx, bn]: Segment): boolean {
  const side = (px: number, pn: number, qx: number, qn: number, rx: number, rn: number) => (qx - px) * (rn - pn) - (qn - pn) * (rx - px);
  return (
    side(ax, an, bx, bn, x, n) > 0 !== side(ax, an, bx, bn, nx, nn) > 0 &&
    side(x, n, nx, nn, ax, an) > 0 !== side(x, n, nx, nn, bx, bn) > 0
  );
}

/** Height on a grid of triangles, or null where the grid has none. */
function onGrid(x: number, n: number, step: number, columns: number, heights: (number | null)[]): number | null {
  const fx = x / step;
  const fn = n / step;
  const i = Math.min(columns - 2, Math.max(0, Math.floor(fx)));
  const j = Math.min(heights.length / columns - 2, Math.max(0, Math.floor(fn)));
  const u = fx - i;
  const v = fn - j;
  const a = heights[j * columns + i];
  const b = heights[j * columns + i + 1];
  const c = heights[(j + 1) * columns + i];
  const d = heights[(j + 1) * columns + i + 1];
  if (a === null || b === null || c === null || d === null) return null;
  return u + v <= 1 ? a + (b - a) * u + (c - a) * v : d + (c - d) * (1 - u) + (b - d) * (1 - v);
}

function contains(ring: Point[], x: number, n: number): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [ax, an] = ring[i];
    const [bx, bn] = ring[j];
    if (an > n !== bn > n && x < ((bx - ax) * (n - an)) / (bn - an) + ax) inside = !inside;
  }
  return inside;
}

export class Walker {
  readonly world: World;
  private readonly terraces: { patch: World["terraces"][number]; bounds: number[] }[];
  private readonly cells = new Map<string, Segment[]>();

  constructor(world: World) {
    this.world = world;
    this.terraces = world.terraces.map((patch) => {
      const [xs, ns] = [0, 1].map((k) => patch.outline.map((p) => p[k]));
      return { patch, bounds: [Math.min(...xs), Math.min(...ns), Math.max(...xs), Math.max(...ns)] };
    });
    for (const ring of world.walls) {
      for (let i = 1; i < ring.length; i++) {
        const [ax, an] = ring[i - 1];
        const [bx, bn] = ring[i];
        const segment: Segment = [ax, an, bx, bn];
        const reach = BODY_RADIUS + SUBSTEP;
        for (let cx = Math.floor((Math.min(ax, bx) - reach) / CELL); cx <= Math.floor((Math.max(ax, bx) + reach) / CELL); cx++) {
          for (let cn = Math.floor((Math.min(an, bn) - reach) / CELL); cn <= Math.floor((Math.max(an, bn) + reach) / CELL); cn++) {
            const key = `${cx},${cn}`;
            const cell = this.cells.get(key);
            if (cell) cell.push(segment);
            else this.cells.set(key, [segment]);
          }
        }
      }
    }
  }

  /** Same triangle split as the terrain mesh (pipeline/build.py). */
  heightAt(x: number, n: number): number {
    const { terrain } = this.world;
    const terrace = this.onTerrace(x, n);
    if (terrace) {
      const height = onGrid(x - terrace.x, n - terrace.n, terrace.step, terrace.columns, terrace.heights);
      if (height !== null) return height;
    }
    return onGrid(x + terrain.half, n + terrain.half, terrain.step, terrain.size, terrain.heights) as number;
  }

  onTerrace(x: number, n: number) {
    for (const { patch, bounds: [x0, n0, x1, n1] } of this.terraces) {
      if (x > x0 && x < x1 && n > n0 && n < n1 && contains(patch.outline, x, n)) return patch;
    }
  }

  private near(x: number, n: number): Segment[] {
    return this.cells.get(`${Math.floor(x / CELL)},${Math.floor(n / CELL)}`) ?? [];
  }

  /** Distance to the nearest wall, or Infinity when none is within reach. */
  clearance(x: number, n: number): number {
    let best = Infinity;
    for (const s of this.near(x, n)) {
      const [px, pn] = nearestOnSegment(x, n, s);
      best = Math.min(best, Math.hypot(x - px, n - pn));
    }
    return best;
  }

  /** The outlines of houses. The walls also hold benches, lamp posts and whatever else is in the way. */
  private houses(): Point[][] {
    return this.world.walls.filter((ring) => {
      let area = 0;
      for (let i = 1; i < ring.length; i++) area += (ring[i - 1][0] * ring[i][1] - ring[i][0] * ring[i - 1][1]) / 2;
      return Math.abs(area) > 30;
    });
  }
  private built?: Point[][];

  /** The nearest point of any house, however far. */
  wallFrom(x: number, n: number): Point {
    let best: Point = [Infinity, Infinity];
    for (const ring of (this.built ??= this.houses())) {
      for (let i = 1; i < ring.length; i++) {
        const p = nearestOnSegment(x, n, [...ring[i - 1], ...ring[i]]);
        if (Math.hypot(p[0] - x, p[1] - n) < Math.hypot(best[0] - x, best[1] - n)) best = p;
      }
    }
    return best;
  }

  insideBuilding(x: number, n: number): boolean {
    // Outlines run counter-clockwise and courtyards clockwise, so overlapping buildings still add up.
    let depth = 0;
    for (const ring of this.world.walls) {
      let inside = false;
      let area = 0;
      for (let i = 1; i < ring.length; i++) {
        const [ax, an] = ring[i - 1];
        const [bx, bn] = ring[i];
        area += ax * bn - bx * an;
        if (an > n !== bn > n && x < ((bx - ax) * (n - an)) / (bn - an) + ax) inside = !inside;
      }
      if (inside) depth += area > 0 ? 1 : -1;
    }
    return depth > 0;
  }

  /** Whether walkers may come here, walls apart: the circle and the streets that lead out of it. */
  inReach(x: number, n: number): boolean {
    return Math.hypot(x, n) <= this.world.walkRadius || this.world.beyond.some((ring) => contains(ring, x, n));
  }

  /** The nearest point of that area. */
  private pullBack(x: number, n: number): Point {
    const scale = this.world.walkRadius / Math.hypot(x, n);
    let best: Point = [x * scale, n * scale];
    for (const ring of this.world.beyond) {
      for (let i = 1; i < ring.length; i++) {
        const p = nearestOnSegment(x, n, [...ring[i - 1], ...ring[i]]);
        if (Math.hypot(p[0] - x, p[1] - n) < Math.hypot(best[0] - x, best[1] - n)) best = p;
      }
    }
    return best;
  }

  /** Move by (dx, dn), sliding along walls and staying inside the walkable area. */
  move([x, n]: Point, dx: number, dn: number): Point {
    const steps = Math.max(1, Math.ceil(Math.hypot(dx, dn) / SUBSTEP));
    for (let s = 0; s < steps; s++) {
      let nx = x + dx / steps;
      let nn = n + dn / steps;
      if (!this.inReach(nx, nn)) [nx, nn] = this.pullBack(nx, nn);
      const walls = this.near(nx, nn);
      for (let pass = 0; pass < 4; pass++) {
        let touched = false;
        for (const wall of walls) {
          const [px, pn] = nearestOnSegment(nx, nn, wall);
          const d = Math.hypot(nx - px, nn - pn);
          if (d >= BODY_RADIUS - 1e-6 || d === 0) continue;
          nx = px + ((nx - px) / d) * BODY_RADIUS;
          nn = pn + ((nn - pn) / d) * BODY_RADIUS;
          touched = true;
        }
        if (!touched) break;
      }
      // Wedged between walls closer than a body width, or pushed out on the far side: stay put.
      if (this.clearance(nx, nn) < BODY_RADIUS * 0.9 || walls.some((w) => crosses(x, n, nx, nn, w))) return [x, n];
      x = nx;
      n = nn;
    }
    return [x, n];
  }

  /** Name of the closest named street within 12 m. */
  streetAt(x: number, n: number): string | null {
    let best = 12;
    let name: string | null = null;
    for (const street of this.world.streets) {
      if (!street.name) continue;
      for (let i = 1; i < street.points.length; i++) {
        const [px, pn] = nearestOnSegment(x, n, [...street.points[i - 1], ...street.points[i]]);
        const d = Math.hypot(x - px, n - pn);
        if (d < best) {
          best = d;
          name = street.name;
        }
      }
    }
    return name;
  }
}
