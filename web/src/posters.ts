// Where the posters of the hunt (hunt.ts) may hang and what they say.
import type { Both } from "./language.ts";
import type { Point, Walker } from "./walk.ts";

export interface Spot {
  /** Middle of the poster on the wall: east, up, north; and the way out of the wall. */
  at: [number, number, number];
  out: Point;
  /** What is there, by the name it has in the "Go to" menu, which is also the one on the screen. */
  name: Both;
  hint: Both;
}
const both = (name: string): Both => ({ en: name, es: name });
// Plaster and wooden doors only: nobody glues a poster to an Inca wall. Measured on the model, see data/reference/cuy/walls.ts and room.ts.
export const FIRST: Spot[] = [
  { at: [-30.09, -0.82, -109.9], out: [0.735, 0.678], name: both("Portal de Comercio"), hint: both("") },
  { at: [-64.54, 5.32, 18], out: [0.733, -0.68], name: both("Portal de Panes"), hint: both("") },
  { at: [119.93, 3.36, -54.75], out: [-0.93, -0.366], name: both("Portal de Belén"), hint: both("") },
];
export const OTHERS: Spot[] = [
  { at: [-71.76, 8.72, 73.65], out: [-0.748, -0.663], name: both("Calle Procuradores"), hint: { en: "in Calle Procuradores, between a shop and a brown door", es: "en la Calle Procuradores, entre una tienda y una puerta marrón" } },
  { at: [-176.08, 5.45, 41.29], out: [0.715, 0.699], name: both("Plateros"), hint: { en: "in Plateros, on a white wall under a long balcony", es: "en Plateros, en una pared blanca bajo un balcón largo" } },
  { at: [-134.9, 3.54, -54.2], out: [-0.558, 0.83], name: both("Espaderos"), hint: { en: "in Espaderos, close to the City Hall, next to a green gate", es: "en Espaderos, cerca de la Municipalidad del Cusco, al lado de un portón verde" } },
  { at: [-215.72, 7.45, -292.70], out: [-0.511, 0.86], name: both("Calle Marqués"), hint: { en: "at the far end of Calle Marqués, where the next square begins", es: "al final de la Calle Marqués, donde empieza la plaza siguiente" } },
  { at: [210.24, 14.88, 146.1], out: [0.857, 0.516], name: both("Siete Culebras"), hint: { en: "in Siete Culebras, on a pink wall", es: "en Siete Culebras, en una pared rosada" } },
  { at: [127.9, 16.1, 128.97], out: [0.876, 0.482], name: { en: "Museum of Pre-Columbian Art", es: "Museo de Arte Precolombino" }, hint: { en: "near the Museum of Pre-Columbian Art, between two brown doors", es: "cerca del Museo de Arte Precolombino, entre dos puertas marrones" } },
  { at: [193.92, -2.50, -160.57], out: [-0.836, -0.549], name: { en: "Church of Santa Catalina", es: "Iglesia de Santa Catalina" }, hint: { en: "across from the Church of Santa Catalina, on a red door behind white posts", es: "frente a la Iglesia de Santa Catalina, en una puerta roja detrás de postes blancos" } },
  { at: [47.28, 11.01, 39.66], out: [-0.815, 0.58], name: both("Cuesta del Almirante"), hint: { en: "in Cuesta del Almirante, by the steps, on a wall that is white above and blue below", es: "en la Cuesta del Almirante, junto a las gradas, en una pared blanca por arriba y azul por abajo" } },
];
const ALL = [...FIRST, ...OTHERS];
export const POSTERS = 3;
const APART = 110; // metres at least from one to the next

const apart = (a: Spot, b: Spot) => Math.hypot(a.at[0] - b.at[0], a.at[2] - b.at[2]);

/** The next place, as a number in the list of all: near the plaza for the first poster, a good walk away for the others. */
export function draw(before: number[], chance = Math.random): number {
  const from = before.length ? OTHERS.filter((spot) => !before.includes(ALL.indexOf(spot)) && apart(spot, ALL[before.at(-1)!]) > APART) : FIRST;
  return ALL.indexOf(from[Math.floor(chance() * from.length)]);
}
export const spotAt = (number: number) => ALL[number];

/** What a poster says to somebody who stands before it. */
export function tell(poster: number, next: Spot | undefined, touch: boolean): { title: Both; text: Both } {
  if (poster === 0)
    return {
      title: { en: "They say…", es: "Dicen que…" },
      text: {
        en: `There are rumours of a performance that is on no programme. Nobody knows who put this up, but there is the print of a paw in the corner. Another poster is said to hang ${next!.hint.en}.`,
        es: `Corren rumores de una función que no figura en ningún programa. Nadie sabe quién pegó esto, pero en la esquina hay una huella de patita. Dicen que hay otro afiche ${next!.hint.es}.`,
      },
    };
  if (poster === 1)
    return {
      title: { en: "Who can it be?", es: "¿Quién será?" },
      text: {
        en: `The artist is small and round, wears chullo and poncho, dances better than you would think, and cannot stand loud bangs. When and where? That is on the last poster, ${next!.hint.en}.`,
        es: `El artista es chiquito y redondo, lleva chullo y poncho, baila mejor de lo que uno creería y no soporta los estruendos. ¿Cuándo y dónde? Lo dice el último afiche, ${next!.hint.es}.`,
      },
    };
  return {
    title: { en: "Whenever you like!", es: "¡Cuando tú quieras!" },
    text: {
      en: `Go to the Plaza de Armas and stand where you can see the Cathedral. Then ${touch ? "tap five times, quickly, in the top left corner of the screen, where the names of the streets appear" : "press the F key"}. Watch for the lightning, and do not leave after the last rocket.`,
      es: `Ve a la Plaza de Armas y ponte donde veas la Catedral. Luego ${touch ? "toca cinco veces, rápido, la esquina superior izquierda de la pantalla, donde aparecen los nombres de las calles" : "pulsa la tecla F"}. Atención al rayo, y no te vayas después del último cohete.`,
    },
  };
}

const STEP = 0.25;
/** The ways over open ground that end before a poster: one across a square or a street, or two along a narrow lane. The first point is at the poster. */
export function trails({ at, out }: Spot, walker: Pick<Walker, "clearance" | "heightAt">, length = 15): Point[][] {
  // A step is shorter than what is kept clear of walls: no ray gets into a house.
  const ray = (from: Point, angle: number, far: number): Point[] => {
    const points: Point[] = [from];
    let up = walker.heightAt(...from);
    for (let k = 1; k * STEP <= far; k++) {
      const p: Point = [from[0] + Math.sin(angle) * k * STEP, from[1] + Math.cos(angle) * k * STEP];
      const height = walker.heightAt(...p);
      if (walker.clearance(...p) < 0.3 || Math.abs(height - up) > 0.3) break;
      up = height;
      points.push(p);
    }
    return points;
  };
  const ahead = Math.atan2(out[0], out[1]);
  const start: Point = [at[0] + out[0] * 0.9, at[2] + out[1] * 0.9];
  const corner = ray(start, ahead, 1).at(-1)!;
  const rays = Array.from({ length: 37 }, (_, k) => (k - 18) * 5).map((degrees) => {
    const points = ray(corner, ahead + (degrees * Math.PI) / 180, length - 1);
    return { degrees, points, worth: points.length * STEP - Math.abs(degrees) * 0.03 };
  });
  const best = (list: typeof rays) => list.reduce((a, b) => (b.worth > a.worth ? b : a));
  const across = best(rays.filter(({ degrees }) => Math.abs(degrees) <= 55));
  const ways = across.points.length * STEP > 9 ? [across] : [best(rays.filter(({ degrees }) => degrees < -55)), best(rays.filter(({ degrees }) => degrees > 55))];
  return ways.filter(({ points }) => points.length * STEP > 2.5).map(({ points }) => [start, ...points]);
}
