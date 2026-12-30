// Where the "Go to" menu leads: squares and monuments with chosen viewpoints, and every street of the map.
import { language, type Both } from "./language.ts";
import type { Point, Walker } from "./walk.ts";

export interface Place {
  name: string;
  /** The Spanish name, where it differs. */
  es?: string;
  /** One more name, for both languages. */
  note?: string;
  at: Point;
  /** Direction of view, clockwise from north, and how far down, in radians. */
  yaw: number;
  pitch: number;
}
export type Group = { title: Both; places: Place[] };

const place = (name: string, es: string, note: string, at: Point, towards: Point, up = 0.1): Place => ({
  name,
  es: es || undefined,
  note: note || undefined,
  at,
  yaw: Math.atan2(towards[0] - at[0], towards[1] - at[1]),
  pitch: -up,
});

const SQUARES = [
  place("Plaza de Armas", "", "Hauqaypata", [-24, -24], [-12, -73], 0),
  place("Plaza Regocijo", "", "Kusipata", [-135, -108], [-172, -50], 0.05),
  place("Plazoleta de las Nazarenas", "", "", [176, 98], [152, 145]),
  place("Plazoleta Espinar", "", "", [-104, -187], [-90, -230]),
  place("Plazoleta Santa Catalina", "", "", [168, -148], [190, -165]),
  place("Plazoleta Santa Teresa", "", "", [-240, 79], [-285, 100]),
  place("Parque San Borja", "", "", [37, 87], [22, 60], 0.05),
];
const MONUMENTS = [
  place("Cathedral", "Catedral del Cusco", "", [2, -38], [72, 2], 0.15),
  place("Church of the Society of Jesus", "Iglesia de la Compañía de Jesús", "", [20, -74], [50, -101], 0.2),
  place("Church of the Holy Family", "Templo de la Sagrada Familia", "", [42, 0], [62, 24], 0.12),
  place("Church of El Triunfo", "Iglesia de El Triunfo", "", [98, -58], [122, -28], 0.15),
  place("Church of La Merced", "Basílica Menor de la Merced", "", [-88, -194], [-64, -205], 0.2),
  place("Church of Santa Catalina", "Iglesia de Santa Catalina", "Monasterio de Santa Catalina", [192, -166], [178, -176], 0.2),
  place("Church of Santa Teresa", "Iglesia de Santa Teresa", "", [-268, 60], [-298, 100], 0.15),
  place("Chapel of San Antonio Abad", "Capilla San Antonio Abad", "", [177, 108], [186, 125], 0.15),
  place("Twelve-angled stone", "Piedra de los Doce Ángulos", "", [274.7, 41.9], [276.4, 39.2], -0.05),
  place("Archbishop's Palace", "Palacio Arzobispal", "Museo de Arte Religioso", [228, 15], [243, 21], 0.15),
  place("Inca Museum", "Museo Inka", "Casa del Almirante", [50, 54], [60, 69], 0.15),
  place("Museum of Pre-Columbian Art", "Museo de Arte Precolombino", "Casa Cabrera", [142, 128], [133, 144], 0.12),
  place("Palacio Nazarenas", "", "Casa de las Sierpes", [146, 139], [162, 149], 0.12),
  place("Hotel Monasterio", "", "Seminario de San Antonio Abad", [181, 95], [197, 89], 0.12),
  place("Casa Garcilaso", "", "Museo Histórico Regional", [-157, -148], [-168, -155], 0.15),
  place("Casa Concha", "", "Museo Machu Picchu", [199, -98], [189, -110], 0.15),
  place("City Hall", "Municipalidad del Cusco", "", [-150, -62], [-170, -42], 0.1),
  place("Palace of Justice", "Palacio de Justicia", "", [78, -284], [106, -278], 0.12),
];
const CAFES = [
  place("Antojitos", "", "Calle Marqués 284", [-209, -283.7], [-211.6, -278.2], 0.12),
];

const LOOK = 70; // metres; a longer view makes a spot no better
const NOT_STREETS = /^(Hauqaypata|Ese|Don Bosco|Plaza|Plazoleta)/; // squares are in the list above
const short = (name: string) => name.replace(/^Calle (del )?/, "");

/** For each street of the map the spot near its middle with the longest view along it. */
function streetPlaces(walker: Walker): Place[] {
  const spots = new Map<string, { name: string; at: Point; along: Point }[]>();
  for (const { name, kind, points } of walker.world.streets) {
    if (!name || kind === "corridor" || NOT_STREETS.test(name)) continue;
    for (let i = 1; i < points.length; i++) {
      const [a, b] = [points[i - 1], points[i]];
      const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
      const along: Point = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
      for (let s = Math.min(2, length / 2); s < length; s += 4) {
        const at: Point = [a[0] + along[0] * s, a[1] + along[1] * s];
        if (Math.hypot(...at) > walker.world.walkRadius - 5) continue;
        const key = short(name);
        spots.set(key, [...(spots.get(key) ?? []), { name, at, along }]);
      }
    }
  }
  const view = ([x, n]: Point, [dx, dn]: Point) => {
    let far = 0;
    while (far < LOOK && walker.clearance(x + dx * far, n + dn * far) > 0.5) far++;
    return far;
  };
  const places: Place[] = [];
  for (const all of spots.values()) {
    if (all.length < 4) continue; // only a corner of it lies inside the circle
    const middle = [0, 1].map((k) => all.reduce((sum, s) => sum + s.at[k], 0) / all.length);
    const best = all
      .filter(({ at }) => walker.clearance(...at) >= 0.8)
      .flatMap(({ at, along }) => [along, [-along[0], -along[1]] as Point].map((to) => ({ at, to, score: view(at, to) - Math.hypot(at[0] - middle[0], at[1] - middle[1]) * 0.4 })))
      .sort((a, b) => b.score - a.score)
      .find(({ at }) => !walker.insideBuilding(...at));
    if (!best) continue;
    const { at, to } = best;
    const rise = walker.heightAt(at[0] + to[0] * 12, at[1] + to[1] * 12) - walker.heightAt(...at);
    const name = all.map((s) => s.name).reduce((a, b) => (b.length > a.length ? b : a));
    places.push({ name, at, yaw: Math.atan2(...to), pitch: -Math.atan2(rise, 12) });
  }
  return places.sort((a, b) => short(a.name).localeCompare(short(b.name), "es"));
}

export function allPlaces(walker: Walker): Group[] {
  const streets = streetPlaces(walker);
  const arcade = (p: Place) => p.name.startsWith("Portal ");
  return [
    { title: { en: "Squares", es: "Plazas" }, places: SQUARES },
    { title: { en: "Churches and monuments", es: "Iglesias y monumentos" }, places: MONUMENTS },
    { title: { en: "Cafés and restaurants", es: "Cafés y restaurantes" }, places: CAFES },
    { title: { en: "Arcades of the plaza", es: "Portales de la plaza" }, places: streets.filter(arcade) },
    { title: { en: "Streets", es: "Calles" }, places: streets.filter((p) => !arcade(p)) },
  ];
}

const plain = (text: string) => text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();

/** The name to show, and the others in small print. */
export function namesOf({ name, es = name, note }: Place): [string, string] {
  const shown = language() === "es" ? es : name;
  return [shown, [language() === "es" ? shown : es, note].filter((n) => n && n !== shown).join(", ")];
}

/** Whether every word of the search begins a word of the place's names; accents and capitals do not matter. */
export function matches({ name, es = "", note = "" }: Place, search: string) {
  const words = plain(`${name} ${es} ${note}`).split(/[^\p{L}\p{N}]+/u);
  return plain(search).split(/[^\p{L}\p{N}]+/u).filter(Boolean).every((s) => words.some((w) => w.startsWith(s)));
}
