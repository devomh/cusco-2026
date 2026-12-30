// Spanish and English. Fixed texts stand in index.html in both languages, and the style sheet hides one of them.

export type Language = "en" | "es";
export type Both = { en: string; es: string };

const root = globalThis.document?.documentElement; // set by index.html before anything is drawn
export const language = (): Language => (root?.lang === "es" ? "es" : "en");
export const say = (text: Both) => text[language()];

const listeners: (() => void)[] = [];
export function onLanguage(listener: () => void) {
  listeners.push(listener);
  listener();
}
export function switchLanguage() {
  root.lang = language() === "es" ? "en" : "es";
  try {
    localStorage.setItem("language", root.lang);
  } catch {} // private windows may refuse
  for (const listener of listeners) listener();
}
