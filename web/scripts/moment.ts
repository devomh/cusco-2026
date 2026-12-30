import type { Page } from "playwright-core";

/** Makes the page believe that it is opened at this moment; its clock then runs on. Without it, checks would depend on the hour in Peru. */
export async function openAt(page: Page, moment: string) {
  await page.addInitScript((shift) => {
    const Real = Date;
    window.Date = new Proxy(Real, {
      construct: (_, given) => (given.length ? new (Real as any)(...given) : new Real(Real.now() + shift)),
      get: (_, name) => (name === "now" ? () => Real.now() + shift : Reflect.get(Real, name)),
    });
  }, Date.parse(moment) - Date.now());
}

export const NOON = "2026-06-15T12:00:00-05:00";
