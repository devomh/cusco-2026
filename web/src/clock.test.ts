import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { isNewYearsNight } from "./clock.ts";

/** Runs the lines of index.html that decide how the page opens. */
function opensAtNight(moment: string) {
  const page = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const rule = page.match(/\/\/ Night in Peru[^]*?(?=<\/script>)/)![0];
  const classes = new Set<string>();
  const document = { documentElement: { classList: { add: (...names: string[]) => names.forEach((n) => classes.add(n)) } } };
  new Function("Date", "document", rule)({ now: () => Date.parse(moment) }, document);
  assert.equal(classes.has("night"), classes.has("late"));
  return classes.has("night");
}

test("the page opens at night from six to six in Peru, wherever the visitor is", () => {
  for (const [moment, night] of [
    ["2026-12-28T17:59:59-05:00", false],
    ["2026-12-28T18:00:00-05:00", true],
    ["2026-12-28T23:59:59-05:00", true],
    ["2026-12-29T00:00:00-05:00", true],
    ["2026-12-29T05:59:59-05:00", true],
    ["2026-12-29T06:00:00-05:00", false],
    ["2026-12-29T12:00:00-05:00", false],
    ["2027-07-01T01:00:00+02:00", true], // 18:00 in Peru, summer time in Madrid
    ["2027-07-01T00:59:59+02:00", false],
  ] as const)
    assert.equal(opensAtNight(moment), night, moment);
});

test("New Year's night lasts from six to six in Peru", () => {
  for (const [moment, festive] of [
    ["2026-12-31T17:59:59-05:00", false],
    ["2026-12-31T18:00:00-05:00", true],
    ["2027-01-01T00:00:00-05:00", true],
    ["2027-01-01T05:59:59-05:00", true],
    ["2027-01-01T06:00:00-05:00", false],
    ["2027-01-01T18:00:00-05:00", false],
    ["2026-12-30T23:00:00-05:00", false],
    ["2026-12-31T00:30:00-05:00", false], // the night before
    ["2027-01-01T08:00:00+09:00", true], // morning in Tokyo, 18:00 in Peru
  ] as const)
    assert.equal(isNewYearsNight(new Date(moment)), festive, moment);
});
