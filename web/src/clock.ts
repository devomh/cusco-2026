/** Peru is five hours behind UTC all year. (Whether the page opens by day or at night is decided in index.html, before anything is drawn.) */
const PERU = -5 * 3600e3;

/** From 18:00 on 31 December to 6:00 on 1 January, in Peru. */
export function isNewYearsNight(now: Date) {
  const there = new Date(now.getTime() + PERU);
  const [month, day, hour] = [there.getUTCMonth(), there.getUTCDate(), there.getUTCHours()];
  return (month === 11 && day === 31 && hour >= 18) || (month === 0 && day === 1 && hour < 6);
}
