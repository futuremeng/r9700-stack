// Browser-measured geometry for the Monitor page. OPTIONAL tool, not part of the test sweep: it needs puppeteer,
// and on a headless server also a few system libraries (libatk, libcups, libgbm, libxi ...). The checks that RUN in
// the sweep are the static ones in tests/test_webui.py; this exists so the numbers written into serve/web/*.css can
// be re-derived instead of trusted.
//
//   R9700_PUPPETEER=$HOME/opt/webrender LD_LIBRARY_PATH=$HOME/opt/webrender/libs/usr/lib/x86_64-linux-gnu \
//     node tests/measure-monitor.mjs http://127.0.0.1:8181 1400 /tmp/monitor-1400.png
//
// Five questions, all answered with measured boxes rather than stylesheet arithmetic:
//   1. does any grid row leave a hole? (a section of 2 cards inside a 4-column grid reads as two missing serves)
//   2. do the slot rows of sibling cards land at the same y? (a ragged slot ladder is what "not lined up" means)
//   3. does any slot wrap to a second line? (a wrapped slot adds a row to one card and breaks #2)
//   4. is any card mostly empty? (a stretched card whose content stops mid-card is a hole inside the card)
//   5. does the page answer with no errors?
//
import { createRequire } from "node:module";

let puppeteer;
for (const from of [import.meta.url,
                    process.env.R9700_PUPPETEER ? `${process.env.R9700_PUPPETEER}/probe.js` : null]) {
  if (!from) continue;
  try { puppeteer = createRequire(from)("puppeteer"); break; } catch (_e) { /* try the next place */ }
}
if (!puppeteer) {
  console.log("skip: puppeteer not found. Install it somewhere and set "
    + "R9700_PUPPETEER=/dir/with/node_modules (this tool is optional; the sweep never runs it).");
  process.exit(0);
}

const BASE = process.argv[2] || "http://127.0.0.1:8181";
const W = Number(process.argv[3] || 1400);
const OUT = process.argv[4] || "";

const b = await puppeteer.launch({ args: ["--no-sandbox", "--disable-dev-shm-usage"] });
const p = await b.newPage();
await p.setViewport({ width: W, height: 1400, deviceScaleFactor: 1 });
const errs = [];
p.on("pageerror", (e) => errs.push("pageerror: " + e.message));
p.on("console", (m) => { if (m.type() === "error") errs.push("console: " + m.text()); });
await p.goto(`${BASE}/monitor`, { waitUntil: "networkidle0", timeout: 30000 });
await p.evaluate(() => new Promise((r) => setTimeout(r, 1500)));   // let one poll paint

const d = await p.evaluate(() => {
  const box = (el) => { const r = el.getBoundingClientRect();
    return { x: +r.x.toFixed(1), y: +r.y.toFixed(1), w: +r.width.toFixed(1), h: +r.height.toFixed(1) }; };
  const run = (el) => { const r = document.createRange(); r.selectNodeContents(el); return r.getBoundingClientRect(); };
  const lines = (el) => Math.max(1, Math.round(run(el).height / parseFloat(getComputedStyle(el).lineHeight)));
  const out = { viewport: innerWidth, pageH: document.body.scrollHeight, sections: [], bands: [] };
  document.querySelectorAll(".band").forEach((b) => out.bands.push({
    id: b.id, ...box(b), text: (b.querySelector("h2") || {}).textContent || "" }));
  document.querySelectorAll("main > section, main > div.band").forEach((sec) => {
    if (sec.tagName === "DIV") return;
    const vis = !sec.hidden && getComputedStyle(sec).display !== "none";
    const kids = [...sec.children].filter((c) => box(c).w > 0);
    const rows = {};
    kids.forEach((c) => { const bb = box(c); (rows[Math.round(bb.y)] ||= []).push({ ...bb, el: c }); });
    out.sections.push({
      cls: sec.className, id: sec.id || "", visible: vis, sec: box(sec),
      avail: +(() => { const cs = getComputedStyle(sec);
                       return box(sec).w - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight); })(),
      tracks: getComputedStyle(sec).gridTemplateColumns.split(" ").map((v) => +parseFloat(v).toFixed(1)),
      rows: Object.entries(rows).map(([y, g]) => ({
        y: +y, n: g.length, filled: +g.reduce((a, c) => a + c.w, 0).toFixed(1),
        hspread: +(Math.max(...g.map((c) => c.h)) - Math.min(...g.map((c) => c.h))).toFixed(1),
        cards: g.map((c) => {          // metrics are computed here; no DOM node may reach the return value
          // .slot is the page's own idiom: a FIXED line that ellipsizes rather than wraps, so a number that grows
          // does not make its card taller than its neighbours. Non-slot .small lines (band subtitles, window notes)
          // may wrap legitimately, so the two are counted apart.
          const slots = [...c.el.querySelectorAll(".label, .value, .small.slot, h2")];
          const free = [...c.el.querySelectorAll(".small:not(.slot)")];
          const kids = [...c.el.children].map((e) => box(e));
          const top = c.el.getBoundingClientRect().top;
          const used = kids.length ? Math.max(...kids.map((b) => b.y + b.h)) - top : 0;
          return { label0: ((c.el.querySelector(".label, h2") || {}).textContent || "").trim().slice(0, 22),
                   x: c.x, w: +c.w.toFixed(1), h: +c.h.toFixed(1),

                   slotY: slots.map((s) => +box(s).y.toFixed(1)),
                   slotLines: slots.map((s) => lines(s)),
                   wrapped: slots.filter((s) => lines(s) > 1).length,
                   freeWrapped: free.filter((s) => lines(s) > 1).length,
                   fill: +((used / c.h) * 100).toFixed(0) };
        }) })) });
    // panels (single-card sections) get their inner grids measured the same way
    if (sec.querySelector(".facts, .gpus, .len-headline, .len-cost, .workspace")) {
      sec.querySelectorAll(".facts, .gpus, .len-headline, .len-cost, .workspace").forEach((g) => {
        const kids = [...g.children].filter((c) => box(c).w > 0);
        const rows = {};
        kids.forEach((c) => { const bb = box(c); (rows[Math.round(bb.y)] ||= []).push(bb); });
        (out.inner ||= []).push({ host: sec.id || sec.className, cls: g.className,
          rows: Object.entries(rows).map(([y, r]) => ({ y: +y, n: r.length,
            filled: +r.reduce((a, c) => a + c.w, 0).toFixed(1) })) });
      });
    }
  });
  return out;
});

const uniq = (a) => [...new Set(a)].sort((x, y) => x - y);
console.log(JSON.stringify(d, null, 1));
console.log("--- verdicts");
const holes = [];
for (const s of d.sections) {
  if (!s.visible || !s.rows.length) continue;
  const avail = s.avail;
  for (const r of s.rows) {
    if (r.filled < avail * 0.72) holes.push([s.id || s.cls, r.y, r.n, r.filled, avail]);
  }
}
console.log(`rows with a hole: ${holes.length ? JSON.stringify(holes) : "none"}`);
for (const s of d.sections) {
  if (!s.visible || s.rows.length === 0) continue;
  const ragged = s.rows.filter((r) => r.cards.length > 1
    && r.cards.some((c) => JSON.stringify(c.slotY) !== JSON.stringify(r.cards[0].slotY)));
  const wrapped = s.rows.flatMap((r) => r.cards.filter((c) => c.wrapped).map((c) => [c.label0, c.wrapped]));
  const empty = s.rows.flatMap((r) => r.cards.filter((c) => c.fill < 62).map((c) => [c.label0, c.fill]));
  console.log(`${(s.id || s.cls).padEnd(26)} tracks=${JSON.stringify(s.tracks)} rows=${s.rows.length} `
    + `cards=${s.rows.map((r) => r.n).join("/")} ragged=${ragged.length} `
    + `wrapped=${wrapped.length ? JSON.stringify(wrapped) : "none"} `
    + `mostly-empty=${empty.length ? JSON.stringify(empty) : "none"}`);
}
for (const g of d.inner || []) {
  console.log(`inner ${(g.host + " " + g.cls).padEnd(30)} rows=${JSON.stringify(g.rows.map((r) => r.n))} `
    + `filled=${JSON.stringify(g.rows.map((r) => r.filled))}`);
}
console.log(`bands: ${d.bands.map((b) => `${b.text || b.id}@${b.y}`).join("  ")}`);
console.log(`page height ${d.pageH} at ${d.viewport}px viewport`);
console.log(`errors: ${errs.length ? errs.join("; ") : "none"}`);
if (OUT) { await p.screenshot({ path: OUT, fullPage: true }); console.log(`png: ${OUT}`); }
await b.close();
