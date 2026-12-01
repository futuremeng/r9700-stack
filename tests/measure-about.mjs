// Browser-measured geometry for the About page's perception card. OPTIONAL tool, not part of the test sweep: it
// needs puppeteer, and on a headless server also a few system libraries (libatk, libcups, libgbm, libxi ...).
// The checks that RUN in the sweep are the static ones in tests/test_webui.py; this exists so the numbers written
// into serve/web/about.css can be re-derived instead of trusted.
//
//   R9700_PUPPETEER=$HOME/opt/webrender LD_LIBRARY_PATH=$HOME/opt/webrender/libs/usr/lib/x86_64-linux-gnu \
//     node tests/measure-about.mjs http://127.0.0.1:8181 1400 /tmp/about-1400.png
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
await p.setViewport({ width: W, height: 1200, deviceScaleFactor: 1 });
const errs = [];
p.on("pageerror", (e) => errs.push("pageerror: " + e.message));
await p.goto(`${BASE}/about`, { waitUntil: "networkidle0", timeout: 30000 });

const d = await p.evaluate(() => {
  const box = (el) => { const r = el.getBoundingClientRect();
    return { x: +r.x.toFixed(1), y: +r.y.toFixed(1), w: +r.width.toFixed(1), h: +r.height.toFixed(1) }; };
  const textW = (el) => { const r = document.createRange(); r.selectNodeContents(el);
    return +r.getBoundingClientRect().width.toFixed(1); };
  const pre0 = document.querySelector("#percept-card pre.code");
  const lh = parseFloat(getComputedStyle(pre0).lineHeight);
  const probe = document.createElement("span");
  probe.style.cssText = "font:" + getComputedStyle(pre0).font + ";position:absolute;left:-9999px";
  probe.textContent = "M".repeat(100);
  document.body.appendChild(probe);
  const advance = +(probe.getBoundingClientRect().width / 100).toFixed(2);
  probe.remove();
  const out = { viewport: innerWidth, card: box(document.querySelector("#percept-card")),
                lineHeightPx: lh, monoAdvancePx: advance, grids: [], pres: [], facts: [] };
  document.querySelectorAll("#percept-card .code-grid").forEach((g, i) =>
    out.grids.push({ i, cols: getComputedStyle(g).gridTemplateColumns.split(" ").map(parseFloat),
                     colH: [...g.children].map((c) => box(c).h) }));
  document.querySelectorAll("#percept-card pre.code").forEach((pre) => {
    const src = (pre.textContent.match(/\n/g) || []).length + 1;
    // scrollHeight cannot see a wrapped line in a stretched pane (it never drops below the padding box), so the
    // line count comes from the text run itself.
    const rg = document.createRange(); rg.selectNodeContents(pre);
    out.pres.push({ id: pre.id, x: box(pre).x, w: box(pre).w, h: box(pre).h, srcLines: src,
                    textLines: Math.round(rg.getBoundingClientRect().height / lh),
                    maxLine: Math.max(...pre.textContent.split("\n").map((l) => l.length)),
                    charsFit: Math.floor((pre.clientWidth - 28) / advance) });
  });
  document.querySelectorAll("#percept-card dl.facts dt").forEach((dt) => {
    const dd = dt.nextElementSibling;
    out.facts.push({ label: dt.textContent, labelW: textW(dt), valueW: textW(dd),
                     labelX: +dt.getBoundingClientRect().x.toFixed(1),
                     valueRight: +dd.getBoundingClientRect().right.toFixed(1),
                     valueBoxW: +dd.getBoundingClientRect().width.toFixed(1),
                     lines: Math.round(dd.getBoundingClientRect().height
                                       / parseFloat(getComputedStyle(dd).lineHeight)) });
  });
  return out;
});

// Four claims, each comparing MEASURED boxes rather than widths assumed from the stylesheet:
//   1. panes in one grid row end at the same y (a one-line step reads as a broken grid);
//   2. no code line wraps (a command broken inside a filename is a command nobody copies);
//   3. no facts value wraps (a two-line value makes its row taller than its neighbour);
//   4. the facts columns land on the panes' column edges -- the point of the two-pair layout.
const uniq = (a) => [...new Set(a)].sort((x, y) => x - y);
const near = (v, set) => set.some((s) => Math.abs(s - v) <= 1);
const unevenRows = d.grids.filter((g) => new Set(g.colH.map(Math.round)).size > 1)
  .map((g) => ({ grid: g.i, heights: g.colH }));
const wrapped = d.pres.filter((x) => x.textLines > x.srcLines)
  .map((x) => [x.id, x.srcLines, x.textLines]);
const wrappedFacts = d.facts.filter((f) => f.lines > 1).map((f) => [f.label, f.lines]);
const paneX = uniq(d.pres.map((x) => x.x)), paneRight = uniq(d.pres.map((x) => +(x.x + x.w).toFixed(1)));
const factX = uniq(d.facts.map((f) => f.labelX)), factRight = uniq(d.facts.map((f) => f.valueRight));
const aligned = factX.every((x) => near(x, paneX)) && factRight.every((x) => near(x, paneRight));

console.log(JSON.stringify(d, null, 1));
console.log("--- verdicts");
console.log(`panes per grid row ${JSON.stringify(d.grids.map((g) => g.colH))}  `
  + (unevenRows.length ? `UNEVEN ${JSON.stringify(unevenRows)}` : "aligned"));
console.log(`code lines wrapped: ${wrapped.length ? JSON.stringify(wrapped) : "none"}  `
  + `(widest text line ${Math.max(...d.pres.map((x) => x.maxLine))} characters, `
  + `a pane line fits ${uniq(d.pres.map((x) => x.charsFit)).join("/")})`);
console.log(`facts values wrapped: ${wrappedFacts.length ? JSON.stringify(wrappedFacts) : "none"}`);
console.log(`columns: pane edges ${JSON.stringify(paneX)} / ${JSON.stringify(paneRight)}, `
  + `facts edges ${JSON.stringify(factX)} / ${JSON.stringify(factRight)}  `
  + (aligned ? "SAME EDGES" : "NOT ALIGNED"));
console.log(`card ${d.card.w} x ${d.card.h} at ${d.viewport}px viewport, mono advance ${d.monoAdvancePx}px, `
  + `line box ${d.lineHeightPx}px`);
console.log(`page errors: ${errs.length ? errs.join("; ") : "none"}`);
if (OUT) { await (await p.$("#percept-card")).screenshot({ path: OUT }); console.log(`png: ${OUT}`); }
await b.close();
