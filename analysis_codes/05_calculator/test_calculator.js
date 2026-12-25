// test_calculator.js
// Runs the calculator page's own calculation code (the <script id="core"> block of
// calculator.html) on development episodes and compares it with scikit-learn.
// Called by 02_build_calculator.py; can also be run alone: node test_calculator.js
const fs = require("fs");
const path = require("path");
const here = __dirname;
const html = fs.readFileSync(path.join(here, "calculator.html"), "utf8");

// pull the model JSON and the core script out of the page exactly as the browser sees them
const modelText = html.match(/<script type="application\/json" id="model">([\s\S]*?)<\/script>/)[1];
const coreText = html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const M = JSON.parse(modelText);
const module_ = { exports: null };
new Function("module", coreText + "\nmodule.exports = NeoRisk;")(module_);
const R = module_.exports(M);

const cases = JSON.parse(fs.readFileSync(path.join(here, "test_cases.json"), "utf8"));
let worst = 0;
for (const c of cases) {
  const p = R.risk(c.inputs);
  worst = Math.max(worst, Math.abs(p - c.sklearn_risk));
  const [lo, hi] = R.range(c.inputs);
  if (!(lo <= hi) || lo < 0 || hi > 1) throw new Error("bootstrap range malformed");   // a valid probability interval
}
// time-to-antibiotics panel vs the R (geepack) predictions
const dcases = JSON.parse(fs.readFileSync(path.join(here, "results", "delay_test_cases.json"), "utf8"));
let worstD = 0;
for (const c of dcases) {
  const r = R.delay(c.risk, c.cp, c.tta);
  worstD = Math.max(worstD, Math.abs(r.p - c.p), Math.abs(r.lo - c.lo), Math.abs(r.hi - c.hi));
}
console.log(`Delay panel vs R on ${dcases.length} cases: max |difference| = ${worstD.toExponential(2)} -> ${worstD < 1e-4 ? "PASS" : "FAIL"}`);
const ok = worst < 1e-4 && worstD < 1e-4;
console.log(`JavaScript vs scikit-learn on ${cases.length} episodes: max |risk difference| = ${worst.toExponential(2)} -> ${ok ? "PASS" : "FAIL"}`);
process.exit(ok ? 0 : 1);
