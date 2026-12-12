/*
 * Recognition accuracy harness.
 *
 * Runs the exact browser pipeline (js/vision.js + js/model.js) over the raw
 * grayscale planes dumped by tools/dump_gray.py, compares the result with the
 * ground-truth puzzles and prints a report.
 *
 *   node test/accuracy.cjs
 */
"use strict";

const fs = require("fs");
const path = require("path");
const Vision = require("../js/vision.js");
const Model = require("../js/model.js");

const testDir = __dirname;
const indexPath = path.join(testDir, "raw", "index.json");
if (!fs.existsSync(indexPath)) {
  console.error("test/raw/index.json missing - run: python tools/dump_gray.py");
  process.exit(2);
}

const cases = JSON.parse(fs.readFileSync(indexPath, "utf8"));
const rows = [];
let totals = { cells: 0, correct: 0, clues: 0, clueHits: 0, predicted: 0, predictedHits: 0 };
let inFrame = { cases: 0, cells: 0, correct: 0, exact: 0 };
const confusion = {};

for (const testCase of cases) {
  const buffer = fs.readFileSync(path.join(testDir, "..", testCase.file));
  const gray = Float32Array.from(buffer);
  const started = process.hrtime.bigint();
  let res;
  try {
    res = Vision.recognizeGray(gray, testCase.width, testCase.height, Model.classify, {});
  } catch (err) {
    rows.push({ name: testCase.name, ok: false, reason: "threw: " + err.message });
    continue;
  }
  const ms = Number(process.hrtime.bigint() - started) / 1e6;
  if (!res.ok) {
    rows.push({ name: testCase.name, ok: false, reason: res.reason, ms: Math.round(ms) });
    continue;
  }

  const truth = testCase.truth.split("").map(Number);
  const wrong = [];
  let correctCells = 0;
  let clueTotal = 0;
  let clueHits = 0;
  let predTotal = 0;
  let predHits = 0;

  for (let i = 0; i < 81; i++) {
    const predicted = res.digits[i];
    const actual = truth[i];
    if (predicted === actual) correctCells++;
    else {
      wrong.push({
        cell: `r${Math.floor(i / 9) + 1}c${(i % 9) + 1}`,
        predicted,
        actual,
        conf: Number(res.conf[i].toFixed(2)),
      });
    }
    if (actual) {
      clueTotal++;
      if (predicted === actual) clueHits++;
    }
    if (predicted) {
      predTotal++;
      if (predicted === actual) predHits++;
      else {
        const key = `${actual}->${predicted}`;
        confusion[key] = (confusion[key] || 0) + 1;
      }
    }
  }

  totals.cells += 81;
  totals.correct += correctCells;
  totals.clues += clueTotal;
  totals.clueHits += clueHits;
  totals.predicted += predTotal;
  totals.predictedHits += predHits;

  if (!res.clipped) {
    inFrame.cases++;
    inFrame.cells += 81;
    inFrame.correct += correctCells;
    if (correctCells === 81) inFrame.exact++;
  }

  rows.push({
    name: testCase.name,
    ok: true,
    clipped: Boolean(res.clipped),
    cellAccuracy: +(correctCells / 81).toFixed(4),
    exact: correctCells === 81,
    clueRecall: clueTotal ? +(clueHits / clueTotal).toFixed(4) : 1,
    cluePrecision: predTotal ? +(predHits / predTotal).toFixed(4) : 1,
    wrongCount: wrong.length,
    wrong: wrong.slice(0, 8),
    ms: Math.round(ms),
  });
}

const summary = {
  cases: rows.length,
  failures: rows.filter((r) => !r.ok).length,
  clipped: rows.filter((r) => r.clipped).length,
  exactBoards: rows.filter((r) => r.exact).length,
  cellAccuracy: +(totals.correct / totals.cells).toFixed(4),
  clueRecall: totals.clues ? +(totals.clueHits / totals.clues).toFixed(4) : 1,
  cluePrecision: totals.predicted ? +(totals.predictedHits / totals.predicted).toFixed(4) : 1,
  inFrameCases: inFrame.cases,
  inFrameExact: inFrame.exact,
  inFrameCellAccuracy: inFrame.cells ? +(inFrame.correct / inFrame.cells).toFixed(4) : null,
  meanMs: Math.round(rows.reduce((a, r) => a + (r.ms || 0), 0) / rows.length),
  confusion,
  model: Model.META,
};

console.log(JSON.stringify({ summary, rows }, null, 2));

// Photos where the grid runs out of frame are reported as `clipped` and the UI
// warns the user; the accuracy gate only covers photos that frame the puzzle.
const ok =
  summary.failures === 0 &&
  summary.inFrameCases > 0 &&
  summary.inFrameExact === summary.inFrameCases;
console.log("GATE: " + (ok ? "PASS" : "FAIL"));
process.exit(ok ? 0 : 1);
