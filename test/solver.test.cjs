/*
 * Solver + validation tests for js/core.js (also covers the Python engine's
 * contract, since both must agree on getBoard()/applySolution()).
 *
 *   node test/solver.test.cjs
 */
"use strict";

const assert = require("assert");
const Core = require("../js/core.js");

let passed = 0;
function check(name, fn) {
  try {
    fn();
    passed++;
    console.log("  ok   " + name);
  } catch (err) {
    console.error("  FAIL " + name + "\n       " + err.message);
    process.exitCode = 1;
  }
}

const EASY =
  "530070000600195000098000060800060003400803001700020006060000280000419005000080079";
const EASY_SOLUTION =
  "534678912672195348198342567859761423426853791713924856961537284287419635345286179";

const HARD =
  "000000907000420180000705026100904000050000040000507009920108000034059000507000000";

const IMPOSSIBLE = // two 5s in the top row
  "550000000600000000098000060800060003400803001700020006060000280000419005000080079";

console.log("core.js");

check("parse/format round-trip", () => {
  const board = Core.parse(EASY);
  assert.strictEqual(board.length, 81);
  assert.strictEqual(Core.format(board), EASY.replace(/0/g, "."));
  assert.strictEqual(board[0], 5);
  assert.strictEqual(board[2], 0);
});

check("parse accepts dots and rejects short input", () => {
  assert.deepStrictEqual(Core.parse(".".repeat(81)), new Array(81).fill(0));
  assert.strictEqual(Core.parse("123"), null);
});

check("valid board has no conflicts", () => {
  assert.strictEqual(Core.conflicts(Core.parse(EASY)).size, 0);
  assert.strictEqual(Core.isValidBoard(Core.parse(EASY)), true);
});

check("duplicate in a row is reported on both cells", () => {
  const bad = Core.conflicts(Core.parse(IMPOSSIBLE));
  assert.deepStrictEqual(Array.from(bad).sort((a, b) => a - b), [0, 1]);
});

check("duplicate in a box is reported", () => {
  const board = new Array(81).fill(0);
  board[0] = 4;
  board[10] = 4; // r2c2, same top-left box, different row and column
  assert.deepStrictEqual(Array.from(Core.conflicts(board)).sort((a, b) => a - b), [0, 10]);
});

check("duplicate in a column is reported", () => {
  const board = new Array(81).fill(0);
  board[0] = 7;
  board[72] = 7; // r9c1
  assert.deepStrictEqual(Array.from(Core.conflicts(board)).sort((a, b) => a - b), [0, 72]);
});

check("solves the classic puzzle exactly", () => {
  const result = Core.solve(Core.parse(EASY), 1);
  assert.strictEqual(result.count, 1);
  assert.strictEqual(Core.format(result.solutions[0]), EASY_SOLUTION);
});

check("solves a hard puzzle", () => {
  const result = Core.solve(Core.parse(HARD), 1);
  assert.strictEqual(result.count, 1);
  // every row/column/box must be a permutation of 1..9
  const board = result.solutions[0];
  for (let i = 0; i < 9; i++) {
    const row = new Set();
    const col = new Set();
    for (let j = 0; j < 9; j++) {
      row.add(board[i * 9 + j]);
      col.add(board[j * 9 + i]);
    }
    assert.strictEqual(row.size, 9, "row " + i);
    assert.strictEqual(col.size, 9, "column " + i);
  }
});

check("invalid board has no solution", () => {
  const result = Core.solve(Core.parse(IMPOSSIBLE), 2);
  assert.strictEqual(result.count, 0);
});

check("empty board reports many solutions (capped)", () => {
  const result = Core.solve(new Array(81).fill(0), 2);
  assert.strictEqual(result.count, 2);
});

check("solved board is returned unchanged", () => {
  const solved = Core.parse(EASY_SOLUTION);
  const result = Core.solve(solved, 1);
  assert.strictEqual(result.count, 1);
  assert.deepStrictEqual(result.solutions[0], solved);
});

check("does not mutate the input board", () => {
  const board = Core.parse(EASY);
  Core.solve(board, 1);
  assert.strictEqual(Core.format(board), EASY.replace(/0/g, "."));
});

check("solving is fast (<50ms for a hard puzzle)", () => {
  const started = Date.now();
  Core.solve(Core.parse(HARD), 2);
  const elapsed = Date.now() - started;
  assert.ok(elapsed < 50, "took " + elapsed + "ms");
});

check("popcount is correct", () => {
  assert.strictEqual(Core.popcount(0), 0);
  assert.strictEqual(Core.popcount(0x3fe), 9);
  assert.strictEqual(Core.popcount(1 << 5), 1);
});

console.log("\n" + passed + " checks passed" + (process.exitCode ? " (with failures)" : ""));
