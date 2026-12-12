/*
 * Sudoku core: board validation, conflict detection and a backtracking solver.
 * Pure JavaScript, no DOM access, so it can be unit-tested in Node and reused
 * as a fallback when the Python (PyScript) engine has not finished loading.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.SudokuCore = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var SIZE = 9;
  var CELLS = 81;

  /** index of the 3x3 box that contains (row, col) */
  function boxIndex(row, col) {
    return Math.floor(row / 3) * 3 + Math.floor(col / 3);
  }

  /**
   * Every cell that shares a row, column or box with another equal digit.
   * Returns a Set of 0..80 indices (empty when the board is legal).
   */
  function conflicts(board) {
    var bad = new Set();
    var groups = [];
    var r, c, i;

    for (r = 0; r < SIZE; r++) {
      var row = [];
      for (c = 0; c < SIZE; c++) row.push(r * SIZE + c);
      groups.push(row);
    }
    for (c = 0; c < SIZE; c++) {
      var col = [];
      for (r = 0; r < SIZE; r++) col.push(r * SIZE + c);
      groups.push(col);
    }
    for (var b = 0; b < SIZE; b++) {
      var box = [];
      var r0 = Math.floor(b / 3) * 3;
      var c0 = (b % 3) * 3;
      for (r = 0; r < 3; r++) {
        for (c = 0; c < 3; c++) box.push((r0 + r) * SIZE + (c0 + c));
      }
      groups.push(box);
    }

    for (i = 0; i < groups.length; i++) {
      var seen = Object.create(null);
      var group = groups[i];
      var j;
      for (j = 0; j < group.length; j++) {
        var v = board[group[j]];
        if (!v) continue;
        if (seen[v] === undefined) {
          seen[v] = j;
        } else {
          bad.add(group[seen[v]]);
          bad.add(group[j]);
        }
      }
    }
    return bad;
  }

  function isValidBoard(board) {
    return board.length === CELLS && conflicts(board).size === 0;
  }

  /**
   * Count solutions (stops at `limit`). Uses bitmasks plus a
   * minimum-remaining-values heuristic, so typical 17..30 clue puzzles
   * finish in well under a millisecond.
   *
   * @returns {{count:number, solutions:number[][]}}
   */
  function solve(board, limit) {
    limit = limit || 1;
    var cells = board.slice();
    var rowMask = new Int32Array(SIZE);
    var colMask = new Int32Array(SIZE);
    var boxMask = new Int32Array(SIZE);
    var empties = [];
    var i, r, c, v, bit;

    for (i = 0; i < CELLS; i++) {
      v = cells[i];
      if (!v) {
        empties.push(i);
        continue;
      }
      r = Math.floor(i / SIZE);
      c = i % SIZE;
      bit = 1 << v;
      rowMask[r] |= bit;
      colMask[c] |= bit;
      boxMask[boxIndex(r, c)] |= bit;
    }

    // Invalid puzzles have no solutions; bail out before searching.
    if (conflicts(cells).size > 0) return { count: 0, solutions: [] };

    var solutions = [];

    function search(remaining) {
      if (remaining.length === 0) {
        solutions.push(cells.slice());
        return solutions.length >= limit;
      }

      // Pick the empty cell with the fewest candidates.
      var bestPos = -1;
      var bestMask = 0;
      var bestCount = 10;
      for (var k = 0; k < remaining.length; k++) {
        var idx = remaining[k];
        var rr = Math.floor(idx / SIZE);
        var cc = idx % SIZE;
        var used = rowMask[rr] | colMask[cc] | boxMask[boxIndex(rr, cc)];
        var free = ~used & 0x3fe; // bits 1..9
        var count = popcount(free);
        if (count < bestCount) {
          bestCount = count;
          bestPos = k;
          bestMask = free;
          if (count <= 1) break;
        }
      }

      if (bestCount === 0) return false; // dead end

      var pos = bestPos;
      var cell = remaining[pos];
      var rest = remaining.slice(0, pos).concat(remaining.slice(pos + 1));
      var r2 = Math.floor(cell / SIZE);
      var c2 = cell % SIZE;
      var b2 = boxIndex(r2, c2);

      for (var n = 1; n <= 9; n++) {
        var test = 1 << n;
        if ((bestMask & test) === 0) continue;
        cells[cell] = n;
        rowMask[r2] |= test;
        colMask[c2] |= test;
        boxMask[b2] |= test;
        if (search(rest)) return true;
        cells[cell] = 0;
        rowMask[r2] &= ~test;
        colMask[c2] &= ~test;
        boxMask[b2] &= ~test;
      }
      return false;
    }

    search(empties);
    return { count: solutions.length, solutions: solutions };
  }

  function popcount(x) {
    x = x - ((x >> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
    x = (x + (x >> 4)) & 0x0f0f0f0f;
    return (x * 0x01010101) >> 24;
  }

  /** Parse a string of 81 characters ("0" or "." = empty) into a board. */
  function parse(text) {
    var board = [];
    for (var i = 0; i < text.length && board.length < CELLS; i++) {
      var ch = text.charAt(i);
      if (ch >= "1" && ch <= "9") board.push(Number(ch));
      else if (ch === "0" || ch === ".") board.push(0);
    }
    return board.length === CELLS ? board : null;
  }

  function format(board) {
    return board.join("").replace(/0/g, ".");
  }

  return {
    SIZE: SIZE,
    CELLS: CELLS,
    boxIndex: boxIndex,
    conflicts: conflicts,
    isValidBoard: isValidBoard,
    solve: solve,
    popcount: popcount,
    parse: parse,
    format: format,
  };
});
