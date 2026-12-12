/*
 * UI controller: builds the 9x9 board, keeps it in sync with the two solver
 * engines (Python/PyScript and the JavaScript fallback) and renders results.
 *
 * The board is the single source of truth for both engines: 81 <input>
 * elements inside #board, read in row-major order.
 */
(function () {
  "use strict";

  var SIZE = 9;
  var CELLS = 81;
  var inputs = [];
  var engineReady = false;
  var autoSolvePending = false;

  var STATUS = {
    idle: "Enter the clues, or scan a photo of the puzzle.",
    empty: "The board is empty — add at least one clue first.",
    invalid: "Those highlighted cells repeat a number in a row, column or box.",
    unsolvable: "No solution exists for this grid. One of the clues must be wrong.",
  };

  /* ---------------------------------------------------------------- *
   * Board construction
   * ---------------------------------------------------------------- */

  function buildBoard() {
    var board = document.getElementById("board");
    var fragment = document.createDocumentFragment();

    for (var index = 0; index < CELLS; index++) {
      var row = Math.floor(index / SIZE);
      var col = index % SIZE;
      var input = document.createElement("input");

      input.type = "text";
      input.id = "cell-" + index;
      input.className = "cell";
      input.maxLength = 1;
      input.autocomplete = "off";
      input.setAttribute("inputmode", "numeric");
      input.setAttribute("pattern", "[1-9]");
      input.setAttribute("aria-label", "Row " + (row + 1) + ", column " + (col + 1));
      input.dataset.row = String(row);
      input.dataset.col = String(col);

      if (col === 2 || col === 5) input.classList.add("sep-right");
      if (row === 2 || row === 5) input.classList.add("sep-bottom");
      if (col === 8) input.classList.add("last-col");
      if (row === 8) input.classList.add("last-row");

      inputs.push(input);
      fragment.appendChild(input);
    }
    board.appendChild(fragment);
  }

  /* ---------------------------------------------------------------- *
   * Board state
   * ---------------------------------------------------------------- */

  function getBoard() {
    var board = [];
    for (var i = 0; i < CELLS; i++) {
      var raw = inputs[i].value.trim();
      board.push(raw >= "1" && raw <= "9" ? Number(raw) : 0);
    }
    return board;
  }

  function setBoard(board) {
    for (var i = 0; i < CELLS; i++) {
      var el = inputs[i];
      el.value = board[i] ? String(board[i]) : "";
      el.classList.remove("solved", "uncertain", "conflict");
      if (board[i]) el.classList.add("given");
      else el.classList.remove("given");
    }
  }

  function clearBoard() {
    for (var i = 0; i < CELLS; i++) {
      inputs[i].value = "";
      inputs[i].classList.remove("solved", "uncertain", "conflict", "given");
    }
    setStatus(STATUS.idle, "idle");
  }

  /* ---------------------------------------------------------------- *
   * Rendering results (called by both engines)
   * ---------------------------------------------------------------- */

  function applySolution(text, milliseconds, engine) {
    if (typeof text !== "string" || text.length < CELLS) {
      setStatus("The solver returned something unexpected.", "error");
      return;
    }
    var clues = getBoard();
    var solved = 0;

    for (var i = 0; i < CELLS; i++) {
      var el = inputs[i];
      var digit = Number(text.charAt(i)) || 0;
      el.classList.remove("conflict", "uncertain");

      if (clues[i]) {
        el.value = String(clues[i]);
        el.classList.add("given");
        el.classList.remove("solved");
      } else {
        el.value = digit ? String(digit) : "";
        el.classList.toggle("solved", Boolean(digit));
        el.classList.remove("given");
        if (digit) solved++;
      }
    }

    var timing = typeof milliseconds === "number" ? milliseconds : 0;
    setStatus(
      "Solved " + solved + " cells in " + timing.toFixed(1) + " ms — " + engine + ".",
      "ok"
    );
  }

  function showError(kind, argument) {
    if (kind === "invalid") {
      var indices = String(argument || "")
        .split(",")
        .filter(Boolean)
        .map(Number);
      for (var i = 0; i < CELLS; i++) inputs[i].classList.remove("conflict");
      indices.forEach(function (index) {
        if (inputs[index]) inputs[index].classList.add("conflict");
      });
      setStatus(
        indices.length
          ? "Those " + indices.length + " cells repeat a number in a row, column or box."
          : STATUS.invalid,
        "error"
      );
      return;
    }

    if (kind === "multiple") {
      // "solution|milliseconds" — still show a solution, but warn.
      var parts = String(argument || "").split("|");
      applySolution(parts[0], Number(parts[1]) || 0, "Python · PyScript");
      setStatus(
        "This grid has more than one solution — showing one of them. Add a clue to pin it down.",
        "warn"
      );
      return;
    }

    if (kind === "empty") {
      setStatus(STATUS.empty, "warn");
      return;
    }
    setStatus(STATUS.unsolvable, "error");
  }

  /** Called by the camera scanner with the 81 recognised digits. */
  function setScanResult(digits, confidences) {
    for (var i = 0; i < CELLS; i++) {
      var el = inputs[i];
      var digit = digits[i] || 0;
      el.value = digit ? String(digit) : "";
      el.classList.remove("solved", "conflict", "uncertain");
      el.classList.toggle("given", Boolean(digit));
      if (digit && confidences && confidences[i] < 0.6) el.classList.add("uncertain");
    }

    var board = getBoard();
    var bad = window.SudokuCore.conflicts(board);
    bad.forEach(function (index) {
      inputs[index].classList.add("conflict");
    });

    var filled = board.filter(Boolean).length;
    var uncertain = document.querySelectorAll("#board .uncertain").length;

    if (bad.size) {
      setStatus(
        "Read " + filled + " clues, but " + bad.size + " of them conflict. Check the highlighted cells.",
        "error"
      );
    } else if (uncertain) {
      setStatus(
        "Read " + filled + " clues. " + uncertain + " look uncertain (amber) — check those before solving.",
        "warn"
      );
    } else {
      setStatus("Read " + filled + " clues from the photo. Ready to solve.", "ok");
    }
  }

  /* ---------------------------------------------------------------- *
   * Status line + engine badge
   * ---------------------------------------------------------------- */

  function setStatus(message, tone) {
    var el = document.getElementById("status");
    if (!el) return;
    el.textContent = message;
    el.dataset.tone = tone || "idle";
  }

  function setEngine(state, label) {
    var wrap = document.getElementById("engine");
    var text = document.getElementById("engine-label");
    if (wrap) wrap.dataset.state = state;
    if (text) text.textContent = label;
  }

  /**
   * Called by the Python engine once it has booted. Single entry point so the
   * badge, the fallback switch and any queued auto-solve all flip together
   * instead of racing a timer.
   */
  function setEngineReady() {
    window.sudokuPyReady = true;
    engineReady = true;
    setEngine("ready", "Python engine ready · PyScript");
    runAutoSolve();
  }

  /* ---------------------------------------------------------------- *
   * Keyboard + editing behaviour
   * ---------------------------------------------------------------- */

  function focusCell(index) {
    var el = inputs[index];
    if (!el) return;
    el.focus();
    el.select();
  }

  function onceEdited(el) {
    el.classList.remove("solved", "conflict");
    if (el.value) el.classList.add("given");
    else el.classList.remove("given");
  }

  function handleInput(event) {
    var el = event.target;
    var digits = el.value.replace(/[^1-9]/g, "");
    el.value = digits.slice(-1);
    onceEdited(el);

    var index = Number(el.dataset.row) * SIZE + Number(el.dataset.col);
    if (el.value && index < CELLS - 1) focusCell(index + 1);
  }

  function handleKeydown(event) {
    var el = event.target;
    var index = Number(el.dataset.row) * SIZE + Number(el.dataset.col);
    var key = event.key;

    if (/^[1-9]$/.test(key)) {
      event.preventDefault();
      el.value = key;
      onceEdited(el);
      if (index < CELLS - 1) focusCell(index + 1);
      return;
    }

    var moves = {
      ArrowLeft: -1,
      ArrowRight: 1,
      ArrowUp: -SIZE,
      ArrowDown: SIZE,
    };

    if (moves[key]) {
      event.preventDefault();
      var next = index + moves[key];
      if (key === "ArrowLeft" && index % SIZE === 0) return;
      if (key === "ArrowRight" && index % SIZE === SIZE - 1) return;
      if (next >= 0 && next < CELLS) focusCell(next);
      return;
    }

    if (key === "Backspace" && !el.value) {
      event.preventDefault();
      var back = index - 1;
      if (back >= 0) {
        inputs[back].value = "";
        onceEdited(inputs[back]);
        focusCell(back);
      }
      return;
    }

    if (key === "Enter") {
      event.preventDefault();
      document.getElementById("solve-btn").click();
    }
  }

  /** Pasting 81 characters fills the whole board; otherwise just one digit. */
  function handlePaste(event) {
    var text = (event.clipboardData || window.clipboardData);
    if (!text) return;
    var raw = text.getData("text").replace(/[\s|_-]/g, "");
    if (raw.length < 81) return;

    var parsed = window.SudokuCore.parse(raw.slice(0, 81));
    if (!parsed) return;
    event.preventDefault();
    setBoard(parsed);
    setStatus("Board filled from the clipboard.", "ok");
  }

  /* ---------------------------------------------------------------- *
   * Solving: the Python engine owns the button once it is ready,
   * otherwise the JavaScript fallback takes over.
   * ---------------------------------------------------------------- */

  function solveWithFallback() {
    var board = getBoard();
    var bad = window.SudokuCore.conflicts(board);
    if (bad.size) {
      showError("invalid", Array.from(bad).join(","));
      return;
    }
    if (!board.some(Boolean)) {
      showError("empty", "");
      return;
    }

    var started = performance.now();
    var result = window.SudokuCore.solve(board, 2);
    var elapsed = performance.now() - started;

    if (!result.count) {
      showError("unsolvable", "");
      return;
    }
    if (result.count > 1) {
      applySolution(result.solutions[0].join(""), elapsed, "JavaScript");
      setStatus(
        "This grid has more than one solution — showing one of them. Add a clue to pin it down.",
        "warn"
      );
      return;
    }
    applySolution(result.solutions[0].join(""), elapsed, "JavaScript");
  }

  function onSolveClick() {
    if (window.sudokuPyReady) return; // the Python handler does the work
    solveWithFallback();
  }

  var SAMPLE =
    "530070000" + "600195000" + "098000060" + "800060003" + "400803001" +
    "700020006" + "060000280" + "000419005" + "000080079";

  function loadSample() {
    setBoard(window.SudokuCore.parse(SAMPLE));
    setStatus("Sample puzzle loaded — press “Solve it!”.", "idle");
  }

  /* ---------------------------------------------------------------- *
   * Boot
   * ---------------------------------------------------------------- */

  function loadFromUrl() {
    var params = new URLSearchParams(window.location.search);
    var puzzle = params.get("p");
    if (!puzzle) return false;
    var board = window.SudokuCore.parse(puzzle);
    if (!board) return false;
    setBoard(board);
    setStatus("Puzzle loaded from the link.", "idle");
    return true;
  }

  /**
   * `?p=<81 chars>&solve=1` opens the page already solved. Handy for sharing a
   * finished puzzle — and it lets a headless browser exercise the whole solve
   * path without scripting the UI.
   *
   * It waits for the Python engine rather than racing it, so the credited
   * engine is deterministic.
   */
  function autoSolveIfRequested() {
    var params = new URLSearchParams(window.location.search);
    if (!params.has("solve")) return;
    autoSolvePending = true;
    runAutoSolve();
  }

  function watchForPython() {
    var waited = 0;
    var timer = window.setInterval(function () {
      if (window.sudokuPyReady) {
        window.clearInterval(timer);
        engineReady = true;
        setEngine("ready", "Python engine ready · PyScript");
        return;
      }
      waited += 250;
      if (waited >= 25000) {
        window.clearInterval(timer);
        setEngine("fallback", "JavaScript engine · Python did not load");
        // The Python engine is not coming: let a queued auto-solve happen now.
        autoSolvePending = true;
        runAutoSolve(true);
      }
    }, 250);
  }

  function runAutoSolve(force) {
    if (!autoSolvePending) return;
    if (!force && !window.sudokuPyReady) return;
    autoSolvePending = false;
    document.getElementById("solve-btn").click();
  }

  function init() {
    buildBoard();

    var board = document.getElementById("board");
    board.addEventListener("input", handleInput);
    board.addEventListener("keydown", handleKeydown);
    board.addEventListener("paste", handlePaste);
    board.addEventListener("focusin", function (event) {
      if (event.target.select) event.target.select();
    });

    document.getElementById("solve-btn").addEventListener("click", onSolveClick);
    document.getElementById("sample-btn").addEventListener("click", loadSample);
    document.getElementById("clear-btn").addEventListener("click", clearBoard);

    if (!loadFromUrl()) setStatus(STATUS.idle, "idle");
    watchForPython();
    autoSolveIfRequested();
  }

  window.SudokuApp = {
    init: init,
    getBoard: getBoard,
    setBoard: setBoard,
    clearBoard: clearBoard,
    applySolution: applySolution,
    showError: showError,
    setScanResult: setScanResult,
    setStatus: setStatus,
    setEngine: setEngine,
    setEngineReady: setEngineReady,
    isEngineReady: function () {
      return engineReady;
    },
  };

  init();
})();
