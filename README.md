# Sudoku Solver with PyScript

A Sudoku solver that runs **entirely in the browser**: Python does the solving, and a
camera scanner reads the puzzle off a photo — also in the browser, with no server, no API
calls and no image ever leaving the device.

<p align="center">
  <em>type it &nbsp;·&nbsp; photograph it &nbsp;·&nbsp; solve it</em>
</p>

| | |
|---|---|
| **Python engine** | PyScript `2026.7.3` (Pyodide), no `numpy` needed |
| **Camera engine** | plain JavaScript, ~15 kB of vision code + a 100 kB int8 model |
| **Digit accuracy** | 99.92 % on printed fonts held out of training |
| **Whole-photo accuracy** | 14/14 in-frame test photos read exactly, ~120 ms each |
| **Network calls at runtime** | none for scanning/solving (only the static page + PyScript runtime) |

---

## Table of contents

1. [Why this fork exists — what was broken](#1-why-this-fork-exists--what-was-broken)
2. [Quick start](#2-quick-start)
3. [High-level design (HLD)](#3-high-level-design-hld)
4. [Low-level design (LLD)](#4-low-level-design-lld)
   - [4.1 Module map](#41-module-map)
   - [4.2 The board ↔ engine contract](#42-the-board--engine-contract)
   - [4.3 Python engine](#43-python-engine)
   - [4.4 JavaScript fallback engine](#44-javascript-fallback-engine)
   - [4.5 Vision pipeline](#45-vision-pipeline)
   - [4.6 Digit classifier](#46-digit-classifier)
   - [4.7 Camera capture](#47-camera-capture)
   - [4.8 Error and fallback matrix](#48-error-and-fallback-matrix)
   - [4.9 Performance budget](#49-performance-budget)
5. [Testing](#5-testing)
6. [Training the classifier](#6-training-the-classifier)
7. [Limitations](#7-limitations)
8. [Repository layout](#8-repository-layout)
9. [Credits](#9-credits)

---

## 1. Why this fork exists — what was broken

The original page pinned `https://pyscript.net/alpha/pyscript.{js,css}`. The `alpha`
channel was retired when PyScript moved to dated releases, so **every element on the page
was inert**: the `<py-script>` tag never executed, `pys-onClick` never fired, and the app
was a static grid of inputs.

Fixing the CDN alone was not enough — the whole alpha-era API is gone. Here is every
defect found, why it happened, and what replaced it.

### 1.1 The fatal one

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | Nothing happens on click | `pyscript.net/alpha/*` no longer exists | Load the current release: `core.css` + `<script type="module" src="…/2026.7.3/core.js">` |
| 2 | `<py-env>` ignored | Element removed in favour of `<script type="py" config="…">` / `packages` | Removed entirely — the solver no longer needs `numpy`, so there is no package to install |
| 3 | `<py-script>` never runs | Replaced by `<script type="py">` | Migrated |
| 4 | `pys-onClick` never fires | Replaced by `py-click` / `from pyscript import when` | `@when("click", "#solve-btn")` |
| 5 | `pyscript.write` undefined | Removed from the API | `document.getElementById(...)` / `SudokuApp.*` |
| 6 | Python dies mid-run | `exit()` raises `SystemExit`; the alpha runtime killed the interpreter and the modern one reports an uncaught error | Removed all `exit()` calls; the solver returns values |

### 1.2 Logic bugs that were hiding behind the dead runtime

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 7 | A board with two equal digits on a **box diagonal** was accepted as valid | `isValidSudoku()` used `and` where it needed `or`: `… and (r)!=row and (c)!=col` skips any cell that differs in *both* coordinates, i.e. exactly the diagonal of a box | Box/row/column validation rewritten around `Set`s in both engines; tested (see `test/solver.test.cjs`) |
| 8 | You could not clear or correct a cell | The inline handler returned `false` for Backspace (`charCode != 8 && …`), cancelling the default delete — and `maxlength=1` blocked overtyping | Native `keydown`/`input` handling, arrow-key navigation, paste-a-whole-grid |
| 9 | Grid lines disappeared in some browsers | Borders were drawn on `<tr>` while the `<td>`s were `float:left`, so the row had no box | CSS Grid board with explicit per-cell separators |
| 10 | "Invalid Board" shown for a valid-but-hard puzzle / silent hang | `solve()` printed status but never reported *no solution* or *multiple solutions*, and `isValidSudoku` was O(n³) with raw numpy scalar comparisons | Solver now counts solutions (capped at 2) and reports `no solution`, `multiple solutions`, or the unique answer, with timing |
| 11 | Any other `<table>` on the page broke the grid | `document.getElementsByTagName('tr')` queried the whole document | Scoped to `#board input` (81 elements, row-major) |
| 12 | ~8 MB of WebAssembly downloaded to store a 9×9 matrix | `numpy` in `<py-env>` | Plain Python lists + bitmasks; faster *and* lighter |

### 1.3 New in this fork

* **Photograph the puzzle.** On-device grid detection, perspective correction and digit
  recognition. No `getUserMedia` round-trip to a server, no OpenCV, no WASM.
* **A JavaScript fallback solver** so the page still works if the PyScript CDN is blocked
  or the Python runtime fails to boot.
* **Confidence review.** Cells the classifier is unsure about are highlighted, and the
  board is validated for conflicts before you solve, so OCR mistakes are visible.
* **Shareable puzzle links** — `?p=<81 characters>`.

---

## 2. Quick start

```bash
git clone https://github.com/SuryaNJena/Sudoku-Solver-with-PyScript.git
cd Sudoku-Solver-with-PyScript

# any static server works; python is the shortest path
python -m http.server 8000
# → http://localhost:8000
```

Opening `index.html` directly from disk also works (the Python is inline, the scripts are
classic `<script>` tags). The **live camera** additionally needs a secure context —
`https://` or `http://localhost` — but the *Take / choose a photo* button works
everywhere, including `file://`. On phones that button opens the camera app directly
(`capture="environment"`), which is the most reliable path on iOS.

Ideas:

* press **Sample** to load a known puzzle,
* press **Try the demo photo** in the scan dialog to run the recogniser on a bundled image,
* paste an image straight into the page (Ctrl+V), or drag one onto it,
* open `?p=530070000600195000…` to load a puzzle from a link, and add `&solve=1` to
  open it already solved.

---

## 3. High-level design (HLD)

The whole application is a **static page**. There is no backend and no user data path off
the device: everything that touches the photograph runs inside the tab, and the only
network traffic is downloading the page's own assets plus the PyScript runtime.

```mermaid
flowchart TB
    subgraph device["USER DEVICE — the trust boundary"]
        direction TB
        cam["Camera / photo library"]
        ui["<b>UI shell</b><br/>index.html · css/style.css"]
        board["<b>Board controller</b><br/>js/app.js<br/>81 inputs · status · conflicts · engine badge"]
        scan["<b>Capture controller</b><br/>js/scan.js<br/>file input · getUserMedia · review overlay"]
        vision["<b>Vision pipeline</b><br/>js/vision.js<br/>threshold · quad · homography · cells"]
        digits["<b>Digit classifier</b><br/>js/model.js<br/>784 → 128 → 10, int8"]
        py["<b>Python engine</b><br/>inline &lt;script type=py&gt;<br/>Pyodide via PyScript"]
        js["<b>JS fallback solver</b><br/>js/core.js<br/>bitmask + MRV"]
    end

    subgraph cdn["STATIC HOSTING — code only, never user data"]
        pyscript["pyscript.net/releases/2026.7.3<br/>core.js · core.css"]
        pyodide["Pyodide (WASM + stdlib)"]
    end

    cam -- "photo / video frame" --> scan
    ui -- "typing, buttons" --> board
    scan -- "ImageBitmap / canvas" --> vision
    vision -- "81 digits + confidence" --> board
    digits -- "digit + probability" --> vision
    board -- "click Solve it!" --> py
    board -. "Python not ready" .-> js
    py -- "applySolution(text, ms)" --> board
    js --> board
    pyscript -. "boots" .-> py
    pyodide -. "downloads once, cached" .-> py
```

### 3.1 Runtime view — one scan

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant S as scan.js
    participant V as vision.js
    participant M as model.js
    participant A as app.js
    participant P as Python engine

    U->>S: “Scan a photo” → camera / file
    S->>S: decode to ImageBitmap, show progress
    S->>V: recognizePuzzle(source)
    V->>V: grayscale ≤ 1000 px
    V->>V: adaptive threshold + connected components
    V->>V: pick the grid quad (largest square-ish blob)
    V->>V: homography → warp to 600×600
    V->>V: grid bounds + line snapping → 81 cells
    loop 81 cells
        V->>V: normalizeCell → 784 floats
        V->>M: classify(feat)
        M-->>V: digit + probability
    end
    V-->>S: {digits, conf, warped, clipped, ms}
    S->>A: setScanResult(digits, conf)
    A-->>U: board filled, uncertain cells amber
    U->>P: “Solve it!”
    P->>P: validate → backtrack (count ≤ 2 solutions)
    P->>A: applySolution("5346…", 3.1, "Python · PyScript")
    A-->>U: solved board, clues black / answers blue
```

### 3.2 Component responsibilities

| Component | Owns | Never does |
|---|---|---|
| `index.html` | Structure, the Python engine source, PyScript boot | Logic |
| `css/style.css` | Board grid lines, states (`given`/`solved`/`uncertain`/`conflict`), dialog | Layout JS |
| `js/app.js` | Board state, keyboard, engine selection, rendering results | Image processing |
| `js/scan.js` | Capture, progress UI, overlay, handing digits to the board | Maths |
| `js/vision.js` | Photo → 81 normalised cell images | Knowing what a digit is |
| `js/model.js` | 784 floats → digit + probability | Any I/O |
| `js/core.js` | Validation + solving (fallback) | Touching the DOM |
| inline Python | Validation + solving (primary) | Touching the DOM beyond two calls |

---

## 4. Low-level design (LLD)

### 4.1 Module map

```
index.html          PyScript bootstrap + inline Python engine + markup
css/style.css       presentation
js/core.js          UMD   board validation, conflict sets, backtracking solver
js/model.js         UMD   int8 weights (base64) + forward pass
js/vision.js        UMD   the whole computer-vision pipeline (DOM-free maths + canvas helper)
js/app.js           IIFE  controller for the board, both engines and status
js/scan.js          IIFE  camera/file capture and the review overlay
tools/sudoku_ml.py  Python port of normalizeCell + synthetic cell renderer
tools/train_model.py Python trainer/exporter
tools/make_test_pages.py  synthetic "photo" generator
tools/dump_gray.py  dumps test photos as raw grayscale for the Node harness
test/*.cjs          solver tests + accuracy gate
```

`core.js`, `model.js` and `vision.js` use a tiny UMD wrapper so the *same* file runs in the
browser, in Node tests, and from `file://` (no ES-module CORS issues).

### 4.2 The board ↔ engine contract

The board is a single source of truth shared by both engines. It is 81 `<input>` elements
inside `#board`, in **row-major order** (index = `row * 9 + col`).

```js
// reading (both engines)
const cells = document.querySelectorAll("#board input");
const board = Array.from(cells, (el) => {
  const v = el.value.trim();
  return v >= "1" && v <= "9" ? Number(v) : 0;
});

// reporting (Python calls the same two functions JavaScript uses)
window.SudokuApp.applySolution("534678912…", 3.1, "Python · PyScript");
window.SudokuApp.showError("invalid", "0,1");        // conflicting cell indices
window.SudokuApp.showError("unsolvable", "");
window.SudokuApp.showError("multiple", "<solution>|<ms>");
```

Keeping rendering in JavaScript means **both engines produce identical pixels**: Python
only computes, it never writes the DOM. That is why swapping engines is invisible to the
user apart from the badge.

| Element id | Purpose |
|---|---|
| `#board` | 9×9 grid, 81 inputs |
| `#status` | `aria-live` status line, `data-tone` = idle/ok/warn/error |
| `#engine`, `#engine-label` | engine badge, `data-state` = loading/ready/fallback |
| `#scan-dialog` and children | the capture modal |
| `#scan-warp` | canvas preview of the rectified grid + recognised digits |
| `#scan-progress` | scan-stage messages, `data-tone` = warn/error |

### 4.3 Python engine

Runs inside a Pyodide worker orchestrated by PyScript. It is ~150 lines, standard library
only, and is embedded in `index.html` so the page has no extra fetch and works from
`file://`.

**Algorithm** — depth-first backtracking with two accelerators borrowed from
bitboard chess:

1. **Bitmask bookkeeping.** `rows[r]`, `cols[c]`, `boxes[b]` are integers whose bit `n`
   is set when digit `n` is used in that unit. "Which digits may go at cell i?" becomes
   one OR, one NOT and one AND against `0x3FE` (bits 1–9). No inner loops.
2. **MRV (minimum remaining values).** Instead of scanning cells in order, each node
   picks the empty cell with the fewest candidates, so contradictions surface earlier.
3. **Solution counting, capped at two.** The search stops at the first solution and keeps
   going only to prove uniqueness. This lets the UI say *"this grid has more than one
   solution"* instead of silently printing one of them.
4. **Validation first.** Repeated digits are detected with sets before any search, and the
   offending cell indices are returned so the UI can highlight exactly those cells.

```python
def search():
    if len(solutions) >= limit: return True
    best, best_free, best_count = -1, 0, 10
    for i in range(81):
        if cells[i]: continue
        row, col = divmod(i, 9)
        free = ~(rows[row] | cols[col] | boxes[BOX_OF[i]]) & ALL
        n = bin(free).count("1")
        if n < best_count:
            best, best_free, best_count = i, free, n
    ...
```

Wiring: `@when("click", "#solve-btn")` registers the handler; on boot the script sets
`window.sudokuPyReady = true`, which flips `js/app.js` from fallback mode to Python mode
and updates the badge. Timing comes from `time.perf_counter()` around the search only.

### 4.4 JavaScript fallback engine

`js/core.js` implements the same validation and the same bitmask+MRV search, capped at two
solutions, so the page degrades instead of breaking when:

* the PyScript CDN is unreachable or blocked by a corporate proxy,
* Pyodide fails to compile (old browsers, no WASM),
* the user clicks Solve before the ~15 MB runtime has finished booting.

Selection is a single flag check at click time — no timers, no double handling:

```js
function onSolveClick() {
  if (window.sudokuPyReady) return;   // the Python handler owns the click
  solveWithFallback();
}
```

`test/solver.test.cjs` asserts the two engines agree on the classic puzzle and on the
error cases.

### 4.5 Vision pipeline

`js/vision.js` is dependency-free and works on typed arrays. The only browser-specific
code is `imageToGray()` (a canvas `drawImage` + `getImageData`); everything after that is
pure maths, which is why `test/accuracy.cjs` can run the identical pipeline in Node.

```mermaid
flowchart LR
    A["HTMLImageElement<br/>HTMLVideoElement<br/>ImageBitmap · canvas"] -->|"canvas drawImage<br/>scale ≤ 1000 px<br/>ITU-R 601 luma"| B["gray<br/>Float32Array w×h"]
    B -->|"boxDownscale ≤ 480 px"| C["detect plane"]
    C -->|"adaptiveThreshold<br/>integral image, r ≈ min/32, C = 10"| D["ink mask<br/>Uint8Array 0/1"]
    D -->|"labelComponents<br/>8-connected flood fill"| E["components + bboxes"]
    E -->|"largest square-ish blob<br/>extremeCorners → orderQuad → quadScore"| F["quad<br/>4 points in source px"]
    F -->|"squareToQuad: 8×8 linear solve"| G["homography H<br/>Float64Array(9)"]
    G -->|"warpToSquare<br/>inverse map + bilinear"| H["warped grid<br/>Float32Array 600×600"]
    H -->|"gridBounds<br/>Otsu + projections"| I["tight grid bbox"]
    I -->|"snapLines 10+10<br/>blendLines"| J["colLines[10] · rowLines[10]"]
    J -->|"cellBoxes"| K["81 cell boxes"]
    K -->|"normalizeCell<br/>13 % margin · Otsu · ink bbox<br/>→ 20×20 → 28×28 · centroid"| L["feature vector<br/>Float32Array(784)"]
    L -->|"classify()"| M["class 0–9<br/>+ probability"]
```

#### Coordinate spaces

```
 source photo (≤1000 px)                        detection plane (≤480 px)
 ┌──────────────────────────────┐               ┌────────────────────┐
 │    ┌───────────┐             │  boxDownscale │   ┌─────────┐      │
 │    │  grid     │  quad       │ ────────────► │   │  grid   │ quad │
 │    └───────────┘             │   (×0.48)     │   └─────────┘      │
 └──────────────────────────────┘               └────────────────────┘
              │                                            │
              │            quad scaled back (÷0.48)  ◄────┘
              ▼
   homography: square(600×600) → quad
              ▼
 ┌──────────────────────┐   gridBounds + snapLines   ┌────────────────────┐
 │  warped 600 × 600    │ ─────────────────────────► │ 81 boxes of ~66 px │
 └──────────────────────┘                            └────────────────────┘
```

#### Stage details

| Stage | Function | Key idea |
|---|---|---|
| Grayscale | `imageToGray` | `0.299R + 0.587G + 0.114B`, longest side capped at 1000 px — enough resolution for 9 cells, small enough to stay fast |
| Binarise | `adaptiveThreshold` | Local mean via a summed-area table (`O(1)` per pixel), `ink = pixel < mean − C`. Survives shadows and phone-flash hotspots that would defeat a global threshold |
| Blobs | `labelComponents` | Iterative 8-connected flood fill with an explicit stack (no recursion limits), returning per-blob area + bbox |
| Candidate | `quadScore` | A Sudoku is a square-ish quadrilateral: opposite sides within 0.55×, short/long ≥ 0.45, shorter side ≥ 25 % of the frame. The largest passing blob wins |
| Corners | `extremeCorners`, `orderQuad` | Convex quads have exactly four extremes of `x+y` and `x−y`; sort by angle around the centroid and rotate so the top-left comes first |
| Rectify | `squareToQuad`, `warpToSquare` | Classic DLT: 4 correspondences → 8 linear equations → `3×3` homography, solved by Gaussian elimination with partial pivoting; then an **inverse** warp with bilinear sampling |
| Grid bounds | `gridBounds` | Otsu on the warped square, then trim rows/columns with almost no ink — the grid does not necessarily fill the warped canvas |
| Line snapping | `snapLines`, `blendLines` | For each of the 10 expected lines, search ±25 % of a cell for the darkest row/column. A snap is only accepted when it is ≥ 8 grey levels darker than its neighbourhood **and** within a quarter cell, otherwise the uniform split is kept |
| Cell crop | `normalizeCell` | 13 % margin removes grid lines; Otsu per cell adapts to local print contrast; a cell with a flat histogram or < 1.2 % ink is empty |
| Normalise | `normalizeCell` | Crop to the ink bounding box, scale so the longest side is 20 px, centre in 28×28, then shift by centre of mass. A cell whose ink spans > 96 % of the box is a grid line, not a digit |

#### The feature contract (the subtle part)

The classifier's input is exactly:

* `28 × 28` floats, **row-major**, range `[0, 1]`, where `1` means ink and `0` means paper;
* the digit scaled so `max(width, height) = 20`, centred in the tile;
* then translated by a whole-pixel shift so its **centre of mass** sits at `(13.5, 13.5)`.

`tools/sudoku_ml.py:normalize_cell()` is a line-by-line port of `normalizeCell()`. If the
two ever drift apart the model silently degrades, so they are kept structurally identical
(same Otsu, same integer snapping, same 20 px box, same centroid rule).

> Two mistakes worth remembering, both found by the test harness:
> `normalizeCell` must **integer-snap** the grid lines it is given (typed arrays return
> `undefined` for fractional indices), and the weight matrix must be exported
> **hidden-major** — see §4.6.

### 4.6 Digit classifier

```
  784 (28×28 ink)  ──W1──►  128 ReLU  ──W2──►  10 logits  ──softmax──►  digit + probability
      int8 × float        (per-layer scale)        int8 × float
```

* **Shape**: 784 → 128 → 10 = 102 528 parameters, ~0.2 M multiply-adds per cell,
  ~16 M per board — a few milliseconds.
* **Storage**: int8 with one scale per layer, base64-encoded into `js/model.js`
  (≈ 100 kB). Decoded lazily into `Int8Array`s; `W1` is stored **hidden-major**
  (`[hidden][input]`) so the hot loop walks memory sequentially.
* **Fallback class 0**: the model is trained with an explicit "empty / line bleed" class,
  so a speck of grid line that survives the ink filters is rejected instead of being read
  as a digit.
* **Confidence**: the softmax probability of the winning class. Cells below `0.6` are
  painted amber in the review canvas and marked `uncertain` on the board.

```js
// js/model.js — the entire inference step
for (h = 0; h < 128; h++) {
  let sum = 0;
  for (i = 0; i < 784; i++) sum += W1[h * 784 + i] * x[i];
  hidden[h] = Math.max(0, sum * SCALE1 + B1[h]);
}
```

Measured on 8 print fonts never seen during training (`Times`, `Georgia`, `Tahoma`,
`Trebuchet`, `Consolas`, `Bookman`, `Palatino`, `Century Schoolbook`): **99.92 %** per-cell
accuracy, quantisation costs nothing measurable.

### 4.7 Camera capture

Two paths, because no single one is reliable everywhere:

| Path | API | When it is best |
|---|---|---|
| Photo / picker | `<input type="file" accept="image/*" capture="environment">` | iOS Safari, locked-down browsers, no permissions, `file://` |
| Live preview | `getUserMedia({ video: { facingMode: { ideal: "environment" } } })` | desktop webcams, repeated scans |

Both converge on one function, `recognizePuzzle(source)`, which accepts any drawable
(`HTMLImageElement`, `<video>`, `ImageBitmap`, `<canvas>`). EXIF orientation is applied by
the browser during decode. The capture controller also accepts **clipboard images**
(Ctrl+V) and **drag & drop**.

Camera failures are mapped to human messages: `NotAllowedError` → permission denied (use
the photo button), `NotFoundError` → no camera, `NotReadableError` → camera busy,
missing `navigator.mediaDevices` → insecure context.

### 4.8 Error and fallback matrix

| Situation | Detection | User sees |
|---|---|---|
| PyScript still booting | `window.sudokuPyReady` false | badge "Starting Python runtime…"; Solve uses JS |
| PyScript never loads | 25 s timeout / CDN error | badge "JavaScript engine · Python did not load" |
| No grid in the photo | no component passes `quadScore` | "Could not find a Sudoku grid…" and the capture UI stays open |
| Grid runs out of frame | component touches the frame edge | result shown with a warning that the grid may be cut off; cells to check are amber |
| Duplicate clues | `conflicts()` before solving | offending cells painted red, count in the status line |
| No solution | search returns 0 | "No solution exists. One of the clues must be wrong." |
| Several solutions | search returns 2 | one solution shown + warning |
| Empty board | all zeros | "The board is empty — add at least one clue first." |
| Low-confidence digits | `conf < 0.6` | amber cells + "check those before solving" |

### 4.9 Performance budget

| Step | Typical | Notes |
|---|---|---|
| Grayscale + resize | 8–15 ms | one canvas pass, ≤ 1000 px |
| Threshold + components | 10–20 ms | at ≤ 480 px |
| Warp to 600×600 | 5–10 ms | 360 k bilinear samples |
| 81 cells + inference | 25–40 ms | ~16 M MACs total |
| **Recognition total** | **~60–120 ms** | measured 123 ms mean over 15 photos (Node, desktop CPU); phones are roughly 2–3× slower |
| Python runtime boot | ~3–8 s once | 15 MB WASM, cached by the browser afterwards |
| Solve (Python or JS) | < 5 ms | bitmask + MRV; the hard test puzzle is sub-millisecond |

---

## 5. Testing

```bash
# 1. solver + validation unit tests (14 checks, no dependencies)
node test/solver.test.cjs

# 2. end-to-end recognition accuracy over synthetic photos
python tools/make_test_pages.py --hard   # regenerate the photo corpus
python tools/dump_gray.py                # decode to raw grayscale
node test/accuracy.cjs                   # runs js/vision.js + js/model.js

# 3. the real page, in a real browser (headless Chrome + CDP)
#    (start a server on :8765 and Chrome with --remote-debugging-port=9222 first)
node test/cdp-check.cjs "http://127.0.0.1:8765/index.html?p=…&solve=1" shot.png <expected-solution>
```

`test/accuracy.cjs` prints a per-photo report and exits non-zero unless **every
photograph that frames the whole grid is read exactly**. Current results:

| Corpus | Result |
|---|---|
| 16 synthetic "photos" (perspective, blur, noise, lighting, 3 font sets) | 14/14 in-frame photos **exactly** right (all 81 cells), including the bundled demo photo |
| 2 photos with the grid cut off by the frame | flagged `clipped` and reported to the user instead of guessed |
| Mean recognition time | 138 ms per photo (Node, desktop CPU); 550 ms in headless Chrome including canvas decode |
| Classifier, unseen fonts | 99.92 % |

Last headless-Chrome run of the real page (`test/cdp-check.cjs`):

```
boot   : pythonReady=true, 81 cells, badge "Python engine ready · PyScript" (16 s cold)
solve  : board == expected solution, "Solved … in 8.9 ms — Python · PyScript"
scan   : "Read 30 clues in 550 ms", board == the puzzle, 0 uncertain, 0 conflicts
```

`test/runner.html` runs the same corpus in a browser (open it from a local server) and
renders each rectified grid, which is handy when tuning the CV parameters.
`test/app-smoke.html` drives the whole app inside an iframe for a `--dump-dom` run.

---

## 6. Training the classifier

```bash
python tools/train_model.py --per-class 2500 --epochs 14   # ~5 min on a laptop CPU
python tools/train_model.py --export-only                  # re-export from the checkpoint
```

* **Data**: no external dataset. `tools/sudoku_ml.py` renders 22 606 synthetic cells from
  64 system fonts, then degrades them like a phone photo: ±8° rotation, shear, scale
  jitter, 0.5–3 px blur, Gaussian noise, lighting gradients, dust, and grid lines bleeding
  into the crop. The empty class is generated from a dedicated "hard empty" renderer
  (dust + line bleed) so the model learns to reject it.
* **Split**: by *font* — 8 ordinary print faces are removed from training entirely, so the
  reported accuracy is on typefaces the model has never seen.
* **Optimiser**: Adam, lr 1e-3, batch 256, 14 epochs, L2 1e-5.
* **Export**: per-layer int8 quantisation, re-scored after quantisation (99.92 % → 99.92 %),
  then `js/model.js` is regenerated together with `tools/metrics.json` and
  `tools/model.npz` (the float checkpoint).

---

## 7. Limitations

* **Handwritten digits are not supported** — the model is trained on print typefaces.
* **The whole grid must be in frame.** If the border is cropped the geometry cannot be
  recovered; the app detects that case and warns rather than inventing a board.
* **Very low resolution** (under ~40 px per cell) or heavy motion blur will drop cells to
  "uncertain" — correct them by hand; that is what the amber highlighting is for.
* **Live camera needs a secure context** (`https://` or `localhost`). The photo button
  always works.
* **PyScript needs the network on first load** for `core.js` and Pyodide. After the first
  load the browser cache usually serves them; for a fully offline page use the
  [offline PyScript bundle](https://pyscript.net/releases/2026.7.3/) and the JavaScript
  fallback solver keeps working in the meantime.

---

## 8. Repository layout

```
index.html                  page + inline Python engine
css/style.css               styles
js/core.js                  validation + solver (JS fallback)
js/model.js                 generated int8 classifier
js/vision.js                camera computer vision
js/app.js                   board controller
js/scan.js                  capture + review UI
assets/demo-puzzle.jpg      bundled demo photo
test/solver.test.cjs        solver unit tests
test/accuracy.cjs           recognition accuracy gate (Node)
test/cdp-check.cjs          real-browser end-to-end check (CDP)
test/runner.html            in-browser corpus runner
test/app-smoke.html         iframe smoke test for --dump-dom runs
test/manifest.json          corpus ground truth
test/images/*.jpg           synthetic photos
tools/sudoku_ml.py          cell renderer + Python port of normalizeCell
tools/train_model.py        trainer + exporter
tools/make_test_pages.py    synthetic photo generator
tools/dump_gray.py          grayscale dumper for the Node harness
tools/metrics.json          last training metrics
tools/model.npz             float checkpoint of the classifier
```

---

## 9. Credits

* The backtracking approach follows the
  [Computerphile Sudoku video](https://www.youtube.com/watch?v=G_UYXzGuqvM) used by the
  original project — the modern version adds bitmasks, MRV, and solution counting.
* [PyScript](https://pyscript.net) for Python in the browser.
* Computer vision and the classifier are original work in this repository; no third-party
  CV libraries are used.

No licence file was present in the original repository; add one if you plan to redistribute.
