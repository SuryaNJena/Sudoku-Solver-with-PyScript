/*
 * Sudoku vision: turn a photograph into 81 digits, entirely on the device.
 *
 * Pipeline:  grayscale -> adaptive threshold -> connected components ->
 *            largest grid quad -> perspective warp -> grid-line snapping ->
 *            81 normalised 28x28 cell images -> tiny neural net (js/model.js)
 *
 * No network calls, no OpenCV, no WebAssembly: plain JS over typed arrays.
 * Everything that touches <canvas> is isolated at the top; the maths below is
 * pure and can be unit-tested with plain arrays.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.SudokuVision = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var WORK_MAX = 1000; // longest side used for the actual warp
  var DETECT_MAX = 480; // longest side used for grid detection
  var WARP_SIZE = 600; // warped grid canvas (each cell is WARP_SIZE / 9 px)
  var FEAT = 28; // classifier input is FEAT x FEAT
  var DIGIT_BOX = 20; // digits are normalised into a 20x20 box inside FEAT

  /* ------------------------------------------------------------------ *
   * Canvas helpers (the only browser-specific part)
   * ------------------------------------------------------------------ */

  function sourceSize(src) {
    return {
      w: src.videoWidth || src.naturalWidth || src.width || 0,
      h: src.videoHeight || src.naturalHeight || src.height || 0,
    };
  }

  /** Draw any drawable source into an offscreen canvas at <= maxDim. */
  function drawScaled(src, maxDim) {
    var dim = sourceSize(src);
    if (!dim.w || !dim.h) throw new Error("Image has no pixels");
    var scale = Math.min(1, maxDim / Math.max(dim.w, dim.h));
    var w = Math.max(1, Math.round(dim.w * scale));
    var h = Math.max(1, Math.round(dim.h * scale));

    var canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    var ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, 0, 0, w, h);
    return { canvas: canvas, ctx: ctx, w: w, h: h };
  }

  /** Convert a drawable source into a float grayscale plane. */
  function imageToGray(src, maxDim) {
    maxDim = maxDim || WORK_MAX;
    var shot = drawScaled(src, maxDim);
    var data = shot.ctx.getImageData(0, 0, shot.w, shot.h).data;
    var n = shot.w * shot.h;
    var gray = new Float32Array(n);
    for (var i = 0, p = 0; i < n; i++, p += 4) {
      gray[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    }
    return { gray: gray, width: shot.w, height: shot.h };
  }

  /* ------------------------------------------------------------------ *
   * Basic image maths
   * ------------------------------------------------------------------ */

  /** Box-average downscale (keeps thin grid lines visible). */
  function boxDownscale(gray, w, h, maxDim) {
    var scale = Math.min(1, maxDim / Math.max(w, h));
    if (scale >= 0.999) return { gray: gray, width: w, height: h };
    var dw = Math.max(1, Math.round(w * scale));
    var dh = Math.max(1, Math.round(h * scale));
    var out = new Float32Array(dw * dh);
    var fx = w / dw;
    var fy = h / dh;
    for (var y = 0; y < dh; y++) {
      var y0 = Math.floor(y * fy);
      var y1 = Math.max(y0 + 1, Math.floor((y + 1) * fy));
      for (var x = 0; x < dw; x++) {
        var x0 = Math.floor(x * fx);
        var x1 = Math.max(x0 + 1, Math.floor((x + 1) * fx));
        var sum = 0;
        var count = 0;
        for (var yy = y0; yy < y1; yy++) {
          var row = yy * w;
          for (var xx = x0; xx < x1; xx++) {
            sum += gray[row + xx];
            count++;
          }
        }
        out[y * dw + x] = sum / count;
      }
    }
    return { gray: out, width: dw, height: dh };
  }

  function integralImage(gray, w, h) {
    var iw = w + 1;
    var I = new Float64Array(iw * (h + 1));
    for (var y = 0; y < h; y++) {
      var rowSum = 0;
      var base = (y + 1) * iw;
      var prev = y * iw;
      for (var x = 0; x < w; x++) {
        rowSum += gray[y * w + x];
        I[base + x + 1] = I[prev + x + 1] + rowSum;
      }
    }
    return I;
  }

  /**
   * Adaptive (local mean) threshold, like OpenCV's ADAPTIVE_THRESH_MEAN_C.
   * Returns a Uint8Array where 1 means "ink" (darker than its surroundings).
   */
  function adaptiveThreshold(gray, w, h, radius, C) {
    radius = Math.max(2, radius || Math.round(Math.min(w, h) / 32));
    C = C === undefined ? 10 : C;
    var I = integralImage(gray, w, h);
    var iw = w + 1;
    var out = new Uint8Array(w * h);
    for (var y = 0; y < h; y++) {
      var y0 = Math.max(0, y - radius);
      var y1 = Math.min(h - 1, y + radius);
      for (var x = 0; x < w; x++) {
        var x0 = Math.max(0, x - radius);
        var x1 = Math.min(w - 1, x + radius);
        var area = (x1 - x0 + 1) * (y1 - y0 + 1);
        var sum =
          I[(y1 + 1) * iw + (x1 + 1)] -
          I[y0 * iw + (x1 + 1)] -
          I[(y1 + 1) * iw + x0] +
          I[y0 * iw + x0];
        out[y * w + x] = gray[y * w + x] * area < sum - C * area ? 1 : 0;
      }
    }
    return out;
  }

  /** 8-connected flood fill; returns labels (-1 = unlabelled) and stats. */
  function labelComponents(bin, w, h, minPixels) {
    var n = w * h;
    var labels = new Int32Array(n).fill(-1);
    var stack = new Int32Array(n);
    var comps = [];
    var next = 0;

    for (var seed = 0; seed < n; seed++) {
      if (!bin[seed] || labels[seed] !== -1) continue;
      var label = next++;
      var sp = 0;
      stack[sp++] = seed;
      labels[seed] = label;
      var count = 0;
      var x0 = w;
      var y0 = h;
      var x1 = 0;
      var y1 = 0;
      while (sp > 0) {
        var idx = stack[--sp];
        var px = idx % w;
        var py = (idx - px) / w;
        count++;
        if (px < x0) x0 = px;
        if (px > x1) x1 = px;
        if (py < y0) y0 = py;
        if (py > y1) y1 = py;
        for (var dy = -1; dy <= 1; dy++) {
          var ny = py + dy;
          if (ny < 0 || ny >= h) continue;
          for (var dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            var nx = px + dx;
            if (nx < 0 || nx >= w) continue;
            var ni = ny * w + nx;
            if (bin[ni] && labels[ni] === -1) {
              labels[ni] = label;
              stack[sp++] = ni;
            }
          }
        }
      }
      if (count >= minPixels) {
        comps.push({ label: label, count: count, x0: x0, y0: y0, x1: x1, y1: y1 });
      }
    }
    return { labels: labels, comps: comps };
  }

  /** Four extreme points (min/max of x+y and x-y) of one labelled component. */
  function extremeCorners(labels, w, h, comp) {
    var mins = Infinity;
    var maxs = -Infinity;
    var mind = Infinity;
    var maxd = -Infinity;
    var pMinS = null;
    var pMaxS = null;
    var pMinD = null;
    var pMaxD = null;
    var label = comp.label;
    for (var y = comp.y0; y <= comp.y1; y++) {
      var row = y * w;
      for (var x = comp.x0; x <= comp.x1; x++) {
        if (labels[row + x] !== label) continue;
        var s = x + y;
        var d = x - y;
        if (s < mins) { mins = s; pMinS = { x: x, y: y }; }
        if (s > maxs) { maxs = s; pMaxS = { x: x, y: y }; }
        if (d < mind) { mind = d; pMinD = { x: x, y: y }; }
        if (d > maxd) { maxd = d; pMaxD = { x: x, y: y }; }
      }
    }
    if (!pMinS) return null;
    return [pMinS, pMaxS, pMinD, pMaxD];
  }

  /** Order 4 arbitrary points as top-left, top-right, bottom-right, bottom-left. */
  function orderQuad(points) {
    var cx = 0;
    var cy = 0;
    var i;
    for (i = 0; i < 4; i++) {
      cx += points[i].x;
      cy += points[i].y;
    }
    cx /= 4;
    cy /= 4;
    var sorted = points.slice().sort(function (a, b) {
      return Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx);
    });
    // In screen coordinates (y down) an increasing angle is clockwise.
    var start = 0;
    var best = Infinity;
    for (i = 0; i < 4; i++) {
      var key = sorted[i].x + sorted[i].y;
      if (key < best) {
        best = key;
        start = i;
      }
    }
    return [
      sorted[start % 4],
      sorted[(start + 1) % 4],
      sorted[(start + 2) % 4],
      sorted[(start + 3) % 4],
    ];
  }

  function dist(a, b) {
    var dx = a.x - b.x;
    var dy = a.y - b.y;
    return Math.sqrt(dx * dx + dy * dy);
  }

  function quadScore(q, w, h) {
    var top = dist(q[0], q[1]);
    var right = dist(q[1], q[2]);
    var bottom = dist(q[2], q[3]);
    var left = dist(q[3], q[0]);
    if (top < 1 || right < 1 || bottom < 1 || left < 1) return -1;

    // Opposite sides should be comparable: a rough perspective sanity check.
    var ratioH = Math.min(top, bottom) / Math.max(top, bottom);
    var ratioV = Math.min(left, right) / Math.max(left, right);
    if (ratioH < 0.55 || ratioV < 0.55) return -1;

    var shortSide = Math.min(top, right, bottom, left);
    var longSide = Math.max(top, right, bottom, left);
    if (shortSide / longSide < 0.45) return -1; // very skewed, not a sudoku
    if (shortSide < 0.25 * Math.min(w, h)) return -1; // too small to read

    // Area via the shoelace formula (in pixels).
    var area = 0;
    for (var i = 0; i < 4; i++) {
      var a = q[i];
      var b = q[(i + 1) % 4];
      area += a.x * b.y - b.x * a.y;
    }
    area = Math.abs(area) / 2;
    var squareness = Math.min(top, right, bottom, left) / Math.max(top, right, bottom, left);
    return area * squareness;
  }

  /* ------------------------------------------------------------------ *
   * Perspective transform
   * ------------------------------------------------------------------ */

  /** Solve an NxN linear system with partial pivoting (A is Nx(N+1)). */
  function solveLinear(A, n) {
    for (var col = 0; col < n; col++) {
      var pivot = col;
      for (var r = col + 1; r < n; r++) {
        if (Math.abs(A[r * (n + 1) + col]) > Math.abs(A[pivot * (n + 1) + col])) pivot = r;
      }
      if (Math.abs(A[pivot * (n + 1) + col]) < 1e-10) return null;
      if (pivot !== col) {
        for (var k = col; k <= n; k++) {
          var tmp = A[col * (n + 1) + k];
          A[col * (n + 1) + k] = A[pivot * (n + 1) + k];
          A[pivot * (n + 1) + k] = tmp;
        }
      }
      var div = A[col * (n + 1) + col];
      for (var j = col; j <= n; j++) A[col * (n + 1) + j] /= div;
      for (var rr = 0; rr < n; rr++) {
        if (rr === col) continue;
        var factor = A[rr * (n + 1) + col];
        if (!factor) continue;
        for (var cc = col; cc <= n; cc++) {
          A[rr * (n + 1) + cc] -= factor * A[col * (n + 1) + cc];
        }
      }
    }
    var x = new Float64Array(n);
    for (var i = 0; i < n; i++) x[i] = A[i * (n + 1) + n];
    return x;
  }

  /**
   * Homography mapping the canonical square (0,0)-(size,size) onto `quad`.
   * The result maps destination pixels back into source coordinates, which is
   * exactly what an inverse warp needs.
   */
  function squareToQuad(quad, size) {
    var src = [
      { x: 0, y: 0 },
      { x: size, y: 0 },
      { x: size, y: size },
      { x: 0, y: size },
    ];
    var A = new Float64Array(8 * 9);
    for (var i = 0; i < 4; i++) {
      var x = src[i].x;
      var y = src[i].y;
      var u = quad[i].x;
      var v = quad[i].y;
      var r0 = i * 2;
      var r1 = i * 2 + 1;
      A[r0 * 9 + 0] = x; A[r0 * 9 + 1] = y; A[r0 * 9 + 2] = 1;
      A[r0 * 9 + 6] = -x * u; A[r0 * 9 + 7] = -y * u; A[r0 * 9 + 8] = u;
      A[r1 * 9 + 3] = x; A[r1 * 9 + 4] = y; A[r1 * 9 + 5] = 1;
      A[r1 * 9 + 6] = -x * v; A[r1 * 9 + 7] = -y * v; A[r1 * 9 + 8] = v;
    }
    var h = solveLinear(A, 8);
    if (!h) return null;
    return new Float64Array([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1]);
  }

  function sampleBilinear(gray, w, h, x, y) {
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x > w - 1) x = w - 1;
    if (y > h - 1) y = h - 1;
    var x0 = Math.floor(x);
    var y0 = Math.floor(y);
    var x1 = Math.min(w - 1, x0 + 1);
    var y1 = Math.min(h - 1, y0 + 1);
    var fx = x - x0;
    var fy = y - y0;
    var a = gray[y0 * w + x0];
    var b = gray[y0 * w + x1];
    var c = gray[y1 * w + x0];
    var d = gray[y1 * w + x1];
    return (
      a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy
    );
  }

  function warpToSquare(gray, w, h, H, size) {
    var out = new Float32Array(size * size);
    for (var y = 0; y < size; y++) {
      var dy = y + 0.5;
      for (var x = 0; x < size; x++) {
        var dx = x + 0.5;
        var den = H[6] * dx + H[7] * dy + H[8];
        var sx = (H[0] * dx + H[1] * dy + H[2]) / den;
        var sy = (H[3] * dx + H[4] * dy + H[5]) / den;
        out[y * size + x] = sampleBilinear(gray, w, h, sx, sy);
      }
    }
    return out;
  }

  /* ------------------------------------------------------------------ *
   * Cell segmentation
   * ------------------------------------------------------------------ */

  function otsu(hist, total) {
    var sum = 0;
    var i;
    for (i = 0; i < 256; i++) sum += i * hist[i];
    var sumB = 0;
    var wB = 0;
    var best = -1;
    var threshold = 127;
    for (var t = 0; t < 256; t++) {
      wB += hist[t];
      if (!wB) continue;
      var wF = total - wB;
      if (!wF) break;
      sumB += t * hist[t];
      var mB = sumB / wB;
      var mF = (sum - sumB) / wF;
      var between = wB * wF * (mB - mF) * (mB - mF);
      if (between > best) {
        best = between;
        threshold = t;
      }
    }
    return threshold;
  }

  /** Otsu threshold of a rectangular region, plus its value range. */
  function regionStats(gray, w, x0, y0, x1, y1) {
    var hist = new Float64Array(256);
    var total = 0;
    var min = 255;
    var max = 0;
    for (var y = y0; y < y1; y++) {
      var row = y * w;
      for (var x = x0; x < x1; x++) {
        var v = gray[row + x];
        if (v < min) min = v;
        if (v > max) max = v;
        hist[Math.max(0, Math.min(255, Math.round(v)))]++;
        total++;
      }
    }
    return { hist: hist, total: total, min: min, max: max, threshold: otsu(hist, total) };
  }

  /** Bilinear resize of a rectangular crop into a new float plane. */
  function resizeRegion(gray, w, h, x0, y0, x1, y1, dw, dh) {
    var sw = x1 - x0;
    var sh = y1 - y0;
    var out = new Float32Array(dw * dh);
    for (var y = 0; y < dh; y++) {
      var sy = y0 + ((y + 0.5) * sh) / dh - 0.5;
      for (var x = 0; x < dw; x++) {
        var sx = x0 + ((x + 0.5) * sw) / dw - 0.5;
        out[y * dw + x] = sampleBilinear(gray, w, h, sx, sy);
      }
    }
    return out;
  }

  /**
   * Normalise one cell into a FEAT x FEAT "ink" image, MNIST style:
   * threshold, crop to the digit, scale into DIGIT_BOX, centre by mass.
   *
   * `box` may hold fractional grid-line positions, so every index is snapped
   * to a whole pixel: typed arrays return undefined for fractional indices.
   *
   * @returns {null|{feat:Float32Array, ink:number, span:number}}
   */
  function normalizeCell(gray, size, box, margin) {
    margin = margin === undefined ? 0.12 : margin;
    var bw = box[2] - box[0];
    var bh = box[3] - box[1];
    var mx = Math.round(bw * margin);
    var my = Math.round(bh * margin);
    var x0 = Math.max(0, Math.ceil(box[0] + mx));
    var y0 = Math.max(0, Math.ceil(box[1] + my));
    var x1 = Math.min(size, Math.floor(box[2] - mx));
    var y1 = Math.min(size, Math.floor(box[3] - my));
    if (x1 - x0 < 8 || y1 - y0 < 8) return null;

    var stats = regionStats(gray, size, x0, y0, x1, y1);
    if (stats.max - stats.min < 45) return null; // flat cell: nothing printed

    var threshold = stats.threshold;
    // Keep the threshold away from the extremes so noise cannot explode.
    if (threshold < stats.min + 8) threshold = stats.min + 8;
    if (threshold > stats.max - 8) threshold = stats.max - 8;

    var ink = 0;
    var ix0 = x1;
    var iy0 = y1;
    var ix1 = x0;
    var iy1 = y0;
    for (var y = y0; y < y1; y++) {
      var row = y * size;
      for (var x = x0; x < x1; x++) {
        if (gray[row + x] < threshold) {
          ink++;
          if (x < ix0) ix0 = x;
          if (x > ix1) ix1 = x;
          if (y < iy0) iy0 = y;
          if (y > iy1) iy1 = y;
        }
      }
    }
    if (ink === 0) return null;

    var area = (x1 - x0) * (y1 - y0);
    var inkRatio = ink / area;
    var digitW = ix1 - ix0 + 1;
    var digitH = iy1 - iy0 + 1;
    var span = Math.max(digitW / (x1 - x0), digitH / (y1 - y0));

    if (inkRatio < 0.012) return null; // dust
    if (span > 0.96) return null; // straight grid line, not a digit

    // Scale the digit so its longest side fills DIGIT_BOX.
    var scale = DIGIT_BOX / Math.max(digitW, digitH);
    var dw = Math.max(1, Math.min(DIGIT_BOX, Math.round(digitW * scale)));
    var dh = Math.max(1, Math.min(DIGIT_BOX, Math.round(digitH * scale)));

    var patch = resizeRegion(gray, size, size, ix0, iy0, ix1 + 1, iy1 + 1, dw, dh);
    var feat = new Float32Array(FEAT * FEAT);
    var ox = Math.floor((FEAT - dw) / 2);
    var oy = Math.floor((FEAT - dh) / 2);
    var mass = 0;
    var cx = 0;
    var cy = 0;
    for (var py = 0; py < dh; py++) {
      for (var px = 0; px < dw; px++) {
        // "inkness": dark pixels become 1, paper becomes 0, antialiased stay grey
        var v = 1 - (patch[py * dw + px] - stats.min) / (threshold - stats.min + 1e-6);
        v = Math.max(0, Math.min(1, v));
        var tx = ox + px;
        var ty = oy + py;
        if (tx < 0 || ty < 0 || tx >= FEAT || ty >= FEAT) continue;
        feat[ty * FEAT + tx] = v;
        mass += v;
        cx += v * tx;
        cy += v * ty;
      }
    }
    if (mass < 1) return null;

    // Centre of mass to the middle of the tile (small integer shift, exactly
    // the same normalisation used while training the classifier).
    cx /= mass;
    cy /= mass;
    var shiftX = Math.round(FEAT / 2 - 0.5 - cx);
    var shiftY = Math.round(FEAT / 2 - 0.5 - cy);
    if (shiftX || shiftY) feat = shiftPlane(feat, FEAT, shiftX, shiftY);

    return { feat: feat, ink: inkRatio, span: span };
  }

  function shiftPlane(feat, size, dx, dy) {
    var out = new Float32Array(size * size);
    for (var y = 0; y < size; y++) {
      var sy = y - dy;
      if (sy < 0 || sy >= size) continue;
      for (var x = 0; x < size; x++) {
        var sx = x - dx;
        if (sx < 0 || sx >= size) continue;
        out[y * size + x] = feat[sy * size + sx];
      }
    }
    return out;
  }

  /** Tight bounding box of the printed grid inside the warped square. */
  function gridBounds(warped, size) {
    var threshold = otsu(histogram(warped), size * size);
    var rows = new Int32Array(size);
    var cols = new Int32Array(size);
    var y;
    var x;
    for (y = 0; y < size; y++) {
      for (x = 0; x < size; x++) {
        if (warped[y * size + x] < threshold) {
          rows[y]++;
          cols[x]++;
        }
      }
    }
    var minRow = Math.max(3, Math.round(size * 0.02));
    var top = 0;
    var bottom = size - 1;
    var left = 0;
    var right = size - 1;
    while (top < size && rows[top] < minRow) top++;
    while (bottom > top && rows[bottom] < minRow) bottom--;
    while (left < size && cols[left] < minRow) left++;
    while (right > left && cols[right] < minRow) right--;

    if (bottom - top < size * 0.5 || right - left < size * 0.5) {
      return { x0: 0, y0: 0, x1: size - 1, y1: size - 1 };
    }
    return { x0: left, y0: top, x1: right, y1: bottom };
  }

  function histogram(gray) {
    var hist = new Float64Array(256);
    for (var i = 0; i < gray.length; i++) {
      hist[Math.max(0, Math.min(255, Math.round(gray[i])))]++;
    }
    return hist;
  }

  /**
   * Snap ten evenly spaced grid lines to the darkest columns/rows around them.
   *
   * Each line is only accepted when it is clearly darker than its
   * neighbourhood, otherwise the expected (uniform) position wins. Reporting the
   * contrast lets blendLines() decide.
   */
  function snapLines(warped, size, bounds, horizontal) {
    var start = horizontal ? bounds.y0 : bounds.x0;
    var end = horizontal ? bounds.y1 : bounds.x1;
    var span = horizontal ? bounds.x1 - bounds.x0 + 1 : bounds.y1 - bounds.y0 + 1;
    var step = (end - start) / 9;
    var radius = Math.max(2, Math.round(step * 0.25));
    var out = [];

    for (var k = 0; k <= 9; k++) {
      var expected = start + k * step;
      var lo = Math.max(start, Math.round(expected - radius));
      var hi = Math.min(end, Math.round(expected + radius));
      var bestPos = Math.round(expected);
      var bestVal = Infinity;
      var sum = 0;
      var count = 0;

      for (var p = lo; p <= hi; p++) {
        var total = 0;
        if (horizontal) {
          for (var x = bounds.x0; x <= bounds.x1; x++) total += warped[p * size + x];
        } else {
          for (var y = bounds.y0; y <= bounds.y1; y++) total += warped[y * size + p];
        }
        var mean = total / span;
        if (mean < bestVal) {
          bestVal = mean;
          bestPos = p;
        }
        sum += mean;
        count++;
      }

      var background = sum / Math.max(1, count);
      out.push({ pos: bestPos, strength: background - bestVal });
    }
    return out;
  }

  /** Build the 81 cell boxes from the (optionally snapped) line positions. */
  function cellBoxes(cols, rows) {
    var boxes = [];
    for (var r = 0; r < 9; r++) {
      for (var c = 0; c < 9; c++) {
        boxes.push([cols[c], rows[r], cols[c + 1], rows[r + 1]]);
      }
    }
    return boxes;
  }

  /* ------------------------------------------------------------------ *
   * Public entry point
   * ------------------------------------------------------------------ */

  /**
   * @param {HTMLImageElement|HTMLCanvasElement|HTMLVideoElement|ImageBitmap} src
   * @param {(feat:Float32Array) => {digit:number, prob:number, probs:Float32Array}} classify
   * @param {{onProgress?: (stage:string)=>void}} [options]
   */
  function recognizePuzzle(src, classify, options) {
    options = options || {};
    var progress = options.onProgress || function () {};
    var t0 = now();

    progress("loading image");
    var work = imageToGray(src, WORK_MAX);
    return recognizeGray(work.gray, work.width, work.height, classify, options, t0);
  }

  /**
   * The pipeline proper: takes an already grayscale plane (0..255 floats).
   * Kept separate from the canvas code so the exact same maths can run in
   * Node tests.
   */
  function recognizeGray(gray, w, h, classify, options, startedAt) {
    options = options || {};
    var progress = options.onProgress || function () {};
    var t0 = typeof startedAt === "number" ? startedAt : now();

    progress("looking for the grid");
    var det = boxDownscale(gray, w, h, DETECT_MAX);
    var bin = adaptiveThreshold(det.gray, det.width, det.height, undefined, 10);
    var labelled = labelComponents(bin, det.width, det.height, 32);

    var minArea = det.width * det.height * 0.04;
    var candidates = labelled.comps
      .filter(function (comp) {
        var bw = comp.x1 - comp.x0 + 1;
        var bh = comp.y1 - comp.y0 + 1;
        if (bw * bh < minArea) return false;
        var aspect = bw / bh;
        return aspect > 0.4 && aspect < 2.5;
      })
      .sort(function (a, b) {
        return (b.x1 - b.x0) * (b.y1 - b.y0) - (a.x1 - a.x0) * (a.y1 - a.y0);
      })
      .slice(0, 6);

    var best = null;
    for (var i = 0; i < candidates.length; i++) {
      var corners = extremeCorners(labelled.labels, det.width, det.height, candidates[i]);
      if (!corners) continue;
      var quad = orderQuad(corners);
      var score = quadScore(quad, det.width, det.height);
      if (score <= 0) continue;
      if (!best || score > best.score) best = { quad: quad, score: score, comp: candidates[i] };
    }

    if (!best) {
      return {
        ok: false,
        reason: "no-grid",
        message: "Could not find a Sudoku grid. Fill the frame with the puzzle and try again.",
        ms: now() - t0,
      };
    }

    // If the grid runs into the edge of the photo, its corners are outside the
    // frame and the geometry cannot be trusted. Say so instead of guessing.
    var margin = 2;
    var clipped =
      best.comp.x0 <= margin ||
      best.comp.y0 <= margin ||
      best.comp.x1 >= det.width - margin - 1 ||
      best.comp.y1 >= det.height - margin - 1;

    // Scale the quad from the detection image up to working resolution.
    var sx = w / det.width;
    var sy = h / det.height;
    var quadWork = best.quad.map(function (p) {
      return { x: p.x * sx, y: p.y * sy };
    });

    // Nudge the corners outwards a little so the outer line is never clipped.
    quadWork = expandQuad(quadWork, 1.02, w, h);

    progress("straightening the grid");
    var H = squareToQuad(quadWork, WARP_SIZE);
    if (!H) {
      return { ok: false, reason: "warp", message: "Could not rectify that grid.", ms: now() - t0 };
    }
    var warped = warpToSquare(gray, w, h, H, WARP_SIZE);

    progress("splitting the cells");
    var bounds = gridBounds(warped, WARP_SIZE);
    var useSnap = bounds.x1 - bounds.x0 > WARP_SIZE * 0.6 && bounds.y1 - bounds.y0 > WARP_SIZE * 0.6;
    var colPos;
    var rowPos;
    if (useSnap) {
      // Snap only when the snapped lines stay close to their expected places.
      var snappedCols = snapLines(warped, WARP_SIZE, bounds, false);
      var snappedRows = snapLines(warped, WARP_SIZE, bounds, true);
      colPos = blendLines(snappedCols, bounds.x0, bounds.x1, WARP_SIZE);
      rowPos = blendLines(snappedRows, bounds.y0, bounds.y1, WARP_SIZE);
    } else {
      colPos = uniformLines(bounds.x0, bounds.x1);
      rowPos = uniformLines(bounds.y0, bounds.y1);
    }

    progress("reading the digits");
    var boxes = cellBoxes(colPos, rowPos);
    var digits = new Int8Array(81);
    var conf = new Float32Array(81);
    var ink = new Float32Array(81);

    for (var idx = 0; idx < 81; idx++) {
      var cell = normalizeCell(warped, WARP_SIZE, boxes[idx], 0.13);
      if (!cell) {
        digits[idx] = 0;
        conf[idx] = 1;
        continue;
      }
      ink[idx] = cell.ink;
      var result = classify ? classify(cell.feat) : null;
      if (!result) {
        digits[idx] = 0;
        conf[idx] = 1;
        continue;
      }
      digits[idx] = result.digit;
      conf[idx] = result.prob;
      if (result.digit === 0) conf[idx] = 1;
    }

    return {
      ok: true,
      reason: "ok",
      clipped: clipped,
      quad: quadWork,
      sourceWidth: w,
      sourceHeight: h,
      warped: warped,
      warpedSize: WARP_SIZE,
      colLines: colPos,
      rowLines: rowPos,
      boxes: boxes,
      digits: digits,
      conf: conf,
      ink: ink,
      ms: now() - t0,
    };
  }

  function uniformLines(start, end) {
    var out = [];
    for (var k = 0; k <= 9; k++) out.push(start + ((end - start) * k) / 9);
    return out;
  }

  function blendLines(snapped, start, end, size) {
    var step = (end - start) / 9;
    var out = [];
    for (var k = 0; k <= 9; k++) {
      var expected = start + k * step;
      var entry = snapped[k];
      // Trust a snapped line only when it is a real dark line and it moved by
      // less than a quarter cell. Otherwise keep the uniform split.
      var strong = entry.strength >= 8;
      var close = Math.abs(entry.pos - expected) <= step * 0.25;
      out.push(strong && close ? (entry.pos + expected) / 2 : expected);
    }
    // Keep the sequence strictly increasing.
    for (var i = 1; i < out.length; i++) {
      if (out[i] <= out[i - 1] + 1) out[i] = out[i - 1] + 1;
    }
    out[0] = Math.max(0, out[0]);
    out[9] = Math.min(size - 1, out[9]);
    return out;
  }

  function expandQuad(quad, factor, w, h) {
    var cx = (quad[0].x + quad[1].x + quad[2].x + quad[3].x) / 4;
    var cy = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) / 4;
    return quad.map(function (p) {
      var x = cx + (p.x - cx) * factor;
      var y = cy + (p.y - cy) * factor;
      return {
        x: Math.max(0, Math.min(w - 1, x)),
        y: Math.max(0, Math.min(h - 1, y)),
      };
    });
  }

  function now() {
    return typeof performance !== "undefined" && performance.now
      ? performance.now()
      : Date.now();
  }

  return {
    WORK_MAX: WORK_MAX,
    DETECT_MAX: DETECT_MAX,
    WARP_SIZE: WARP_SIZE,
    FEAT: FEAT,
    imageToGray: imageToGray,
    boxDownscale: boxDownscale,
    integralImage: integralImage,
    adaptiveThreshold: adaptiveThreshold,
    labelComponents: labelComponents,
    extremeCorners: extremeCorners,
    orderQuad: orderQuad,
    quadScore: quadScore,
    squareToQuad: squareToQuad,
    warpToSquare: warpToSquare,
    sampleBilinear: sampleBilinear,
    otsu: otsu,
    regionStats: regionStats,
    normalizeCell: normalizeCell,
    resizeRegion: resizeRegion,
    gridBounds: gridBounds,
    snapLines: snapLines,
    cellBoxes: cellBoxes,
    recognizePuzzle: recognizePuzzle,
    recognizeGray: recognizeGray,
  };
});
