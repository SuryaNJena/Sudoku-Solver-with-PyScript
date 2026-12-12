"""
Synthetic training data for the on-device digit classifier.

The important part is `normalize_cell()`: it is a line-by-line port of
`normalizeCell()` in js/vision.js, so the features the model is trained on are
byte-for-byte the features the browser will produce.  `tools/check_parity.py`
verifies that by comparing both implementations on the same images.
"""

from __future__ import annotations

import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FEAT = 28
DIGIT_BOX = 20
MARGIN = 0.13
CELL = 67.0  # css size of one cell in the warped grid (WARP_SIZE / 9)

FONT_DIR = r"C:\Windows\Fonts"


# --------------------------------------------------------------------------
# image maths (mirrors js/vision.js)
# --------------------------------------------------------------------------


def _round_half_up(x: float) -> int:
    """JavaScript's Math.round semantics (numpy/Python round to even)."""
    return int(np.floor(x + 0.5))


def otsu(hist: np.ndarray, total: float) -> int:
    total_sum = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0.0
    best = -1.0
    threshold = 127
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (total_sum - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > best:
            best = between
            threshold = t
    return threshold


def region_stats(region: np.ndarray):
    values = np.clip(np.round(region), 0, 255).astype(np.uint8).ravel()
    hist = np.bincount(values, minlength=256).astype(np.float64)
    return {
        "hist": hist,
        "total": float(region.size),
        "min": float(region.min()),
        "max": float(region.max()),
        "threshold": otsu(hist, float(region.size)),
    }


def resize_bilinear(img: np.ndarray, dw: int, dh: int) -> np.ndarray:
    h, w = img.shape
    ys = (np.arange(dh) + 0.5) * h / dh - 0.5
    xs = (np.arange(dw) + 0.5) * w / dw - 0.5
    ys = np.clip(ys, 0, h - 1)
    xs = np.clip(xs, 0, w - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    a = img[np.ix_(y0, x0)]
    b = img[np.ix_(y0, x1)]
    c = img[np.ix_(y1, x0)]
    d = img[np.ix_(y1, x1)]
    return (
        a * (1 - fx) * (1 - fy)
        + b * fx * (1 - fy)
        + c * (1 - fx) * fy
        + d * fx * fy
    )


def shift_plane(feat: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(feat)
    h, w = feat.shape
    for y in range(h):
        sy = y - dy
        if sy < 0 or sy >= h:
            continue
        for x in range(w):
            sx = x - dx
            if sx < 0 or sx >= w:
                continue
            out[y, x] = feat[sy, sx]
    return out


def normalize_cell(img: np.ndarray, margin: float = MARGIN):
    """Port of normalizeCell() from js/vision.js. Returns a (784,) float32 or None."""
    h, w = img.shape
    mx = _round_half_up(w * margin)
    my = _round_half_up(h * margin)
    x0, y0 = max(0, mx), max(0, my)
    x1, y1 = w - mx, h - my
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None

    region = img[y0:y1, x0:x1]
    stats = region_stats(region)
    if stats["max"] - stats["min"] < 45:
        return None

    threshold = stats["threshold"]
    if threshold < stats["min"] + 8:
        threshold = stats["min"] + 8
    if threshold > stats["max"] - 8:
        threshold = stats["max"] - 8

    ink_mask = region < threshold
    ink = int(ink_mask.sum())
    if ink == 0:
        return None

    ys, xs = np.nonzero(ink_mask)
    ix0, ix1 = int(xs.min()), int(xs.max())
    iy0, iy1 = int(ys.min()), int(ys.max())

    area = region.size
    ink_ratio = ink / area
    digit_w = ix1 - ix0 + 1
    digit_h = iy1 - iy0 + 1
    span = max(digit_w / region.shape[1], digit_h / region.shape[0])

    if ink_ratio < 0.012:
        return None
    if span > 0.96:
        return None

    scale = DIGIT_BOX / max(digit_w, digit_h)
    dw = max(1, min(DIGIT_BOX, _round_half_up(digit_w * scale)))
    dh = max(1, min(DIGIT_BOX, _round_half_up(digit_h * scale)))

    patch = resize_bilinear(region[iy0 : iy1 + 1, ix0 : ix1 + 1], dw, dh)
    feat = np.zeros((FEAT, FEAT), dtype=np.float64)
    ox = (FEAT - dw) // 2
    oy = (FEAT - dh) // 2

    inkness = 1.0 - (patch - stats["min"]) / (threshold - stats["min"] + 1e-6)
    inkness = np.clip(inkness, 0.0, 1.0)

    tx0 = max(0, ox)
    ty0 = max(0, oy)
    tx1 = min(FEAT, ox + dw)
    ty1 = min(FEAT, oy + dh)
    if tx1 <= tx0 or ty1 <= ty0:
        return None
    feat[ty0:ty1, tx0:tx1] = inkness[ty0 - oy : ty1 - oy, tx0 - ox : tx1 - ox]

    mass = feat.sum()
    if mass < 1:
        return None
    ys2, xs2 = np.indices(feat.shape)
    cx = float((feat * xs2).sum() / mass)
    cy = float((feat * ys2).sum() / mass)
    shift_x = _round_half_up(FEAT / 2 - 0.5 - cx)
    shift_y = _round_half_up(FEAT / 2 - 0.5 - cy)
    if shift_x or shift_y:
        feat = shift_plane(feat, shift_x, shift_y)

    return feat.astype(np.float32)


# --------------------------------------------------------------------------
# synthetic cell rendering
# --------------------------------------------------------------------------


def find_fonts(limit: int | None = None) -> list[str]:
    """Pick fonts that actually render distinct digits.

    Preference is given to the classic print faces first (that is what real
    Sudoku puzzles use), then a spread of everything else for robustness.
    """
    preferred = [
        "arial.ttf", "arialbd.ttf", "arialn.ttf", "ariblk.ttf",
        "verdana.ttf", "verdanab.ttf", "tahoma.ttf", "tahomabd.ttf",
        "calibri.ttf", "calibrib.ttf", "segoeui.ttf", "segoeuib.ttf",
        "seguisb.ttf", "segoeuisl.ttf", "candara.ttf", "candarab.ttf",
        "corbel.ttf", "corbelb.ttf", "franklin gothic medium.ttf",
        "lucon.ttf", "luconb.ttf", "bahnschrift.ttf", "palab.ttf",
        "BOOKOS.TTF", "BOOKOSB.TTF", "CENTURY.TTF", "GOTHIC.TTF",
        "DLGA4W.TTF", "SCHLBKB.TTF",
    ]
    preferred_lower = {p.lower() for p in preferred}
    usable = []
    for name in sorted(os.listdir(FONT_DIR)):
        if not name.lower().endswith((".ttf", ".otf")):
            continue
        path = os.path.join(FONT_DIR, name)
        try:
            font = ImageFont.truetype(path, 40)
        except Exception:
            continue
        counts = []
        ok = True
        for digit in "123456789":
            img = Image.new("L", (60, 60), 255)
            try:
                ImageDraw.Draw(img).text((5, 5), digit, font=font, fill=0)
            except Exception:
                ok = False
                break
            arr = np.asarray(img)
            ink = int((arr < 128).sum())
            if ink < 20 or ink > 1200:
                ok = False
                break
            counts.append(ink)
        if not ok:
            continue
        # Reject dingbat/emoji fonts where every glyph looks identical.
        if len(set(counts)) < 5:
            continue
        usable.append(path)

    def rank(path):
        name = os.path.basename(path).lower()
        return (0 if name in preferred_lower else 1, name)

    usable.sort(key=rank)
    if limit:
        usable = usable[:limit]
    return usable


def _paper_color(rng: random.Random) -> int:
    base = rng.randint(198, 255)
    return base


_FONT_CACHE: dict = {}


def get_font(path: str, size: int):
    key = (path, size)
    font = _FONT_CACHE.get(key)
    if font is None:
        font = ImageFont.truetype(path, max(6, size))
        _FONT_CACHE[key] = font
    return font


def render_cell(rng: random.Random, font_cache: dict, font_path: str, digit: int,
                cell: int = 67, supersample: int = 3) -> np.ndarray:
    """Render one synthetic cell that looks like a photo of a printed puzzle."""
    ss = supersample
    size = cell * ss
    paper = _paper_color(rng)
    tint = rng.randint(-6, 6)
    img = Image.new("L", (size, size), paper)
    draw = ImageDraw.Draw(img)

    # A hint of the neighbouring grid lines (usually cropped away by the margin).
    if rng.random() < 0.45:
        line_vals = rng.randint(20, 120)
        thickness = rng.randint(1, 3) * ss
        inset = rng.choice([0, 0, 0, ss])
        for side in rng.sample(["t", "b", "l", "r"], k=rng.randint(1, 2)):
            if side == "t":
                draw.rectangle([0, inset, size, inset + thickness], fill=line_vals)
            elif side == "b":
                draw.rectangle([0, size - inset - thickness, size, size - inset], fill=line_vals)
            elif side == "l":
                draw.rectangle([inset, 0, inset + thickness, size], fill=line_vals)
            else:
                draw.rectangle([size - inset - thickness, 0, size - inset, size], fill=line_vals)

    if digit > 0:
        target_h = rng.uniform(0.52, 0.72) * size  # 52..72 % of the cell
        # binary search a font size that yields the requested cap height
        lo, hi = 4, size
        best_size = max(6, int(target_h))
        for _ in range(10):
            mid = (lo + hi) // 2
            font = get_font(font_path, mid)
            bbox = font.getbbox("8")
            glyph_h = bbox[3] - bbox[1]
            if glyph_h < target_h:
                lo = mid
                best_size = mid
            else:
                hi = mid
        font = get_font(font_path, best_size)

        text = str(digit)
        bbox = font.getbbox(text)
        gw = bbox[2] - bbox[0]
        gh = bbox[3] - bbox[1]
        stroke = rng.choice([0, 0, 0, 1]) if rng.random() < 0.35 else 0

        glyph = Image.new("L", (max(1, gw + 8 * stroke + 4), max(1, gh + 8 * stroke + 4)), paper)
        ImageDraw.Draw(glyph).text(
            (2 - bbox[0] + 2 * stroke, 2 - bbox[1] + 2 * stroke),
            text,
            font=font,
            fill=rng.randint(0, 70),
            stroke_width=stroke,
            stroke_fill=rng.randint(0, 70),
        )
        angle = rng.uniform(-8, 8)
        glyph = glyph.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=paper)
        # slight shear to mimic camera perspective
        shear = rng.uniform(-0.10, 0.10)
        glyph = glyph.transform(
            glyph.size,
            Image.AFFINE,
            (1, shear, -shear * glyph.size[1] / 2, 0, 1, 0),
            resample=Image.BICUBIC,
            fillcolor=paper,
        )
        # random scale
        scale = rng.uniform(0.92, 1.08)
        new_size = (max(1, int(glyph.size[0] * scale)), max(1, int(glyph.size[1] * scale)))
        glyph = glyph.resize(new_size, Image.BILINEAR)

        cx = size // 2 + rng.randint(-int(0.06 * size), int(0.06 * size))
        cy = size // 2 + rng.randint(-int(0.06 * size), int(0.06 * size))
        img.paste(glyph, (int(cx - glyph.size[0] / 2), int(cy - glyph.size[1] / 2)))

    if rng.random() < 0.25:  # camera blur
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.1) * ss))

    img = img.resize((cell, cell), Image.LANCZOS)

    arr = np.asarray(img).astype(np.float32)

    # lighting gradient (photos are rarely evenly lit)
    if rng.random() < 0.5:
        yy, xx = np.indices(arr.shape).astype(np.float32)
        gx = rng.uniform(-0.18, 0.18)
        gy = rng.uniform(-0.18, 0.18)
        arr = arr * (1 + gx * (xx / cell - 0.5) + gy * (yy / cell - 0.5))

    # sensor noise + dust
    arr = arr + np.random.normal(0, rng.uniform(0.6, 7.0), arr.shape)

    if rng.random() < 0.35:
        for _ in range(rng.randint(1, 4)):
            x = np.random.randint(4, cell - 4)
            y = np.random.randint(4, cell - 4)
            arr[y : y + 2, x : x + 2] -= rng.uniform(30, 90)
        arr = np.clip(arr, 0, 255)
        blurred = Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
        arr = np.asarray(blurred).astype(np.float32)

    return np.clip(arr + tint, 0, 255)


def render_empty_cell(rng: random.Random, cell: int = 67, supersample: int = 3) -> np.ndarray:
    """An empty cell that is *hard*: dust, JPEG-ish noise and grid lines that
    bleed into the cropped area.  These are the genuine false-positive risks."""
    ss = supersample
    size = cell * ss
    paper = _paper_color(rng)
    img = Image.new("L", (size, size), paper)
    draw = ImageDraw.Draw(img)

    # grid lines, sometimes well inside the cell (a slightly mis-warped crop)
    for side in rng.sample(["t", "b", "l", "r"], k=rng.randint(1, 3)):
        thickness = rng.randint(1, 3) * ss
        # insets chosen so the line lands *inside* the 13% crop margin
        inset = int(rng.choice([6, 7, 8, 9, 10, 11, 12]) * ss)
        value = rng.randint(10, 160)
        span_end = size if rng.random() < 0.6 else int(size * rng.uniform(0.45, 0.95))
        if side == "t":
            draw.rectangle([0, inset, span_end, inset + thickness], fill=value)
        elif side == "b":
            draw.rectangle([0, size - inset - thickness, span_end, size - inset], fill=value)
        elif side == "l":
            draw.rectangle([inset, 0, inset + thickness, span_end], fill=value)
        else:
            draw.rectangle([size - inset - thickness, 0, size - inset, span_end], fill=value)

    # random dust / print-through specks
    for _ in range(rng.randint(0, 6)):
        x = rng.randint(2, size - 2)
        y = rng.randint(2, size - 2)
        r = rng.randint(1, 3) * ss
        draw.ellipse([x, y, x + r, y + r], fill=rng.randint(20, 120))

    if rng.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.4) * ss))

    img = img.resize((cell, cell), Image.LANCZOS)
    arr = np.asarray(img).astype(np.float32)

    if rng.random() < 0.5:
        yy, xx = np.indices(arr.shape).astype(np.float32)
        arr = arr * (
            1
            + rng.uniform(-0.2, 0.2) * (xx / cell - 0.5)
            + rng.uniform(-0.2, 0.2) * (yy / cell - 0.5)
        )
    arr = arr + np.random.normal(0, rng.uniform(0.8, 6.0), arr.shape)
    return np.clip(arr, 0, 255)



# Fonts the model never sees during training, so the validation number is an
# honest "unseen typeface" score.  All of them are ordinary print faces.
VAL_FONT_NAMES = [
    "times.ttf", "georgia.ttf", "tahoma.ttf", "trebuc.ttf",
    "consola.ttf", "BOOKOS.TTF", "palab.ttf", "CENTURY.TTF",
]


def build_dataset(per_class: int = 2000, seed: int = 7, train_font_limit: int = 64):
    """Returns (X_train, y_train, X_val, y_val, meta)."""
    rng = random.Random(seed)
    np.random.seed(seed)
    fonts = find_fonts()
    if len(fonts) < 10:
        raise SystemExit("Not enough usable fonts found in %s" % FONT_DIR)

    wanted = {name.lower() for name in VAL_FONT_NAMES}
    val_fonts = [f for f in fonts if os.path.basename(f).lower() in wanted]
    pool = [f for f in fonts if f not in val_fonts]
    # Keep the print faces at the front, then spread the remainder around so we
    # are not biased towards fonts whose names start with "A".
    head = pool[:16]
    tail = pool[16:]
    rng.shuffle(tail)
    train_fonts = (head + tail)[:train_font_limit]
    if len(val_fonts) < 4:  # fall back to a random split
        rng.shuffle(fonts)
        val_fonts = fonts[:8]
        train_fonts = fonts[8:][:train_font_limit]

    font_cache: dict = {}

    def make(samples_per_class: int, font_pool: list[str]):
        X, y = [], []
        for digit in range(0, 10):
            made = 0
            attempts = 0
            # Empty cells are intrinsically rarer once the ink filters run, so
            # they get a much larger attempt budget.
            budget = samples_per_class * (40 if digit == 0 else 8)
            while made < samples_per_class and attempts < budget:
                attempts += 1
                if digit == 0:
                    cell = render_empty_cell(rng)
                else:
                    cell = render_cell(rng, font_cache, rng.choice(font_pool), digit)
                feat = normalize_cell(cell)
                if feat is None:
                    continue
                X.append(feat.ravel())
                y.append(digit)
                made += 1
            print(f"  class {digit}: {made} samples ({attempts} attempts)", flush=True)
        return np.stack(X), np.array(y, dtype=np.int64)

    def make(samples_per_class: int, font_pool: list[str]):
        X, y = [], []
        for digit in range(0, 10):
            made = 0
            attempts = 0
            while made < samples_per_class and attempts < samples_per_class * 8:
                attempts += 1
                font_path = rng.choice(font_pool)
                cell = render_cell(rng, font_cache, font_path, digit)
                feat = normalize_cell(cell)
                if feat is None:
                    continue
                X.append(feat.ravel())
                y.append(digit)
                made += 1
            print(f"  class {digit}: {made} samples ({attempts} attempts)", flush=True)
        return np.stack(X), np.array(y, dtype=np.int64)

    print("training fonts:", len(train_fonts), "held-out fonts:", val_fonts, flush=True)
    print("generating train split", flush=True)
    Xtr, ytr = make(per_class, train_fonts)
    print("generating validation split (unseen fonts)", flush=True)
    Xva, yva = make(max(200, per_class // 6), val_fonts)
    return Xtr, ytr, Xva, yva, {
        "val_fonts": [os.path.basename(f) for f in val_fonts],
        "font_count": len(train_fonts),
    }


if __name__ == "__main__":
    # quick visual sanity check:
    # python tools/sudoku_ml.py --preview
    import sys

    if "--preview" in sys.argv:
        rng = random.Random(3)
        fonts = find_fonts(12)
        cache: dict = {}
        tiles = []
        for digit in range(0, 10):
            for f in fonts[:6]:
                tiles.append(render_cell(rng, cache, f, digit))
        cols = 6
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("L", (cols * 72, rows * 72), 255)
        for i, tile in enumerate(tiles):
            sheet.paste(Image.fromarray(tile.astype(np.uint8)), ((i % cols) * 72 + 2, (i // cols) * 72 + 2))
        sheet.save("tools/preview_cells.png")
        print("wrote tools/preview_cells.png")
