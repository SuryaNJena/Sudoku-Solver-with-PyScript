"""
Render synthetic *photographs* of Sudoku puzzles to test the on-device
recognition pipeline end to end.

Each page is a full grid with clue digits, wrapped in fake newspaper text, then
put through a random camera simulation: perspective warp, rotation, uneven
lighting, blur, sensor noise and JPEG compression.

Usage:
    python tools/make_test_pages.py            # 12 test pages + manifest
    python tools/make_test_pages.py --demo     # the demo photo used by the UI
"""

from __future__ import annotations

import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sudoku_ml import find_fonts, get_font  # noqa: E402

SAMPLES = [
    # classic 30-clue puzzle
    "530070000600195000098000060800060003400803001700020006060000280000419005000080079",
    # hard-ish
    "000000907000420180000705026100904000050000040000507009920108000034059000507000000",
    "000000010400000000020000000000050407008000300001090000300400200050100000000806000",
    "000004028406000005100030600000301000087000140000709000002010003900000507670400000",
    "200080300060070084030500209000105408000000000402706000301007040720040060004010003",
    "000000000002000000009000000407000000000000000000000000000000000000000000000000000",
]


def random_board(rng: random.Random) -> str:
    """A valid, uniquely solvable board with roughly 24-34 clues."""
    import itertools

    base = 3
    side = base * base

    def pattern(r, c):
        return (base * (r % base) + r // base + c) % side

    def shuffle(s):
        return rng.sample(s, len(s))

    rows = [g * base + r for g in shuffle(list(range(base))) for r in shuffle(list(range(base)))]
    cols = [g * base + c for g in shuffle(list(range(base))) for c in shuffle(list(range(base)))]
    nums = shuffle(list(range(1, 10)))
    solution = [[nums[pattern(r, c)] for c in cols] for r in rows]

    target_clues = rng.randint(26, 36)
    cells = [(r, c) for r in range(9) for c in range(9)]
    rng.shuffle(cells)
    keep = set(cells[:target_clues])
    return "".join(str(solution[r][c]) if (r, c) in keep else "0" for r in range(9) for c in range(9))


def draw_grid(width: int, height: int, board: str, font_path: str, rng: random.Random,
              margin: float = 0.16) -> Image.Image:
    """A crisp, flat rendering of the puzzle (the 'scene' before the camera)."""
    page = Image.new("RGB", (width, height), (252, 250, 245))
    draw = ImageDraw.Draw(page)

    # fake newspaper text around the grid
    body = get_font("C:\\Windows\\Fonts\\georgia.ttf", 15)
    for i, y in enumerate(range(28, int(height * margin) - 10, 22)):
        text = "THE DAILY PUZZLE   ·   PAGE " + str(4 + i % 3) + "   ·   " + "─" * 40
        draw.text((width * 0.08, y), text, font=body, fill=(90, 88, 84))

    grid_w = int(width * (1 - 2 * margin))
    grid_h = int(min(grid_w, height * (1 - 2 * margin)))
    grid_w = grid_h = min(grid_w, grid_h)
    x0 = (width - grid_w) // 2
    y0 = (height - grid_h) // 2
    cell = grid_w / 9.0

    for i in range(10):
        thickness = 3 if i % 3 == 0 else 1
        x = int(x0 + i * cell)
        y = int(y0 + i * cell)
        draw.line([(x, y0), (x, y0 + grid_h)], fill=(30, 30, 30), width=thickness)
        draw.line([(x0, y), (x0 + grid_w, y)], fill=(30, 30, 30), width=thickness)

    digit_font_size = int(cell * rng.uniform(0.52, 0.62))
    font = get_font(font_path, digit_font_size)

    for index, ch in enumerate(board):
        if ch == "0":
            continue
        r, c = divmod(index, 9)
        cx = x0 + (c + 0.5) * cell
        cy = y0 + (r + 0.5) * cell
        bbox = draw.textbbox((0, 0), ch, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        draw.text((cx - w / 2 - bbox[0], cy - h / 2 - bbox[1]), ch, font=font, fill=(20, 20, 20))

    caption = get_font("C:\\Windows\\Fonts\\arial.ttf", 14)
    draw.text((x0, y0 + grid_h + 12), "Fill in the grid so every row, column and box holds 1-9.",
              font=caption, fill=(80, 80, 80))
    return page


def perspective_coeffs(dst, src):
    """PIL PERSPECTIVE coefficients mapping output (dst) to input (src)."""
    A = []
    B = []
    for (xd, yd), (xs, ys) in zip(dst, src):
        A.append([xd, yd, 1, 0, 0, 0, -xd * xs, -yd * xs])
        B.append(xs)
        A.append([0, 0, 0, xd, yd, 1, -xd * ys, -yd * ys])
        B.append(ys)
    res = np.linalg.solve(np.array(A, dtype=np.float64), np.array(B, dtype=np.float64))
    return res.tolist()


def simulate_camera(page: Image.Image, rng: random.Random, strength: float = 1.0,
                    angle: float | None = None) -> Image.Image:
    w, h = page.size
    out_w, out_h = w, h

    # 1. rotate the "camera" a little
    if angle is None:
        angle = rng.uniform(-12, 12) * strength
    page = page.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(250, 248, 243))

    # 2. perspective: jitter the four corners, then warp
    jitter = 0.035 * strength
    src = [
        (0, 0),
        (w - 1, 0),
        (w - 1, h - 1),
        (0, h - 1),
    ]
    dst = [
        (rng.uniform(-jitter, jitter) * w, rng.uniform(-jitter, jitter) * h),
        (w - 1 + rng.uniform(-jitter, jitter) * w, rng.uniform(-jitter, jitter) * h),
        (w - 1 + rng.uniform(-jitter, jitter) * w, h - 1 + rng.uniform(-jitter, jitter) * h),
        (rng.uniform(-jitter, jitter) * w, h - 1 + rng.uniform(-jitter, jitter) * h),
    ]
    coeffs = perspective_coeffs(dst, src)
    page = page.transform((out_w, out_h), Image.PERSPECTIVE, coeffs, resample=Image.BICUBIC,
                          fillcolor=(250, 248, 243))

    # 3. uneven lighting + vignette
    arr = np.asarray(page).astype(np.float32)
    yy, xx = np.indices((out_h, out_w)).astype(np.float32)
    gx = rng.uniform(-0.28, 0.28) * strength
    gy = rng.uniform(-0.22, 0.22) * strength
    r = np.sqrt(((xx / out_w) - rng.uniform(0.35, 0.65)) ** 2 + ((yy / out_h) - 0.5) ** 2)
    light = 1.0 + gx * (xx / out_w - 0.5) + gy * (yy / out_h - 0.5) - rng.uniform(0.0, 0.35) * strength * r
    arr = arr * light[..., None]

    # 4. blur + sensor noise
    page = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    page = page.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.3) * strength))
    arr = np.asarray(page).astype(np.float32)
    arr += np.random.normal(0, rng.uniform(1.5, 6.0) * strength, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_case(rng: random.Random, fonts: list[str], board: str, width: int, height: int,
              strength: float) -> Image.Image:
    page = draw_grid(width, height, board, rng.choice(fonts), rng)
    return simulate_camera(page, rng, strength)


def make_hard_cases(rng: random.Random, fonts: list[str]) -> list[dict]:
    """Deliberately awkward photos: tight crop, 28 degree tilt, dim lighting."""
    cases = []

    # 1. the puzzle fills the frame (no page margin at all)
    board = SAMPLES[1]
    page = draw_grid(620, 620, board, rng.choice(fonts), rng, margin=0.03)
    page = page.crop((18, 18, 602, 602)).resize((520, 520), Image.LANCZOS)
    page = simulate_camera(page, rng, 0.7, angle=rng.uniform(-3, 3))
    page = page.filter(ImageFilter.GaussianBlur(radius=0.7))
    cases.append(("page_hard_crop.jpg", board, page, 0.7))

    # 2. tilted a lot
    board = SAMPLES[2]
    page = draw_grid(900, 900, board, rng.choice(fonts), rng, margin=0.10)
    page = simulate_camera(page, rng, 1.3, angle=28)
    cases.append(("page_hard_tilt.jpg", board, page, 1.3))

    # 3. dim, grainy indoor light
    board = SAMPLES[3]
    page = draw_grid(760, 1000, board, rng.choice(fonts), rng, margin=0.12)
    page = simulate_camera(page, rng, 1.0, angle=rng.uniform(-6, 6))
    arr = np.asarray(page).astype(np.float32) * 0.55 + 40
    arr += np.random.normal(0, 7.0, arr.shape)
    page = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    cases.append(("page_hard_dim.jpg", board, page, 1.0))

    written = []
    for name, truth, image, strength in cases:
        image.save(os.path.join("test/images", name), quality=78)
        written.append({"name": name, "truth": truth, "strength": strength})
        print("wrote", name, image.size, flush=True)
    return written


def main():
    rng = random.Random(2024)
    np.random.seed(2024)
    fonts = find_fonts()
    # Prefer print faces for the test pages, like real puzzles.
    print_fonts = [f for f in fonts if os.path.basename(f).lower() in {
        "arial.ttf", "arialbd.ttf", "times.ttf", "timesbd.ttf", "georgia.ttf",
        "tahoma.ttf", "verdana.ttf", "calibri.ttf", "segoeui.ttf", "consola.ttf",
        "cour.ttf", "trebuc.ttf", "bahnschrift.ttf", "lucon.ttf", "palab.ttf",
        "BOOKOS.TTF", "CENTURY.TTF", "GOTHIC.TTF",
    }]
    fonts = print_fonts or fonts

    os.makedirs("test/images", exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    if "--demo" in sys.argv:
        board = SAMPLES[0]
        page = make_case(rng, fonts, board, 1000, 1000, 0.7)
        page.save("assets/demo-puzzle.jpg", quality=88)
        print("wrote assets/demo-puzzle.jpg")
        return

    cases = []
    sizes = [(1200, 1600), (1000, 1000), (900, 1200), (1400, 1050), (800, 1000)]
    strengths = [0.5, 0.8, 1.0, 1.2]

    for i in range(12):
        board = SAMPLES[i % len(SAMPLES)] if i < 6 else random_board(rng)
        width, height = sizes[i % len(sizes)]
        strength = strengths[i % len(strengths)]
        image = make_case(rng, fonts, board, width, height, strength)
        name = f"page_{i:02d}.jpg"
        image.save(os.path.join("test/images", name), quality=rng.randint(72, 92))
        cases.append({"name": name, "truth": board, "strength": strength})
        print("wrote", name, image.size, "strength", strength, flush=True)

    with open("test/manifest.json", "w", encoding="utf-8") as fh:
        json.dump(cases, fh, indent=2)
    print("wrote test/manifest.json", len(cases), "cases")

    if "--hard" in sys.argv:
        cases.extend(make_hard_cases(rng, fonts))
        with open("test/manifest.json", "w", encoding="utf-8") as fh:
            json.dump(cases, fh, indent=2)
        print("appended hard cases ->", len(cases), "cases total")


if __name__ == "__main__":
    main()
