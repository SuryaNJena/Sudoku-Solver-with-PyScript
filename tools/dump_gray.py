"""
Dump the test photographs as raw 8-bit grayscale planes so the vision pipeline
can be exercised in Node without a browser.

The resize matches js/vision.js `WORK_MAX` (1000 px on the longest side), which
is the only image operation the browser version does before it hands the pixels
to the pure-JS pipeline.
"""

from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

WORK_MAX = 1000

# The puzzle in assets/demo-puzzle.jpg — same board as the "Sample" button in
# js/app.js.  Dumped as one more test case so the demo asset stays honest.
DEMO_TRUTH = (
    "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
)


def dump(image_path: str, stem: str, truth: str, strength):
    image = Image.open(image_path).convert("L")
    width, height = image.size
    scale = min(1.0, WORK_MAX / max(width, height))
    if scale < 1.0:
        image = image.resize((round(width * scale), round(height * scale)), Image.LANCZOS)
    arr = np.asarray(image, dtype=np.uint8)
    out_file = os.path.join("test/raw", stem + ".bin")
    arr.tofile(out_file)
    print("dumped", out_file, arr.shape, flush=True)
    return {
        "name": os.path.basename(image_path),
        "truth": truth,
        "file": out_file.replace("\\", "/"),
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "strength": strength,
    }


def main():
    with open("test/manifest.json", encoding="utf-8") as fh:
        manifest = json.load(fh)

    os.makedirs("test/raw", exist_ok=True)
    index = []
    for case in manifest:
        path = os.path.join("test/images", case["name"])
        stem = os.path.splitext(case["name"])[0]
        index.append(dump(path, stem, case["truth"], case.get("strength")))

    if os.path.exists("assets/demo-puzzle.jpg"):
        index.append(dump("assets/demo-puzzle.jpg", "demo", DEMO_TRUTH, 0.7))

    with open("test/raw/index.json", "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)
    print("wrote test/raw/index.json", len(index), "cases")


if __name__ == "__main__":
    main()
