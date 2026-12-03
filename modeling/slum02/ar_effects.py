"""Small shared textures for the neon-wipe and dissolve effects (one set for all devices).

Run: uv run python -m modeling.slum02.ar_effects --output content/slum02/ar-effects-v1
mask-a: right half opaque white; mask-b: left half opaque white; neon-line: the two
center columns opaque white. These are 64x4 RGBA; transparent pixels are black with alpha 0.
dissolve-a-v2: 64x32 RGBA, RGB white and alpha a smooth noise n: a fixed-seed 16x8 lattice,
smoothstep-interpolated, plus a small per-texel detail, then rank-equalized to 1..254 so the
area with n >= p shrinks in proportion to p. dissolve-b-v2: the same with alpha 255 - n.
All are used with Clamp and no mipmaps (the dissolve masks also uncompressed and linear).
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import random

from PIL import Image

from .ar_atlas import write_generated_file

SIZE = (64, 4)
NOISE_SIZE = (64, 32)
NOISE_GRID = (16, 8)    # coarse lattice cells across NOISE_SIZE
NOISE_DETAIL = 0.15     # weight of the per-texel detail added before equalization
NOISE_SEED = 20261028


def _png(white_columns: range) -> bytes:
    image = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    for x in white_columns:
        for y in range(SIZE[1]):
            image.putpixel((x, y), (255, 255, 255, 255))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _dissolve_alpha() -> list[int]:
    # random() keeps its sequence across Python versions; 0 and 255 never occur.
    rng = random.Random(NOISE_SEED)
    (width, height), (grid_x, grid_y) = NOISE_SIZE, NOISE_GRID
    lattice = [[rng.random() for _ in range(grid_x + 1)] for _ in range(grid_y + 1)]

    def cell(position: float, cells: int) -> tuple[int, float]:
        index = min(int(position), cells - 1)
        t = position - index
        return index, t * t * (3 - 2 * t)  # smoothstep

    raw = []
    for y in range(height):
        j, ty = cell((y + 0.5) * grid_y / height, grid_y)
        for x in range(width):
            i, tx = cell((x + 0.5) * grid_x / width, grid_x)
            top = lattice[j][i] * (1 - tx) + lattice[j][i + 1] * tx
            bottom = lattice[j + 1][i] * (1 - tx) + lattice[j + 1][i + 1] * tx
            raw.append(top * (1 - ty) + bottom * ty + NOISE_DETAIL * rng.random())
    order = sorted(range(len(raw)), key=lambda k: (raw[k], k))
    alpha = [0] * len(raw)
    for rank, k in enumerate(order):  # rank equalization: every value 1..254 about equally often
        alpha[k] = 1 + rank * 254 // len(raw)
    return alpha


def _alpha_png(alpha: list[int]) -> bytes:
    image = Image.new("RGBA", NOISE_SIZE)
    image.putdata([(255, 255, 255, a) for a in alpha])
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def effect_textures() -> dict[str, bytes]:
    half = SIZE[0] // 2
    noise = _dissolve_alpha()
    return {
        "mask-a.png": _png(range(half, SIZE[0])),
        "mask-b.png": _png(range(0, half)),
        "neon-line.png": _png(range(half - 1, half + 1)),
        "dissolve-a-v2.png": _alpha_png(noise),
        "dissolve-b-v2.png": _alpha_png([255 - v for v in noise]),
    }


def write_effect_textures(output_dir: Path) -> dict[str, Any]:
    """Write the PNGs; an existing different file is never overwritten."""
    textures = effect_textures()
    for name, data in textures.items():  # all-or-nothing preflight is inside each write
        write_generated_file(output_dir / name, data)
    return {"size": list(SIZE), "outputs": [
        {"path": name, "sha256": hashlib.sha256(data).hexdigest()} for name, data in textures.items()]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_effect_textures(args.output), indent=2))


if __name__ == "__main__":
    main()
