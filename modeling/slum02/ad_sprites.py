"""Write the AR ad sprite-sheet and club sign banner textures used by ``postprocess``.

Run: uv run --with pillow python -m modeling.slum02.ad_sprites SOURCE_DIR

``SOURCE_DIR`` holds the delivered sheets: ``nova_sprite_01.png`` .. ``nova_sprite_24.png``
(ten 2:1 frames in a 2 x 5 grid, read left to right from the top row) and the club creatives
``dollhouse01.png`` / ``dollhouse02.png`` (four 2:1 frames in a 2 x 2 grid), and the club sign
banners named by the layout signs (two horizontal frames, with delivered outer padding cropped
away and no added letterboxing). Use ``--club-signs-only`` to update only those four banners. Stall banners are copied unchanged
from the separate yatai delivery directory, not regenerated here. Each image in use is written to
``content/slum02/textures-v1/<asset>.png`` as RGB, scaled where needed so every frame is a whole
number of 4 x 4 pixel blocks (block compression); a reused sheet is written with
its frames shifted (frame k shows source frame k + shift), so the ads that share a sheet show
different frames under the same world clock.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image

from modeling.slum02 import PROJECT_ROOT
from modeling.slum02.layout import build_layout
from modeling.slum02.postprocess import (
    SURFACE_TEXTURE_DIR,
    AdSprite,
    ad_sprite,
    banner_asset,
)

OUTPUT_DIR = PROJECT_ROOT / "content" / "slum02" / SURFACE_TEXTURE_DIR


def fitted(sheet: Image.Image, grid: tuple[int, int]) -> Image.Image:
    """The sheet scaled up to the nearest size whose frames are made of whole 4 x 4 blocks."""
    cols, rows = grid
    size = (math.ceil(sheet.width / (cols * 4)) * cols * 4, math.ceil(sheet.height / (rows * 4)) * rows * 4)
    return sheet if sheet.size == size else sheet.resize(size, Image.Resampling.LANCZOS)


def shifted(sheet: Image.Image, sprite: AdSprite) -> Image.Image:
    """The sheet with frame k replaced by frame (k + shift) mod the frame count."""
    cols, rows = sprite.grid
    fw, fh = sheet.width // cols, sheet.height // rows
    out = Image.new(sheet.mode, sheet.size)
    for k in range(sprite.frames):
        src = (k + sprite.shift) % sprite.frames
        sx, sy = src % cols * fw, src // cols * fh
        out.paste(sheet.crop((sx, sy, sx + fw, sy + fh)), (k % cols * fw, k // cols * fh))
    return out


def banner_sheet(sheet: Image.Image, aspect: float, frames: int, crop=None) -> Image.Image:
    """Crop the delivered outer padding, keeping both frames at the same scale.

    Block alignment only resamples the pixels: the QuadMesh retains the artwork's
    original aspect ratio, without padding the displayed image to a larger board.
    """
    sheet = sheet.convert("RGB")
    if crop is not None:
        sheet = sheet.crop(tuple(crop))
    if sheet.width % frames:
        raise ValueError("banner width must be divisible by its frame count")
    if not math.isclose(sheet.width / frames / sheet.height, aspect, rel_tol=0.001):
        raise ValueError("cropped banner frame proportions differ from the layout")
    return fitted(sheet, (frames, 1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, help="directory with the delivered sprite sheets")
    p.add_argument("--club-signs-only", action="store_true", help="leave every AR ad texture unchanged")
    args = p.parse_args()
    layout = build_layout()
    banners = [s for s in layout["signs"] if "banner" in s and s["target"].startswith("club-")]
    for sign in banners:
        with Image.open(args.source / f"{sign['banner']}.png") as source:
            image = banner_sheet(source, sign["aspect"], sign.get("bannerFrames", 1), sign.get("bannerCrop"))
        out = OUTPUT_DIR / f"{banner_asset(sign['banner'])}.png"
        image.save(out, optimize=True)
        print(out.relative_to(PROJECT_ROOT), image.size)
    if args.club_signs_only:
        return
    sprites = {s.asset: s for i, spec in enumerate(layout["ads"]) for s in [ad_sprite(i, spec)]}
    for sprite in sorted(sprites.values()):
        image = fitted(Image.open(args.source / f"{sprite.source}.png").convert("RGB"), sprite.grid)
        out = OUTPUT_DIR / f"{sprite.asset}.png"
        (shifted(image, sprite) if sprite.shift else image).save(out, optimize=True)
        print(out.relative_to(PROJECT_ROOT), image.size)


if __name__ == "__main__":
    main()
