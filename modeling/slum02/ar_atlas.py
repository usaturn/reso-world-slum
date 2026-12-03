"""Build six lossless, shared AR atlases without touching the normal world pipeline.

Run: uv run python -m modeling.slum02.ar_atlas SOURCE --output DIR

All report indices are zero-based: sheet 0 is nova_sprite_01.png. Frames are
read left-to-right, top-to-bottom, without resizing or alpha compositing.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import errno
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import stat
from typing import Any, Iterator

from PIL import Image

CELL_SIZE = (512, 256)
SOURCE_GRID = (2, 5)
ATLAS_GRID = (8, 5)
SHEET_COUNT = 24
FRAMES_PER_SHEET = 10


@contextmanager
def _output_parent(path: Path, *, create: bool) -> Iterator[int | None]:
    """Walk from / using directory FDs: never follow output ancestor symlinks."""
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.absolute().parent.parts[1:]:
            try:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    yield None
                    return
                try:
                    os.mkdir(part, dir_fd=fd)
                except FileExistsError:
                    pass  # A concurrent creator is still checked with O_NOFOLLOW.
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise FileExistsError(f"Unsafe output ancestor: {path}") from exc
                raise
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _existing_matches(parent: int, path: Path, data: bytes) -> bool:
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    except FileNotFoundError:
        return False
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise FileExistsError(f"Refusing output symlink: {path}") from exc
        raise
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise FileExistsError(f"Output is not a regular file: {path}")
        if stream.read() != data:
            raise FileExistsError(f"Output differs; refusing to overwrite: {path}")
    return True


def _preflight_output(path: Path, data: bytes) -> None:
    with _output_parent(path, create=False) as parent:
        if parent is not None:
            _existing_matches(parent, path, data)


def write_generated_file(path: Path, data: bytes) -> None:
    """Create an immutable output, or leave a byte-identical regular file alone.

    Different files and symlinks (including output-directory symlinks) are
    refused. Exclusive creation also prevents overwriting a racing creator.
    """
    with _output_parent(path, create=True) as parent:
        assert parent is not None
        if _existing_matches(parent, path, data):
            return
        fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o644, dir_fd=parent)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _box(frame: int, columns: int) -> tuple[int, int, int, int]:
    width, height = CELL_SIZE
    x, y = frame % columns * width, frame // columns * height
    return x, y, x + width, y + height


def _verify_pixels(atlas: Image.Image, sources: list[Image.Image], atlas_index: int) -> None:
    if atlas.size != (4096, 1280):
        raise ValueError(f"Unexpected atlas size: {atlas.size}")
    rgba = atlas.convert("RGBA")
    for local_sheet in range(4):
        sheet = atlas_index * 4 + local_sheet
        for frame in range(FRAMES_PER_SHEET):
            actual = rgba.crop(_box(local_sheet * 10 + frame, 8))
            expected = sources[sheet].crop(_box(frame, 2))
            if actual.tobytes() != expected.tobytes():
                raise ValueError(f"Pixel mismatch: sheet={sheet}, frame={frame}, atlas={atlas_index}")


def build_atlases(source_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Read all 24 delivered PNGs, preflight every output, and verify 240 cells.

    PNG palette transparency is expanded to straight RGBA, with no mask,
    resampling, premultiplication, or color transform. A shared ICC profile is
    retained per atlas; incompatible source profiles are refused. Gamma/sRGB
    chunks are recorded but not copied. Input bytes are never written.
    """
    source_dir, output_dir = source_dir.absolute(), output_dir.absolute()
    sources: list[Image.Image] = []
    profiles: list[bytes | None] = []
    inputs: list[dict[str, Any]] = []
    for sheet in range(SHEET_COUNT):
        path = source_dir / f"nova_sprite_{sheet + 1:02d}.png"
        data = path.read_bytes()
        with Image.open(BytesIO(data)) as image:
            if image.format != "PNG" or image.size != (1024, 1280):
                raise ValueError(f"Expected a 1024x1280 PNG: {path}")
            rgba = image.convert("RGBA")
            alpha_range = rgba.getchannel("A").getextrema()
            profile = image.info.get("icc_profile")
            profiles.append(profile)
            inputs.append({
                "sheet": sheet, "path": str(path), "size": list(image.size),
                "mode": image.mode, "sha256": _sha256(data),
                "transparency": {
                    "paletteTransparency": "transparency" in image.info,
                    "hasTransparentPixels": alpha_range[0] < 255,
                    "alphaRange": list(alpha_range),
                },
                "colorMetadata": {
                    "iccProfileSha256": _sha256(profile) if profile is not None else None,
                    "gamma": image.info.get("gamma"), "srgb": image.info.get("srgb"),
                },
            })
            sources.append(rgba)

    pending: list[tuple[Path, bytes]] = []
    outputs: list[dict[str, Any]] = []
    frames: list[dict[str, int]] = []
    for atlas_index in range(6):
        start = atlas_index * 4
        profile = profiles[start]
        if any(other != profile for other in profiles[start:start + 4]):
            raise ValueError(f"Incompatible ICC profiles in atlas {atlas_index}")
        atlas = Image.new("RGBA", (4096, 1280))
        for sheet in range(start, start + 4):
            for frame in range(FRAMES_PER_SHEET):
                atlas_frame = (sheet % 4) * 10 + frame
                x, y, _, _ = _box(atlas_frame, 8)
                atlas.paste(sources[sheet].crop(_box(frame, 2)), (x, y))
                frames.append({"sheet": sheet, "frame": frame,
                               "atlasIndex": atlas_index, "atlasFrame": atlas_frame})
        buffer = BytesIO()
        atlas.save(buffer, format="PNG", icc_profile=profile)
        png = buffer.getvalue()
        with Image.open(BytesIO(png)) as serialized:
            _verify_pixels(serialized, sources, atlas_index)
        path = output_dir / f"ar-atlas-{atlas_index:02d}.png"
        pending.append((path, png))
        outputs.append({
            "atlasIndex": atlas_index, "path": str(path), "size": list(atlas.size),
            "mode": "RGBA", "sha256": _sha256(png),
            "iccProfileSha256": _sha256(profile) if profile is not None else None,
        })

    report: dict[str, Any] = {
        "schemaVersion": 1, "grid": list(ATLAS_GRID), "cellSize": list(CELL_SIZE),
        "sourceGrid": list(SOURCE_GRID), "frameCount": len(frames), "pixelVerified": True,
        "inputs": inputs, "outputs": outputs, "frames": frames,
        "pixelHandling": {
            "mode": "RGBA", "alpha": "straight; palette transparency expanded; no compositing",
            "resampling": "none", "colorTransform": "none; decoded channel values preserved",
            "iccProfile": "preserved per atlas when identical across its four sources; otherwise refused",
            "gammaAndSrgbChunks": "recorded on inputs; not copied",
            "indexing": "zero-based; sheet 0 is nova_sprite_01.png; row-major from top-left",
        },
        "liveVerified": False, "applied": False, "runtimeStatus": "blocked_missing_dll",
    }
    report_path = output_dir / "atlas-report.json"
    report_data = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # Check the entire set, including the report, before creating any output.
    for path, data in [*pending, (report_path, report_data)]:
        _preflight_output(path, data)
    for atlas_index, (path, data) in enumerate(pending):
        write_generated_file(path, data)
        with Image.open(path) as saved:
            _verify_pixels(saved, sources, atlas_index)
    # Only publish success after reopening all six on-disk PNGs.
    write_generated_file(report_path, report_data)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_atlases(args.source, args.output)
    for output in report["outputs"]:
        print(output["path"], output["size"], output["sha256"])
    print(f"Verified {report['frameCount']} RGBA frames; report: {args.output / 'atlas-report.json'}")


if __name__ == "__main__":
    main()
