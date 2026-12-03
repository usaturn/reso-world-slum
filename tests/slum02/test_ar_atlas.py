"""S: catch silent frame/alpha corruption and writes over user-owned output."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def source_sheets(tmp_path: Path) -> Path:
    source = tmp_path / "素材"
    source.mkdir()
    for sheet in range(24):
        image = Image.new("P", (1024, 1280))
        palette = [0] * 768
        for frame in range(10):
            for marker in range(5):
                index = frame * 5 + marker
                palette[index * 3:index * 3 + 3] = [sheet * 9, frame * 21, marker * 51]
            x, y = frame % 2 * 512, frame // 2 * 256
            image.paste(frame * 5, (x, y, x + 512, y + 256))
            # Unequal corner sizes identify both axes, even under a flip or rotation.
            for marker, box in enumerate([
                (x, y, x + 7, y + 3),
                (x + 501, y, x + 512, y + 5),
                (x, y + 247, x + 13, y + 256),
                (x + 495, y + 241, x + 512, y + 256),
            ], start=1):
                image.paste(frame * 5 + marker, box)
        image.putpalette(palette)
        image.save(source / f"nova_sprite_{sheet + 1:02d}.png",
                   transparency=bytes([255, 0, 71, 139, 223] * 10 + [255] * 206))
    return source


def test_frame_roundtrip_preserves_pixels_order_and_alpha(source_sheets: Path, tmp_path: Path):
    # Would fail for column-major reading, flipped cells, reordered sheets, RGB
    # conversion, or masked paste (which changes RGB/alpha at translucent pixels).
    from modeling.slum02.ar_atlas import build_atlases

    original = {p: p.read_bytes() for p in source_sheets.iterdir()}
    report = build_atlases(source_sheets, tmp_path / "atlases")
    assert report["pixelVerified"] is True
    assert len(report["outputs"]) == 6
    assert len(report["frames"]) == 240
    expected_mapping = []
    for atlas_number, output in enumerate(report["outputs"]):
        with Image.open(output["path"]) as saved:
            assert saved.size == (4096, 1280)
            atlas = saved.convert("RGBA")
        assert output["sha256"] == hashlib.sha256(Path(output["path"]).read_bytes()).hexdigest()
        for cell in range(40):
            ordinal = atlas_number * 40 + cell
            sheet, frame = divmod(ordinal, 10)
            expected_mapping.append({"sheet": sheet, "frame": frame,
                                     "atlasIndex": atlas_number, "atlasFrame": cell})
            with Image.open(source_sheets / f"nova_sprite_{sheet + 1:02d}.png") as source:
                x, y = frame % 2 * 512, frame // 2 * 256
                expected = source.convert("RGBA").crop((x, y, x + 512, y + 256))
            x, y = cell % 8 * 512, cell // 8 * 256
            actual = atlas.crop((x, y, x + 512, y + 256))
            assert actual.tobytes() == expected.tobytes(), (sheet, frame)
    assert report["frames"] == expected_mapping
    assert {p: p.read_bytes() for p in original} == original


def test_output_guard_preserves_existing_or_symlink_target(tmp_path: Path):
    # Would fail if identical files were rewritten, or different existing files /
    # symlink targets were overwritten instead of refusing the write.
    from modeling.slum02.ar_atlas import write_generated_file

    path = tmp_path / "new" / "generated.bin"
    write_generated_file(path, b"generated")
    before = path.stat()
    write_generated_file(path, b"generated")
    assert path.read_bytes() == b"generated"
    assert (path.stat().st_ino, path.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    with pytest.raises(FileExistsError):
        write_generated_file(path, b"different")
    assert path.read_bytes() == b"generated"

    target = tmp_path / "user-owned.bin"
    target.write_bytes(b"user data")
    link = tmp_path / "outward.bin"
    link.symlink_to(target)
    # Equal bytes must not make a symlink acceptable either.
    with pytest.raises(FileExistsError):
        write_generated_file(link, b"user data")
    assert link.is_symlink()
    assert target.read_bytes() == b"user data"

    outside = tmp_path / "outside"
    outside.mkdir()
    linked_dir = tmp_path / "linked-dir"
    linked_dir.symlink_to(outside, target_is_directory=True)
    with pytest.raises(FileExistsError):
        write_generated_file(linked_dir / "new.bin", b"generated")
    assert list(outside.iterdir()) == []
