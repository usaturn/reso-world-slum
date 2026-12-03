"""Baked ground-surface textures: seamless tiling, normal-map convention, PNG output and wiring."""
import math
import zlib

import numpy as np

from modeling.slum02 import postprocess as pp
from modeling.slum02 import surfaces as s
from modeling.slum02.layout import build_layout
from modeling.slum02.materials import MATERIALS
from modeling.slum02.uv import uv_triangle_issues, world_face_uvs, world_planar_uvs


def _seam_ratio(field):
    """Jump across the wrap edges relative to the mean step between neighbouring pixels."""
    inner = (np.abs(np.diff(field, axis=0)).mean() + np.abs(np.diff(field, axis=1)).mean()) / 2
    seam = (np.abs(field[0] - field[-1]).mean() + np.abs(field[:, 0] - field[:, -1]).mean()) / 2
    return seam / inner


def test_noise_fields_wrap_without_a_seam():
    rng = np.random.default_rng(1)
    assert _seam_ratio(s.value_noise(64, 4, rng)) < 2.0
    assert _seam_ratio(s.fbm(64, 3, 3, rng)) < 2.0
    f1, f2, _ = s.worley(64, 4, rng)
    assert _seam_ratio(f1) < 2.0 and _seam_ratio(f2 - f1) < 2.0
    assert _seam_ratio(s.streak_noise(64, 16, 2, rng)) < 2.0


def test_streak_noise_runs_down_the_image():
    runs = s.streak_noise(64, 16, 2, np.random.default_rng(3))
    assert np.abs(np.diff(runs, axis=0)).mean() < 0.25 * np.abs(np.diff(runs, axis=1)).mean()


def test_normal_map_follows_the_opengl_convention():
    flat = s.normal_map(np.zeros((8, 8)))
    assert np.allclose(flat, [0.0, 0.0, 1.0])
    cols = np.tile(np.sin(np.linspace(0, 2 * np.pi, 16, endpoint=False)), (16, 1)) * 0.01
    n = s.normal_map(cols)
    assert np.allclose(np.linalg.norm(n, axis=-1), 1.0) and (n[..., 2] > 0).all()
    # Height rising along U (to the right) tilts the normal towards -U; rising up the image (+V) towards -V.
    assert n[0, 2, 0] < 0
    assert s.normal_map(cols.T)[2, 0, 1] > 0      # rows grow downwards, so height rising with the row falls along +V


def test_png_round_trip(tmp_path):
    img = np.random.default_rng(2).integers(0, 256, (5, 7, 3), dtype=np.uint8)
    path = tmp_path / "t.png"
    s._png(path, img)
    data = path.read_bytes()
    idat = data[data.index(b"IDAT") + 4:data.index(b"IEND") - 8]
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(5, 7 * 3 + 1)
    assert (raw[:, 0] == 0).all() and (raw[:, 1:].reshape(5, 7, 3) == img).all()


def test_world_planar_uvs_are_continuous_and_pass_the_uv_audit():
    a = [(0.0, 0.0, 0.1), (1.0, 0.0, 0.1), (1.0, 1.0, 0.1)]
    b = [(1.0, 0.0, 0.1), (2.0, 0.0, 0.1), (2.0, 1.0, 0.1)]
    ua, ub = world_planar_uvs(a), world_planar_uvs(b)
    assert ua[1] == ub[0]                                   # the shared corner keeps its UV
    # Blender upward face (outward +Z), audited as blender_io does (handedness -1).
    assert uv_triangle_issues(a, ua, (0.0, 0.0, 1.0), uv_per_meter=0.5, handedness=-1) == []


def _audit(points, uvs, outward):
    # blender_io passes the negated Blender normal to the projection and audits with handedness -1.
    return uv_triangle_issues(points[:3], uvs[:3], outward, uv_per_meter=0.5, handedness=-1)


def test_world_face_uvs_are_metric_continuous_and_hang_down_vertical_faces():
    # Two coplanar halves of a slanted panel far from the origin share the corner UVs.
    a = [(5.0, 3.0, 0.0), (6.0, 3.0, 0.3), (6.0, 4.0, 0.3)]
    b = [(6.0, 3.0, 0.3), (7.0, 3.0, 0.6), (7.0, 4.0, 0.6)]
    outward = (-0.287, 0.0, 0.958)
    inward = tuple(-c for c in outward)
    ua, ub = world_face_uvs(a, inward), world_face_uvs(b, inward)
    assert np.allclose(ua[1], ub[0])
    assert _audit(a, ua, outward) == []
    # A vertical wall facing +X (Blender, Z up): V grows with height, and the audit passes.
    wall = [(2.0, 0.0, 0.0), (2.0, 1.0, 0.0), (2.0, 1.0, 1.0)]
    uw = world_face_uvs(wall, (-1.0, 0.0, 0.0))
    assert uw[2][1] - uw[1][1] == 0.5 and uw[1][0] != uw[0][0]
    assert _audit(wall, uw, (1.0, 0.0, 0.0)) == []
    # A face pointing down still maps without mirroring.
    under = [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
    assert _audit(under, world_face_uvs(under, (0.0, 0.0, 1.0)), (0.0, 0.0, -1.0)) == []


def test_surface_materials_point_at_their_textures():
    manifest = {"schemaVersion": "1", "ownership": {"key": "t"}, "slot": {"key": "root", "name": "r"}, "children": [
        {"slot": {"key": "p", "name": "p"}, "components": [
            {"key": f"mat_material_Slum02_{name}_00000000", "type": "FrooxEngine.PBS_Metallic", "fields": {}}
            for name, spec in MATERIALS.items() if spec.surface]}]}
    m = pp.postprocess(manifest, build_layout())
    comps = {}

    def walk(node):
        for c in node.get("components", []):
            comps[c["key"]] = c
        for child in node.get("children", []):
            walk(child)
    walk(m)
    for name, spec in MATERIALS.items():
        if not spec.surface:
            continue
        fields = comps[f"mat_material_Slum02_{name}_00000000"]["fields"]
        for member, kind in (("AlbedoTexture", "albedo"), ("NormalMap", "normal")):
            tex = comps[fields[member].removeprefix("$component:")]
            assert tex["type"] == "FrooxEngine.StaticTexture2D"
            assert tex["fields"]["IsNormalMap"] is (kind == "normal")
            asset = m["assets"][tex["fields"]["URL"].removeprefix("$asset:")]
            # The asset is the file surfaces.write_textures writes, relative to the unified manifest.
            assert asset["kind"] == "texture"
            assert (s.OUTPUT_DIR.parent / asset["source"]) == s.OUTPUT_DIR / f"{spec.surface}-{kind}.png"


def test_surface_textures_map_at_their_tile_size():
    # A texture scale that does not match its surface's tile stretches the texture (the stall plywood
    # sheets, the east wall's form panels and the props are drawn at true size).
    from modeling.slum02.blender_io import UV_PER_METER

    for name, spec in MATERIALS.items():
        if spec.surface:
            tile = s.SURFACES[spec.surface].metres
            assert np.allclose([1 / (UV_PER_METER * k) for k in spec.texture_scale], tile), name


def test_stall_wall_wear_sits_at_the_ground_and_stamps_wrap():
    # The stall wall UVs start at the ground with V up the wall, so the ground is the bottom image row.
    damp, splash = s._bottom_wear(256, 4.0, np.random.default_rng(5))
    y = s._height_rows(256, 4.0)[:, 0]
    assert damp[y < 0.1].mean() > 0.8 and splash[y < 0.1].max() > 0.5
    assert damp[y > 0.6].max() == 0.0 and splash[y > 0.4].max() == 0.0
    field = np.zeros((32, 32), dtype=np.float32)
    s._stamp(field, 0.5, 31.5, 2.0)                             # a disc on the corner wraps to the other three
    assert field[31, 0] == 1.0 and field[0, 0] > 0.5 and field[31, 31] > 0.5 and field[0, 31] > 0.5
    assert field[16, 16] == 0.0


def test_hanging_runs_fall_below_their_source_and_wrap():
    source = np.zeros((16, 4), dtype=np.float32)
    source[12, 1] = 1.0
    runs = s.hanging_runs(source, 2.0)
    assert runs[12, 1] == 1.0
    assert runs[11, 1] < 0.01                                  # nothing above the source
    assert 0.6 < runs[13, 1] < 0.61 and runs[14, 1] < runs[13, 1]   # e^-0.5 one row below, then fading
    assert runs[1, 1] > runs[2, 1] > 0                          # continues over the bottom edge into the top
    assert np.allclose(runs[:, [0, 2, 3]], 0.0)                # stays in its column


def test_wall_texture_panel_joints_fall_on_the_east_wall_fins():
    from modeling.slum02 import geometry as g
    from modeling.slum02 import plaza
    from modeling.slum02.blender_io import UV_PER_METER

    spec = MATERIALS["wall_concrete"]
    assert spec.surface == "cast-concrete" and spec.projection == "world"
    tile = s.SURFACES[spec.surface].metres
    assert np.allclose([1 / (UV_PER_METER * k) for k in spec.texture_scale], tile)
    pw, ph = s.FORM_PANEL
    assert np.isclose(tile / pw, round(tile / pw)) and np.isclose(tile / ph, round(tile / ph))
    wall = next(a for a in plaza.plaza_assemblies(build_layout()) if a.name == "east-wall")
    body_lo, body_hi = g.bounds([g.transformed(p, 0.0, wall.origin) for p in wall.parts if p.name == "wall-body"])
    # The texture is anchored on the world origin, so its joints are the multiples of the panel size.
    joints_z = {round(k * pw, 3) for k in range(-10, 11) if body_lo[2] + 0.05 < k * pw < body_hi[2] - 0.05}
    joints_y = {round(k * ph, 3) for k in range(20) if body_lo[1] + 0.05 < k * ph < body_hi[1] - 0.05}
    for face in ("front", "back"):
        fins = [g.bounds([g.transformed(p, 0.0, wall.origin)]) for p in wall.parts if p.name.startswith(f"wall-joint-{face}-")]
        vertical = {round((lo[2] + hi[2]) / 2, 3) for lo, hi in fins if hi[1] - lo[1] > hi[2] - lo[2]}
        horizontal = {round((lo[1] + hi[1]) / 2, 3) for lo, hi in fins if hi[1] - lo[1] < hi[2] - lo[2]}
        assert vertical == joints_z and horizontal == joints_y, face


def _corrugated_facets(profile, place):
    """Facets of a corrugated strip 1 m long: ``place(x, h, t)`` maps across / out / along onto Blender XYZ."""
    facets = []
    for (x0, h0), (x1, h1) in zip(profile, profile[1:]):
        facets.append([place(x0, h0, 0.0), place(x1, h1, 0.0), place(x1, h1, 1.0), place(x0, h0, 1.0)])
    return facets


def _outward(pts):
    a, b, c = (np.asarray(p, dtype=float) for p in pts[:3])
    n = np.cross(b - a, c - a)
    return tuple(n / np.linalg.norm(n))


def test_box_projection_maps_the_folds_of_a_corrugated_sheet_continuously():
    from modeling.slum02.geometry import corrugation
    from modeling.slum02.uv import box_axis, principal_yaw

    profile = corrugation(0.0, 1.0)
    yaw = math.radians(23.0)
    c, s_ = math.cos(yaw), math.sin(yaw)
    # A wall turned by 23 degrees (the corrugation folds out along its normal) and a roof sheet lying flat.
    wall = _corrugated_facets(profile, lambda x, h, t: (5 + x * c - h * s_, 7 + x * s_ + h * c, t))
    roof = _corrugated_facets(profile, lambda x, h, t: (5 + x, 7 - t, 2.5 + h))
    for facets in (wall, roof):
        normals = [_outward(f) for f in facets]
        if facets is wall:
            # The rise and fall facets lean +-30 degrees about the wall but do not move its heading.
            assert math.isclose(principal_yaw(normals, [1.0] * len(normals)) % (math.pi / 2), yaw, abs_tol=1e-6)
        axes = {box_axis(n, yaw) for n in normals}
        assert len(axes) == 1                                   # every fold snaps to the sheet's own plane
        axis = axes.pop()
        uvs = [world_face_uvs(f, tuple(-k for k in axis)) for f in facets]   # as blender_io passes the normal
        for i in range(len(facets) - 1):                       # the edge shared by neighbouring facets
            assert np.allclose(uvs[i][1], uvs[i + 1][0]) and np.allclose(uvs[i][2], uvs[i + 1][3])
        for f, uv, n in zip(facets, uvs, normals):             # never mirrored
            assert "reversed orientation" not in _audit(f, uv, n)


def test_facade_tiles_hold_whole_storeys_and_dirt_hangs_below_the_slab_lips():
    from modeling.slum02 import towers

    tile = s.FACADE_TILE_METRES
    assert np.isclose(tile / towers.FLOOR_H, round(tile / towers.FLOOR_H))
    # The facade UVs start at the ground (V up), so the lips at every floor sit on the same rows of every tile.
    lips = {round((k * towers.FLOOR_H - towers.LIP_H / 2) % tile, 6) for k in range(1, 20)}
    assert lips == {round(h, 6) for h in s.FACADE_LEDGES}
    size = 256
    w = s._facade_weather(size, np.random.default_rng(4))
    y = s._height_rows(size, tile)[:, 0]
    for h in s.FACADE_LEDGES:
        below = w["band"][(y > h - 0.15) & (y < h - 0.03)].mean()
        above = w["band"][((y - h) % tile > 0.05) & ((y - h) % tile < 0.3)].mean()
        assert below > 0.4 and above < 0.05, h
