import math

import pytest

from modeling.slum02 import geometry as g
from modeling.slum02 import ads
from modeling.slum02.layout import build_layout


def test_spin_panel_pivot_is_panel_centre():
    data = build_layout()
    for spec in [a for a in data["ads"] if a["anim"] == "spin"]:
        panel = next(a for a in ads.build_ad(spec) if a.name == f"{spec['id']}-panel")
        assert panel.origin == tuple(spec["position"])
        lo, hi = g.bounds(panel.parts)
        assert abs((lo[0] + hi[0]) / 2) < 0.05 and abs((lo[1] + hi[1]) / 2) < 0.05


def test_holo_material_only_on_holo_faces_and_scroll_consistent():
    for spec in build_layout()["ads"]:
        for a in ads.build_ad(spec):
            holo = [p for p in a.parts if p.material.startswith("holo_")]
            if a.name.endswith("-mount"):
                assert not holo
                continue
            assert holo and all(p.material == spec["material"] for p in holo)
            if spec["anim"] == "scroll":
                assert spec["material"].endswith("_scroll")


# --------------------------------------------------------------------------- extra invariants

TOL = 1e-6


@pytest.fixture(scope="module")
def data():
    return build_layout()


@pytest.fixture(scope="module")
def built(data):
    return ads.ads_assemblies(data)


def _local(a, spec):
    """Undo the baked yaw: parts back into the ad frame (+Z faces out, X across, wall at z=-WALL_OFF)."""
    yaw = math.radians(spec["rotation"])
    return [g.transformed(m, -yaw, (0.0, 0.0, 0.0)) for m in a.parts]


def _closed_consistent(mesh):
    directed = set()
    for face in mesh.faces:
        for x, y in zip(face, (*face[1:], face[0])):
            if (x, y) in directed:
                return False
            directed.add((x, y))
    return all((y, x) in directed for x, y in directed)


def test_names_sector_origin_and_determinism(data, built):
    expected = []
    for spec in data["ads"]:
        expected += [f"{spec['id']}-mount", f"{spec['id']}-panel"] if spec["anim"] == "spin" else [spec["id"]]
    assert [a.name for a in built] == expected
    by_id = {s["id"]: s for s in data["ads"]}
    for a in built:
        spec = by_id[a.name.removesuffix("-mount").removesuffix("-panel")]
        assert a.sector == "ads" and a.kind == "ad"
        assert a.origin == pytest.approx(tuple(spec["position"]), abs=1e-9)
    again = ads.ads_assemblies(build_layout())
    assert [(a.name, [(p.name, p.vertices) for p in a.parts]) for a in again] == \
           [(a.name, [(p.name, p.vertices) for p in a.parts]) for a in built]


def test_every_part_is_a_closed_outward_shell(built):
    """R11: no normal recalculation in Blender, so every part is a closed outward shell."""
    for a in built:
        for part in a.parts:
            assert _closed_consistent(part), (a.name, part.name)
            assert g.signed_volume(part) > 0, (a.name, part.name)


def test_polygons_are_planar_for_metric_uvs(built):
    for a in built:
        for part in a.parts:
            for face in part.faces:
                if len(face) == 3:
                    continue
                pts = [part.vertices[i] for i in face]
                n = g.face_normal(pts)
                c = [sum(p[k] for p in pts) / len(pts) for k in range(3)]
                assert max(abs(sum((p[k] - c[k]) * n[k] for k in range(3))) for p in pts) < 1e-5, (a.name, part.name)


def test_wall_ads_cover_their_occluder_box(data):
    """Panel+frame world AABB must contain the layout occluder ``occ-ad-NN`` (brief rule)."""
    occ = {o["id"]: o for o in data["occluders"]}
    for spec in [a for a in data["ads"] if a["kind"] == "wall"]:
        a = ads.build_ad(spec)[0]
        assert a.meta["occludes"] == [f"occ-{spec['id']}"]
        lo, hi = g.bounds([g.transformed(p, 0.0, a.origin) for p in a.parts])
        box = occ[f"occ-{spec['id']}"]
        assert all(l <= m + TOL for l, m in zip(lo, box["min"])), (a.name, lo, box["min"])
        assert all(h >= m - TOL for h, m in zip(hi, box["max"])), (a.name, hi, box["max"])


def test_mounted_ads_bracket_into_the_wall_and_stay_in_front(data):
    """Wall/street ads: plates anchor into the facade, nothing sinks more than 3 cm in."""
    for spec in [a for a in data["ads"] if a["kind"] in ("wall", "street")]:
        a = ads.build_ad(spec)[0]
        local = _local(a, spec)
        lo, hi = g.bounds(local)
        assert -ads.WALL_OFF - 0.03 <= lo[2] < -ads.WALL_OFF + TOL, (a.name, lo[2])  # plate buried <=3cm
        assert hi[2] <= 0.3, (a.name, hi[2])                    # modest projection off the facade
        arms = [p for p in local if p.name.startswith("frame") or "arm" in p.name]
        assert g.bounds(arms)[0][2] < -0.06, a.name             # arms reach back toward the wall


def test_holo_face_sits_just_in_front_of_the_frame(data):
    """ホロ面は枠の 0.03 手前: the gap between the frame front and the holo back is ~0.03."""
    for spec in data["ads"]:
        for a in ads.build_ad(spec):
            local = _local(a, spec)
            holo = [p for p in local if p.material.startswith("holo_")]
            if not holo:
                continue
            frame = [p for p in local if p.name.startswith("frame")]
            assert frame, a.name
            gap = g.bounds(holo)[0][2] - g.bounds(frame)[1][2]
            assert gap == pytest.approx(0.03, abs=0.011), (a.name, gap)


def test_float_projector_and_lens_sit_below_the_panel(data):
    for spec in [a for a in data["ads"] if a["kind"] == "float"]:
        for a in ads.build_ad(spec):
            if a.name.endswith("-panel"):
                continue
            local = _local(a, spec)
            lens = [p for p in local if p.material == "neon_cyan"]
            assert len(lens) == 1, a.name
            # the lens points up at the panel: its top stays below the canvas bottom
            assert g.bounds(lens)[1][1] < -spec["size"][1] / 2, a.name
            housing = [p for p in local if p.name.startswith("housing")]
            assert housing and g.bounds(housing)[1][1] < -spec["size"][1] / 2, a.name


def test_float_supports(data):
    """Pole-mounted floats plant a pole on the ground; the others float free. Nothing rises above
    the frame of a float (a cable drop line ending in mid-air there read as a stray line)."""
    for spec in [a for a in data["ads"] if a["kind"] == "float"]:
        for a in ads.build_ad(spec):
            if a.name.endswith("-panel"):
                continue
            local = _local(a, spec)
            lo, hi = g.bounds(local)
            pole = [p for p in local if p.name == "pole"]
            if pole:
                assert lo[1] == pytest.approx(-spec["position"][1], abs=0.02), a.name  # foot on the ground
                assert spec["anim"] == "spin", a.name                  # a mast-mounted float always spins
            else:
                assert a.meta["support"] == "none" and spec["anim"] == "none", a.name
            assert hi[1] <= spec["size"][1] / 2 + ads.THIN_W + 1e-6, a.name


def test_holo_canvas_aspect(data):
    """Every canvas is 2:1 landscape, the aspect of the ad sprite frames shown across it."""
    from modeling.slum02 import layout as L
    for spec in data["ads"]:
        w, h = spec["size"]
        assert w / h == pytest.approx(L.AD_ASPECT, abs=0.01), (spec["id"], w, h)


def test_spin_mount_and_panel_split(data):
    for spec in [a for a in data["ads"] if a["anim"] == "spin"]:
        pair = ads.build_ad(spec)
        assert [a.name for a in pair] == [f"{spec['id']}-mount", f"{spec['id']}-panel"]
        mount, panel = pair
        assert mount.origin == pytest.approx(tuple(spec["position"]))
        local_m = _local(mount, spec)
        local_p = _local(panel, spec)
        # the mount top (projector box) stays below the panel bottom edge
        assert g.bounds(local_m)[1][1] < -spec["size"][1] / 2, spec["id"]
        # the panel is the thin frame + the holo canvas centred on the pivot
        assert len(local_p) == 2 and {p.material for p in local_p} == {"steel_dark", spec["material"]}


def test_club_ads_clear_the_sign_board_and_entrance(data):
    """R18: the club street ads must not cover the physical sign board or the door."""
    from modeling.slum02 import nightlife
    checked = 0
    for spec in data["clubs"]:
        ad = next((a for a in data["ads"] if a.get("mount") == spec["id"]), None)
        if ad is None:
            continue
        club = nightlife.build_club(spec, data)
        f = club.meta["frame"]
        p = g.rotate_y((ad["position"][0] - club.origin[0], 0.0, ad["position"][2] - club.origin[2]), -f["yaw"])
        ax0, ax1 = p[0] - ad["size"][0] / 2, p[0] + ad["size"][0] / 2
        ay0, ay1 = ad["position"][1] - ad["size"][1] / 2, ad["position"][1] + ad["size"][1] / 2
        for x0, y0, x1, y1 in (f["board"], f["door"]):
            assert ax1 <= x0 + TOL or ax0 >= x1 - TOL or ay1 <= y0 + TOL or ay0 >= y1 - TOL, \
                (spec["id"], (ax0, ay0, ax1, ay1), (x0, y0, x1, y1))
        # and it still hangs on the facade, clear of the edge columns (0.05 test pad)
        w, _d = nightlife._dims(spec)
        assert max(abs(ax0), abs(ax1)) <= w / 2 - nightlife.COL_W - 0.05 + TOL, spec["id"]
        checked += 1
    assert checked == 2


def test_facade_ads_stand_clear_of_their_building(data):
    """Nothing on the tower or club front (fins, slab lips, balconies, parasite rooms, AC units, neon
    strips, columns, canopies) or overhead (cables, bridges, hanging signs) comes between a wall/street
    ad's frame back and half a metre in front of it inside its frame: the sprite quad in front of the
    holo face would otherwise be cut by it. Checked on the built geometry."""
    from modeling.slum02 import nightlife, overhead, towers
    mounts = {t["id"]: t for t in data["towers"]} | {c["id"]: c for c in data["clubs"]}
    wiring = overhead.overhead_assemblies(data)
    checked = 0
    for spec in [a for a in data["ads"] if a["kind"] in ("wall", "street")]:
        m = mounts[spec["mount"]]
        mount = nightlife.build_club(m, data) if m["id"].startswith("club") else towers.build_tower(m)
        yaw = math.radians(spec["rotation"])
        n, u = (math.sin(yaw), math.cos(yaw)), (math.cos(yaw), -math.sin(yaw))
        px, py, pz = spec["position"]
        hw, hh = spec["size"][0] / 2 + ads.FRAME_W, spec["size"][1] / 2 + ads.FRAME_W
        hits = set()
        for asm in [mount, *wiring]:
            for part in asm.parts:
                pts = [(x + asm.origin[0] - px, y + asm.origin[1] - py, z + asm.origin[2] - pz)
                       for x, y, z in part.vertices]
                for face in part.faces:
                    vs = [pts[i] for i in face]
                    ns = [v[0] * n[0] + v[2] * n[1] for v in vs]
                    if max(ns) <= -ads.FRAME_D / 2 or min(ns) >= 0.5:
                        continue
                    us, ys = [v[0] * u[0] + v[2] * u[1] for v in vs], [v[1] for v in vs]
                    if min(us) < hw and max(us) > -hw and min(ys) < hh and max(ys) > -hh:
                        hits.add(f"{asm.name}:{part.name}")
        assert not hits, (spec["id"], sorted(hits))
        checked += 1
    assert checked == 20


def test_sector_registration_and_budget(data, built):
    from modeling.slum02.sectors import sector_assemblies
    assert [x.name for x in sector_assemblies(data, "ads")] == [a.name for a in built]
    assert sum(g.triangle_count(p) for a in built for p in a.parts) <= 20000
