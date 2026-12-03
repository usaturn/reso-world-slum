"""Static colliders follow the visible shapes, so an avatar never bumps into air (a transparent wall)."""
import math
import random

from modeling.slum02 import SEED, plaza
from modeling.slum02 import geometry as g
from modeling.slum02 import postprocess as pp
from modeling.slum02.layout import STREET_TOP, _extent, _to_world, build_layout
from modeling.slum02.nightlife import SETBACK

# Thin protrusions the machine boxes leave out on purpose: an open door, a hanging hose, a leaning
# ladder, a cover lying on the street and a riser pipe are easier to brush past than a wall of air.
LEFT_OUT = {
    "tank": ("tank-ladder", "tank-manway-cover", "tank-riser"),
    "press": ("press-control-door", "press-flake-door", "press-hose-b"),
}


def _box_corners_xz(slot, size):
    x, y, z, w = slot["rotation"]
    assert abs(x) < 1e-9 and abs(z) < 1e-9          # building boxes only turn about Y
    yaw = 2 * math.atan2(y, w)
    cx, _, cz = slot["position"]
    corners = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            p = g.rotate_y((sx * size[0] / 2, 0.0, sz * size[2] / 2), yaw)
            corners.append((cx + p[0], cz + p[2]))
    return corners


def _footprint_corners(item, front_setback=0.0):
    """Corners of the layout footprint (extents along world X/Z before the residual yaw)."""
    w, d = _extent(item)
    x0, x1, z0, z1 = -w / 2, w / 2, -d / 2, d / 2
    if front_setback:
        if item["front"] == "-x":
            x0 += front_setback
        elif item["front"] == "+x":
            x1 -= front_setback
        elif item["front"] == "-z":
            z0 += front_setback
        else:
            z1 -= front_setback
    return [_to_world(item, x, z) for x in (x0, x1) for z in (z0, z1)]


def test_building_colliders_match_the_buildings():
    layout = build_layout()
    slots = {s["slot"]["key"]: s for s in pp.collider_slots(layout)}
    for kind in ("towers", "clubs", "shacks"):
        for item in layout[kind]:
            s = slots[f"collider-{item['id']}"]
            got = _box_corners_xz(s["slot"], s["components"][0]["fields"]["Size"])
            # Clubs: the ground-floor shopfront is recessed under the upper floors; leave that open.
            want = _footprint_corners(item, SETBACK if kind == "clubs" else 0.0)
            for corner in want:
                assert min(math.dist(corner, c) for c in got) < 0.01, (item["id"], corner, got)


def test_machine_colliders_hug_their_bodies():
    built = {
        "tank": plaza._tank(0.0, 0.0, 0.0, random.Random(SEED + 608), ground=STREET_TOP),
        "press": plaza._press(0.0, 0.0, 0.0, random.Random(SEED + 606), guard_at=(0.0, 0.0, 0.0)),
    }
    for kind, a in built.items():
        loose = set(a.meta.get("loose", ()))
        body = [p for p in a.parts if p.name not in loose and not p.name.startswith(LEFT_OUT[kind])]
        lo, hi = g.bounds(body)
        center, size = pp.MACHINE_COLLIDERS[kind]
        for i in range(3):
            assert center[i] - size[i] / 2 >= lo[i] - 0.15, (kind, i)
            assert center[i] + size[i] / 2 <= hi[i] + 0.15, (kind, i)
