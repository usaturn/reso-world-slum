"""The factory lot's big pieces were thrown out towards the ring streets so avatars can move
around the centre (create-reso-world spec 2026-10-10-slum02-plaza-open-center-design.md)."""
import math

import pytest

from modeling.slum02 import geometry as g
from modeling.slum02 import plaza
from modeling.slum02 import postprocess as pp
from modeling.slum02.layout import _extent, _to_local, build_layout
from modeling.slum02.sectors import SECTORS, sector_assemblies

MOVED = ("plaza-columns", "plaza-crane-rail", "plaza-truss", "plaza-press", "plaza-conveyor", "plaza-tank",
         "plaza-machine-bases")
THROWN = ("plaza-crane-rail", "plaza-truss", "plaza-press", "plaza-conveyor", "plaza-tank")
CENTRE = 7.0
LEANS = {0: "tower-17", 2: "tower-18"}


@pytest.fixture(scope="module")
def data():
    return build_layout()


@pytest.fixture(scope="module")
def named(data):
    return {a.name: a for a in plaza.plaza_assemblies(data)}


def _support(x, z, streets):
    """Surface under (x, z): plaza floor, street, or the ground between (curbs ignored)."""
    if abs(x) < 10 and abs(z) < 10:
        return plaza.FLOOR_TOP
    if any(s["min"][0] <= x <= s["max"][0] and s["min"][1] <= z <= s["max"][1] for s in streets):
        return 0.08
    return 0.10


def test_centre_is_clear(named):
    for name in MOVED:
        for p in named[name].parts:
            for x, y, z in p.vertices:
                assert not (abs(x) < CENTRE and abs(z) < CENTRE and y > plaza.FLOOR_TOP + 0.01), (name, p.name)


def test_thrown_pieces_rest_on_the_surface_under_them(data, named):
    streets = data["streets"]
    for name in THROWN:
        gaps = [v[1] - _support(v[0], v[2], streets) for p in named[name].parts for v in p.vertices]
        assert min(gaps) >= -0.03, name          # nothing sinks into the floor or street
        assert min(gaps) <= 0.05, name           # and it does not float
    fallen = [p for p in named["plaza-columns"].parts if p.name.startswith("fallen-")]
    gaps = [v[1] - _support(v[0], v[2], streets) for p in fallen for v in p.vertices]
    assert -0.03 <= min(gaps) <= 0.05


def _face_gap(tower, x, z):
    """Signed distance outside the near face of ``tower`` (the face its column fell against)."""
    w, d = _extent(tower)
    lx, lz = _to_local(tower, x, z)
    return abs(lz) - d / 2 if abs(lz) / (d / 2) > abs(lx) / (w / 2) else abs(lx) - w / 2


def test_leaning_columns_rest_on_their_towers(data, named):
    towers = {t["id"]: t for t in data["towers"]}
    parts = named["plaza-columns"].parts
    for k, tower_id in LEANS.items():
        tower = towers[tower_id]
        shaft = [v for p in parts if p.name.startswith(f"shaft-{k}-") for v in p.vertices]
        gap = min(_face_gap(tower, v[0], v[2]) for v in shaft)
        assert abs(gap) <= 0.05, (k, gap)
        # The top stays below the collapsed zone of the tower it leans on.
        assert max(v[1] for v in shaft) < tower["core_height"], k


def test_press_blocks_the_west_street(data, named):
    ring_w = next(s for s in data["streets"] if s["id"] == "ring-w")
    lo, hi = g.bounds(named["plaza-press"].parts)
    assert lo[0] <= ring_w["min"][0] and hi[0] >= ring_w["max"][0]
    assert ring_w["min"][1] <= lo[2] and hi[2] <= ring_w["max"][1]


# --------------------------------------------------------------------------- no clipping into other sectors


def _triangles(m):
    for f in m.faces:
        for i in range(1, len(f) - 1):
            yield m.vertices[f[0]], m.vertices[f[i]], m.vertices[f[i + 1]]


def _edges(m):
    seen = set()
    for f in m.faces:
        for a, b in zip(f, (*f[1:], f[0])):
            if (b, a) not in seen:
                seen.add((a, b))
                yield m.vertices[a], m.vertices[b]


def _hit(p0, p1, tri):
    """Point where segment p0-p1 crosses triangle ``tri`` (Moller-Trumbore), or None."""
    a, b, c = tri
    d = g.sub(p1, p0)
    e1, e2 = g.sub(b, a), g.sub(c, a)
    h = g.cross(d, e2)
    det = g.dot(e1, h)
    if abs(det) < 1e-12:
        return None
    s = g.sub(p0, a)
    u = g.dot(s, h) / det
    if not 0.0 <= u <= 1.0:
        return None
    q = g.cross(s, e1)
    v = g.dot(d, q) / det
    if v < 0.0 or u + v > 1.0:
        return None
    t = g.dot(e2, q) / det
    return tuple(p0[i] + d[i] * t for i in range(3)) if 0.0 <= t <= 1.0 else None


def _overlap(a, b, tol):
    return all(a[0][i] < b[1][i] - tol and b[0][i] < a[1][i] - tol for i in range(3))


def _crossings(p, q):
    for tri in _triangles(p):
        for e in _edges(q):
            if (x := _hit(*e, tri)) is not None:
                yield x
    for tri in _triangles(q):
        for e in _edges(p):
            if (x := _hit(*e, tri)) is not None:
                yield x


def test_no_clipping_into_other_sectors(data, named):
    # Region the thrown pieces reach: the ring streets up to the facing towers, stalls and shacks.
    region = ((-18.0, -1.0, -18.0), (18.0, 12.0, 18.0))
    others = []
    for sector in SECTORS:
        if sector in ("plaza", "ground", "backdrop"):
            continue
        for a in sector_assemblies(data, sector):
            for q in a.parts:
                q = g.transformed(q, 0.0, a.origin)
                box = g.bounds([q])
                if _overlap(box, region, 0.0):
                    others.append((a.name, q, box))
    tips = {}
    for k, (x, z, tilt, h, heading) in enumerate(data["plaza_features"]["columns"]):
        if k in LEANS:
            t, a = math.radians(tilt), math.radians(heading)
            length = h - 0.185
            tips[LEANS[k]] = (x + math.cos(a) * math.sin(t) * length, 0.185 + math.cos(t) * length,
                              z + math.sin(a) * math.sin(t) * length)
    for name in MOVED:
        for p in named[name].parts:
            pbox = g.bounds([p])
            for owner, q, qbox in others:
                if not _overlap(pbox, qbox, 0.01):
                    continue
                for x in _crossings(p, q):
                    # A leaning column may touch the facade it rests on, but only with its top.
                    tip = tips.get(owner) if name == "plaza-columns" else None
                    assert tip is not None and math.dist(x, tip) < 0.6, (name, p.name, owner, q.name, x)


# --------------------------------------------------------------------------- colliders and the floodlight


def _rotate(q, v):
    x, y, z, w = q
    m = ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
         (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
         (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))
    return tuple(sum(m[r][c] * v[c] for c in range(3)) for r in range(3))


def _share_inside(slot, size, vertices, margin):
    """Share of ``vertices`` inside the collider box (in its own frame) grown by ``margin``."""
    q = slot["rotation"]
    inv = (-q[0], -q[1], -q[2], q[3])
    inside = 0
    for v in vertices:
        local = _rotate(inv, g.sub(v, slot["position"]))
        inside += all(abs(local[i]) <= size[i] / 2 + margin for i in range(3))
    return inside / len(vertices)


def test_colliders_follow_the_moved_pieces(data, named):
    slots = {s["slot"]["key"]: s for s in pp.collider_slots(data)}
    for kind in ("press", "conveyor", "tank"):
        s = slots[f"collider-plaza-{kind}"]
        a = named[f"plaza-{kind}"]
        loose = set(a.meta.get("loose", ()))
        verts = [v for p in a.parts if p.name not in loose for v in p.vertices]
        # The boxes approximate the bodies (an open door or a riser may stick out); a wrong rotation
        # would leave most of the machine outside.
        assert _share_inside(s["slot"], s["components"][0]["fields"]["Size"], verts, 0.1) >= 0.95, kind
    for k in range(5):
        s = slots[f"collider-column-{k + 1:02d}"]
        verts = [v for p in named["plaza-columns"].parts if p.name.startswith(f"shaft-{k}-") for v in p.vertices]
        assert _share_inside(s["slot"], s["components"][0]["fields"]["Size"], verts, 0.05) == 1.0, k


def test_floodlight_hangs_from_column_1(data):
    x, z, _tilt, height, _heading = data["plaza_features"]["columns"][1]
    flood = next(l for l in data["lights"] if l.get("target") == "east-wall")
    px, py, pz = flood["position"]
    assert 0.25 <= math.hypot(px - x, pz - z) <= 0.5      # just outside the H section, not inside it
    assert height - 0.6 <= py <= height
