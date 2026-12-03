"""Central plaza: the ruined factory lot (floor, pits, steel, machinery, burnt car, fire barrel)
and the huge east wall. The image mural on the wall is not geometry: postprocess adds it
as a textured quad in front of the wall face (``postprocess.mural_slots``).

Pure Python and deterministic. Coordinates are Resonite XYZ (Y up, metres, +Z north).
Every assembly except ``east-wall`` is authored in world space around origin (0, 0, 0);
``east-wall`` parts are local to its origin ``(9.6, FLOOR_TOP - 0.12, 0)``.

R11 winding rule: every part is a closed shell with outward winding (positive signed
volume). Hand-built shells go through ``_outward`` which flips a consistently wound
shell if it came out inside-out, so no part depends on Blender's normal recalculation.

The wall wear masks (``east-wall`` ``meta["sprays"]``) are pure Python; the Blender hook
(``blender_hook``) bakes the Geometry Nodes rubble scatter (``rubble_prototypes`` on
``scatter_surface``) into ``plaza-rubble``.
"""
from __future__ import annotations

import dataclasses
import math
import random
from collections.abc import Callable, Sequence
from typing import Any

from modeling.slum02 import SEED
from modeling.slum02 import geometry as g
from modeling.slum02.materials import BLENDER_PREFIX
from modeling.slum02.sectors import register, register_blender_hook
from modeling.slum02.vcolor import Spray, value_noise3, vertex_colors

FLOOR_TOP = 0.12
WALL_ORIGIN = (9.6, FLOOR_TOP - 0.12, 0.0)
WALL_HEIGHT = 8.8
WALL_FRONT_X = 9.2
PILASTER_Z = (-8.0, -4.0, 0.0, 4.0, 8.0)
PILASTER_STUB_TOP = 1.7          # centre pilasters are broken off low, below the mural
RAIL_HEIGHT = 7.0
FORM_JOINTS_Y = (1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 8.4)          # formwork panel joints (fins), wall-local
FORM_JOINTS_Z = (-9.6, -7.2, -4.8, -2.4, 0.0, 2.4, 4.8, 7.2, 9.6)
TAG_COLORS = ((0.6, 1.0, 0.3), (0.3, 0.9, 1.0), (1.0, 0.3, 0.8))

Vec = tuple[float, float, float]
_BOX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


# --------------------------------------------------------------------------- vector helpers


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


# Shared vector/shell helpers live in geometry.py (Task 8 fix: deduplicated copies).
_sub, _mul, _dot, _cross, _norm = g.sub, g.mul, g.dot, g.cross, g.norm
signed_volume = g.signed_volume
_outward, _planarize, _combine, _fan_prism = g.outward, g.planarize, g.combine, g.fan_prism
_basis, _frame, _beam = g.basis, g.frame, g.beam


# --------------------------------------------------------------------------- mesh helpers


def _tessellate(m: g.MeshData, max_edge: float) -> g.MeshData:
    """Split quads into a bilinear grid (no edge above ``max_edge``) so per-vertex wear and AO resolve.

    Both quads on a shared edge derive the same split count from that edge, and vertices are
    interned, so a closed shell stays closed. Triangles must already be short (bevel corners).
    """
    b = g.GridBuilder()
    for face in m.faces:
        pts = [m.vertices[i] for i in face]
        if len(pts) == 3:
            if max(math.dist(pts[k], pts[k - 1]) for k in range(3)) > max_edge + 1e-9:
                raise ValueError(f"{m.name}: long triangle edge cannot be tessellated without T-junctions")
            b.faces.append(tuple(b.v(p) for p in pts))
            continue
        if len(pts) != 4:
            raise ValueError(f"{m.name}: only quads and short triangles can be tessellated")
        p0, p1, p2, p3 = pts
        nu = max(1, math.ceil(max(math.dist(p0, p1), math.dist(p3, p2)) / max_edge - 1e-9))
        nv = max(1, math.ceil(max(math.dist(p0, p3), math.dist(p1, p2)) / max_edge - 1e-9))

        def at(i, j):
            u, v = i / nu, j / nv
            return tuple((1 - u) * (1 - v) * p0[k] + u * (1 - v) * p1[k] + u * v * p2[k] + (1 - u) * v * p3[k] for k in range(3))
        for i in range(nu):
            for j in range(nv):
                b.quad(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
    return b.build(m.name, m.material)


def _hexa(name: str, corners: Sequence[Sequence[float]], material: str) -> g.MeshData:
    """Deformed box from 8 corners in ``geometry.box`` order (-x-y-z, +x-y-z, +x+y-z, -x+y-z, ... +z)."""
    return _outward(g.mesh(name, corners, _BOX_FACES, material))


def _block(name: str, x0: float, x1: float, z0: float, z1: float, y0: float,
           tops: Sequence[float], material: str, bottoms: Sequence[float] | None = None) -> g.MeshData:
    """Axis-aligned footprint with independent corner heights; ``tops``/``bottoms`` at (x0,z0),(x1,z0),(x1,z1),(x0,z1)."""
    b = bottoms or (y0, y0, y0, y0)
    t = tops
    return _hexa(name, ((x0, b[0], z0), (x1, b[1], z0), (x1, t[1], z0), (x0, t[0], z0),
                        (x0, b[3], z1), (x1, b[2], z1), (x1, t[2], z1), (x0, t[3], z1)), material)


def _move(m: g.MeshData, offset: Sequence[float], yaw: float = 0.0, name: str | None = None) -> g.MeshData:
    return g.transformed(m, yaw, offset, name)


def _cells(name: str, node: Callable[[int, int, int], Sequence[float]], ni: int, nj: int,
           solid: Callable[[int, int], bool], material: str, periodic: bool = False) -> g.MeshData:
    """Closed shell of hexahedral cells (i, j) with k=0/1 layers; faces between solid cells are dropped."""
    b = g.GridBuilder()

    def is_solid(i: int, j: int) -> bool:
        if periodic:
            i %= ni
        elif not 0 <= i < ni:
            return False
        return 0 <= j < nj and solid(i, j)

    def p(i: int, j: int, k: int):
        return node(i % ni if periodic else i, j, k)

    for i in range(ni):
        for j in range(nj):
            if not is_solid(i, j):
                continue
            c = [p(i + sa, j + sb, sc) for sa, sb, sc in
                 ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]
            emit = [True, True, not is_solid(i, j - 1), not is_solid(i + 1, j), not is_solid(i, j + 1), not is_solid(i - 1, j)]
            for face, on in zip(_BOX_FACES, emit):
                if on:
                    b.faces.append(tuple(b.v(c[k]) for k in face))
    return _outward(b.build(name, material))


def _sweep(name: str, pts: Sequence[Vec], across: Sequence[Vec], normals: Sequence[Vec],
           width: float, thick: float, material: str) -> g.MeshData:
    """Closed flat strip along ``pts``; ``across``/``normals`` are per-point unit vectors."""
    def node(i, j, k):
        return _add(_add(pts[i], _mul(across[i], (j - 0.5) * width)), _mul(normals[i], (k - 0.5) * thick))
    return _cells(name, node, len(pts) - 1, 1, lambda i, j: True, material)


def _revolve(name: str, profile: Sequence[tuple[float, float]], segments: int, material: str,
             loop: bool = False) -> g.MeshData:
    """Solid of revolution around local +Y; profile entries are (radius, y); radius 0 makes a pole."""
    b = g.GridBuilder()

    def ring(r, y):
        if r <= 1e-9:
            return [b.v((0.0, y, 0.0))] * segments
        return [b.v((r * math.cos(math.tau * s / segments), y, r * math.sin(math.tau * s / segments))) for s in range(segments)]

    rings = [ring(r, y) for r, y in profile]
    pairs = list(zip(rings, rings[1:])) + ([(rings[-1], rings[0])] if loop else [])
    for a, c in pairs:
        for s in range(segments):
            quad = (a[s], a[(s + 1) % segments], c[(s + 1) % segments], c[s])
            face = tuple(v for k, v in enumerate(quad) if v != quad[k - 1])
            if len(face) >= 3:
                b.faces.append(face)
    return _outward(b.build(name, material))


def h_beam(name: str, length: float, depth: float = 0.4, flange: float = 0.3, t: float = 0.025,
           material: str = "rust", rng: random.Random | None = None, tear: float = 0.0,
           tear_bottom: float = 0.0) -> g.MeshData:
    """H section (two flanges + web), long in +Y from 0 to ``length``, depth along X.

    ``tear``/``tear_bottom`` shorten each plate corner by a random amount so torn ends are ragged.
    """
    def cut(amount):
        if not amount or rng is None:
            return (0.0, 0.0, 0.0, 0.0)
        return tuple(rng.uniform(0.0, amount) for _ in range(4))

    hd, hf = depth / 2, flange / 2
    plates = (("fa", hd - t, hd, -hf, hf), ("fb", -hd, -hd + t, -hf, hf), ("web", -hd + t, hd - t, -t / 2, t / 2))
    parts = []
    for tag, x0, x1, z0, z1 in plates:
        top, bot = cut(tear), cut(tear_bottom)
        parts.append(_block(f"{name}-{tag}", x0, x1, z0, z1, 0.0, [length - c for c in top], material, bottoms=list(bot)))
    return _combine(name, parts, material)


def _bolt(name: str, x: float, y: float, z: float, stick: float = 0.12) -> g.MeshData:
    """Anchor bolt with hex nut and square washer, standing on the surface at height ``y``."""
    washer = g.box(f"{name}-washer", (x, y + 0.005, z), (0.1, 0.01, 0.1), "steel_dark")
    nut = g.cylinder(f"{name}-nut", (x, y + 0.01 + 0.0175, z), 0.036, 0.035, 6, "steel_dark")
    rod = g.cylinder(f"{name}-rod", (x, y + stick / 2, z), 0.016, stick, 8, "steel_dark")
    return _combine(name, [washer, nut, rod], "steel_dark")


# --------------------------------------------------------------------------- east wall


def _to_wall(m: g.MeshData, name: str | None = None) -> g.MeshData:
    """Wall-local (a = world Z along the wall, y, c = +towards the plaza) -> part coordinates."""
    return g.transformed(m, -math.pi / 2, (0.0, 0.0, 0.0), name)


def _free_runs(lo: float, hi: float, blocked: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The parts of ``[lo, hi]`` outside the ``blocked`` intervals."""
    runs, start = [], lo
    for b0, b1 in sorted(blocked):
        if b0 > start:
            runs.append((start, min(b0, hi)))
        start = max(start, b1)
    if start < hi:
        runs.append((start, hi))
    return [r for r in runs if r[1] - r[0] > 1e-6]


def _wall_sprays(rng: random.Random) -> list[Spray]:
    sprays: list[Spray] = []
    # Other crews' tags low on the wall (0.5-3 m), clear of the mural.
    for k, (z, y) in enumerate(((9.3, 1.2), (7.0, 2.4), (5.6, 0.8), (-7.4, 1.5), (-8.6, 2.7), (-9.4, 0.7))):
        sprays.append(Spray((WALL_FRONT_X, y, z), round(rng.uniform(0.5, 0.8), 3), TAG_COLORS[k % 3], 0.45))
    # Rain streaks below the four window recesses and grime at the foot of the wall.
    for z in (-9.15, 9.15):
        for y in (3.9, 3.2, 6.1, 5.5):
            sprays.append(Spray((WALL_FRONT_X, y, z), 0.45, (0.55, 0.53, 0.5), 0.5))
    for k in range(9):
        sprays.append(Spray((WALL_FRONT_X, 0.2, -9.0 + 2.25 * k), 1.3, (0.6, 0.56, 0.5), 0.4))
    return sprays


def _east_wall(rng: random.Random) -> g.Assembly:
    windows = [(8.7, 4.4, 9.6, 5.6), (8.7, 6.6, 9.6, 7.8), (-9.6, 4.4, -8.7, 5.6), (-9.6, 6.6, -8.7, 7.8)]
    parts: list[g.MeshData] = []
    body = g.wall_with_openings("wall-body", 20.0, WALL_HEIGHT, 0.8, windows, 0.3, 0.25, "wall_concrete")
    parts.append(_to_wall(body))
    ht = 0.4
    # Window sills (small projecting ledges).
    for k, (a0, y0, a1, _y1) in enumerate(windows):
        parts.append(_to_wall(g.beveled_box(f"wall-sill-{k}", ((a0 + a1) / 2, y0 - 0.06, ht + 0.05),
                                            (a1 - a0 + 0.2, 0.12, 0.1), 0.02, "wall_concrete")))
    # Formwork joints (raised fins) on every 2.4 x 1.2 m form panel joint, the 0.4 m filler panels at
    # the ends included, and form-tie plugs on both faces. On the front the fins stop at the window
    # recesses. The wall texture (cast-concrete) carries the same panel grid.
    for side, c in ((1, ht + 0.002), (-1, -ht - 0.002)):
        tag = "front" if side > 0 else "back"
        for k, y in enumerate(FORM_JOINTS_Y):
            blocked = [(w[0] - 0.1, w[2] + 0.1) for w in windows if side > 0 and w[1] < y < w[3]]
            for r, (a0, a1) in enumerate(_free_runs(-9.98, 9.98, blocked)):
                parts.append(_to_wall(g.box(f"wall-joint-{tag}-h{k}-{r}", ((a0 + a1) / 2, y, c), (a1 - a0, 0.02, 0.006), "wall_concrete_joint")))
        for k, a in enumerate(FORM_JOINTS_Z):
            blocked = [(w[1], w[3]) for w in windows if side > 0 and w[0] - 0.02 <= a <= w[2] + 0.02]
            for r, (y0, y1) in enumerate(_free_runs(0.02, WALL_HEIGHT - 0.02, blocked)):
                parts.append(_to_wall(g.box(f"wall-joint-{tag}-v{k}-{r}", (a, (y0 + y1) / 2, c), (0.02, y1 - y0, 0.006), "wall_concrete_joint")))
        ties = []
        for i in range(22):
            a = -9.45 + 0.9 * i
            for j in range(7):
                y = 0.6 + 1.2 * j
                if any(w[0] - 0.1 < a < w[2] + 0.1 and w[1] - 0.1 < y < w[3] + 0.1 for w in windows):
                    continue
                ties.append(g.box(f"tie-{tag}-{i}-{j}", (a, y, c), (0.045, 0.045, 0.006), "wall_concrete_joint"))
        parts.append(_to_wall(_combine(f"wall-ties-{tag}", ties, "wall_concrete_joint")))
    # Pilasters on the plaza side; the centre three are broken off below the mural.
    for k, a in enumerate(PILASTER_Z):
        if k in (0, 4):
            top = WALL_HEIGHT - 0.02
            parts.append(_to_wall(g.beveled_box(f"wall-pilaster-{k}", (a, top / 2, ht + 0.175), (0.6, top, 0.35), 0.03, "wall_concrete")))
        else:
            tops = [PILASTER_STUB_TOP - rng.uniform(0.0, 0.35) for _ in range(4)]
            parts.append(_to_wall(_block(f"wall-pilaster-{k}", a - 0.3, a + 0.3, ht, ht + 0.35, 0.0, tops, "wall_concrete")))
            for s in range(2):
                y1 = max(tops) + rng.uniform(0.15, 0.4)
                pa = a + (-0.18 if s == 0 else 0.18)
                parts.append(_to_wall(g.tube(f"wall-stub-bar-{k}-{s}", [(pa, 1.1, ht + 0.25), (pa, y1, ht + 0.25),
                                                                        (pa + rng.uniform(-0.1, 0.1), y1 + 0.12, ht + 0.25 + rng.uniform(0.02, 0.12))],
                                             0.012, 5, "rust")))
    # Crumbling crown: irregular blocks along the top, 20 % missing; rebar sticks out of the gaps.
    a = -10.0
    k = 0
    gaps: list[tuple[float, float]] = []
    crown_tops: list[tuple[float, float, float]] = []
    while a < 10.0 - 1e-6:
        step = min(rng.uniform(0.4, 1.6), 10.0 - a)
        if step < 0.3:
            step = 10.0 - a
        a1 = a + step
        if rng.random() < 0.2:
            gaps.append((a, a1))
        else:
            h = rng.uniform(0.2, 1.2)
            tops = [WALL_HEIGHT + h * rng.uniform(0.55, 1.0) for _ in range(4)]
            front = ht - rng.uniform(0.0, 0.2)
            back = -ht + rng.uniform(0.0, 0.2)
            inset = 0.02 if a > -9.99 else 0.0
            parts.append(_to_wall(_block(f"wall-crown-{k:02d}", a + inset, a1 - (0.02 if a1 < 9.99 else 0.0), back, front,
                                         WALL_HEIGHT - 0.03, tops, "wall_concrete")))
            crown_tops.append((a, a1, min(tops)))
            k += 1
        a = a1
    spots: list[tuple[float, float]] = []
    for a0, a1 in gaps:
        n = max(1, int((a1 - a0) / 0.35))
        spots += [(a0 + (a1 - a0) * (s + 0.5) / n, WALL_HEIGHT) for s in range(n)]
    for a0, a1, top in crown_tops:
        spots.append(((a0 + a1) / 2, top))
    rng.shuffle(spots)
    spots = sorted(spots[:18])
    while len(spots) < 18:  # always 18 bars (brief)
        spots.append((rng.uniform(-9.5, 9.5), WALL_HEIGHT))
    for k, (a, base_y) in enumerate(sorted(spots)):
        c = rng.choice((-0.28, 0.28)) + rng.uniform(-0.04, 0.04)
        rise = rng.uniform(0.3, 1.1)
        p0 = (a, base_y - 0.3, c)
        p1 = (a, base_y + rise, c)
        bend = rng.uniform(0.15, 0.5)
        p2 = (a + rng.uniform(-0.3, 0.3), base_y + rise + rng.uniform(-0.25, 0.1), max(-0.62, min(0.62, c + math.copysign(bend, c))))
        parts.append(_to_wall(g.tube(f"rebar-{k:02d}", [p0, p1, p2], 0.012, 5, "rust")))
    return g.Assembly("east-wall", "east-wall", "plaza", WALL_ORIGIN, parts,
                      meta={"sprays": _wall_sprays(rng)})


# --------------------------------------------------------------------------- floor + pits


def _pit_depth(k: int) -> float:
    return (0.9, 1.4)[k % 2]


def _crack(name: str, rng: random.Random, start: tuple[float, float], avoid: list[tuple[float, float, float, float]]) -> g.MeshData:
    heading = rng.uniform(0, math.tau)
    pts2 = [start]
    for _ in range(rng.randint(5, 9)):
        heading += rng.uniform(-0.7, 0.7)
        step = rng.uniform(0.35, 1.0)
        x = pts2[-1][0] + math.cos(heading) * step
        z = pts2[-1][1] + math.sin(heading) * step
        if abs(x) > 9.0 or abs(z) > 9.6 or any(r[0] - 0.2 < x < r[2] + 0.2 and r[1] - 0.2 < z < r[3] + 0.2 for r in avoid):
            break
        pts2.append((x, z))
    if len(pts2) < 3:
        pts2.append((pts2[-1][0] + 0.4, pts2[-1][1] + 0.2))
    pts = [(x, FLOOR_TOP, z) for x, z in pts2]
    across, normals = [], []
    for i in range(len(pts)):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
        t = _norm(_sub(b, a))
        across.append((-t[2], 0.0, t[0]))
        normals.append((0.0, 1.0, 0.0))
    return _sweep(name, pts, across, normals, 0.04, 0.008, "concrete_dark")


def _floor(data: dict[str, Any], rng: random.Random) -> g.Assembly:
    pits = [tuple(p) for p in data["plaza_features"]["pits"]]
    xs = g._splits(-10.0, 10.0, 0.5, [c for p in pits for c in (p[0], p[2])])
    zs = g._splits(-10.0, 10.0, 0.5, [c for p in pits for c in (p[1], p[3])])

    def in_pit(i, j):
        mx, mz = (xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
        return any(p[0] < mx < p[2] and p[1] < mz < p[3] for p in pits)

    parts = [_cells("floor-slab", lambda i, j, k: (xs[i], (0.0, FLOOR_TOP)[k], zs[j]), len(xs) - 1, len(zs) - 1,
                    lambda i, j: not in_pit(i, j), "factory_floor")]
    sprays: list[Spray] = []
    for k, (x0, z0, x1, z1) in enumerate(pits):
        d = _pit_depth(k)
        w = 0.12
        top = FLOOR_TOP - 0.01
        for s, (a0, a1, b0, b1) in enumerate(((x0, x1, z0, z0 + w), (x0, x1, z1 - w, z1), (x0, x0 + w, z0 + w, z1 - w), (x1 - w, x1, z0 + w, z1 - w))):
            parts.append(_block(f"pit-{k}-wall-{s}", a0, a1, b0, b1, -d, [top] * 4, "concrete_dark"))
        # Steel edge nosing around the rim.
        n = 0.07
        for s, (cx, cz, sx, sz) in enumerate((((x0 + x1) / 2, z0 + 0.015, x1 - x0 + 0.04, n), ((x0 + x1) / 2, z1 - 0.015, x1 - x0 + 0.04, n),
                                               (x0 + 0.015, (z0 + z1) / 2, n, z1 - z0 - 0.1), (x1 - 0.015, (z0 + z1) / 2, n, z1 - z0 - 0.1))):
            parts.append(g.box(f"pit-{k}-nosing-{s}", (cx, FLOOR_TOP - 0.01, cz), (sx, 0.03, sz), "steel_dark"))
        parts.append(g.box(f"pit-{k}-mud", ((x0 + x1) / 2, -d - 0.05, (z0 + z1) / 2), (x1 - x0, 0.1, z1 - z0), "mud"))
        wx0, wx1 = x0 + w + 0.02, x1 - w - rng.uniform(0.3, 0.7)
        wz0, wz1 = z0 + w + rng.uniform(0.1, 0.4), z1 - w - 0.02
        parts.append(g.box(f"pit-{k}-water", ((wx0 + wx1) / 2, -d + 0.03, (wz0 + wz1) / 2), (wx1 - wx0, 0.06, wz1 - wz0), "asphalt_wet"))
        sprays.append(Spray(((x0 + x1) / 2, FLOOR_TOP, (z0 + z1) / 2), max(x1 - x0, z1 - z0) * 0.9, (0.62, 0.6, 0.57), 0.6))
        # Ladder rungs cast into the pit wall.
        for r in range(int(d / 0.3)):
            y = -d + 0.35 + 0.3 * r
            parts.append(g.box(f"pit-{k}-rung-{r}", (x0 + w + 0.06, y, z0 + 0.45), (0.12, 0.025, 0.4), "rust"))
    # Pit 0 is a drain sump: half-covered by a broken grating; one grate panel fell in.
    x0, z0, x1, z1 = pits[0]
    bars = []
    for b in range(9):
        z = z0 + 0.15 + b * 0.1
        bars.append(g.box(f"grate-bar-{b}", ((x0 + x1) / 2 + 0.3, FLOOR_TOP - 0.03, z), (x1 - x0 - 0.8 + (0.4 if b % 3 else 0.0), 0.03, 0.02), "rust_dark"))
    for s, x in enumerate((x0 + 0.4, x1 - 0.12)):
        bars.append(g.box(f"grate-frame-{s}", (x, FLOOR_TOP - 0.03, z0 + 0.6), (0.04, 0.04, 0.95), "rust_dark"))
    parts.append(_combine("pit-0-grate", bars, "rust_dark"))
    fallen = [g.box(f"fallen-grate-bar-{b}", (b * 0.1 - 0.35, 0.0, 0.0), (0.02, 0.03, 0.9), "rust_dark") for b in range(8)]
    fallen.append(g.box("fallen-grate-frame", (0.0, -0.02, 0.0), (0.8, 0.02, 0.05), "rust_dark"))
    parts.append(g.transformed_xyz(_combine("pit-0-fallen-grate", fallen, "rust_dark"), 0.0, 0.3, math.radians(32),
                                   (x0 + 0.9, -_pit_depth(0) + 0.35, z1 - 0.6)))
    # Pit 1 is a machine pit crossed by a broken pipe.
    x0, z0, x1, z1 = pits[1]
    parts.append(g.pipe("pit-1-pipe", (x0 + 0.13, -0.6, z0 + 0.7), (x1 - 0.13, -0.75, z0 + 0.8), 0.09, "rust", 10))
    parts.append(g.pipe("pit-1-pipe-flange", (x0 + 0.9, -0.64, z0 + 0.72), (x0 + 0.95, -0.64, z0 + 0.72), 0.14, "rust_dark", 10))
    # Cracks: 12 dark polylines, width 0.04, 4 mm proud.
    starts = [(-7.0, -2.0), (-3.5, 1.5), (2.0, -1.0), (5.5, 4.5), (-6.5, 8.0), (0.0, 8.8), (-8.5, -8.8), (7.5, -7.5),
              (-1.0, -6.0), (4.5, 1.5), (-3.0, 5.5), (6.5, 2.5)]
    for k, s in enumerate(starts):
        parts.append(_crack(f"crack-{k:02d}", rng, s, pits))
    # Heaved slab fragments near the pits and the car.
    for k, (x, z, sx, sz, rx, rz) in enumerate(((-3.0, -8.8, 1.1, 0.8, 0.10, 0.06), (1.9, -8.6, 0.9, 1.2, -0.08, 0.12),
                                                   (7.3, 2.6, 1.3, 0.9, 0.12, -0.05), (-6.8, 1.2, 0.8, 0.7, -0.1, -0.1))):
        slab = g.beveled_box(f"slab-chunk-{k}", (0, 0, 0), (sx, 0.12, sz), 0.02, "factory_floor")
        parts.append(g.transformed_xyz(slab, rx, rng.uniform(0, math.pi), rz, (x, FLOOR_TOP + 0.05, z)))
    # Cause-based floor dirt: oil under machines, soot under the car and the fire, rust at column feet.
    fx, fz = data["plaza_features"]["fire_barrel"]
    cx, cz, _ = data["plaza_features"]["car"]
    sprays += [Spray((cx, FLOOR_TOP, cz), 3.0, (0.3, 0.29, 0.28), 0.85), Spray((fx, FLOOR_TOP, fz), 1.6, (0.35, 0.33, 0.3), 0.8)]
    for x, z, *_ in data["plaza_features"]["columns"]:
        sprays.append(Spray((x, FLOOR_TOP, z), 1.0, (1.1, 0.62, 0.38), 0.6))
    for m in data["plaza_features"]["machines"]:
        x, _y, z = m["position"]
        sprays.append(Spray((x + 0.4, FLOOR_TOP, z - 0.3), 2.2, (0.45, 0.43, 0.42), 0.65))
    for _ in range(10):
        sprays.append(Spray((rng.uniform(-9, 8), FLOOR_TOP, rng.uniform(-9, 9)), rng.uniform(1.2, 2.6), (1.18, 1.15, 1.1), rng.uniform(0.3, 0.6)))
    # Water ponds and old oil soaked into the slab: broad dark blotches of varying strength.
    for _ in range(26):
        tone = rng.uniform(0.35, 0.65)
        sprays.append(Spray((rng.uniform(-9.5, 8.8), FLOOR_TOP, rng.uniform(-9.5, 9.5)), rng.uniform(1.2, 3.2),
                            (tone, tone * 0.97, tone * 0.93), rng.uniform(0.6, 0.9)))
    # Damp, dirty margins where debris collects: along the slab edges and the foot of the east wall.
    for k in range(11):
        t = -9.5 + 1.9 * k
        for c in ((-9.6, t), (t, 9.6), (t, -9.6), (9.0, t)):
            sprays.append(Spray((c[0], FLOOR_TOP, c[1]), 1.3, (0.55, 0.54, 0.5), 0.6))
    return g.Assembly("plaza-floor", "plaza-floor", "plaza", (0.0, 0.0, 0.0), parts, meta={"sprays": sprays})


# --------------------------------------------------------------------------- machine bases


BASES = (  # (x, z, sx, sz, height, carries); the bases near the centre were broken out (2026-10-10)
    (-7.8, -8.0, 1.4, 1.4, 0.3, None),
)


def _machine_bases(rng: random.Random) -> g.Assembly:
    parts = []
    for k, (x, z, sx, sz, h, carries) in enumerate(BASES):
        top = FLOOR_TOP + h
        y0 = FLOOR_TOP - 0.05
        parts.append(g.beveled_box(f"base-{k}", (x, (top + y0) / 2, z), (sx, top - y0, sz), 0.05, "concrete_raw"))
        for s, (bx, bz) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            px, pz = x + bx * (sx / 2 - 0.22), z + bz * (sz / 2 - 0.22)
            if carries:
                parts.append(_bolt(f"bolt-{k}-{s}", px, top, pz, 0.14))
            else:
                bolt = _bolt(f"bolt-{k}-{s}", 0.0, 0.0, 0.0, rng.uniform(0.08, 0.2))
                parts.append(g.transformed_xyz(bolt, rng.uniform(-0.3, 0.3), 0.0, rng.uniform(-0.3, 0.3), (px, top, pz)))
        if not carries:
            # Torn machine foot and steel shims left behind when the machine was cut away.
            parts.append(g.box(f"shim-{k}", (x + rng.uniform(-0.3, 0.3), top + 0.006, z + rng.uniform(-0.2, 0.2)),
                               (0.35, 0.012, 0.25), "steel_dark"))
            parts.append(_block(f"foot-{k}", x - 0.25, x + 0.25, z - 0.18, z + 0.18, top,
                                [top + rng.uniform(0.05, 0.25) for _ in range(4)], "rust"))
            parts.append(g.box(f"grout-{k}", (x, top + 0.004, z), (sx - 0.5, 0.008, sz - 0.5), "concrete_dark"))
    return g.Assembly("plaza-machine-bases", "plaza-machine-bases", "plaza", (0.0, 0.0, 0.0), parts)


# --------------------------------------------------------------------------- columns + crane rail


def _heading(deg: float) -> Vec:
    """Horizontal unit vector of a layout heading (0 = +X, 90 = +Z)."""
    a = math.radians(deg)
    return (math.cos(a), 0.0, math.sin(a))


def _column_parts(k: int, x: float, z: float, tilt_deg: float, height: float, heading: Vec, yaw_dir: Vec,
                  rng: random.Random, broken: bool, corbel: bool, ragged: bool) -> list[g.MeshData]:
    parts: list[g.MeshData] = []
    base_y = FLOOR_TOP + 0.065
    parts.append(g.box(f"grout-{k}", (x, FLOOR_TOP + 0.01, z), (0.8, 0.06, 0.9), "concrete_dark"))
    plate = _frame(g.box(f"baseplate-{k}", (0, 0.0125, 0), (0.6, 0.025, 0.7), "rust"), (x, FLOOR_TOP + 0.04, z), (0.0, 1.0, 0.0), yaw_dir)
    parts.append(plate)
    u, _, w = _basis((0.0, 1.0, 0.0), yaw_dir)
    for s, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        px = x + u[0] * a * 0.22 + w[0] * b * 0.27
        pz = z + u[2] * a * 0.22 + w[2] * b * 0.27
        parts.append(_bolt(f"colbolt-{k}-{s}", px, base_y, pz, 0.1))
    # Shaft direction: tilted away from vertical towards the layout heading.
    t = math.radians(tilt_deg)
    d = _norm((heading[0] * math.sin(t), math.cos(t), heading[2] * math.sin(t)))
    origin = (x, base_y, z)
    shaft = height * 0.5 if broken else height - base_y
    rust_len = 1.1
    lower = h_beam(f"shaft-{k}-rust", rust_len, material="rust")
    upper = h_beam(f"shaft-{k}-paint", shaft - rust_len, material="paint_yellow_faded", rng=rng,
                   tear=(0.5 if broken else 0.3) if ragged else 0.0)
    parts.append(_frame(lower, origin, d, yaw_dir))
    parts.append(_frame(_move(upper, (0.0, rust_len, 0.0)), origin, d, yaw_dir))
    # Base gussets on both flange faces.
    for s, (gx, gz) in enumerate(((0.2 + 0.06, 0.0), (-0.2 - 0.06, 0.0))):
        gusset = _block(f"gusset-{k}-{s}", gx - 0.06, gx + 0.06, gz - 0.006, gz + 0.006, 0.0,
                        [0.25, 0.02, 0.02, 0.25] if gx > 0 else [0.02, 0.25, 0.25, 0.02], "rust")
        parts.append(_frame(gusset, origin, d, yaw_dir))
    if k == 1:  # clean cap plate: Task 7 mounts the spray-wall floodlight here
        parts.append(_frame(g.box(f"cap-{k}", (0.0, shaft + 0.01, 0.0), (0.45, 0.02, 0.4), "rust"), origin, d, yaw_dir))
    if corbel:
        # Crane corbel: tapered bracket left on the flange that carried the runway girder.
        y_rel = RAIL_HEIGHT - base_y
        corbel_block = _block(f"corbel-{k}", 0.2, 0.85, -0.15, 0.15, 0.0, [0.5, 0.5, 0.5, 0.5], "paint_yellow_faded",
                              bottoms=[0.0, 0.32, 0.32, 0.0])
        parts.append(_frame(_move(corbel_block, (0.0, y_rel - 0.5, 0.0)), origin, d, yaw_dir))
        parts.append(_frame(g.box(f"corbel-plate-{k}", (0.55, y_rel - 0.01, 0.0), (0.7, 0.02, 0.36), "rust"), origin, d, yaw_dir))
    if broken:
        # The upper half lies on the floor next to the stump, resting on one flange.
        length = height * 0.5 - 0.35
        fallen = h_beam(f"fallen-{k}", length, material="paint_yellow_faded", rng=rng, tear=0.4, tear_bottom=0.4)
        lay = _norm((heading[0] * 0.99, -0.02, heading[2] * 0.99 + 0.1))
        start = (x + heading[0] * 0.45, FLOOR_TOP + 0.2 + 0.02, z + 0.35)
        parts.append(_frame(fallen, start, lay, (0.0, 1.0, 0.0), f"fallen-{k}"))
        parts.append(_frame(h_beam(f"fallen-{k}-rust", 0.6, material="rust", rng=rng, tear=0.2),
                            _add(start, _mul(lay, length)), lay, (0.0, 1.0, 0.0), f"fallen-{k}-end"))
    return parts


LEANING_COLUMNS = (0, 2)   # rest their tops on the towers across the north street
CORBEL_COLUMNS = (0, 1)    # carried the crane runway


def _columns(data: dict[str, Any], rng: random.Random) -> g.Assembly:
    parts: list[g.MeshData] = []
    for k, (x, z, tilt, h, heading_deg) in enumerate(data["plaza_features"]["columns"]):
        heading = _heading(heading_deg)
        if k in LEANING_COLUMNS:
            yaw_dir = heading  # depth along the fall, so the top flange corner meets the facade
        else:
            a = rng.uniform(0, math.pi)
            yaw_dir = (math.cos(a), 0.0, math.sin(a))
        parts += _column_parts(k, x, z, tilt, h, heading, yaw_dir, rng, broken=(k == 4), corbel=k in CORBEL_COLUMNS,
                               ragged=k not in LEANING_COLUMNS)
    return g.Assembly("plaza-columns", "plaza-columns", "plaza", (0.0, 0.0, 0.0), parts)


def _crane_rail(data: dict[str, Any], rng: random.Random) -> g.Assembly:
    """The runway girder came down off its corbels in two pieces that now lie across the south street:
    the long piece B from the plaza edge over the drain pit, the short piece A (with its rail) beside it."""
    crane = data["plaza_features"]["crane"]
    up = (0.0, 1.0, 0.0)
    parts: list[g.MeshData] = []
    b0, b1 = (tuple(p) for p in crane["girder_b"])
    db = _norm(_sub(b1, b0))
    len_b = math.dist(b0, b1)
    split = 3.6
    parts.append(_frame(h_beam("girder-b-paint", split, depth=0.6, flange=0.3, t=0.02, material="paint_yellow_faded",
                               rng=rng, tear_bottom=0.15), b0, db, up))
    parts.append(_frame(h_beam("girder-b-rust", len_b - split, depth=0.6, flange=0.3, t=0.02, material="rust", rng=rng,
                               tear=0.3), _add(b0, _mul(db, split)), db, up))
    a0, a1 = (tuple(p) for p in crane["girder_a"])
    da = _norm(_sub(a1, a0))
    len_a = math.dist(a0, a1)
    parts.append(_frame(h_beam("girder-a", len_a, depth=0.6, flange=0.3, t=0.02, material="paint_yellow_faded"), a0, da, up))
    # Rail head and clips along A; the snapped rail still sticks out past its torn end.
    rail_len = len_a + 0.9
    parts.append(_frame(g.box("rail-head", (0.34, rail_len / 2, 0.0), (0.08, rail_len, 0.07), "steel_dark"), a0, da, up))
    for s in range(4):
        parts.append(_frame(g.box(f"rail-clip-{s}", (0.31, 0.3 + s * 0.8, 0.0), (0.02, 0.12, 0.22), "steel_dark"), a0, da, up))
    # Torn flange shards where B tore off A, scattered on the street.
    tear = _add(a1, _mul(da, 0.5))
    for s in range(3):
        shard = _block(f"kink-shard-{s}", -0.12, 0.12, -0.01, 0.01, 0.0, [rng.uniform(0.2, 0.45) for _ in range(4)], "rust")
        lying = g.transformed_xyz(shard, math.radians(90), rng.uniform(0, math.pi), 0.0, (0.0, 0.0, 0.0))
        lo, _ = g.bounds([lying])
        parts.append(_move(lying, (tear[0] + rng.uniform(-0.6, 0.6), crane["street"] - lo[1], tear[2] + rng.uniform(-0.6, 0.6))))
    # The hoist block came down with it and lies on the street by A's torn end.
    block = g.beveled_box("hoist-hook-block", (0.0, 0.0, 0.0), (0.22, 0.34, 0.14), 0.03, "paint_yellow_faded")
    block = g.transformed_xyz(block, 0.0, 0.4, math.radians(90), (0.0, 0.0, 0.0))
    lo, _ = g.bounds([block])
    parts.append(_move(block, (a1[0] + 0.5, crane["street"] - lo[1], a1[2] - 0.4)))
    return g.Assembly("plaza-crane-rail", "plaza-crane-rail", "plaza", (0.0, 0.0, 0.0), parts)


# --------------------------------------------------------------------------- truss


def _angle(name: str, a: tuple[float, float], b: tuple[float, float], z: float, material: str = "rust",
           leg: float = 0.075, t: float = 0.008) -> g.MeshData:
    """Equal-leg angle between two points of the truss plane (local x-y, thickness z)."""
    p0, p1 = (a[0], a[1], z), (b[0], b[1], z)
    leg_a = _beam(f"{name}-a", p0, p1, leg, t, material, hint=(0.0, 0.0, 1.0))
    leg_b = _beam(f"{name}-b", p0, p1, t, leg, material, hint=(0.0, 0.0, 1.0))
    return _combine(name, [leg_a, _move(leg_b, (0.0, 0.0, leg / 2 - t / 2 if z >= 0 else -(leg / 2 - t / 2)))], material)


def _truss(data: dict[str, Any], rng: random.Random) -> g.Assembly:
    span, rise = 8.0, 2.4
    members: list[g.MeshData] = []

    def top(x):
        return rise * (1 - x / span)

    for side, z in (("l", 0.045), ("r", -0.045)):  # chords are back-to-back double angles
        members.append(_angle(f"bottom-chord-{side}", (0.0, 0.0), (7.6, 0.0), z))
        members.append(_angle(f"top-chord-{side}", (0.0, rise), (7.0, top(7.0)), z))
    members.append(_angle("end-post", (0.0, 0.0), (0.0, rise), 0.0))
    xs = [1.6, 3.2, 4.8, 6.4]
    prev = 0.0
    for k, x in enumerate(xs):
        members.append(_angle(f"vertical-{k}", (x, 0.0), (x, top(x)), 0.0))
        if k % 2 == 0:
            members.append(_angle(f"diagonal-{k}", (prev, top(prev)), (x, 0.0), 0.0))
        else:
            members.append(_angle(f"diagonal-{k}", (prev, 0.0), (x, top(x)), 0.0))
        prev = x
    for k, x in enumerate([0.0, *xs]):
        members.append(g.box(f"gusset-{k}", (x, 0.08, 0.0), (0.34, 0.26, 0.01), "rust_dark"))
        members.append(g.box(f"gusset-top-{k}", (x, top(x) - 0.08, 0.0), (0.3, 0.24, 0.01), "rust_dark"))
    # Glazing mullions left in the tall end, and purlin stubs on the top chord.
    for k, y in enumerate((0.6, 1.2, 1.8)):
        members.append(g.box(f"mullion-{k}", (0.0, y, 0.25), (0.04, 0.04, 0.5 + 0.2 * k), "steel_dark"))
    for k, x in enumerate((0.8, 2.4, 5.6, 6.8)):
        ln = rng.uniform(0.4, 1.3)
        members.append(g.box(f"purlin-{k}", (x, top(x) + 0.09, ln / 2 - 0.1), (0.05, 0.15, ln), "rust"))
    # Two corrugated sheet remnants still hanging on the purlins.
    for k, (x0, w) in enumerate(((0.6, 1.3), (5.2, 1.0))):
        waves = 12
        length = 1.2

        def node(i, j, kk, x0=x0, w=w):
            s = i / waves
            xx = x0 + w * s
            yy = top(xx) + 0.17 + 0.018 * math.sin(s * waves * math.pi) + 0.004 * kk
            return (xx, yy, -0.1 + j * length)
        sheet = _cells(f"sheet-{k}", node, waves, 1, lambda i, j: True, "corrugated_rust")
        members.append(sheet)
    local = _combine("truss", [m for m in members if m.material == "rust"], "rust")
    parts = [local] + [m for m in members if m.material != "rust"]
    pose = data["plaza_features"]["truss"]
    placed = [_pose_mesh(m, pose, f"truss-{m.name}") for m in parts]
    # Rubble blocks prop the raised top chord where it came down.
    for k, (lx, size, yaw) in enumerate(((1.6, (1.1, 0.9), 0.12), (4.4, (0.8, 0.7), 0.5))):
        chord = _pose_point((lx, top(lx) - 0.09, 0.0), pose)
        h = chord[1] - FLOOR_TOP + 0.02
        rest = g.beveled_box(f"rest-block-{k}", (0, 0, 0), (size[0], h, size[1]), 0.05, "concrete_raw")
        placed.append(g.transformed_xyz(rest, 0.0, yaw, 0.0, (chord[0], FLOOR_TOP - 0.02 + h / 2, chord[2]), f"truss-rest-block-{k}"))
    return g.Assembly("plaza-truss", "plaza-truss", "plaza", (0.0, 0.0, 0.0), placed)


# --------------------------------------------------------------------------- poses


def _pose_point(p: Sequence[float], pose: dict[str, Any]) -> Vec:
    rx, ry, rz = (math.radians(v) for v in pose["rotation"])
    return _add(g.rotate_xyz(p, rx, ry, rz), pose["position"])


def _pose_mesh(m: g.MeshData, pose: dict[str, Any], name: str | None = None) -> g.MeshData:
    rx, ry, rz = (math.radians(v) for v in pose["rotation"])
    return g.transformed_xyz(m, rx, ry, rz, pose["position"], name)


def _posed(a: g.Assembly, pose: dict[str, Any]) -> g.Assembly:
    """Move a machine built upright at the origin into its layout pose (sprays follow);
    parts named in ``meta["loose"]`` are already placed in world space."""
    loose = set(a.meta.get("loose", ()))
    a.parts = [p if p.name in loose else _pose_mesh(p, pose) for p in a.parts]
    a.meta["sprays"] = [dataclasses.replace(s, center=_pose_point(s.center, pose)) for s in a.meta.get("sprays", ())]
    return a


# --------------------------------------------------------------------------- machines


def _rust_patch(name: str, center: Vec, axis: int, sign: int, radius: float, rng: random.Random,
                material: str = "rust") -> g.MeshData:
    """Paint flaked off a face: an irregular 3 mm plate on the face with normal ``sign`` x axis ``axis``."""
    ta, tb = [k for k in range(3) if k != axis]
    ring = []
    for i in range(8):
        a = math.tau * i / 8 + rng.uniform(-0.25, 0.25)
        r = radius * rng.uniform(0.55, 1.0)
        ring.append((r * math.cos(a) * rng.uniform(0.8, 1.5), r * math.sin(a)))
    local = _fan_prism(name, ring, 0.0, 0.003, material)   # thickness along local y

    def place(p):
        out = [0.0, 0.0, 0.0]
        out[axis] = center[axis] + sign * p[1]
        out[ta] = center[ta] + p[0]
        out[tb] = center[tb] + p[2]
        return tuple(out)
    return _outward(g.MeshData(name, tuple(place(p) for p in local.vertices), local.faces, material))


def _press_rust(y0: float, rng: random.Random) -> list[g.MeshData]:
    """Flaked paint where water sits and hands, chains and forklifts hit: low on the bed, at the upright feet,
    along the crown edges and in puddles on its top."""
    # Flat face areas (inside the bevels): axis, sign, plane, (lo, hi) along the first and second tangent axes.
    faces = {
        "bed-z": lambda s: (2, s, s * 0.9, (-1.34, 1.34), (y0 + 0.06, y0 + 0.84)),
        "bed-x": lambda s: (0, s, s * 1.4, (y0 + 0.06, y0 + 0.84), (-0.84, 0.84)),
        "upright-x": lambda s: (0, s, s * 1.425, (y0 + 1.5, y0 + 3.45), (-0.7, 0.7)),
        "crown-z": lambda s: (2, s, s * 0.95, (-1.48, 1.48), (y0 + 3.68, y0 + 4.43)),
        "crown-x": lambda s: (0, s, s * 1.55, (y0 + 3.57, y0 + 4.43), (-0.88, 0.88)),
        "crown-top": lambda s: (1, 1, y0 + 4.5, (-1.48, 1.48), (-0.88, 0.88)),
    }
    parts: list[g.MeshData] = []

    def add(face: str, s: int, a: float, b: float, r: float) -> None:
        axis, sign, plane, (a0, a1), (b0, b1) = faces[face](s)
        a = min(max(a, a0 + 1.5 * r), a1 - 1.5 * r)   # the outline stretches up to 1.5 r along the first tangent
        b = min(max(b, b0 + r), b1 - r)
        c = [0.0, 0.0, 0.0]
        c[axis] = plane
        ta, tb = [k for k in range(3) if k != axis]
        c[ta], c[tb] = a, b
        k = len(parts)
        parts.append(_rust_patch(f"press-flake-{k:02d}", tuple(c), axis, sign, r, rng, "rust_dark" if k % 3 else "rust"))

    for zf in (-1, 1):
        a = -1.3
        while a < 1.3:                                                      # bed: a ragged rust band along the foot
            r = rng.uniform(0.1, 0.2)
            add("bed-z", zf, a + r, y0, r)
            a += r * rng.uniform(1.6, 3.2)
        for xe in (-1.34, 1.34):                                            # bed: knocked vertical edges
            add("bed-z", zf, xe, y0 + rng.uniform(0.3, 0.7), rng.uniform(0.06, 0.1))
        for _ in range(5):                                                  # crown: top edge, between the ribs
            add("crown-z", zf, rng.choice((-0.9, -0.3, 0.3, 0.9)) + rng.uniform(-0.1, 0.1), y0 + 4.43, rng.uniform(0.05, 0.1))
        for _ in range(3):                                                  # crown: water line above the band
            add("crown-z", zf, rng.choice((-0.9, -0.3, 0.3, 0.9)) + rng.uniform(-0.1, 0.1), y0 + 3.7, rng.uniform(0.04, 0.07))
    for s in (-1, 1):
        for _ in range(3):                                                  # upright outer faces, above the rust band
            add("upright-x", s, y0 + rng.uniform(1.6, 2.3), rng.uniform(-0.7, 0.7), rng.uniform(0.07, 0.14))
        add("bed-x", s, y0 + rng.uniform(0.1, 0.4), rng.uniform(-0.8, 0.8), rng.uniform(0.1, 0.18))
        add("crown-x", s, y0 + rng.uniform(3.6, 4.4), rng.uniform(-0.8, 0.8), rng.uniform(0.07, 0.14))
    for _ in range(5):                                                      # rust puddles on the crown top
        add("crown-top", 1, rng.uniform(-1.3, 1.3), rng.uniform(-0.8, 0.8), rng.uniform(0.12, 0.24))
    return parts


def _press(x: float, z: float, yaw: float, rng: random.Random,
           guard_at: Sequence[float] | None = None) -> g.Assembly:
    """The N-7 press. ``guard_at`` (world x, z, yaw deg) lays the fallen guard panel flat on the floor
    there instead of leaning it on the bed; those parts are listed in ``meta["loose"]``."""
    y0 = FLOOR_TOP + 0.35
    L: list[g.MeshData] = []
    # The big painted castings are tessellated (0.2 m) so the grime, rust bleed and AO read per vertex.
    L.append(_tessellate(g.beveled_box("press-bed", (0, y0 + 0.45, 0), (2.8, 0.9, 1.8), 0.06, "paint_teal_faded"), 0.2))
    L.append(g.box("press-bolster", (0, y0 + 0.96, 0), (2.2, 0.12, 1.4), "steel_dark"))
    for s in (-1, 1):
        L.append(_tessellate(g.beveled_box(f"press-upright-{s}", (s * 1.15, y0 + 0.9 + 1.3, 0), (0.55, 2.6, 1.5), 0.05,
                                           "paint_teal_faded"), 0.2))
        L.append(g.box(f"press-upright-rust-{s}", (s * 1.15, y0 + 1.25, 0), (0.57, 0.5, 1.52), "rust"))
        for r in (-0.5, 0.5):
            L.append(g.cylinder(f"press-tierod-{s}-{r}", (s * 1.5, y0 + 2.3, r), 0.06, 4.6, 10, "steel_bare"))
            L.append(g.cylinder(f"press-tienut-{s}-{r}", (s * 1.5, y0 + 4.56, r), 0.1, 0.12, 6, "steel_dark"))
    L.append(_tessellate(g.beveled_box("press-crown", (0, y0 + 3.5 + 0.5, 0), (3.1, 1.0, 1.9), 0.07, "paint_teal_faded"), 0.2))
    L += _press_rust(y0, rng)
    L.append(g.cylinder("press-cylinder", (0, y0 + 4.85, 0), 0.36, 0.7, 20, "steel_dark"))
    L.append(g.cylinder("press-cylinder-flange", (0, y0 + 4.54, 0), 0.46, 0.08, 20, "rust_dark"))
    L.append(g.beveled_box("press-ram", (0, y0 + 2.35, 0), (1.7, 0.7, 1.3), 0.04, "steel_dark"))
    L.append(g.box("press-ram-die", (0, y0 + 1.95, 0), (1.3, 0.1, 1.0), "rust"))
    # Flywheel with a hub and belt guard on the +X side.
    L.append(g.cylinder("press-flywheel", (1.75, y0 + 3.3, 0.2), 0.78, 0.22, 28, "rust_dark", axis="X"))
    L.append(g.cylinder("press-hub", (1.75, y0 + 3.3, 0.2), 0.16, 0.36, 12, "steel_dark", axis="X"))
    # Yellow sheet-metal parts are tessellated too and carry their own flaked patches, so the fade
    # and grime vary across the panel instead of sitting only on its corners.
    L.append(_tessellate(_block("press-guard", 1.95, 1.99, -0.7, 1.1, y0 + 2.4, [y0 + 4.1] * 4, "paint_yellow_faded"), 0.2))
    for k, (gy, gz, r) in enumerate(((y0 + 2.55, -0.35, 0.09), (y0 + 2.6, 0.55, 0.12), (y0 + 3.3, 1.0, 0.06),
                                     (y0 + 3.95, -0.1, 0.07), (y0 + 2.9, 0.1, 0.05))):
        gy = min(max(gy, y0 + 2.4 + 1.5 * r), y0 + 4.1 - 1.5 * r)
        gz = min(max(gz, -0.7 + r), 1.1 - r)
        L.append(_rust_patch(f"press-flake-guard-{k}", (1.99, gy, gz), 0, 1, r, rng, "rust_dark" if k % 2 else "rust"))
    # Motor on the crown, control box with a hanging door, hydraulic lines.
    L.append(g.cylinder("press-motor", (-0.7, y0 + 4.78, -0.55), 0.26, 0.8, 16, "paint_teal_faded", axis="X"))
    L.append(g.box("press-motor-foot", (-0.7, y0 + 4.56, -0.55), (0.6, 0.12, 0.4), "steel_dark"))
    L.append(_tessellate(g.box("press-control-box", (-1.15, y0 + 2.0, 0.95), (0.5, 0.8, 0.3), "paint_yellow_faded"), 0.15))
    door = [_tessellate(g.box("press-control-door", (0.25, 0.0, 0.0), (0.5, 0.78, 0.02), "paint_yellow_faded"), 0.15),
            _rust_patch("press-flake-door-0", (0.36, -0.25, 0.01), 2, 1, 0.06, rng, "rust"),
            _rust_patch("press-flake-door-1", (0.12, 0.22, -0.01), 2, -1, 0.05, rng, "rust_dark")]
    L += [g.transformed_xyz(m, 0.0, math.radians(-110), math.radians(-8), (-1.4, y0 + 2.0, 1.12)) for m in door]
    L.append(g.tube("press-hose-a", [(0.3, y0 + 4.7, -0.35), (0.9, y0 + 4.5, -0.9), (1.35, y0 + 3.2, -0.95), (1.4, y0 + 1.2, -0.95)], 0.035, 6, "rubber"))
    L.append(g.tube("press-hose-b", [(-0.3, y0 + 4.7, -0.35), (-0.8, y0 + 4.4, -1.0), (-1.2, y0 + 1.0, -1.0), (-1.3, FLOOR_TOP + 0.06, -1.6)], 0.03, 6, "rubber"))
    # Stiffening ribs on the uprights and the crown (layered, cast-steel look) and a crown handrail.
    for s in (-1, 1):
        for zf in (-1, 1):
            for dx in (-0.14, 0.14):
                L.append(g.box(f"press-rib-{s}-{zf}-{dx}", (s * 1.15 + dx, y0 + 2.2, zf * 0.79), (0.06, 2.5, 0.08), "paint_teal_faded"))
    for zf in (-1, 1):
        for rx in (-1.2, -0.6, 0.0, 0.6, 1.2):
            L.append(g.box(f"press-crown-rib-{zf}-{rx}", (rx, y0 + 4.0, zf * 0.99), (0.07, 0.94, 0.08), "paint_teal_faded"))
        L.append(g.box(f"press-crown-band-{zf}", (0.0, y0 + 3.62, zf * 0.99), (3.0, 0.12, 0.1), "rust_dark"))
    rail_pts = [(-1.45, -0.85), (1.45, -0.85), (1.45, 0.85), (-1.45, 0.85)]
    def rail_tube(name, p0, p1, radius):   # rings every ~0.25 m so the wear varies along the rail
        n = max(2, math.ceil(math.dist(p0, p1) / 0.25))
        return g.tube(name, [tuple(p0[k] + (p1[k] - p0[k]) * i / n for k in range(3)) for i in range(n + 1)],
                      radius, 6, "paint_yellow_faded")
    for k, (px, pz) in enumerate(rail_pts):
        L.append(rail_tube(f"press-rail-post-{k}", (px, y0 + 4.5, pz), (px, y0 + 5.5, pz), 0.025))
    for k in range(3):  # one side of the handrail is gone
        a, b2 = rail_pts[k], rail_pts[k + 1]
        L.append(rail_tube(f"press-rail-{k}", (a[0], y0 + 5.45, a[1]), (b2[0], y0 + 5.45, b2[1]), 0.022))
    L.append(g.box("press-nameplate", (0.0, y0 + 0.55, 0.905), (0.5, 0.22, 0.01), "steel_bare"))
    # Guard panel that fell off and leans on the bed.
    panel = [_tessellate(_block("press-fallen-guard", -0.6, 0.6, -0.01, 0.01, 0.0, [0.9] * 4, "paint_yellow_faded"), 0.15),
             _rust_patch("press-flake-fallen-0", (-0.35, 0.12, 0.01), 2, 1, 0.08, rng, "rust"),
             _rust_patch("press-flake-fallen-1", (0.3, 0.2, 0.01), 2, 1, 0.1, rng, "rust_dark"),
             _rust_patch("press-flake-fallen-2", (0.1, 0.7, -0.01), 2, -1, 0.07, rng, "rust")]
    if guard_at is None:
        L += [g.transformed_xyz(m, math.radians(-28), 0.0, 0.0, (-0.2, FLOOR_TOP + 0.36, -1.45)) for m in panel]
    parts = [g.transformed(m, math.radians(yaw), (x, 0.0, z)) for m in L]
    loose = []
    if guard_at is not None:
        gx, gz, gyaw = guard_at
        loose = [g.transformed_xyz(m, math.radians(-90), math.radians(gyaw), 0.0, (gx, FLOOR_TOP + 0.02, gz)) for m in panel]
    yellow = ("paint_yellow_faded",)
    not_yellow = tuple(sorted({m.material for m in L} - set(yellow)))
    # Decades outdoors: both paints are chalked and dirtied towards grey-brown, grime splashes up from
    # the base, rust bleeds out under the flakes, oil leaked from the cylinder, rain washed dirt down from
    # the crown edge in streaks, and dirt settled on the top. The fade is a per-channel tint, so the teal
    # tint (red up, green/blue down) is kept off the yellow paint, which would turn saturated orange;
    # the yellow gets its own tint (red/green down, blue up) that greys it towards khaki.
    sprays = [Spray((x, y0 + 0.9, z), 3.2, (1.3, 0.45, 0.4), 0.9, not_yellow),
              Spray((x, y0 + 4.2, z), 3.4, (1.3, 0.45, 0.4), 0.9, not_yellow),
              Spray((x, y0 + 2.8, z), 6.0, (0.55, 0.65, 1.3), 0.9, yellow),
              Spray((x + 1.97, y0 + 2.6, z + 0.2), 0.9, (0.45, 0.42, 0.4), 0.6, yellow),  # belt grime on the guard
              Spray((x, y0 + 0.1, z), 2.2, (0.42, 0.38, 0.34), 0.85),                   # grime at the foot
              Spray((x + 0.3, y0 + 4.5, z - 0.95), 0.9, (0.3, 0.27, 0.24), 0.8),       # hydraulic oil leak
              Spray((x + 0.3, y0 + 3.4, z - 0.95), 0.8, (0.35, 0.3, 0.26), 0.7),
              Spray((x - 1.15, y0 + 1.3, z + 0.8), 0.9, (1.15, 0.6, 0.35), 0.8, not_yellow),   # rust bleeding through paint
              Spray((x + 1.15, y0 + 1.0, z - 0.8), 0.9, (1.15, 0.6, 0.35), 0.8, not_yellow),
              Spray((x - 1.3, y0 + 0.4, z - 0.9), 0.7, (1.15, 0.6, 0.35), 0.75, not_yellow),
              Spray((x + 0.9, y0 + 0.3, z + 0.9), 0.7, (1.15, 0.6, 0.35), 0.75, not_yellow),
              Spray((x, y0 + 4.6, z), 1.5, (0.8, 0.7, 0.62), 0.6)]                     # dirt settled on the crown
    for zf in (-1, 1):
        for rx in (-0.9, -0.3, 0.3, 0.9):
            for k, (dy, strength) in enumerate(((4.35, 0.65), (4.05, 0.5), (3.8, 0.35))):
                sprays.append(Spray((x + rx + 0.05 * k * zf, y0 + dy, z + zf * 0.95), 0.28, (0.45, 0.42, 0.4), strength))
    return g.Assembly("plaza-press", "plaza-press", "plaza", (0.0, 0.0, 0.0), parts + loose,
                      meta={"sprays": sprays, "loose": [m.name for m in loose]})


def _conveyor(x: float, z: float, yaw: float, rng: random.Random) -> g.Assembly:
    L: list[g.MeshData] = []
    y_top = 0.95
    ex = -1.2  # stringers collapse west of this point
    collapsed_y = 0.3
    for s in (-1, 1):
        L.append(_beam(f"stringer-{s}", (ex, y_top, s * 0.45), (3.0, y_top, s * 0.45), 0.2, 0.05, "rust", hint=(0.0, 1.0, 0.0)))
        L.append(_beam(f"stringer-fallen-{s}", (-3.0, collapsed_y, s * 0.45), (ex, y_top, s * 0.45), 0.2, 0.05, "rust", hint=(0.0, 1.0, 0.0)))
        for k, lx in enumerate((-0.5, 1.2, 2.8)):
            L.append(g.box(f"leg-{s}-{k}", (lx, (FLOOR_TOP + y_top - 0.1) / 2, s * 0.47), (0.06, y_top - 0.1 - FLOOR_TOP, 0.06), "steel_dark"))
            L.append(g.box(f"leg-foot-{s}-{k}", (lx, FLOOR_TOP + 0.005, s * 0.47), (0.16, 0.01, 0.16), "steel_dark"))
        L.append(_beam(f"leg-bent-{s}", (-2.0, FLOOR_TOP + 0.04, s * 0.47 + 0.1), (-1.2, 0.35, s * 0.6), 0.06, 0.06, "steel_dark"))
    for k, lx in enumerate((-0.5, 1.2, 2.8)):
        L.append(_beam(f"brace-{k}", (lx, 0.3, -0.45), (lx, 0.8, 0.45), 0.04, 0.04, "steel_dark", hint=(1.0, 0.0, 0.0)))
    # Rollers (some missing), along the level run and the collapsed run.
    k = 0
    lx = -2.8
    while lx < 2.9:
        if k % 5 != 3:
            y = y_top + 0.05 if lx >= ex else collapsed_y + (y_top - collapsed_y) * (lx + 3.0) / (ex + 3.0) + 0.05
            L.append(g.cylinder(f"roller-{k}", (lx, y, 0.0), 0.055, 0.86, 8, "steel_bare", axis="Z"))
        lx += 0.35
        k += 1
    L.append(g.cylinder("drive-drum", (3.0, y_top + 0.02, 0.0), 0.16, 0.9, 16, "steel_dark", axis="Z"))
    L.append(g.beveled_box("gearbox", (3.05, y_top - 0.25, 0.75), (0.45, 0.4, 0.4), 0.03, "paint_teal_faded"))
    L.append(g.cylinder("motor", (3.05, y_top - 0.25, 1.15), 0.18, 0.45, 14, "paint_teal_faded", axis="Z"))
    # Belt: lies on the level rollers, then droops off the end to the floor.
    belt_pts = [(2.95, y_top + 0.115, 0.0), (1.5, y_top + 0.115, 0.0), (0.2, y_top + 0.115, 0.0), (-0.25, y_top - 0.05, 0.0),
                (-0.55, 0.45, 0.0), (-0.7, FLOOR_TOP + 0.05, 0.0), (-1.5, FLOOR_TOP + 0.01, 0.0)]
    across = [(0.0, 0.0, 1.0)] * len(belt_pts)
    normals = []
    for i in range(len(belt_pts)):
        a, b = belt_pts[max(i - 1, 0)], belt_pts[min(i + 1, len(belt_pts) - 1)]
        t = _norm(_sub(b, a))
        normals.append(_norm(_cross((0.0, 0.0, 1.0), t)))
    L.append(_sweep("belt", belt_pts, across, normals, 0.8, 0.012, "rubber"))
    parts = [g.transformed(m, math.radians(yaw), (x, 0.0, z), f"conveyor-{m.name}") for m in L]
    drive = g.rotate_y((3.05, 0.0, 0.95), math.radians(yaw))
    sprays = [Spray((x + drive[0], y_top - 0.25, z + drive[2]), 0.9, (1.3, 0.45, 0.4), 0.9)]   # weathered drive paint
    return g.Assembly("plaza-conveyor", "plaza-conveyor", "plaza", (0.0, 0.0, 0.0), parts, meta={"sprays": sprays})


def _tank(x: float, z: float, yaw: float, rng: random.Random, ground: float = FLOOR_TOP) -> g.Assembly:
    """Horizontal tank on its saddles; ``ground`` is the surface under the saddles, ladder and cover."""
    r, length, t = 0.78, 4.0, 0.012
    seg = 32
    base_top = ground
    axis_y = base_top + 0.06 + r
    zs = [-length / 2 + length * j / 16 for j in range(17)]
    hole = {(i, j) for i in range(12, 16) for j in range(6, 10)} | {(12, 10), (15, 5), (13, 5)}  # upper west side
    jitter: dict[tuple[int, int], tuple[float, float, float]] = {}

    def on_rim(i, j):
        return any(((i + di) % seg, j + dj) in hole for di in (-1, 0) for dj in (-1, 0)) and \
            not all(((i + di) % seg, j + dj) in hole for di in (-1, 0) for dj in (-1, 0))

    def node(i, j, k):
        a = math.tau * i / seg
        rr = r - t * (1 - k)
        da = dz = dr = 0.0
        if on_rim(i, j):
            da, dz, dr = jitter.setdefault((i, j), (rng.uniform(-0.05, 0.05), rng.uniform(-0.06, 0.06), rng.uniform(0.04, 0.16)))
        return ((rr + dr) * math.cos(a + da), (rr + dr) * math.sin(a + da), zs[j] + dz)

    L: list[g.MeshData] = []
    L.append(_cells("tank-shell", node, seg, 16, lambda i, j: (i, j) not in hole, "rust", periodic=True))
    head = [(0.0, 0.26), (0.31, 0.235), (0.54, 0.165), (0.71, 0.07), (r - 0.002, 0.0), (r - 0.002, -0.06), (0.0, -0.06)]
    for s in (-1, 1):
        h = _revolve(f"tank-head-{s}", head, seg, "rust_dark")
        L.append(_frame(h, (0.0, 0.0, s * (length / 2 - 0.02)), (0.0, 0.0, float(s)), (1.0, 0.0, 0.0)))
    for s, zz in enumerate((-1.25, 1.5)):
        seam = _revolve(f"tank-seam-{s}", [(r, -0.02), (r + 0.012, -0.02), (r + 0.012, 0.02), (r, 0.02)], seg, "rust_dark", loop=True)
        L.append(_frame(seam, (0.0, 0.0, zz), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)))
    # Nozzles: a flanged stub on the bottom head and a snapped pipe on top.
    L.append(g.cylinder("tank-nozzle", (0.0, -0.4, length / 2 + 0.3), 0.08, 0.35, 10, "rust_dark", axis="Z"))
    L.append(g.cylinder("tank-nozzle-flange", (0.0, -0.4, length / 2 + 0.47), 0.14, 0.03, 10, "rust_dark", axis="Z"))
    L.append(g.tube("tank-riser", [(0.2, r - 0.05, 0.9), (0.2, r + 0.5, 0.9), (0.45, r + 0.62, 1.05)], 0.05, 8, "rust_dark"))
    # Manway neck on top; its cover slid off and lies on the floor.
    L.append(g.cylinder("tank-manway", (0.0, r + 0.1, -0.6), 0.28, 0.3, 16, "rust_dark", axis="Y"))
    L.append(g.cylinder("tank-manway-flange", (0.0, r + 0.25, -0.6), 0.34, 0.03, 16, "rust_dark", axis="Y"))
    tank_parts = [g.transformed(g.transformed(m, 0.0, (0.0, axis_y, 0.0)), math.radians(yaw), (x, 0.0, z)) for m in L]
    tank_parts.append(g.transformed_xyz(g.cylinder("tank-manway-cover", (0, 0, 0), 0.34, 0.03, 16, "rust_dark"),
                                        0.08, 0.0, 0.12, (x - 1.55, ground + 0.06, z - 1.2)))
    # Saddles on the base, and a ladder that fell against the tank.
    for s, zz in enumerate((-1.2, 1.1)):
        z0, z1 = z + zz - 0.12, z + zz + 0.12
        low = axis_y - math.sqrt(r * r - 0.2 ** 2) - 0.005
        high = axis_y - math.sqrt(r * r - 0.75 ** 2) - 0.02
        tank_parts.append(_block(f"tank-saddle-{s}-a", x - 0.75, x - 0.2, z0, z1, base_top, [high, low, low, high], "steel_dark"))
        tank_parts.append(_block(f"tank-saddle-{s}-b", x + 0.2, x + 0.75, z0, z1, base_top, [low, high, high, low], "steel_dark"))
        tank_parts.append(g.box(f"tank-saddle-{s}-c", (x, (base_top + axis_y - r - 0.005) / 2, z + zz), (0.42, axis_y - r - 0.005 - base_top, 0.24), "steel_dark"))
        tank_parts.append(g.box(f"tank-saddle-pad-{s}", (x, base_top + 0.015, z + zz), (1.7, 0.03, 0.34), "steel_dark"))
    rails = []
    foot = (x - 1.75, ground, z - 0.1)
    rest_y = axis_y + 0.45
    contact = (x - math.sqrt(r * r - (rest_y - axis_y) ** 2) - 0.04, rest_y, z - 0.1)
    lean = _norm(_sub(contact, foot))
    ladder_len = math.dist(contact, foot)
    for s in (-0.22, 0.22):
        rails.append(_beam(f"ladder-rail-{s}", _add(foot, (0.0, 0.0, s)), _add(contact, (0.0, 0.0, s)), 0.05, 0.05, "steel_dark"))
    for k in range(int((ladder_len - 0.3) / 0.3)):
        p = _add(foot, _mul(lean, 0.25 + 0.3 * k))
        rails.append(_beam(f"ladder-rung-{k}", (p[0], p[1], p[2] - 0.22), (p[0], p[1], p[2] + 0.22), 0.025, 0.025, "steel_dark",
                           hint=(1.0, 0.0, 0.0)))
    tank_parts.append(_combine("tank-ladder", rails, "steel_dark"))
    sprays = [Spray((x, axis_y, z), 3.2, (0.55, 0.52, 0.5), 0.6),                       # weathered overall
              Spray((x, axis_y - r, z), 1.6, (0.45, 0.42, 0.38), 0.7),                  # grime and splash at the bottom
              Spray((x - 0.6, axis_y + 0.5, z + 0.3), 0.7, (0.35, 0.3, 0.27), 0.75),     # dark stain around the tear
              Spray((x + 0.2, axis_y + r, z + 0.9), 0.8, (0.5, 0.42, 0.35), 0.6),
              Spray((x, axis_y + r, z - 1.8), 1.2, (0.6, 0.57, 0.52), 0.5)]
    return g.Assembly("plaza-tank", "plaza-tank", "plaza", (0.0, 0.0, 0.0), tank_parts, meta={"sprays": sprays})


# --------------------------------------------------------------------------- car + fire barrel


def _car(x: float, z: float, yaw: float) -> g.Assembly:
    L: list[g.MeshData] = []
    body_y = 0.27 + 0.35
    L.append(g.beveled_box("car-body", (0.0, body_y, 0.0), (4.2, 0.7, 1.8), 0.08, "car_burnt"))
    yb, yt = body_y + 0.35, body_y + 0.83
    # Cabin: glassless trapezoid made of roof + pillars, so the burnt interior shows.
    L.append(_hexa("car-roof", ((-0.58, yt - 0.05, -0.7), (0.62, yt - 0.05, -0.7), (0.6, yt, -0.68), (-0.55, yt, -0.68),
                                (-0.58, yt - 0.05, 0.7), (0.62, yt - 0.05, 0.7), (0.6, yt, 0.68), (-0.55, yt, 0.68)), "car_burnt"))
    for s in (-1, 1):
        for k, (bx, tx) in enumerate(((1.1, 0.6), (0.05, 0.02), (-1.0, -0.55))):
            L.append(_beam(f"car-pillar-{s}-{k}", (bx, yb - 0.02, s * 0.8), (tx, yt - 0.03, s * 0.66), 0.08, 0.06, "car_burnt",
                           hint=(1.0, 0.0, 0.0)))
    L.append(g.box("car-dash", (0.85, yb + 0.12, 0.0), (0.35, 0.25, 1.5), "car_burnt"))
    L.append(g.tube("car-steering", [(0.62, yb + 0.28 + 0.16 * math.sin(a), 0.4 + 0.16 * math.cos(a)) for a in
                                      [math.tau * s / 10 for s in range(11)]], 0.015, 4, "car_steel_burnt"))
    for s in (-0.4, 0.4):
        L.append(g.box(f"car-seat-{s}", (0.1, yb + 0.12, s), (0.5, 0.06, 0.48), "car_steel_burnt"))
        L.append(_beam(f"car-seatback-{s}", (-0.15, yb + 0.1, s), (-0.28, yb + 0.62, s), 0.05, 0.46, "car_steel_burnt", hint=(1.0, 0.0, 0.0)))
    L.append(g.box("car-rear-seat", (-0.72, yb + 0.12, 0.0), (0.45, 0.06, 1.4), "car_steel_burnt"))
    # Rims only (tyres burnt away): the car sits on them.
    for sx in (-1.35, 1.35):
        for sz in (-0.84, 0.84):
            L.append(g.cylinder(f"car-rim-{sx}-{sz}", (sx, 0.3, sz), 0.3, 0.18, 16, "car_steel_burnt", axis="Z"))
            L.append(g.cylinder(f"car-hub-{sx}-{sz}", (sx, 0.3, sz * 1.08), 0.1, 0.06, 8, "car_burnt", axis="Z"))
    L.append(g.box("car-bumper-front", (2.14, 0.45, 0.0), (0.1, 0.16, 1.7), "car_steel_burnt"))
    L.append(g.box("car-plate", (2.2, 0.45, 0.0), (0.02, 0.12, 0.34), "steel_bare"))
    for sz in (-0.6, 0.6):
        L.append(g.cylinder(f"car-lamp-{sz}", (2.1, 0.72, sz), 0.1, 0.04, 10, "car_steel_burnt", axis="X"))
    L.append(g.box("car-hood-seam", (1.5, body_y + 0.352, 0.0), (0.02, 0.006, 1.5), "car_steel_burnt"))
    L.append(g.box("car-trunk-seam", (-1.6, body_y + 0.352, 0.0), (0.02, 0.006, 1.5), "car_steel_burnt"))
    for s in (-1, 1):
        L.append(g.box(f"car-door-seam-{s}", (0.05, body_y, s * 0.902), (0.02, 0.5, 0.006), "car_steel_burnt"))
    # The shell lists 5 deg towards +Z: the burnt springs on that side sagged, the other side hangs at
    # full droop. Lift the car until the low-side rims just bite into the floor, then drop each
    # high-side wheel (rim + hub) straight down onto the floor as well.
    rest = FLOOR_TOP - 0.015
    parts = [g.transformed_xyz(m, math.radians(5.0), math.radians(yaw), 0.0, (x, 0.0, z)) for m in L]
    def low_y(m: g.MeshData) -> float:
        return min(v[1] for v in m.vertices)
    lift = rest - min(low_y(m) for m in parts if m.name.startswith("car-rim-"))
    parts = [g.transformed(m, 0.0, (0.0, lift, 0.0)) for m in parts]
    drop = {m.name[len("car-rim-"):]: low_y(m) - rest for m in parts if m.name.startswith("car-rim-")}
    parts = [g.transformed(m, 0.0, (0.0, -drop.get(m.name.split("-", 2)[-1], 0.0), 0.0))
             if m.name.startswith(("car-rim-", "car-hub-")) else m for m in parts]
    bumper = g.box("car-bumper-rear", (0, 0, 0), (0.16, 0.1, 1.7), "car_steel_burnt")  # fell off, lying flat
    rear = g.rotate_y((-2.6, 0.0, 0.5), math.radians(yaw))
    parts.append(g.transformed_xyz(bumper, 0.06, math.radians(yaw + 35), 0.0, (x + rear[0], FLOOR_TOP + 0.05, z + rear[2])))
    # Burnt out: soot everywhere, heaviest over the engine bay and cabin; grey ash on the roof. The burnt-paint
    # texture carries the char, rust and smudges, so the sprays only keep the large-scale gradient.
    def at(lx, ly, lz):
        p = g.rotate_y((lx, ly, lz), math.radians(yaw))
        return (x + p[0], FLOOR_TOP + p[1], z + p[2])
    sprays = [Spray(at(0.0, 0.8, 0.0), 3.6, (0.6, 0.57, 0.54), 0.6),     # the whole shell is scorched (few vertices)
              Spray(at(1.4, 0.9, 0.0), 1.5, (0.42, 0.4, 0.38), 0.7), Spray(at(0.0, 1.2, 0.0), 1.6, (0.45, 0.42, 0.4), 0.7),
              Spray(at(-1.5, 0.8, 0.0), 1.3, (0.55, 0.52, 0.48), 0.6), Spray(at(0.0, 1.6, 0.0), 0.6, (1.6, 1.5, 1.4), 0.5),
              Spray(at(1.6, 1.0, 0.5), 0.5, (1.5, 1.45, 1.35), 0.45)]
    return g.Assembly("plaza-car", "plaza-car", "plaza", (0.0, 0.0, 0.0), parts, meta={"sprays": sprays})


def _fire_barrel(x: float, z: float, rng: random.Random) -> g.Assembly:
    seg, r, t = 20, 0.29, 0.012
    ys = [0.0, 0.12, 0.2, 0.3, 0.44, 0.58, 0.72, 0.88]
    tops = {i: rng.uniform(-0.025, 0.0) for i in range(seg)}

    def node(i, j, k):
        a = math.tau * i / seg
        rr = r - t * (1 - k)
        y = ys[j] + (tops[i] if j == len(ys) - 1 else 0.0)
        return (rr * math.cos(a), FLOOR_TOP + y, rr * math.sin(a))

    L: list[g.MeshData] = []
    L.append(_cells("drum-shell", node, seg, len(ys) - 1, lambda i, j: not (j == 1 and i % 3 == 0), "rust_dark", periodic=True))
    L.append(g.cylinder("drum-bottom", (0.0, FLOOR_TOP + 0.01, 0.0), r - 0.013, 0.02, seg, "rust_dark"))
    for k, y in enumerate((0.3, 0.58)):
        rib = _revolve(f"drum-rib-{k}", [(r, -0.012), (r + 0.012, -0.012), (r + 0.012, 0.012), (r, 0.012)], seg, "rust_dark", loop=True)
        L.append(_move(rib, (0.0, FLOOR_TOP + y, 0.0)))
    L.append(g.cylinder("embers", (0.0, FLOOR_TOP + 0.7, 0.0), r - 0.02, 0.04, seg, "neon_orange"))
    for k in range(5):
        a = rng.uniform(0, math.tau)
        coal = g.beveled_box(f"coal-{k}", (0, 0, 0), (0.09, 0.05, 0.07), 0.015, "neon_orange")
        L.append(g.transformed_xyz(coal, rng.uniform(-0.4, 0.4), a, 0.0, (0.12 * math.cos(a), FLOOR_TOP + 0.74, 0.12 * math.sin(a))))
    # Charred sticks poking out of the drum, and scrap wood / seats around it.
    for k in range(4):
        a = math.tau * k / 4 + rng.uniform(-0.3, 0.3)
        p0 = (0.08 * math.cos(a), FLOOR_TOP + 0.72, 0.08 * math.sin(a))
        p1 = (0.36 * math.cos(a), FLOOR_TOP + 1.05 + rng.uniform(0, 0.12), 0.36 * math.sin(a))
        L.append(_beam(f"stick-{k}", p0, p1, 0.05, 0.035, "pallet_wood", hint=(0.0, 1.0, 0.0)))
    for k in range(7):
        a = rng.uniform(0, math.tau)
        rad = rng.uniform(0.55, 1.3)
        ln = rng.uniform(0.4, 1.1)
        plank = g.box(f"plank-{k}", (0, 0, 0), (ln, 0.025, rng.uniform(0.08, 0.14)), "pallet_wood" if k % 2 else "plywood")
        L.append(g.transformed_xyz(plank, rng.uniform(-0.1, 0.1), rng.uniform(0, math.pi), rng.uniform(-0.12, 0.12),
                                   (rad * math.cos(a), FLOOR_TOP + 0.02 + 0.03 * (k % 3), rad * math.sin(a))))
    for k, (dx, dz) in enumerate(((1.1, 0.4), (-0.5, -1.0))):
        L.append(g.beveled_box(f"seat-block-{k}", (dx, FLOOR_TOP + 0.1, dz), (0.39, 0.19, 0.19), 0.015, "rubble_concrete"))
        L.append(g.beveled_box(f"seat-block-top-{k}", (dx, FLOOR_TOP + 0.29, dz), (0.39, 0.19, 0.19), 0.015, "rubble_concrete"))
    crate = g.beveled_box("seat-crate", (0, 0, 0), (0.5, 0.32, 0.36), 0.02, "plastic_crate")
    L.append(g.transformed_xyz(crate, 0.0, 0.4, 0.0, (-0.9, FLOOR_TOP + 0.16, 0.7)))
    parts = [_move(m, (x, 0.0, z)) for m in L]
    sprays = [Spray((x, FLOOR_TOP + 0.95, z), 0.9, (0.18, 0.17, 0.16), 0.95),      # charred sticks and sooty drum lip
              Spray((x, FLOOR_TOP + 0.75, z), 0.45, (0.3, 0.27, 0.25), 0.8),
              Spray((x, FLOOR_TOP, z), 1.4, (0.45, 0.42, 0.4), 0.7)]               # ash-stained scrap around it
    return g.Assembly("plaza-fire-barrel", "plaza-fire-barrel", "plaza", (0.0, 0.0, 0.0), parts,
                      meta={"sprays": sprays, "light": {"position": [x, FLOOR_TOP + 1.2, z], "color": [1.0, 0.55, 0.2]}})


# --------------------------------------------------------------------------- rubble prototypes + scatter surface


SCATTER_CLASSES = {"small": (3.0, 0.15, 0.40), "medium": (0.6, 0.4, 0.9), "large": (0.12, 0.9, 1.8)}
SCATTER_CELL = 0.5
SCATTER_EDGE = 9.0        # cell centres stay 0.25 m inside this, so chunks stop short of the slab edges
SCATTER_EAST = 8.5        # the east wall pilasters stand 0.35 m proud of x = 9.2
PATH_HALF_WIDTH = 0.7     # 1.4 m walkway from each exit to the plaza centre


def _sunk(parts: Sequence[g.MeshData]) -> list[g.MeshData]:
    """Shift parts together so the base sits at y = -0.1 x height (10 % sink, origin at the base)."""
    lo, hi = g.bounds(parts)
    dy = -lo[1] - 0.1 * (hi[1] - lo[1])
    return [g.MeshData(p.name, tuple((v[0], v[1] + dy, v[2]) for v in p.vertices), p.faces, p.material) for p in parts]


def _chunk(name: str, size: Sequence[float], seed: int, material: str = "rubble_concrete") -> g.MeshData:
    """Jittered concrete lump: subdivided box (max edge 0.5) with +-18 % value-noise jitter per axis.

    The base vertices keep their y so the lump still sits flat before the 10 % sink.
    """
    box = g.subdivided_box(name, (0.0, size[1] / 2, 0.0), size, 0.5, material)
    verts = []
    for v in box.vertices:
        j = [(value_noise3(v[0] * 3.1 + 11.7 * k, v[1] * 3.1, v[2] * 3.1, seed + k) - 0.5) * 2 * 0.18 * size[k] for k in range(3)]
        verts.append((v[0] + j[0], v[1] if v[1] <= 1e-9 else v[1] + j[1], v[2] + j[2]))
    return _outward(_planarize(g.MeshData(name, tuple(verts), box.faces, material)))


def _slate_sheet(rng: random.Random) -> list[g.MeshData]:
    """Broken corrugated slate: 6 folded crests, two back-to-back single-sided sheets, one long edge propped up."""
    width, amp, crests = 0.9, 0.045, 6
    xs = [-width / 2 + width * i / (2 * crests) for i in range(2 * crests + 1)]
    ends = [1.05 - rng.uniform(0.0, 0.25) for _ in xs]          # ragged broken far end
    tilt = math.radians(8.0)
    top: list[Vec] = []
    bot: list[Vec] = []
    for i, x in enumerate(xs):
        y = amp * (i % 2)
        for z in (-0.5, -0.5 + ends[i]):
            for layer, dy in ((top, 0.002), (bot, -0.002)):
                layer.append(g.rotate_xyz((x, y + dy, z), 0.0, 0.0, tilt))
    ft, fb = [], []
    for i in range(len(xs) - 1):
        a, d, b, c = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3     # a/b at the near end, d/c at the far end
        ft.append((a, d, c, b))                                # faces up
        fb.append((a, b, c, d))                                # faces down
    return [g.mesh("slate-top", top, ft, "rubble_slate"), g.mesh("slate-bottom", bot, fb, "rubble_slate")]


def _rubble_parts() -> list[tuple[str, str, list[g.MeshData]]]:
    """(size_class, name, parts) for the 8 rubble prototypes; parts may mix materials (rebar)."""
    rng = random.Random(SEED + 240)
    out: list[tuple[str, str, list[g.MeshData]]] = []
    out.append(("small", "concrete-chunk-a", [_chunk("concrete-chunk-a", (0.5, 0.55, 0.45), SEED + 241)]))
    out.append(("medium", "concrete-chunk-b", [_chunk("concrete-chunk-b", (0.9, 0.6, 0.75), SEED + 242)]))
    out.append(("large", "concrete-chunk-c", [_chunk("concrete-chunk-c", (0.8, 0.55, 0.7), SEED + 243, "rubble_concrete_stained")]))
    core = _chunk("rebar-chunk-core", (0.75, 0.6, 0.65), SEED + 244)
    bars = []
    for k in range(3):
        a = math.tau * k / 3 + rng.uniform(-0.4, 0.4)
        p0 = (0.1 * math.cos(a), 0.3, 0.1 * math.sin(a))
        p1 = (0.45 * math.cos(a), 0.45 + rng.uniform(0.0, 0.2), 0.45 * math.sin(a))
        p2 = (0.62 * math.cos(a + 0.3), 0.75 + rng.uniform(0.0, 0.25), 0.62 * math.sin(a + 0.3))
        bars.append(g.tube(f"rebar-chunk-bar-{k}", [p0, p1, p2], 0.014, 5, "rubble_rust"))
    out.append(("large", "rebar-chunk", [core, *bars]))
    ring = []
    for k in range(7):
        a = math.tau * k / 7 + rng.uniform(-0.2, 0.2)
        r = rng.uniform(0.28, 0.4)
        ring.append((r * math.cos(a) * 1.15, r * math.sin(a)))
    slab = _fan_prism("slab-shard", ring, 0.0, 0.13, "factory_floor")
    # Spalled top: lift/drop the top outline so it does not read as a flat paving stone.
    bumps = {i: rng.uniform(-0.035, 0.03) for i, v in enumerate(slab.vertices) if v[1] > 0.1}
    slab = _planarize(g.MeshData(slab.name, tuple((v[0], v[1] + bumps.get(i, 0.0), v[2]) for i, v in enumerate(slab.vertices)),
                                 slab.faces, slab.material))
    out.append(("large", "slab-shard", [g.transformed_xyz(slab, 0.0, 0.0, math.radians(7.0), (0.0, 0.0, 0.0))]))
    bricks = [g.box("brick-0", (0.0, 0.1, -0.17), (0.66, 0.2, 0.32), "rubble_concrete_stained"),
              g.box("brick-1", (0.05, 0.1, 0.17), (0.66, 0.2, 0.32), "rubble_concrete_stained"),
              g.box("brick-2", (0.25, 0.3, 0.0), (0.66, 0.2, 0.32), "rubble_concrete_stained")]
    out.append(("small", "brick-block", [_combine("brick-block", bricks, "rubble_concrete_stained")]))
    beam = h_beam("beam-stub", 0.9, depth=0.24, flange=0.22, t=0.028, material="rubble_rust", rng=rng, tear=0.15, tear_bottom=0.15)
    out.append(("medium", "beam-stub", [g.transformed_xyz(beam, 0.0, 0.0, -math.pi / 2, (-0.45, 0.0, 0.0))]))
    out.append(("medium", "slate-sheet", _slate_sheet(rng)))
    return [(cls, name, _sunk(parts)) for cls, name, parts in out]


def rubble_prototypes() -> list[tuple[str, g.MeshData, str]]:
    """``(size_class, mesh, name)`` for the 8 scatter prototypes; origin at the base centre, base at y = -0.1 x height."""
    return [(cls, _combine(name, parts, parts[0].material), name) for cls, name, parts in _rubble_parts()]


def _local_bounds(parts: Sequence[g.MeshData], cx: float, cz: float, yaw_deg: float, max_y: float | None = None):
    """(x0, z0, x1, z1) of the part vertices in the frame centred on (cx, cz) and yawed by ``yaw_deg``."""
    pts = [g.rotate_y((v[0] - cx, 0.0, v[2] - cz), -math.radians(yaw_deg))
           for p in parts for v in p.vertices if max_y is None or v[1] <= max_y]
    return min(p[0] for p in pts), min(p[2] for p in pts), max(p[0] for p in pts), max(p[2] for p in pts)


def _scatter_keepouts(data: dict[str, Any]) -> list[Callable[[float, float], bool]]:
    """Keep-out tests for the rubble grid, measured from the actual plaza assemblies."""
    feats = data["plaza_features"]
    named = {a.name: a for a in plaza_assemblies(data)}
    low = FLOOR_TOP + 0.6
    tests: list[Callable[[float, float], bool]] = []

    def box(x0, z0, x1, z1, margin, cx=0.0, cz=0.0, yaw=0.0):
        def blocked(x, z):
            p = g.rotate_y((x - cx, 0.0, z - cz), -math.radians(yaw))
            return x0 - margin <= p[0] <= x1 + margin and z0 - margin <= p[2] <= z1 + margin
        return blocked

    def circle(cx, cz, r):
        return lambda x, z: (x - cx) ** 2 + (z - cz) ** 2 <= r * r

    for p in feats["pits"]:
        tests.append(box(*p, 0.2))
    for part in named["plaza-machine-bases"].parts:
        if part.name.startswith("base-"):
            tests.append(box(*_local_bounds([part], 0.0, 0.0, 0.0), 0.15))
    # Wreckage: every part that comes within 0.6 m of the floor keeps its own low footprint clear
    # (per part), so debris can still gather between legs and members.
    for name in ("plaza-press", "plaza-tank", "plaza-conveyor", "plaza-truss", "plaza-crane-rail"):
        for part in named[name].parts:
            if min(v[1] for v in part.vertices) < low:
                tests.append(box(*_local_bounds([part], 0.0, 0.0, 0.0, max_y=low), 0.15))
    cx, cz, cyaw = feats["car"]
    car = named["plaza-car"].parts
    tests.append(box(*_local_bounds([p for p in car if p.name != "car-bumper-rear"], cx, cz, cyaw), 0.3, cx, cz, cyaw))
    tests.append(box(*_local_bounds([p for p in car if p.name == "car-bumper-rear"], 0.0, 0.0, 0.0), 0.2))
    fx, fz = feats["fire_barrel"]
    tests.append(circle(fx, fz, 1.6))
    for x, z, *_ in feats["columns"]:
        tests.append(circle(x, z, 0.65))
    fallen = [p for p in named["plaza-columns"].parts if p.name.startswith("fallen-")]
    tests.append(box(*_local_bounds(fallen, 0.0, 0.0, 0.0), 0.2))
    for r in feats["cleared"]:
        tests.append(box(*r, 0.15))
    for x0, z0, x1, z1 in feats["exits"]:
        ex, ez = (x0 + x1) / 2, (z0 + z1) / 2
        length = math.hypot(ex, ez)
        tests.append(box(0.0, -PATH_HALF_WIDTH, length, PATH_HALF_WIDTH, 0.0, 0.0, 0.0,
                         math.degrees(math.atan2(-ez, ex))))
    return tests


def scatter_density(x: float, z: float) -> float:
    """Density factor written to the ``density`` point attribute: piles and clear patches."""
    return 0.35 + 0.65 * value_noise3(x * 0.25, 0.0, z * 0.25, SEED + 9)


def scatter_surface(data: dict[str, Any]) -> g.MeshData:
    """Plaza floor cells (0.5 m, y = FLOOR_TOP, facing up) where rubble may land."""
    tests = _scatter_keepouts(data)
    b = g.GridBuilder()
    n = int(round(20.0 / SCATTER_CELL))
    for i in range(n):
        for j in range(n):
            x0, z0 = -10.0 + i * SCATTER_CELL, -10.0 + j * SCATTER_CELL
            x1, z1 = x0 + SCATTER_CELL, z0 + SCATTER_CELL
            cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
            if abs(cx) > SCATTER_EDGE - 0.25 or abs(cz) > SCATTER_EDGE - 0.25 or cx > SCATTER_EAST - 0.25:
                continue
            if any(t(cx, cz) for t in tests):
                continue
            b.quad((x0, FLOOR_TOP, z0), (x0, FLOOR_TOP, z1), (x1, FLOOR_TOP, z1), (x1, FLOOR_TOP, z0))
    return b.build("plaza-scatter-surface", "factory_floor")


# --------------------------------------------------------------------------- Blender hook: GN rubble scatter


_GN_TREE = "Slum02PlazaScatter"
_GN_TMP = "Slum02PlazaScatterTmp"


def _cleanup_gn(bpy) -> None:
    tmp = bpy.data.collections.get(_GN_TMP)
    if tmp is not None:
        for coll in [tmp, *tmp.children_recursive]:
            for obj in list(coll.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
        for coll in list(tmp.children_recursive):
            bpy.data.collections.remove(coll)
        bpy.data.collections.remove(tmp)
    tree = bpy.data.node_groups.get(_GN_TREE)
    if tree is not None:
        bpy.data.node_groups.remove(tree)
    for me in [m for m in bpy.data.meshes if m.users == 0]:
        bpy.data.meshes.remove(me)


def _merged_from_blender(name: str, verts, faces, face_mats, slot_names) -> g.MergedMesh:
    """Blender (XZY, reversed winding) -> Resonite MergedMesh; unused/None slots are dropped."""
    used = sorted(set(face_mats))
    remap = {old: k for k, old in enumerate(used)}
    return g.MergedMesh(name, tuple((v[0], v[2], v[1]) for v in verts), tuple(tuple(reversed(f)) for f in faces),
                        tuple(remap[m] for m in face_mats), tuple(slot_names[m] for m in used))


def _gn_scatter(bpy, bmesh, io, surface: g.MeshData, lookup) -> tuple[g.MergedMesh, dict[str, Any]]:
    tmp = bpy.data.collections.new(_GN_TMP)
    bpy.context.scene.collection.children.link(tmp)
    classes = list(SCATTER_CLASSES)
    by_class: dict[str, list[tuple[str, list[g.MeshData]]]] = {c: [] for c in classes}
    for cls, name, parts in _rubble_parts():
        by_class[cls].append((name, parts))
    proto_class: dict[str, str] = {}
    colls = {}
    for cls in classes:
        coll = bpy.data.collections.new(f"{_GN_TMP}_{cls}")
        tmp.children.link(coll)
        for name, parts in by_class[cls]:
            merged = g.merge_assembly(g.Assembly(name, name, "plaza", (0.0, 0.0, 0.0), list(parts)))
            obj, _ = io.create_object(bpy, bmesh, merged, (0.0, 0.0, 0.0), lookup, uv_exempt=True)
            obj.name = f"Slum02Proto_{name}"
            obj.hide_render = True
            coll.objects.link(obj)
            proto_class[obj.name] = cls
        colls[cls] = coll
    me = bpy.data.meshes.new("Slum02PlazaScatterSurface_Mesh")
    me.from_pydata([(v[0], v[2], v[1]) for v in surface.vertices], [], [list(reversed(f)) for f in surface.faces])
    me.update()
    attr = me.attributes.new("density", "FLOAT", "POINT")
    attr.data.foreach_set("value", [scatter_density(v[0], v[2]) for v in surface.vertices])
    plane = bpy.data.objects.new("Slum02PlazaScatterSurface", me)
    plane.hide_render = True
    tmp.objects.link(plane)

    # Node and socket names verified against Blender 5.0.1 RNA (akichi probe); Random Value has no
    # ROTATION type, so an XYZ euler FLOAT_VECTOR converts implicitly into the Rotation socket.
    tree = bpy.data.node_groups.new(_GN_TREE, "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = tree.nodes, tree.links
    node_in, node_out = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    in_geom = next(s for s in node_in.outputs if s.type == "GEOMETRY")
    out_geom = next(s for s in node_out.inputs if s.type == "GEOMETRY")
    join = nodes.new("GeometryNodeJoinGeometry")
    links.new(join.outputs["Geometry"], out_geom)
    named = nodes.new("GeometryNodeInputNamedAttribute")
    named.data_type = "FLOAT"
    named.inputs["Name"].default_value = "density"
    info: dict[str, Any] = {"density_factor": True}
    realizes = []

    def sock(coll, ident):
        return next(s for s in coll if s.identifier == ident)

    # Random Value keeps one socket set per data type (probed in 5.0.1): FLOAT_VECTOR "Min"/"Max"/"Value",
    # FLOAT "Min_001"/"Max_001"/"Value_001", INT "Min_002"/"Max_002"/"Value_002".
    rv_ids = {"FLOAT_VECTOR": ("Min", "Max", "Value"), "FLOAT": ("Min_001", "Max_001", "Value_001"),
              "INT": ("Min_002", "Max_002", "Value_002")}

    def random_value(data_type, lo, hi, seed):
        node = nodes.new("FunctionNodeRandomValue")
        node.data_type = data_type
        i_min, i_max, o_val = rv_ids[data_type]
        sock(node.inputs, i_min).default_value = lo
        sock(node.inputs, i_max).default_value = hi
        node.inputs["Seed"].default_value = seed
        return sock(node.outputs, o_val)

    for ci, cls in enumerate(classes):
        density, s_min, s_max = SCATTER_CLASSES[cls]
        dist = nodes.new("GeometryNodeDistributePointsOnFaces")
        dist.inputs["Seed"].default_value = SEED + ci
        density_factor = sock(dist.inputs, "Density Factor")
        if density_factor.enabled:
            dist.inputs["Density"].default_value = density
            links.new(named.outputs["Attribute"], density_factor)
            info["density_socket"] = "Density Factor"
        else:
            # 5.0.1 only enables "Density Factor" for Poisson disk; the Random mode "Density" input
            # is itself a field, so class density x density attribute gives the same variation.
            info["distribute_inputs"] = [s.name for s in dist.inputs if s.enabled]
            mul = nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            links.new(named.outputs["Attribute"], mul.inputs[0])
            mul.inputs[1].default_value = density
            links.new(mul.outputs["Value"], dist.inputs["Density"])
            info["density_socket"] = "Density (field: class density x density attribute)"
        links.new(in_geom, dist.inputs["Mesh"])
        cinfo = nodes.new("GeometryNodeCollectionInfo")
        cinfo.inputs["Collection"].default_value = colls[cls]
        cinfo.inputs["Separate Children"].default_value = True
        cinfo.inputs["Reset Children"].default_value = True
        pick = random_value("INT", 0, len(by_class[cls]) - 1, SEED + 300 + ci)
        rot = random_value("FLOAT_VECTOR", (-0.26, -0.26, -math.pi), (0.26, 0.26, math.pi), SEED + 310 + ci)
        scale = random_value("FLOAT", s_min, s_max, SEED + 320 + ci)
        inst = nodes.new("GeometryNodeInstanceOnPoints")
        inst.inputs["Pick Instance"].default_value = True
        links.new(dist.outputs["Points"], inst.inputs["Points"])
        links.new(cinfo.outputs["Instances"], inst.inputs["Instance"])
        links.new(pick, inst.inputs["Instance Index"])
        links.new(rot, inst.inputs["Rotation"])
        links.new(scale, inst.inputs["Scale"])
        realize = nodes.new("GeometryNodeRealizeInstances")
        links.new(inst.outputs["Instances"], realize.inputs["Geometry"])
        links.new(realize.outputs["Geometry"], join.inputs["Geometry"])
        realizes.append(realize)
    mod = plane.modifiers.new("Slum02PlazaScatter", "NODES")
    mod.node_group = tree

    # Count instances with the realize nodes muted (instances pass through), then bake realized.
    for r in realizes:
        r.mute = True
    depsgraph = bpy.context.evaluated_depsgraph_get()
    depsgraph.update()
    counts = {c: 0 for c in classes}
    for inst in depsgraph.object_instances:
        if inst.is_instance and inst.parent is not None and inst.parent.original == plane:
            cls = proto_class.get(inst.object.original.name)
            if cls:
                counts[cls] += 1
    for r in realizes:
        r.mute = False
    depsgraph = bpy.context.evaluated_depsgraph_get()
    depsgraph.update()
    ev = plane.evaluated_get(depsgraph)
    out = ev.to_mesh()
    if out is None or not out.polygons or not out.materials:
        ev.to_mesh_clear()
        raise RuntimeError("GN scatter produced an empty or material-less mesh")
    verts = [tuple(v.co) for v in out.vertices]
    faces = [tuple(p.vertices) for p in out.polygons]
    mats = [p.material_index for p in out.polygons]
    slots = [m.name[len(BLENDER_PREFIX):] if m is not None else "rubble_concrete" for m in out.materials]
    ev.to_mesh_clear()
    _cleanup_gn(bpy)
    if sum(counts.values()) == 0:
        raise RuntimeError("GN scatter instance count is zero")
    info["instances"] = {**counts, "total": sum(counts.values())}
    return _merged_from_blender("plaza-rubble", verts, faces, mats, slots), info


def _euler_blender(p: Vec, e: Vec) -> Vec:
    """XYZ euler rotation in Blender axes (same order as Instance on Points)."""
    x, y, z = p
    c, s = math.cos(e[0]), math.sin(e[0])
    y, z = y * c - z * s, y * s + z * c
    c, s = math.cos(e[1]), math.sin(e[1])
    x, z = x * c + z * s, -x * s + z * c
    c, s = math.cos(e[2]), math.sin(e[2])
    x, y = x * c - y * s, x * s + y * c
    return (x, y, z)


def _python_scatter(surface: g.MeshData) -> tuple[g.MergedMesh, dict[str, Any]]:
    """Fallback with the GN graph's densities, scale and rotation ranges (``random.Random(SEED + 250)``)."""
    rng = random.Random(SEED + 250)
    protos: dict[str, list[g.MergedMesh]] = {c: [] for c in SCATTER_CLASSES}
    for cls, name, parts in _rubble_parts():
        protos[cls].append(g.merge_assembly(g.Assembly(name, name, "plaza", (0.0, 0.0, 0.0), list(parts))))
    verts: list[Vec] = []
    faces: list[tuple[int, ...]] = []
    fmats: list[int] = []
    mats: list[str] = []
    counts = {c: 0 for c in SCATTER_CLASSES}
    for cls, (density, s_min, s_max) in SCATTER_CLASSES.items():
        for face in surface.faces:
            pts = [surface.vertices[i] for i in face]
            xs, zs = [p[0] for p in pts], [p[2] for p in pts]
            lam = density * (max(xs) - min(xs)) * (max(zs) - min(zs)) * scatter_density(sum(xs) / 4, sum(zs) / 4)
            n = int(lam) + (1 if rng.random() < lam - int(lam) else 0)
            for _ in range(n):
                px, pz = rng.uniform(min(xs), max(xs)), rng.uniform(min(zs), max(zs))
                proto = rng.choice(protos[cls])
                e = (rng.uniform(-0.26, 0.26), rng.uniform(-0.26, 0.26), rng.uniform(-math.pi, math.pi))
                s = rng.uniform(s_min, s_max)
                off = len(verts)
                for v in proto.vertices:
                    b = _euler_blender((v[0] * s, v[2] * s, v[1] * s), e)   # Resonite -> Blender axes
                    verts.append((px + b[0], FLOOR_TOP + b[2], pz + b[1]))
                for f, m in zip(proto.faces, proto.face_materials):
                    mat = proto.materials[m]
                    if mat not in mats:
                        mats.append(mat)
                    faces.append(tuple(off + i for i in f))
                    fmats.append(mats.index(mat))
                counts[cls] += 1
    merged = g.MergedMesh("plaza-rubble", tuple(verts), tuple(faces), tuple(fmats), tuple(mats))
    return merged, {"instances": {**counts, "total": sum(counts.values())}, "density_factor": True}


def _rubble(bpy, bmesh, io, data: dict[str, Any], lookup) -> tuple[Any, dict[str, Any]]:
    surface = scatter_surface(data)
    errors: list[str] = []
    result = None
    for attempt in (1, 2):
        try:
            merged, info = _gn_scatter(bpy, bmesh, io, surface, lookup)
            result = (merged, {"method": "geometry-nodes", "attempts": attempt, **info})
            break
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            _cleanup_gn(bpy)
    if result is None:
        merged, info = _python_scatter(surface)
        result = (merged, {"method": "python-fallback", "attempts": 2, **info})
    merged, info = result
    if errors:
        info["errors"] = errors
    exposed = sum(1 for v in merged.vertices if v[1] > FLOOR_TOP) / len(merged.vertices)
    if exposed < 0.45:  # Review Focus 5: avoid akichi's buried-rubble look
        raise RuntimeError(f"rubble exposed_fraction {exposed:.3f} < 0.45")
    obj, _ = io.create_object(bpy, bmesh, merged, (0.0, 0.0, 0.0), lookup, uv_exempt=True)
    io.write_colors(obj, vertex_colors(merged, (0.0, 0.0, 0.0), SEED + 77))
    info.update(triangles=sum(len(f) - 2 for f in merged.faces), vertices=len(merged.vertices),
                exposed_fraction=round(exposed, 3), surface_area_m2=len(surface.faces) * SCATTER_CELL ** 2,
                materials=list(merged.materials))
    return obj, info


@register_blender_hook("plaza")
def blender_hook(bpy, bmesh, data, lookup, export_collection):
    """Adds the baked ``plaza-rubble`` scatter (one object)."""
    from modeling.slum02 import blender_io as io
    report: dict[str, Any] = {}
    rubble, report["scatter"] = _rubble(bpy, bmesh, io, data, lookup)
    rubble["slum02_kind"] = "plaza-rubble"
    rubble["slum02_sector"] = "plaza"
    rubble["evaluated_from_geometry_nodes"] = report["scatter"]["method"] == "geometry-nodes"
    export_collection.objects.link(rubble)
    return [rubble], report


# --------------------------------------------------------------------------- sector


@register("plaza")
def plaza_assemblies(data: dict[str, Any]) -> list[g.Assembly]:
    feats = data["plaza_features"]
    machines = {m["kind"]: m for m in feats["machines"]}
    press, conveyor, tank = machines["press"], machines["conveyor"], machines["tank"]
    car = feats["car"]
    assemblies = [
        _floor(data, random.Random(SEED + 601)),
        _machine_bases(random.Random(SEED + 602)),
        _columns(data, random.Random(SEED + 603)),
        _crane_rail(data, random.Random(SEED + 604)),
        _truss(data, random.Random(SEED + 605)),
        _posed(_press(0.0, 0.0, 0.0, random.Random(SEED + 606), guard_at=press["guard"]), press),
        _posed(_conveyor(0.0, 0.0, 0.0, random.Random(SEED + 607)), conveyor),
        _posed(_tank(0.0, 0.0, 0.0, random.Random(SEED + 608), ground=tank["ground"]), tank),
        _car(car[0], car[1], car[2]),
        _fire_barrel(feats["fire_barrel"][0], feats["fire_barrel"][1], random.Random(SEED + 609)),
        _east_wall(random.Random(SEED + 611)),
    ]
    for a in assemblies:
        a.parts = [_planarize(p) for p in a.parts]
    return assemblies
