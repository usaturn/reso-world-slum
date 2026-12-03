"""Tileable surface textures for slum02: albedo multiplier + tangent-space normal map.

The street asphalt, the packed dirt and gravel between the buildings and the factory-lot concrete
looked smooth: their only detail was a white NoiseTexture and 1 m vertex-colour grime. Each surface
here is a periodic height field (metres) and a linear albedo multiplier on a ``size`` x ``size``
grid that covers ``Surface.metres`` square. Every lattice wraps, so the maps tile seamlessly; the
ground materials map them with world-planar UVs (``uv.world_planar_uvs``).

The factory-lot rubble and the burnt car get prop surfaces (broken concrete, rust scale, burnt
paint) on per-face world-anchored UVs (``uv.world_face_uvs``): V runs up vertical faces, so the
vertical runs in rust and burnt paint hang downwards. The ground and concrete albedos are neutral
multipliers; rust and burnt paint carry their own hues (rust, ash, char), so their materials use
near-neutral base colours.

The stall and shack roofs get roofing sheets (galvanised zinc, painted sheet rusted through) and a woven
tarp, and the tower and club facades get finishes (glazed tiles, peeling paint, precast panels,
board-formed concrete) that tile every two storeys; the tarp and facade albedos are neutral, so one
texture serves every colour of tarp, tile or paint.

The albedo multiplies the material colour and the cause-based vertex-colour grime, so it carries
grain, aggregate and stains but no large-scale dirt of its own. The normal map follows the
OpenGL/Unity convention (+X along U, +Y along V, V up the image).

Run: ``uv run python -m modeling.slum02.surfaces`` (writes ``content/slum02/textures-v1``).
NumPy is required here only; Blender-side modules never import this file.
"""
from __future__ import annotations

import math
import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modeling.slum02 import PROJECT_ROOT, SEED

SIZE = 2048
TILE_METRES = 4.0
PROP_TILE_METRES = 2.0     # small rubble and steel parts: a 2 m tile at SIZE // 2 keeps the ground's 2 mm per pixel
# The east wall's board-formed concrete: plywood form panels of 2.4 x 1.2 m (width along U, height along V),
# two across and four up per tile. UVs are anchored on the world origin, so the panel joints of the
# texture fall on the wall's formwork fins (plaza._east_wall), which sit on the same grid.
FORM_PANEL = (2.4, 1.2)
WALL_TILE_METRES = 4.8
# Market stall wall panels: pallet boards and corrugated tin on the 4 m tile, and plywood in Japanese 3x6
# sheets (0.91 x 1.82 m), four across and two up per tile. Their UVs start at the ground (V up the wall),
# so the bottom rows of these tiles meet the ground and carry the damp and the splashed mud.
PLY_SHEET = (0.91, 1.82)
PLY_TILE_METRES = 3.64
OUTPUT_DIR = PROJECT_ROOT / "content" / "slum02" / "textures-v1"


# --------------------------------------------------------------------------- periodic noise


def _smooth(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6 - 15) + 10)


def value_noise(size: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    """Periodic value noise in [0, 1] with ``cells`` lattice cells across the tile."""
    lattice = rng.random((cells, cells), dtype=np.float32)
    coord = np.arange(size, dtype=np.float32) * (cells / size)
    i0 = np.floor(coord).astype(np.int64)
    f = _smooth(coord - i0)
    i0 %= cells
    i1 = (i0 + 1) % cells
    a = lattice[np.ix_(i0, i0)]
    b = lattice[np.ix_(i0, i1)]
    c = lattice[np.ix_(i1, i0)]
    d = lattice[np.ix_(i1, i1)]
    fy, fx = f[:, None], f[None, :]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(size: int, cells: int, octaves: int, rng: np.random.Generator, gain: float = 0.5) -> np.ndarray:
    """Periodic fractal noise normalised to [0, 1]."""
    total = np.zeros((size, size), dtype=np.float32)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        total += amp * value_noise(size, cells * 2 ** o, rng)
        norm += amp
        amp *= gain
    total /= norm
    lo, hi = float(total.min()), float(total.max())
    return (total - lo) / (hi - lo)


def worley(size: int, cells: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic cellular noise: (F1, F2) in cell units and the random id in [0, 1) of the nearest point."""
    points = rng.random((cells, cells, 2), dtype=np.float32)
    ids = rng.random((cells, cells), dtype=np.float32)
    coord = np.arange(size, dtype=np.float32) * (cells / size)
    gy, gx = np.meshgrid(coord, coord, indexing="ij")
    cy, cx = np.floor(gy).astype(np.int64), np.floor(gx).astype(np.int64)
    f1 = np.full((size, size), np.inf, dtype=np.float32)
    f2 = np.full((size, size), np.inf, dtype=np.float32)
    nearest = np.zeros((size, size), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ny, nx = cy + dy, cx + dx
            p = points[ny % cells, nx % cells]
            d = np.hypot(ny + p[..., 0] - gy, nx + p[..., 1] - gx)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            nearest = np.where(closer, ids[ny % cells, nx % cells], nearest)
            f1 = np.where(closer, d, f1)
    return f1, f2, nearest


def streak_noise(size: int, cells_u: int, cells_v: int, rng: np.random.Generator) -> np.ndarray:
    """Periodic value noise in [0, 1] stretched along V: narrow across U, long down the image."""
    lattice = rng.random((cells_v, cells_u), dtype=np.float32)

    def axis(cells: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        coord = np.arange(size, dtype=np.float32) * (cells / size)
        i0 = np.floor(coord).astype(np.int64)
        return i0 % cells, (i0 + 1) % cells, _smooth(coord - i0)

    r0, r1, fy = axis(cells_v)
    c0, c1, fx = axis(cells_u)
    fy, fx = fy[:, None], fx[None, :]
    top = lattice[np.ix_(r0, c0)] * (1 - fx) + lattice[np.ix_(r0, c1)] * fx
    bottom = lattice[np.ix_(r1, c0)] * (1 - fx) + lattice[np.ix_(r1, c1)] * fx
    return top * (1 - fy) + bottom * fy


# --------------------------------------------------------------------------- surfaces


def _ramp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _grain(size: int, rng: np.random.Generator, px: int = 2) -> np.ndarray:
    """Periodic sand-scale grain in [0, 1] (lattice of ``px`` pixels)."""
    return value_noise(size, size // px, rng)


def asphalt(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Worn street asphalt: aggregate in dark binder, tar bleed, wear that bares the stones, hairline cracks."""
    m = TILE_METRES
    coarse_f1, _, coarse_id = worley(size, int(m / 0.022), rng)      # stones ~2 cm
    fine_f1, _, fine_id = worley(size, int(m / 0.008), rng)          # grit ~8 mm
    crack_f1, crack_f2, _ = worley(size, 7, rng)
    wear = fbm(size, 3, 4, rng)
    tar = fbm(size, 5, 4, rng)
    crack_mask = _ramp(fbm(size, 4, 3, rng), 0.68, 0.82)
    grain = _grain(size, rng)
    exposed = _ramp(wear, 0.4, 0.85)                                  # worn wheel paths bare the aggregate
    stone = _ramp(0.42 - coarse_f1, 0.0, 0.12) * (coarse_id > 0.2)
    grit = _ramp(0.40 - fine_f1, 0.0, 0.15) * (fine_id > 0.35)
    tar_bleed = _ramp(tar, 0.62, 0.8) * (1 - exposed)
    crack = _ramp(0.02 - (crack_f2 - crack_f1), 0.0, 0.02) * crack_mask
    height = (0.004 * stone + 0.0018 * grit + 0.0004 * grain) * (1 - 0.6 * tar_bleed) - 0.005 * crack
    binder = 0.34 + 0.14 * fbm(size, 40, 3, rng) + 0.06 * grain
    show = (0.45 + 0.55 * exposed) * (1 - 0.7 * tar_bleed)            # how much the stones show through
    stone_tone = 0.7 + 0.3 * coarse_id
    grit_tone = 0.55 + 0.35 * fine_id
    albedo = binder * (1 - stone * show) + stone_tone * stone * show
    albedo = albedo * (1 - grit * show) + grit_tone * grit * show
    albedo = albedo * (1 - 0.35 * tar_bleed) * (1 - 0.6 * crack)
    rgb = np.stack([albedo, albedo * 0.99, albedo * 0.975 + 0.02 * stone * show], axis=-1)
    return height, rgb


def dirt_gravel(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Packed earth with scattered gravel, foot-worn undulation, damp patches and dried cracks."""
    m = TILE_METRES
    peb_f1, _, peb_id = worley(size, int(m / 0.035), rng)            # pebbles ~3.5 cm
    grit_f1, _, grit_id = worley(size, int(m / 0.01), rng)           # grit ~1 cm
    crack_f1, crack_f2, _ = worley(size, 18, rng)                    # dried-mud polygons ~22 cm
    gravel_density = _ramp(fbm(size, 4, 3, rng), 0.35, 0.75)
    damp = _ramp(fbm(size, 3, 4, rng), 0.6, 0.85)
    dry = 1 - damp
    grain = _grain(size, rng)
    pebble = _ramp(0.45 - peb_f1, 0.0, 0.18) * (peb_id < 0.2 + 0.6 * gravel_density)
    grit = _ramp(0.38 - grit_f1, 0.0, 0.15) * (grit_id < 0.5)
    crack = _ramp(0.025 - (crack_f2 - crack_f1), 0.0, 0.025) * dry * _ramp(fbm(size, 5, 3, rng), 0.62, 0.78)
    undulation = fbm(size, 6, 4, rng)
    height = 0.012 * undulation + 0.008 * pebble + 0.0015 * grit + 0.0005 * grain - 0.003 * crack
    earth = 0.42 + 0.3 * fbm(size, 24, 4, rng) + 0.08 * grain
    tint = fbm(size, 8, 3, rng)
    peb_tone = 0.72 + 0.28 * peb_id
    albedo = earth * (1 - pebble) + peb_tone * pebble
    albedo = albedo * (1 - 0.4 * damp) * (1 - 0.5 * crack) * (0.9 + 0.1 * grit)
    # Earth warms where it is dry; pebbles stay grey-blue against it.
    warm = (1 - pebble) * (0.04 + 0.08 * tint) * dry
    rgb = np.stack([albedo * (1 + warm), albedo, albedo * (1 - warm) + 0.03 * pebble], axis=-1)
    return height, rgb


def concrete_floor(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Factory slab: sandy wearing surface, trowel waves, bug holes, spalled chips, old oil and water stains."""
    m = TILE_METRES
    pit_f1, _, pit_id = worley(size, int(m / 0.04), rng)             # bug holes
    fines_f1, _, fines_id = worley(size, int(m / 0.006), rng)        # exposed sand and fine aggregate
    grain = _grain(size, rng)
    trowel = fbm(size, 6, 4, rng)
    mottle = fbm(size, 16, 5, rng)
    stain = _ramp(fbm(size, 3, 4, rng), 0.58, 0.82)
    worn = _ramp(fbm(size, 12, 3, rng), 0.45, 0.75)
    pit = _ramp(0.14 - pit_f1, 0.0, 0.06) * (pit_id < 0.3)
    chip = _ramp(fbm(size, 24, 4, rng), 0.84, 0.88)                  # irregular spalled chips
    fines = _ramp(0.38 - fines_f1, 0.0, 0.14) * (fines_id < 0.45)
    height = (0.0025 * trowel + 0.0005 * grain + 0.0006 * fines * worn
              - 0.003 * pit - 0.006 * chip)
    albedo = (0.6 + 0.3 * mottle + 0.06 * grain) * (1 - 0.35 * stain) * (1 - 0.5 * pit) * (1 - 0.25 * chip)
    albedo = albedo * (1 - fines * worn * 0.5) + (0.55 + 0.4 * fines_id) * fines * worn * 0.5
    rgb = np.stack([albedo * (1 + 0.02 * stain), albedo, albedo * (1 - 0.04 * stain)], axis=-1)
    return height, rgb


def _mix(rgb: np.ndarray, color: tuple[float, float, float], weight: np.ndarray) -> np.ndarray:
    w = np.clip(weight, 0.0, 1.0)[..., None]
    return rgb * (1 - w) + np.asarray(color, dtype=np.float32) * w


def _cut(field: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Ramp between the ``lo`` and ``hi`` quantiles of ``field``: sets the area share instead of a raw level."""
    a, b = np.quantile(field[::8, ::8], (lo, hi))
    return _ramp(field, float(a), float(b))


def broken_concrete(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Fracture faces of demolished concrete: angular aggregate cut through or pulled out of the paste,
    fine aggregate, air voids, fracture ridges, grime, pale dust and rust stains from the rebar."""
    m = PROP_TILE_METRES
    agg_f1, agg_f2, agg_id = worley(size, int(m / 0.022), rng)         # coarse aggregate ~2 cm
    fine_f1, fine_f2, fine_id = worley(size, int(m / 0.008), rng)      # fine aggregate ~5 mm
    pore_f1, _, pore_id = worley(size, int(m / 0.03), rng)             # air voids
    ridge = 1 - np.abs(2 * fbm(size, 5, 5, rng) - 1)                   # fracture ridges and valleys
    relief = fbm(size, 3, 4, rng)
    mottle = fbm(size, 10, 4, rng)
    grime = _cut(fbm(size, 4, 4, rng) + 0.1 * fbm(size, 32, 2, rng), 0.65, 0.9)
    dust = _cut(fbm(size, 5, 4, rng) + 0.1 * fbm(size, 40, 2, rng), 0.75, 0.95)
    stain = _cut(fbm(size, 6, 4, rng), 0.9, 0.98)
    grain = _grain(size, rng)
    interior = _ramp(agg_f2 - agg_f1 + 0.05 * (grain - 0.5), 0.05, 0.16)   # ragged polygonal stones
    stone = interior * (agg_id < 0.38)
    socket = interior * ((agg_id >= 0.38) & (agg_id < 0.45))            # stones pulled out of the paste
    fine = _ramp(fine_f2 - fine_f1, 0.05, 0.2) * (fine_id < 0.35) * (1 - stone)
    pore = _ramp(0.15 - pore_f1, 0.0, 0.06) * (pore_id < 0.25) * (1 - stone)
    height = (0.005 * relief + 0.003 * ridge + 0.0012 * stone * (0.5 + agg_id) + 0.0004 * fine
              - 0.002 * socket - 0.0025 * pore + 0.0003 * grain)
    tone = 0.42 + 0.4 * np.modf(agg_id * 7.31)[0]                     # dark basalt to light quartz
    albedo = (0.62 + 0.16 * mottle + 0.06 * grain) * (1 - stone) + tone * stone
    albedo = albedo * (1 - 0.6 * fine) + (0.4 + 0.5 * fine_id) * 0.6 * fine
    albedo = albedo * (1 - 0.45 * socket) * (1 - 0.55 * pore) * (1 - 0.45 * grime)
    albedo = albedo * (1 - 0.3 * dust) + 0.8 * 0.3 * dust               # pale demolition dust
    warm = (np.modf(agg_id * 13.7)[0] - 0.5) * 0.16 * stone
    rgb = np.stack([albedo * (1 + warm - 0.1 * stain), albedo * (1 - 0.3 * stain), albedo * (1 - warm - 0.55 * stain)], axis=-1)
    return height, rgb


RUST_GAIN = 2.2       # rust and burnt paint store absolute linear albedo x gain; their base colours scale it back


def rust_scale(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Heavily corroded steel: brown rust with orange and ochre blooms, laminated scale whose flakes have
    partly fallen off, a little dark steel, pitting and rust runs down the face."""
    m = PROP_TILE_METRES
    flake_f1, flake_f2, flake_id = worley(size, int(m / 0.018), rng)   # scale flakes ~2 cm
    pit_f1, _, pit_id = worley(size, int(m / 0.006), rng)              # pits ~6 mm
    stage = fbm(size, 4, 5, rng) + 0.12 * fbm(size, 40, 3, rng)        # how far the corrosion has gone
    bloom = fbm(size, 10, 4, rng) + 0.1 * fbm(size, 60, 2, rng)
    runs = streak_noise(size, int(m / 0.012), 3, rng)                  # ~1 cm wide runs down the face
    grain = _grain(size, rng)
    scale = _cut(stage, 0.55, 0.7)                                     # thick laminated scale
    plate = _ramp(flake_f2 - flake_f1 + 0.04 * (grain - 0.5), 0.02, 0.07)
    lost = (flake_id < 0.25) * scale                                   # fallen flakes bare the dark under-layer
    steel = 1 - _cut(stage, 0.02, 0.05)                                # a little dark steel is left
    pit = _ramp(0.32 - pit_f1, 0.0, 0.16) * (pit_id < 0.45) * (1 - steel)
    run = _ramp(runs, 0.65, 0.92)
    height = (0.001 * stage + 0.0012 * scale * plate * (1 - lost) - 0.0006 * pit
              + 0.0004 * grain * (0.5 + scale))
    rgb = np.full((size, size, 3), (0.12, 0.048, 0.022), dtype=np.float32)    # brown rust
    rgb = _mix(rgb, (0.27, 0.09, 0.028), _cut(bloom, 0.45, 0.8))
    rgb = _mix(rgb, (0.36, 0.2, 0.055), _cut(bloom, 0.93, 0.99) * scale)
    rgb = _mix(rgb, (0.06, 0.05, 0.045), steel)
    rgb = _mix(rgb, (0.2, 0.07, 0.024), 0.35 * run)
    rgb = _mix(rgb, (0.04, 0.028, 0.022), 0.8 * lost + 0.5 * scale * (1 - plate) + 0.7 * pit)
    rgb = rgb * (0.82 + 0.36 * grain)[..., None]
    return height, rgb * RUST_GAIN


def burnt_paint(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Burnt-out car body years after the fire: mostly brown and orange rust over the bare steel, scorched
    grey-black oxide, a few whitish ash blooms, charred and blistered paint left where the fire was cooler,
    soot smudges, flaking, pitting, rust runs and heat-warped panels."""
    m = TILE_METRES
    heat = fbm(size, 4, 5, rng) + 0.12 * fbm(size, 48, 3, rng)
    weather = fbm(size, 8, 5, rng) + 0.1 * fbm(size, 64, 2, rng)
    whiten = fbm(size, 12, 4, rng)
    soot = _cut(fbm(size, 5, 4, rng), 0.7, 0.92)
    warp = fbm(size, 2, 3, rng)
    blister_f1, _, blister_id = worley(size, int(m / 0.012), rng)      # paint blisters ~1.2 cm
    flake_f1, flake_f2, flake_id = worley(size, int(m / 0.02), rng)    # rust flakes ~2 cm
    pit_f1, _, pit_id = worley(size, int(m / 0.005), rng)
    runs = streak_noise(size, int(m / 0.015), 5, rng)
    grain = _grain(size, rng)
    paint = 1 - _cut(heat, 0.03, 0.05)                                 # paint left where the fire was cooler
    char = (1 - _cut(heat, 0.09, 0.12)) * (1 - paint)                  # charred band at the edge of the burn
    burnt = 1 - paint - char
    rusted = _cut(weather, 0.25, 0.4) * burnt                          # bare steel that rusted after the fire
    ash = _cut(whiten, 0.85, 0.99) * burnt * (1 - rusted)              # whitish ash bloom on the oxide
    mottle = fbm(size, 24, 4, rng)
    blister = _ramp(0.4 - blister_f1, 0.0, 0.25) ** 2 * (blister_id < 0.6) * (char + 0.5 * paint)
    plate = _ramp(flake_f2 - flake_f1 + 0.04 * (grain - 0.5), 0.02, 0.08)
    lost = (flake_id < 0.3) * rusted * _cut(fbm(size, 16, 3, rng), 0.85, 0.95)
    pit = _ramp(0.3 - pit_f1, 0.0, 0.15) * (pit_id < 0.4) * burnt
    run = _ramp(runs, 0.65, 0.9) * (1 - paint)
    height = (0.003 * warp + 0.0003 * (paint + char) + 0.0008 * blister + 0.0005 * rusted * plate * (1 - lost)
              - 0.0005 * pit + 0.0002 * grain)
    rgb = np.full((size, size, 3), (0.045, 0.055, 0.07), dtype=np.float32)    # faded, smoke-stained navy paint
    rgb = _mix(rgb, (0.025, 0.022, 0.02), char * (1 - 0.3 * blister))
    rgb = _mix(rgb, (0.085, 0.08, 0.075), burnt)                       # scorched grey-black oxide
    rgb = rgb * (0.7 + 0.6 * mottle)[..., None]
    rgb = _mix(rgb, (0.24, 0.23, 0.215), 0.8 * ash)
    rgb = _mix(rgb, (0.1, 0.042, 0.02), rusted)
    rgb = _mix(rgb, (0.2, 0.072, 0.026), rusted * _cut(weather, 0.7, 0.95))
    rgb = _mix(rgb, (0.18, 0.06, 0.02), 0.3 * run)
    rgb = _mix(rgb, (0.03, 0.02, 0.015), 0.7 * pit + 0.8 * lost + 0.5 * rusted * (1 - plate))
    rgb = rgb * ((1 - 0.7 * soot) * (0.85 + 0.3 * grain))[..., None]
    return height, rgb * RUST_GAIN


def hanging_runs(source: np.ndarray, length_px: float) -> np.ndarray:
    """Periodic downward smear of ``source``: rows grow down the image, which is down a wall face (V runs up).

    Each pixel keeps the strongest source above it, fading by 1/e every ``length_px`` rows, so stains
    hang below where they start and wrap over the tile edge like the rest of the texture.
    """
    out = source.astype(np.float32, copy=True)
    shift = 1
    while shift < source.shape[0]:
        out = np.maximum(out, np.roll(out, shift, axis=0) * np.float32(np.exp(-shift / length_px)))
        shift *= 2
    return out


def cast_concrete(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Weathered board-formed concrete wall: a tone and grain strength per plywood form panel, the wavy
    grain imprint of the plywood, grout lost at the panel joints, sand streaks, bug holes, map cracking
    with lime runs, small spalls that bare the aggregate and bleed rust, and dirt runs hanging from the
    joint ledges. The panels sit on the tile grid (``FORM_PANEL``), so their joints line up with the
    wall's formwork fins."""
    m = WALL_TILE_METRES
    px = m / size
    cols, rows = round(m / FORM_PANEL[0]), round(m / FORM_PANEL[1])
    pw, ph = size // cols, size // rows

    def per_panel(values: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(values, ph, axis=0), pw, axis=1)

    tone = per_panel(rng.uniform(0.88, 1.12, (rows, cols)).astype(np.float32))
    warmth = per_panel(rng.uniform(-0.012, 0.012, (rows, cols)).astype(np.float32))
    grain_k = per_panel(rng.uniform(0.25, 1.0, (rows, cols)).astype(np.float32))      # reused forms print less grain
    phase = per_panel(rng.integers(0, size, (rows, cols)))
    y_in = (np.arange(size) + 0.5) % ph                                # pixels below the joint above
    x_in = (np.arange(size) + 0.5) % pw
    joint_m = np.minimum(np.minimum(y_in, ph - y_in)[:, None], np.minimum(x_in, pw - x_in)[None, :]) * px

    grain = _grain(size, rng)
    cloud = fbm(size, 3, 5, rng)
    mottle = fbm(size, 20, 4, rng)
    blotch = _cut(fbm(size, 8, 4, rng), 0.8, 0.95)                     # uneven form-release oil
    # Plywood grain: thin lines along U (the panel length), wavy, with its own phase in every panel.
    lines = (0.65 * streak_noise(size, int(m / 0.006), 6, rng) + 0.35 * streak_noise(size, int(m / 0.02), 4, rng)).T
    warp = (fbm(size, 5, 3, rng) - 0.5) * 40 + phase
    row_idx = (np.arange(size)[:, None] + warp).astype(np.int64) % size
    lines = _ramp(np.take_along_axis(lines, row_idx, axis=0), 0.35, 0.75)
    sand = _cut(streak_noise(size, int(m / 0.02), 3, rng), 0.96, 0.995)  # bleed water ran along the form
    grout = _ramp(0.035 - joint_m, 0.0, 0.025) * _cut(fbm(size, 24, 3, rng), 0.45, 0.8)
    pit_f1, _, pit_id = worley(size, int(m / 0.03), rng)               # bug holes 2-4 mm, in clusters
    pit = _ramp(0.06 + 0.8 * pit_id - pit_f1, 0.0, 0.05) * (pit_id < 0.1) * _cut(fbm(size, 10, 3, rng), 0.5, 0.9)
    crack_n = fbm(size, 4, 6, rng)                                     # wandering hairline cracks
    crack = _ramp(0.0015 - np.abs(crack_n - 0.5), 0.0, 0.0015) * _cut(fbm(size, 3, 3, rng), 0.55, 0.85)
    spall_field = fbm(size, 6, 4, rng) + 0.15 * fbm(size, 48, 3, rng)
    spall = _cut(spall_field, 0.99, 0.996)                             # a few spalls 10-20 cm across
    rim = _cut(spall_field, 0.984, 0.99) * (1 - spall)
    agg_f1, agg_f2, agg_id = worley(size, int(m / 0.025), rng)
    stone = _ramp(agg_f2 - agg_f1, 0.05, 0.16) * (agg_id < 0.5)         # aggregate bared by a spall
    rivulets = _ramp(streak_noise(size, int(m / 0.012), 4, rng), 0.35, 0.85)   # runs split into ~1 cm rivulets
    # Water spills over the joint fins (the ledges) at a few places and drags dirt down; lime leaches
    # out of cracks and some joints; the rebar behind a spall bleeds rust.
    ledge = ((y_in > 4.5) & (y_in < 10.5)).astype(np.float32)[:, None]
    spill = _cut(fbm(size, 40, 3, rng), 0.7, 0.97)[:1] * (0.5 + 0.5 * _cut(fbm(size, 6, 2, rng), 0.2, 0.9)[:1])
    dirt = hanging_runs(ledge * spill, 0.6 / px) * (0.15 + rivulets)
    wash = hanging_runs(ledge * _cut(fbm(size, 12, 3, rng), 0.6, 0.95)[:1], 0.9 / px)
    leach = _cut(fbm(size, 10, 3, rng), 0.5, 0.8)
    lime = hanging_runs(crack * leach + 0.6 * ledge * _cut(fbm(size, 12, 3, rng), 0.85, 0.97)[:1], 0.16 / px)
    lime = lime * (0.3 + 0.8 * rivulets)
    rust = hanging_runs(spall * _cut(spall_field, 0.993, 0.996), 0.35 / px) * (0.2 + rivulets) * (1 - spall)
    dirt, wash, lime, rust = (np.clip(f, 0.0, 1.0) for f in (dirt, wash, lime, rust))

    height = (0.0003 * grain + 0.0004 * grain_k * lines + 0.0003 * sand + 0.0006 * cloud
              - 0.0012 * grout * (0.6 + 0.4 * grain) - 0.002 * pit - 0.0012 * crack
              - 0.006 * spall + 0.0012 * spall * stone * (0.5 + agg_id) + 0.0002 * lime)
    albedo = (0.64 * tone * (0.82 + 0.36 * cloud) * (0.92 + 0.16 * mottle) + 0.05 * (grain - 0.5))
    albedo = albedo * (1 - 0.12 * grain_k * lines) * (1 - 0.14 * blotch) * (1 - 0.25 * wash)
    albedo = albedo * (1 - 0.35 * sand) + 0.8 * 0.35 * sand
    albedo = albedo * (1 - 0.35 * grout) * (1 - 0.65 * pit) * (1 - 0.45 * crack) * (1 - 0.35 * rim)
    stone_tone = 0.32 + 0.3 * np.modf(agg_id * 7.31)[0]
    albedo = albedo * (1 - spall) + spall * (0.42 * (1 - stone) + stone_tone * stone)
    rgb = np.stack([albedo * (1 + warmth), albedo, albedo * (1 - warmth)], axis=-1)
    rgb = _mix(rgb, (0.27, 0.26, 0.24), 0.7 * dirt)
    rgb = _mix(rgb, (0.5, 0.24, 0.1), 0.65 * rust)
    rgb = _mix(rgb, (0.9, 0.9, 0.88), 0.5 * lime)
    return height, rgb


# --------------------------------------------------------------------------- market stall walls


WOOD_GAIN = 2.0       # boards and plywood store absolute linear albedo x gain, like the rust surfaces


def _height_rows(size: int, metres: float) -> np.ndarray:
    """Height above the ground (metres) of every image row, as a column, for UVs that start at the ground."""
    return (metres * (1 - (np.arange(size, dtype=np.float32) + 0.5) / size))[:, None]


def _window(size: int, x: float, y: float, rx: float, ry: float):
    """Indices of the pixels within (rx, ry) of the point (x, y), wrapping over the tile edges, and the
    offsets of their centres from the point (a row and a column, in pixels)."""
    xs = np.arange(math.floor(x - rx) - 1, math.ceil(x + rx) + 2)
    ys = np.arange(math.floor(y - ry) - 1, math.ceil(y + ry) + 2)
    return np.ix_(ys % size, xs % size), (xs + 0.5 - x)[None, :].astype(np.float32), (ys + 0.5 - y)[:, None].astype(np.float32)


def _stamp(field: np.ndarray, x: float, y: float, rx: float, ry: float | None = None,
           value: float = 1.0, soft: float = 1.0) -> None:
    """Max-blend a soft-edged ellipse (radii and edge width in pixels) into ``field``, wrapping."""
    ry = rx if ry is None else ry
    r = max(rx, ry) + soft
    idx, dx, dy = _window(field.shape[0], x, y, r, r)
    edge = np.clip((1 - np.hypot(dx / rx, dy / ry)) * min(rx, ry) / soft + 0.5, 0.0, 1.0)
    field[idx] = np.maximum(field[idx], value * edge)


def _stroke(field: np.ndarray, xs: np.ndarray, ys: np.ndarray, radius: float, value: float = 1.0,
            soft: float = 1.0) -> None:
    for x, y in zip(xs, ys):
        _stamp(field, float(x), float(y), radius, value=value, soft=soft)


def _speckle(size: int, metres: float, spot: float, share: float, rng: np.random.Generator) -> np.ndarray:
    """Periodic dots about ``spot`` metres across, on about ``share`` of the cells."""
    f1, _, ids = worley(size, int(metres / spot), rng)
    return _ramp(0.3 - f1, 0.0, 0.15) * (ids < share)


def _bottom_wear(size: int, metres: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Damp darkening rising about 0.4 m from the ground, and mud splashed up to about 0.35 m."""
    y_m = _height_rows(size, metres)
    damp = _ramp(0.4 - y_m + 0.15 * (fbm(size, 10, 3, rng) - 0.5), 0.0, 0.3)
    f1, _, ids = worley(size, int(metres / 0.012), rng)
    splash = _ramp(0.25 - f1, 0.0, 0.12) * (ids < 0.55 * _ramp(0.35 - y_m, 0.0, 0.33))
    return damp, splash


POSTER_PAPER = ((0.45, 0.43, 0.37), (0.44, 0.36, 0.14), (0.42, 0.23, 0.27), (0.3, 0.4, 0.32))
POSTER_INK = ((0.45, 0.03, 0.03), (0.02, 0.02, 0.025), (0.03, 0.12, 0.4), (0.5, 0.02, 0.3), (0.0, 0.28, 0.35))


def _posters(size: int, metres: float, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flyers pasted at eye level and torn away from the bottom up, the brown tape that held them and the
    paper and glue left where they tore: (colour, coverage, glue residue)."""
    px = metres / size
    colour = np.zeros((size, size, 3), dtype=np.float32)
    cover = np.zeros((size, size), dtype=np.float32)
    glue = np.zeros((size, size), dtype=np.float32)
    rag = fbm(size, 40, 3, rng)
    tear = fbm(size, 8, 3, rng)
    tape = np.asarray((0.38, 0.27, 0.12), dtype=np.float32)
    for _ in range(count):
        w = rng.uniform(0.18, 0.3) / px
        h = w * rng.uniform(1.3, 1.45)
        cx, cy = rng.uniform(0, size), (1 - rng.uniform(1.0, 1.6) / metres) * size
        a = math.radians(rng.uniform(-5.0, 5.0))
        idx, dx, dy = _window(size, cx, cy, math.hypot(w, h) / 2 + 2, math.hypot(w, h) / 2 + 2)
        lu = (dx * math.cos(a) + dy * math.sin(a)) / w + 0.5
        lv = (dy * math.cos(a) - dx * math.sin(a)) / h + 0.5
        inside = (lu > 0) & (lu < 1) & (lv > 0) & (lv < 1)
        paper = np.asarray(POSTER_PAPER[rng.integers(len(POSTER_PAPER))], dtype=np.float32)
        ink_col = np.asarray(POSTER_INK[rng.integers(len(POSTER_INK))], dtype=np.float32)
        head = (lv > 0.06) & (lv < 0.24) & (lu > 0.06) & (lu < 0.94)
        for v0 in (0.1, 0.16):                                         # headline knocked out of the band
            head &= ~((lv > v0) & (lv < v0 + 0.04) & (lu > 0.12) & (lu < rng.uniform(0.5, 0.88)))
        body = np.zeros_like(inside)
        top = 0.3
        if rng.random() < 0.5:                                         # a photo block
            photo = (lu > 0.1) & (lu < 0.9) & (lv > 0.3) & (lv < 0.56)
            body |= photo & (rag[idx] > 0.45)
            top = 0.6
        for v0 in np.arange(top, 0.82, 0.05):
            body |= (lv > v0) & (lv < v0 + 0.016) & (lu > 0.08) & (lu < 0.08 + rng.uniform(0.35, 0.84))
        tabs = (lv > 0.86) & (np.modf(lu * 8)[0] < 0.1)                # tear-off phone-number tabs
        fade = rng.uniform(0.55, 0.85)
        rgb = np.broadcast_to(paper, (*lu.shape, 3)).copy()
        rgb = _mix(rgb, tuple(ink_col), fade * head)
        rgb = _mix(rgb, (0.05, 0.05, 0.055), fade * (body | tabs))
        keep = tear[idx] + rng.uniform(0.6, 1.0) * lv + 0.2 * (rag[idx] - 0.5) < rng.uniform(0.75, 1.2)
        keep &= inside & ~((lv > 0.86) & (np.floor(lu * 8 + rng.integers(8)) % 3 == 0))
        colour[idx] = np.where(keep[..., None], rgb, colour[idx])
        cover[idx] = np.maximum(cover[idx], keep.astype(np.float32))
        glue[idx] = np.maximum(glue[idx], (inside & ~keep) * _ramp(rag[idx] + 0.3 * tear[idx] - 0.45, 0.0, 0.3))
        for sx in (-1, 1):                                             # tape over the top corners
            tx, ty = cx + sx * w / 2 * math.cos(a), cy - h / 2 - sx * w / 2 * math.sin(a)
            tmask = np.zeros((size, size), dtype=np.float32)
            _stamp(tmask, tx, ty, 0.03 / px, 0.009 / px, soft=0.8)
            t_idx, _, _ = _window(size, tx, ty, 0.03 / px + 2, 0.03 / px + 2)
            colour[t_idx] = _mix(colour[t_idx], tuple(tape), tmask[t_idx])
            cover[t_idx] = np.maximum(cover[t_idx], 0.8 * tmask[t_idx])
    return colour, cover, glue


TAG_COLOURS = ((0.015, 0.015, 0.018), (0.4, 0.02, 0.22), (0.02, 0.25, 0.3), (0.42, 0.42, 0.4), (0.42, 0.17, 0.02))


def _tags(size: int, metres: float, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Spray-painted tags: a looping script with an underline swoosh, soft overspray and a few drips."""
    px = metres / size
    colour = np.zeros((size, size, 3), dtype=np.float32)
    cover = np.zeros((size, size), dtype=np.float32)
    drips = _ramp(streak_noise(size, int(metres / 0.01), 4, rng), 0.88, 0.95)
    patchy = fbm(size, 24, 3, rng)
    for _ in range(count):
        mask = np.zeros((size, size), dtype=np.float32)
        width, height = rng.uniform(0.35, 0.7) / px, rng.uniform(0.1, 0.18) / px
        x0, y0 = rng.uniform(0, size), (1 - rng.uniform(0.7, 1.5) / metres) * size
        letters = int(rng.integers(3, 6))
        t = np.linspace(0.0, 1.0, int(8 * width))
        knots = np.linspace(0.0, 1.0, letters + 2)                  # loop size, height and lift vary per letter
        loop = np.interp(t, knots, rng.uniform(0.9, 1.9, letters + 2)) * width / (math.tau * letters)
        amp = np.interp(t, knots, rng.uniform(0.25, 0.65, letters + 2)) * height
        lift = np.interp(t, knots, rng.uniform(-0.2, 0.2, letters + 2)) * height
        ys = y0 - amp * np.cos(math.tau * letters * t + rng.uniform(-0.5, 0.5)) + lift
        xs = x0 + width * t - loop * np.sin(math.tau * letters * t) - 0.35 * (ys - y0)     # slanted script
        radius = rng.uniform(0.005, 0.009) / px
        swoosh_x = x0 - 0.05 * width + 1.1 * width * t
        swoosh_y = y0 + 0.75 * height - 0.2 * height * np.sin(math.pi * t)
        for sx, sy in ((xs, ys), (swoosh_x, swoosh_y)):
            _stroke(mask, sx, sy, radius * 2.6, value=0.22, soft=radius * 2)       # overspray
            _stroke(mask, sx, sy, radius, soft=1.2)
        mask = np.clip(mask + 0.6 * hanging_runs(mask * drips, 0.05 / px) * drips, 0.0, 1.0)
        mask *= 0.65 + 0.35 * patchy
        colour = _mix(colour, TAG_COLOURS[rng.integers(len(TAG_COLOURS))], mask)
        cover = np.maximum(cover, mask)
    return colour, cover


# (weight, linear colour, grain contrast, painted): boards of aged, fresh, sun-greyed, hardwood and
# oil-soaked pallets, and boards still carrying the faded paint of the pallet or crate they came from.
PLANK_KINDS = (
    (0.28, (0.3, 0.2, 0.11), 0.22, False),
    (0.12, (0.45, 0.32, 0.17), 0.18, False),
    (0.24, (0.21, 0.195, 0.17), 0.3, False),
    (0.13, (0.24, 0.11, 0.055), 0.14, False),
    (0.08, (0.085, 0.06, 0.04), 0.1, False),
    (0.04, (0.07, 0.11, 0.16), 0.0, True),
    (0.04, (0.2, 0.06, 0.045), 0.0, True),
    (0.03, (0.08, 0.12, 0.075), 0.0, True),
    (0.04, (0.42, 0.41, 0.38), 0.0, True),
)


def pallet_planks(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Stall wall of boards from broken-up pallets nailed across studs: every board its own wood, age or
    old paint, with grain, knots, saw marks, split ends, nail pairs on the studs bleeding rust, old nail
    holes, a few pallet stamps, dark gaps between the boards, water stains, mould, and damp and splashed
    mud along the bottom."""
    m = TILE_METRES
    px = m / size
    y_m = _height_rows(size, m)
    # Studs every 4/9 m (about the 455 mm pitch). A board spans 1-3 of them, so the butt joints and the
    # nail pairs line up on the studs and stagger from row to row like brickwork.
    studs = 9
    stud_px = size / studs
    n_rows = round(m / 0.11)
    widths = rng.uniform(0.08, 0.145, n_rows)
    edges = np.round(np.concatenate([[0.0], np.cumsum(widths)]) / widths.sum() * size).astype(np.int64)
    board = np.zeros((size, size), dtype=np.int64)
    u_in, u_len, v_in, v_len = (np.zeros((size, size), dtype=np.float32) for _ in range(4))
    cols = np.arange(size, dtype=np.float32) + 0.5
    boards: list[tuple[int, float, list[float], int, int]] = []        # (row, left px, stud lines px, top, height)
    for k in range(n_rows):
        spans: list[int] = []
        while sum(spans) < studs:
            spans.append(min(int(rng.choice((1, 2, 2, 3, 3, 3))), studs - sum(spans)))
        start = int(rng.integers(studs)) * stud_px
        cum = np.concatenate([[0], np.cumsum(spans)]) * stud_px
        shifted = (cols - start) % size
        seg = np.searchsorted(cum, shifted, side="right") - 1
        top, bottom = int(edges[k]), int(edges[k + 1])
        board[top:bottom] = len(boards) + seg
        u_in[top:bottom] = shifted - cum[seg]
        u_len[top:bottom] = cum[seg + 1] - cum[seg]
        v_in[top:bottom] = (np.arange(top, bottom) + 0.5 - top)[:, None]
        v_len[top:bottom] = bottom - top
        for s in range(len(spans)):
            left = start + cum[s]
            boards.append((k, left, [left + j * stud_px for j in range(spans[s] + 1)], top, bottom - top))
    nb = len(boards)
    weights = np.asarray([k[0] for k in PLANK_KINDS])
    kind = rng.choice(len(PLANK_KINDS), nb, p=weights / weights.sum())
    tone = rng.uniform(0.82, 1.15, nb).astype(np.float32)
    colour = np.asarray([PLANK_KINDS[k][1] for k in kind], dtype=np.float32) * tone[:, None]
    painted = np.asarray([PLANK_KINDS[k][3] for k in kind])
    contrast = np.where(painted, 0.2, [PLANK_KINDS[k][2] for k in kind]).astype(np.float32)
    phase = rng.uniform(0, size, nb)
    lift = rng.uniform(-0.0015, 0.0015, nb)                            # boards of different thickness
    cup = rng.uniform(0.0003, 0.0015, nb)
    sawn = (rng.random(nb) < 0.5).astype(np.float32)                   # rough-sawn boards show band-saw marks
    keep_paint = rng.uniform(0.4, 0.8, nb)
    greyed = rng.uniform(0.0, 0.5, nb)
    gap_row = np.where(rng.random(n_rows) < 0.12, rng.uniform(0.008, 0.016, n_rows), rng.uniform(0.002, 0.006, n_rows)) / px
    gap_end = rng.uniform(0.001, 0.003, nb) / px
    row_of = np.asarray([b[0] for b in boards])

    gv, ge = gap_row[row_of[board]], gap_end[board]
    gap = np.maximum(_ramp(gv - v_in + 0.5, 0.0, 1.0), _ramp(ge - u_in + 0.5, 0.0, 1.0))
    edge_m = np.clip(np.minimum(np.minimum(u_in - ge, u_len - u_in), np.minimum(v_in - gv, v_len - v_in)), 0, None) * px
    bevel = 1 - _ramp(edge_m, 0.0, 0.004)

    grain = _grain(size, rng)
    mottle = fbm(size, 24, 4, rng)
    lines = (0.6 * streak_noise(size, int(m / 0.005), 8, rng) + 0.4 * streak_noise(size, int(m / 0.018), 5, rng)).T
    warp = (fbm(size, 8, 3, rng) - 0.5) * (0.02 / px) + phase[board]
    rows = (np.arange(size)[:, None] + warp).astype(np.int64) % size
    lines = _ramp(np.take_along_axis(lines, rows, axis=0), 0.35, 0.8)
    saw = (0.5 + 0.5 * np.sin(math.tau * (u_in + 0.2 * v_in) * px / 0.008 + phase[board])) * sawn[board]
    chips = 0.55 * fbm(size, 14, 4, rng) + 0.3 * streak_noise(size, int(m / 0.03), 4, rng).T + 0.15 * fbm(size, 70, 2, rng)
    paint = painted[board] * (1 - _ramp(chips + 0.4 * bevel - keep_paint[board], -0.02, 0.02))     # flakes along the grain
    weather = _cut(fbm(size, 6, 4, rng), 0.2, 0.9)
    stain = _cut(fbm(size, 5, 4, rng), 0.75, 0.9)
    rivulets = _ramp(streak_noise(size, int(m / 0.01), 4, rng), 0.35, 0.85)
    cluster = _cut(fbm(size, 7, 3, rng), 0.6, 0.95) * (0.3 + 0.7 * _ramp(1.0 - y_m, 0.0, 0.8))
    mould = _speckle(size, m, 0.004, 0.4, rng) * cluster
    damp, splash = _bottom_wear(size, m, rng)

    knot, halo, split, nail, hole, rust_src, ink = (np.zeros((size, size), dtype=np.float32) for _ in range(7))
    for b, (_row, left, stud_lines, top, h) in enumerate(boards):
        length = stud_lines[-1] - left
        for _ in range(int(rng.choice((0, 0, 1, 1, 2)))):
            rx = rng.uniform(0.007, 0.016) / px
            ry = min(rx * rng.uniform(0.55, 0.8), 0.25 * h)
            x, y = left + rng.uniform(0.1, 0.9) * length, top + rng.uniform(0.35, 0.65) * h
            _stamp(knot, x, y, rx, ry, soft=1.5)
            _stamp(halo, x, y, rx * 2.4, min(ry * 1.8, 0.45 * h), value=0.6, soft=rx)
        for end, sign in ((left, 1), (stud_lines[-1], -1)):
            if rng.random() < 0.2:                                     # a split running in from the end
                n = int(rng.uniform(0.03, 0.14) / px)
                xs = end + sign * np.arange(n, dtype=np.float32)
                ys = top + rng.uniform(0.3, 0.7) * h + np.cumsum(rng.normal(0, 0.12, n))
                for i, (x, y) in enumerate(zip(xs, ys)):
                    _stamp(split, float(x), float(y), max(0.3, 0.9 * (1 - i / n)), soft=0.8)
        for j, sx in enumerate(stud_lines):
            dx = 0.018 / px if j == 0 else -0.018 / px if j == len(stud_lines) - 1 else rng.normal(0, 0.003 / px)
            for frac in (0.28, 0.72):
                x, y = sx + dx + rng.normal(0, 0.002 / px), top + (frac + rng.normal(0, 0.04)) * h
                if rng.random() < 0.08:                                # pulled nail: only the hole is left
                    _stamp(hole, x, y, 0.0016 / px, soft=0.8)
                    _stamp(rust_src, x, y, 0.004 / px, value=0.4, soft=2.0)
                else:
                    _stamp(nail, x, y, 0.0045 / px, soft=0.8)
                    _stamp(rust_src, x, y, 0.008 / px, value=float(rng.uniform(0.3, 1.0)), soft=3.0)
        for _ in range(int(rng.integers(0, 4))):                       # holes from the pallet it came from
            x, y = left + rng.uniform(0.05, 0.95) * length, top + rng.uniform(0.25, 0.75) * h
            _stamp(hole, x, y, 0.0016 / px, soft=0.8)
            _stamp(rust_src, x, y, 0.005 / px, value=0.5, soft=2.0)
        if rng.random() < 0.1 and h * px > 0.07:                       # heat-treatment stamp near one end
            sw, sh = 0.075 / px, min(0.045 / px, 0.6 * h)
            x = left + 0.06 / px if rng.random() < 0.5 else stud_lines[-1] - 0.06 / px - sw
            idx, dx, dy = _window(size, x + sw / 2, top + h / 2, sw / 2 + 2, sh / 2 + 2)
            lx, ly = dx / sw + 0.5, dy / sh + 0.5
            t = 0.0028 / px / sw
            box = (lx > 0) & (lx < 1) & (ly > 0) & (ly < 1)
            mark = box & ((lx < t) | (lx > 1 - t) | (ly < t * sw / sh) | (ly > 1 - t * sw / sh) | (np.abs(lx - 0.36) < t / 2))
            mark |= box & (np.hypot((lx - 0.18) * sw, (ly - 0.5) * sh) < 0.3 * sh)
            for v0 in (0.2, 0.45, 0.7):
                mark |= (lx > 0.45) & (lx < rng.uniform(0.7, 0.92)) & (ly > v0) & (ly < v0 + 0.14)
            ink[idx] = np.maximum(ink[idx], mark * rng.uniform(0.5, 0.8))
    rust = np.clip(hanging_runs(rust_src * _ramp(rust_src, 0.25, 0.6), 0.05 / px) * (0.25 + rivulets), 0.0, 1.0)

    height = (lift[board] + cup[board] * (2 * v_in / v_len - 1) ** 2
              + 0.0015 * contrast[board] * lines * (1 - paint) + 0.00015 * saw + 0.0002 * mottle
              + 0.0003 * grain - 0.0012 * bevel - 0.0003 * knot - 0.0025 * split + 0.0005 * nail - 0.002 * hole)
    height = height * (1 - gap) - 0.006 * gap

    aged = np.asarray(PLANK_KINDS[0][1], dtype=np.float32)
    rgb = np.where(painted[board][..., None], aged * tone[board][..., None], colour[board])
    rgb = rgb * ((1 - contrast[board] * lines) * (0.88 + 0.24 * mottle) * (1 - 0.06 * saw))[..., None]
    rgb = _mix(rgb, (0.2, 0.19, 0.17), greyed[board] * weather)
    rgb = _mix(rgb, (0.07, 0.04, 0.025), knot)
    rgb = rgb * (1 - 0.25 * halo)[..., None]
    rgb = _mix(rgb, colour[board] * (0.9 + 0.2 * mottle)[..., None], paint)
    rgb = rgb * ((1 - 0.18 * bevel) * (1 - 0.25 * stain) * (1 - 0.35 * damp))[..., None]
    rgb = _mix(rgb, (0.03, 0.03, 0.035), 0.75 * ink * (1 - 0.5 * weather))
    rgb = _mix(rgb, (0.2, 0.07, 0.025), 0.6 * rust)
    rgb = _mix(rgb, (0.05, 0.048, 0.045), nail)
    rgb = _mix(rgb, (0.02, 0.015, 0.01), np.maximum(hole, split))
    rgb = _mix(rgb, (0.03, 0.035, 0.025), 0.8 * mould)
    rgb = _mix(rgb, (0.11, 0.09, 0.07), 0.85 * splash)
    rgb = _mix(rgb, (0.015, 0.012, 0.01), gap)
    rgb = rgb * (0.92 + 0.16 * grain)[..., None]
    return height, rgb * WOOD_GAIN


# (linear colour, painted): lauan and softwood faces, sun-greyed and dark-stained sheets, and sheets reused
# from old signs in faded teal, off-white, barn red and mustard. Every tile of eight sheets shows two lauan,
# two softwood, a greyed, a stained and two differently painted sheets.
PLY_COATS = (
    ((0.3, 0.165, 0.09), False),
    ((0.4, 0.29, 0.16), False),
    ((0.22, 0.205, 0.18), False),
    ((0.1, 0.065, 0.04), False),
    ((0.05, 0.14, 0.14), True),
    ((0.42, 0.41, 0.37), True),
    ((0.18, 0.05, 0.035), True),
    ((0.32, 0.23, 0.06), True),
)


def plywood_sheets(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Stall wall of weathered plywood sheets (``PLY_SHEET``, joints on the tile grid): a face and tone per
    sheet, rotary-cut grain and figure, oval veneer patches, nail rows on the edges and the middle stud,
    water wicking in from the edges, the face veneer peeling off near the ground, a tide line, water runs,
    mould, torn flyers with their tape, and a spray tag."""
    m = PLY_TILE_METRES
    px = m / size
    y_m = _height_rows(size, m)
    cols, rows = round(m / PLY_SHEET[0]), round(m / PLY_SHEET[1])
    sw, sh = size / cols, size / rows
    pos = np.arange(size, dtype=np.float32) + 0.5
    sheet = (pos // sh).astype(np.int64)[:, None] * cols + (pos // sw).astype(np.int64)[None, :]
    x_in, y_in = (pos % sw)[None, :], (pos % sh)[:, None]
    to_edge = np.minimum(np.minimum(x_in, sw - x_in), np.minimum(y_in, sh - y_in))     # px
    n = cols * rows
    coat = rng.permutation([0, 0, 1, 1, 2, 3, *rng.choice([4, 5, 6, 7], n - 6, replace=False)])
    colour = np.asarray([PLY_COATS[c][0] for c in coat], dtype=np.float32) * rng.uniform(0.85, 1.12, (n, 1)).astype(np.float32)
    painted = np.asarray([PLY_COATS[c][1] for c in coat])
    greyed = rng.uniform(0.0, 0.6, n)
    keep_paint = rng.uniform(0.55, 0.95, n)
    phase = rng.integers(0, size, n)

    grain = _grain(size, rng)
    mottle = fbm(size, 20, 4, rng)
    shift = ((fbm(size, 6, 3, rng) - 0.5) * (0.025 / px) + phase[sheet]).astype(np.int64)
    cols_idx = (np.arange(size)[None, :] + shift) % size
    lines = 0.6 * streak_noise(size, int(m / 0.005), 6, rng) + 0.4 * streak_noise(size, int(m / 0.016), 4, rng)
    lines = _ramp(np.take_along_axis(lines, cols_idx, axis=1), 0.35, 0.8)
    figure = _ramp(np.take_along_axis(streak_noise(size, int(m / 0.06), 3, rng), cols_idx, axis=1), 0.3, 0.9)
    inner_lines = _ramp(streak_noise(size, int(m / 0.006), 6, rng).T, 0.35, 0.8)     # cross grain of the core ply

    gap = _ramp(0.0013 / px - to_edge + 0.5, 0.0, 1.0)
    wick = (0.4 * np.exp(-to_edge * px / 0.02) + 0.6 * np.exp(-(sh - y_in) * px / 0.05)) * (0.5 + 0.5 * fbm(size, 20, 3, rng))
    peel_field = 0.7 * fbm(size, 10, 4, rng) + 0.3 * fbm(size, 40, 3, rng)
    zone = _ramp(0.4 - y_m, 0.0, 0.3) + 0.5 * np.exp(-(sh - y_in) * px / 0.05)
    peel = _ramp(peel_field + 0.5 * zone - 1.0, 0.0, 0.03)
    curl = _ramp(peel_field + 0.5 * zone - 0.97, 0.0, 0.03) * (1 - peel)
    tide_h = 0.18 + 0.15 * fbm(size, 8, 3, rng)[:1]
    below = _ramp(tide_h - y_m, 0.0, 0.01)
    tide = np.exp(-np.abs(y_m - tide_h) / 0.004)
    chips = 0.55 * fbm(size, 14, 4, rng) + 0.3 * streak_noise(size, int(m / 0.03), 4, rng) + 0.15 * fbm(size, 70, 2, rng)
    paint = painted[sheet] * (1 - _ramp(chips + 0.5 * np.exp(-to_edge * px / 0.01) - keep_paint[sheet], -0.02, 0.02))
    weather = _cut(fbm(size, 6, 4, rng), 0.2, 0.9)
    rivulets = _ramp(streak_noise(size, int(m / 0.012), 4, rng), 0.35, 0.85)
    spill = _cut(fbm(size, 40, 3, rng), 0.7, 0.97)[:1]
    runs = np.clip(hanging_runs((y_in < 3).astype(np.float32) * spill, 0.35 / px) * (0.15 + rivulets), 0.0, 1.0)
    cluster = _cut(fbm(size, 7, 3, rng), 0.55, 0.95) * (0.25 + 0.75 * np.maximum(_ramp(0.8 - y_m, 0.0, 0.6), wick))
    mould = _speckle(size, m, 0.004, 0.4, rng) * cluster
    damp, splash = _bottom_wear(size, m, rng)

    patch, patch_tone, nail, popped, rust_src = (np.zeros((size, size), dtype=np.float32) for _ in range(5))
    patch_tone += 1
    for s in range(n):
        sx0, sy0 = (s % cols) * sw, (s // cols) * sh
        for _ in range(int(rng.integers(0, 4))):                       # oval veneer repair patches
            x, y = sx0 + rng.uniform(0.1, 0.9) * sw, sy0 + rng.uniform(0.1, 0.9) * sh
            rx, ry = rng.uniform(0.012, 0.02) / px, rng.uniform(0.045, 0.07) / px
            one = np.zeros((size, size), dtype=np.float32)
            _stamp(one, x, y, rx, ry, soft=1.0)
            idx, _, _ = _window(size, x, y, rx + 2, ry + 2)
            patch[idx] = np.maximum(patch[idx], one[idx])
            patch_tone[idx] = np.where(one[idx] > 0.5, rng.uniform(0.82, 1.15), patch_tone[idx])
        lines_x = [sx0 + 0.012 / px, sx0 + sw / 2, sx0 + sw - 0.012 / px]
        nails = [(x, y) for x in lines_x for y in np.arange(sy0 + 0.05 / px, sy0 + sh, (0.15 if x != lines_x[1] else 0.2) / px)]
        nails += [(x, y) for y in (sy0 + 0.012 / px, sy0 + sh - 0.012 / px) for x in np.arange(sx0 + 0.08 / px, sx0 + sw, 0.15 / px)]
        for x, y in nails:
            if rng.random() < 0.05:
                continue
            x, y = x + rng.normal(0, 0.002 / px), y + rng.normal(0, 0.002 / px)
            _stamp(nail, x, y, 0.0022 / px, soft=0.7)
            if rng.random() < 0.3:
                _stamp(popped, x, y, 0.0022 / px, soft=0.7)
            _stamp(rust_src, x, y, 0.006 / px, value=float(rng.uniform(0.2, 0.8)), soft=2.0)
    outline = _ramp(patch, 0.02, 0.2) * (1 - _ramp(patch, 0.6, 0.98))
    rust = np.clip(hanging_runs(rust_src * _ramp(rust_src, 0.3, 0.7), 0.04 / px) * (0.2 + rivulets), 0.0, 1.0)
    posters, poster_cover, glue = _posters(size, m, 4, rng)
    tags, tag_cover = _tags(size, m, 1, rng)

    height = (0.00025 * lines + 0.0004 * figure + 0.0003 * grain + 0.0002 * mottle - 0.0003 * outline
              - 0.0009 * peel + 0.0004 * curl + 0.0008 * popped + 0.0003 * nail + 0.0003 * poster_cover)
    height = height * (1 - gap) - 0.003 * gap

    face = np.where(painted[sheet][..., None], np.asarray(PLY_COATS[0][0], dtype=np.float32), colour[sheet])
    rgb = face * ((1 - 0.2 * lines) * (0.85 + 0.3 * figure) * (0.9 + 0.2 * mottle) * patch_tone)[..., None]
    rgb = _mix(rgb, (0.21, 0.2, 0.18), greyed[sheet] * weather)
    rgb = _mix(rgb, colour[sheet] * (0.9 + 0.2 * mottle)[..., None], paint * (1 - peel))
    rgb = rgb * (1 - 0.35 * outline)[..., None]
    rgb = _mix(rgb, (0.17, 0.1, 0.055) * (0.8 + 0.4 * inner_lines)[..., None], peel)
    rgb = _mix(rgb, (0.3, 0.24, 0.16), 0.35 * curl)
    rgb = rgb * ((1 - 0.4 * wick) * (1 - 0.25 * below) * (1 - 0.3 * tide) * (1 - 0.25 * runs) * (1 - 0.3 * damp))[..., None]
    rgb = _mix(rgb, (0.4, 0.38, 0.33), 0.3 * glue)
    rgb = _mix(rgb, posters, poster_cover * (0.85 + 0.15 * weather))
    rgb = _mix(rgb, tags, tag_cover)
    rgb = _mix(rgb, (0.2, 0.07, 0.025), 0.55 * rust)
    rgb = _mix(rgb, (0.06, 0.058, 0.055), nail)
    rgb = _mix(rgb, (0.03, 0.035, 0.025), 0.8 * mould)
    rgb = _mix(rgb, (0.11, 0.09, 0.07), 0.85 * splash)
    rgb = _mix(rgb, (0.015, 0.012, 0.01), gap)
    rgb = rgb * (0.92 + 0.16 * grain)[..., None]
    return height, rgb * WOOD_GAIN


# (linear colour, coat): bare galvanised sheet, faded blue, red-oxide primer, faded green and cream paint,
# and sheets rusted right through their coat. Every tile of twelve pieces shows three bare, four rusted and
# five painted ones.
TIN_COATS = (
    ((0.23, 0.24, 0.24), 0),
    ((0.05, 0.1, 0.16), 1),
    ((0.17, 0.05, 0.032), 1),
    ((0.06, 0.12, 0.065), 1),
    ((0.38, 0.34, 0.25), 1),
    ((0.12, 0.048, 0.022), 2),
)


def corrugated_tin(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Stall wall of reused corrugated sheet (about 76 mm pitch and 18 mm deep, ridges up the wall): sheets
    of bare zinc with spangle and bloom, old paint or rust, lapped side by side and once up the wall; rust
    spreading from the ground, the laps and the nails, paint flaking ahead of it, rust and dirt running
    down, nails with washers on the ridges, dents, rust holes at the bottom and splashed mud."""
    m = TILE_METRES
    px = m / size
    y_m = _height_rows(size, m)
    waves = 52
    pitch = size / waves
    x = np.arange(size, dtype=np.float32) + 0.5
    profile = np.cos(math.tau * x / pitch)[None, :]                    # +1 on the ridges
    valley = (1 - profile) / 2
    widths = rng.permutation([9, 8, 9, 9, 8, 9])
    first = int(rng.integers(waves)) * pitch
    cum = np.concatenate([[0], np.cumsum(widths)]) * pitch
    shifted = (x - first) % size
    col = np.searchsorted(cum, shifted, side="right") - 1
    u_in = (shifted - cum[col])[None, :]                               # px from the sheet's lapped edge
    lap_y = rng.uniform(1.72, 1.95, len(widths))
    lap_at = lap_y[col][None, :]
    upper = (y_m > lap_at).astype(np.float32)
    piece = col[None, :] + len(widths) * upper.astype(np.int64)
    n = 2 * len(widths)
    coat = rng.permutation([0, 0, 0, 5, 5, 5, 5, 1, 2, 3, 4, int(rng.integers(1, 5))])
    colour = np.asarray([TIN_COATS[c][0] for c in coat], dtype=np.float32) * rng.uniform(0.85, 1.12, (n, 1)).astype(np.float32)
    kind = np.asarray([TIN_COATS[c][1] for c in coat])
    thr = np.asarray([0.85, 1.0, 0.2])[kind] + rng.uniform(-0.08, 0.08, n)

    grain = _grain(size, rng)
    mottle = fbm(size, 16, 4, rng)
    stage = 0.65 * fbm(size, 4, 5, rng) + 0.3 * streak_noise(size, int(m / 0.12), 3, rng) + 0.15 * fbm(size, 40, 3, rng)
    bloom = fbm(size, 10, 4, rng) + 0.1 * fbm(size, 60, 2, rng)
    flake = fbm(size, 30, 3, rng)
    _sp1, _sp2, spangle = worley(size, int(m / 0.015), rng)            # zinc crystals ~1.5 cm
    flake_f1, flake_f2, flake_id = worley(size, int(m / 0.018), rng)
    pit = _speckle(size, m, 0.006, 0.45, rng)
    rivulets = _ramp(streak_noise(size, int(m / 0.012), 4, rng), 0.35, 0.85)
    damp, splash = _bottom_wear(size, m, rng)
    lap_up = np.exp(-np.abs(y_m - lap_at) / 0.05)
    lap_side = np.exp(-u_in * px / 0.04)
    ground = _ramp(0.6 - y_m, 0.0, 0.6)

    nail, washer, rust_src = (np.zeros((size, size), dtype=np.float32) for _ in range(3))
    for s, w in enumerate(widths):
        every = int(rng.integers(2, 4))
        for row in np.arange(0.15, m, 0.455):
            y = (1 - row / m) * size
            for j in range(int(rng.integers(every)), int(w), every):
                cx = first + cum[s] + j * pitch + rng.normal(0, 0.002 / px)   # on a ridge
                _stamp(washer, cx, y, 0.007 / px, soft=0.8)
                _stamp(nail, cx, y, 0.004 / px, soft=0.8)
                _stamp(rust_src, cx, y, 0.012 / px, value=float(rng.uniform(0.3, 1.0)), soft=3.0)
    dents = np.zeros((size, size), dtype=np.float32)
    for _ in range(5):
        r = rng.uniform(0.05, 0.15) / px
        idx, dx, dy = _window(size, rng.uniform(0, size), (1 - rng.uniform(0.1, 1.4) / m) * size, 2.5 * r, 2.5 * r)
        dents[idx] += rng.uniform(0.002, 0.006) * np.exp(-(dx ** 2 + dy ** 2) / r ** 2)

    corr = stage + 0.35 * ground + 0.25 * lap_up + 0.2 * lap_side + 0.3 * rust_src + 0.08 * valley
    rusted = _ramp(corr - thr[piece], 0.0, 0.08)
    paint_left = (kind[piece] == 1) * (1 - _ramp(corr + 0.2 * flake - thr[piece] + 0.12, 0.0, 0.03))
    holes = _ramp(corr + 0.3 * flake - thr[piece] - 0.95, 0.0, 0.03) * ground * (kind[piece] == 2)
    plate = _ramp(flake_f2 - flake_f1 + 0.04 * (grain - 0.5), 0.02, 0.07)
    lost = (flake_id < 0.25) * rusted * _cut(stage, 0.6, 0.8)
    runs = np.clip(hanging_runs(rusted * _ramp(corr - thr[piece] - 0.1, 0.0, 0.2) * 0.6 + rust_src * 0.8, 0.18 / px)
                   * (0.2 + rivulets) * (0.4 + 0.6 * valley), 0.0, 1.0)
    dirt = np.clip(hanging_runs((np.abs(y_m - lap_at) < 2 * px).astype(np.float32) * _cut(fbm(size, 30, 3, rng), 0.5, 0.95)[:1],
                                0.5 / px) * (0.2 + rivulets), 0.0, 1.0)
    below_lap = lap_at - y_m                                           # metres below the upper sheet's edge
    lap_line = np.exp(-u_in / 1.5) + _ramp(below_lap, -px, 0.0) * _ramp(4 * px - below_lap, 0.0, px)

    height = (0.009 * profile + 0.0011 * (u_in < 1.3 * pitch) + 0.0012 * upper - dents
              + 0.0005 * rusted * plate * (1 - lost) - 0.0004 * pit * rusted + 0.0002 * grain
              + 0.0015 * nail + 0.0008 * washer - 0.003 * holes)

    zinc = np.asarray(TIN_COATS[0][0], dtype=np.float32) * ((0.85 + 0.3 * mottle) * (0.94 + 0.12 * spangle))[..., None]
    rgb = _mix(zinc, (0.11, 0.115, 0.115), 0.7 * _cut(fbm(size, 6, 4, rng), 0.35, 0.8))
    rgb = _mix(rgb, (0.45, 0.45, 0.43), 0.4 * _cut(bloom, 0.75, 0.95) * (1 - rusted))
    rgb = _mix(rgb, colour[piece] * (0.85 + 0.3 * mottle)[..., None], paint_left)
    rust = np.full((size, size, 3), (0.12, 0.048, 0.022), dtype=np.float32)
    rust = _mix(rust, (0.27, 0.09, 0.028), _cut(bloom, 0.6, 0.92))
    rust = _mix(rust, (0.04, 0.028, 0.022), 0.8 * lost + 0.5 * pit)
    rgb = _mix(rgb, rust, rusted)
    rgb = rgb * ((1 - 0.1 * valley) * (1 - 0.3 * damp) * (1 - 0.35 * np.clip(lap_line, 0, 1)))[..., None]
    rgb = _mix(rgb, (0.2, 0.07, 0.024), 0.5 * runs)
    rgb = _mix(rgb, (0.12, 0.11, 0.1), 0.5 * dirt)
    tags, tag_cover = _tags(size, m, 1, rng)
    rgb = _mix(rgb, tags, tag_cover * (1 - 0.6 * rusted))
    rgb = _mix(rgb, (0.03, 0.03, 0.03), washer)
    rgb = _mix(rgb, (0.1, 0.1, 0.1), nail)
    rgb = _mix(rgb, (0.11, 0.09, 0.07), 0.85 * splash)
    rgb = _mix(rgb, (0.008, 0.006, 0.005), holes)
    rgb = rgb * (0.9 + 0.2 * grain)[..., None]
    return height, rgb * RUST_GAIN


# --------------------------------------------------------------------------- roofs and tarps
# The stall and shack roofs (and the shack walls) are folded sheets mapped on their own plane
# (``uv.box_axis``), whose heading on the roof is not known, so these textures carry no direction.


def _dents(size: int, metres: float, count: int, rng: np.random.Generator) -> np.ndarray:
    """Soft dents (negative height, metres) scattered over the tile."""
    px = metres / size
    dents = np.zeros((size, size), dtype=np.float32)
    for _ in range(count):
        r = rng.uniform(0.05, 0.18) / px
        idx, dx, dy = _window(size, rng.uniform(0, size), rng.uniform(0, size), 2.5 * r, 2.5 * r)
        dents[idx] += rng.uniform(0.002, 0.005) * np.exp(-(dx ** 2 + dy ** 2) / r ** 2)
    return dents


def roof_zinc(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Galvanised roofing sheet: zinc spangle, dull grey patina, white-rust bloom, rust breaking out at
    pinholes with a brown halo ahead of it, flaking scale, rotting leaf litter, a little algae and soot."""
    m = TILE_METRES
    grain = _grain(size, rng)
    mottle = fbm(size, 16, 4, rng)
    patina = _cut(fbm(size, 6, 4, rng) + 0.1 * fbm(size, 48, 2, rng), 0.3, 0.8)
    bloom = fbm(size, 10, 4, rng) + 0.1 * fbm(size, 60, 2, rng)
    _sp1, _sp2, spangle = worley(size, int(m / 0.015), rng)           # zinc crystals ~1.5 cm
    flake_f1, flake_f2, flake_id = worley(size, int(m / 0.018), rng)
    pin_f1, _, pin_id = worley(size, int(m / 0.09), rng)               # pinholes; a few rust through
    pin = _ramp(0.15 - pin_f1, 0.0, 0.12) * (pin_id < 0.15)
    stage = 0.75 * fbm(size, 4, 5, rng) + 0.15 * fbm(size, 40, 3, rng) + 0.45 * pin
    rusted = _cut(stage, 0.8, 0.86)
    halo = _cut(stage, 0.68, 0.8) * (1 - rusted)
    plate = _ramp(flake_f2 - flake_f1 + 0.04 * (grain - 0.5), 0.02, 0.07)
    lost = (flake_id < 0.25) * rusted * _cut(stage, 0.9, 0.97)
    pit = _speckle(size, m, 0.006, 0.45, rng) * rusted
    litter = _cut(fbm(size, 5, 4, rng) + 0.25 * fbm(size, 30, 3, rng), 0.86, 0.97)
    algae = _cut(fbm(size, 7, 4, rng), 0.88, 0.97) * (1 - rusted)
    soot = _cut(fbm(size, 3, 4, rng), 0.55, 0.9)

    height = (0.0005 * rusted * plate * (1 - lost) - 0.0004 * lost - 0.0003 * pit + 0.0004 * litter * grain
              + 0.0002 * grain - _dents(size, m, 6, rng))
    zinc = np.asarray((0.23, 0.24, 0.24), dtype=np.float32) * ((0.85 + 0.3 * mottle) * (0.94 + 0.12 * spangle))[..., None]
    rgb = _mix(zinc, (0.1, 0.105, 0.105), 0.75 * patina)
    rgb = _mix(rgb, (0.45, 0.45, 0.43), 0.45 * _cut(bloom, 0.78, 0.95) * (1 - rusted))
    rgb = _mix(rgb, (0.13, 0.07, 0.04), 0.6 * halo)
    rust = np.full((size, size, 3), (0.12, 0.048, 0.022), dtype=np.float32)
    rust = _mix(rust, (0.27, 0.09, 0.028), _cut(bloom, 0.55, 0.9))
    rust = _mix(rust, (0.04, 0.028, 0.022), 0.8 * lost + 0.5 * pit)
    rgb = _mix(rgb, rust, rusted)
    rgb = _mix(rgb, (0.035, 0.03, 0.025), 0.7 * litter)
    rgb = _mix(rgb, (0.045, 0.06, 0.03), 0.55 * algae)
    rgb = rgb * ((1 - 0.25 * soot) * (0.9 + 0.2 * grain))[..., None]
    return height, rgb * RUST_GAIN


# Faded red oxide, blue, green, cream and sky-blue roof paint: the sheets were repainted in patches.
ROOF_COATS = ((0.14, 0.05, 0.035), (0.06, 0.095, 0.13), (0.07, 0.105, 0.07), (0.27, 0.25, 0.2), (0.1, 0.135, 0.15))


def roof_rust(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Painted roofing rusted through: chalky patches of faded paint from repaints over the years, left
    between rust that has eaten most of the sheet, lifting paint at the rust front, scale flakes, rust
    holes and black bitumen daubed over the worst leaks."""
    m = TILE_METRES
    px = m / size
    # Each coat claims the area where its own field is highest (a sheet shows one or two coats).
    coat = np.argmax(np.stack([fbm(size, 2, 3, rng) for _ in ROOF_COATS]), axis=0)
    colour = np.asarray(ROOF_COATS, dtype=np.float32)[coat]
    grain = _grain(size, rng)
    mottle = fbm(size, 18, 4, rng)
    chalk = _cut(fbm(size, 8, 4, rng), 0.5, 0.95)
    bloom = fbm(size, 10, 4, rng) + 0.1 * fbm(size, 60, 2, rng)
    flake_f1, flake_f2, flake_id = worley(size, int(m / 0.02), rng)
    stage = 0.6 * fbm(size, 5, 5, rng) + 0.25 * fbm(size, 24, 3, rng) + 0.08 * flake_id
    rusted = _cut(stage, 0.42, 0.47)                                   # about 55 % of the sheet
    rim = _cut(stage, 0.37, 0.42) * (1 - rusted)                       # paint lifting at the rust front
    holes = _cut(stage, 0.988, 0.994)
    plate = _ramp(flake_f2 - flake_f1 + 0.04 * (grain - 0.5), 0.02, 0.07)
    lost = (flake_id < 0.3) * rusted * _cut(stage, 0.75, 0.9)
    pit = _speckle(size, m, 0.006, 0.45, rng) * rusted
    blobs = np.zeros((size, size), dtype=np.float32)
    for _ in range(int(rng.integers(3, 6))):
        _stamp(blobs, rng.uniform(0, size), rng.uniform(0, size), rng.uniform(0.1, 0.25) / px,
               rng.uniform(0.08, 0.2) / px, soft=0.15 / px)
    bitumen = _ramp(blobs + 0.6 * (fbm(size, 40, 4, rng) - 0.5), 0.5, 0.56)          # daubed with ragged edges
    litter = _cut(fbm(size, 5, 4, rng) + 0.25 * fbm(size, 30, 3, rng), 0.88, 0.97)
    grime = _cut(fbm(size, 4, 4, rng), 0.3, 0.9)

    height = (0.0003 * (1 - rusted) + 0.0003 * rim + 0.0006 * rusted * plate * (1 - lost) - 0.0004 * lost
              - 0.0003 * pit - 0.002 * holes + 0.001 * bitumen + 0.0002 * grain - _dents(size, m, 6, rng))
    rgb = colour * ((0.8 + 0.4 * mottle) * (0.92 + 0.16 * grain) * (1 - 0.35 * grime))[..., None]
    rgb = _mix(rgb, (0.3, 0.29, 0.27), 0.3 * chalk)
    rgb = _mix(rgb, (0.32, 0.3, 0.28), 0.4 * rim)
    rust = np.full((size, size, 3), (0.12, 0.048, 0.022), dtype=np.float32)
    rust = _mix(rust, (0.27, 0.09, 0.028), _cut(bloom, 0.5, 0.88))
    rust = _mix(rust, (0.36, 0.2, 0.055), _cut(bloom, 0.95, 0.99))
    rust = _mix(rust, (0.04, 0.028, 0.022), 0.8 * lost + 0.5 * pit + 0.4 * rusted * (1 - plate))
    rgb = _mix(rgb, rust, rusted)
    rgb = _mix(rgb, (0.035, 0.03, 0.025), 0.6 * litter)
    rgb = _mix(rgb, (0.008, 0.006, 0.005), holes)
    rgb = _mix(rgb, (0.025, 0.024, 0.024), bitumen)
    return height, rgb * RUST_GAIN


def tarp_weave(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Woven polyethylene tarp as a brightness multiplier (the material colour makes it blue, orange or
    green): the weave, straight creases from being folded in storage, crumpled wrinkles, sun-bleached
    patches, pooled dirt and leaf litter, and mildew specks."""
    m = TILE_METRES
    px = m / size
    pos = np.arange(size)
    weave = ((pos[:, None] // 2 + pos[None, :] // 2) % 2).astype(np.float32)          # basket weave, 4 px
    strand = 0.5 + 0.5 * np.cos(math.tau * (pos % 2 + 0.5) / 2)
    grain = _grain(size, rng)
    crease = np.zeros((size, size), dtype=np.float32)
    fold = np.zeros((size, size), dtype=np.float32)
    for axis in (0, 1):
        spacing = rng.uniform(0.45, 0.9, int(m / 0.45) + 2)
        lines = np.cumsum(spacing)
        lines = lines[lines < m] * (size / m)
        d = np.min(np.abs(((pos[:, None] + 0.5) - lines[None, :] + size / 2) % size - size / 2), axis=1)
        sign = np.where(np.argmin(np.abs(((pos[:, None] + 0.5) - lines[None, :] + size / 2) % size - size / 2), axis=1) % 2, 1.0, -1.0)
        line = np.exp(-d * px / 0.006).astype(np.float32)
        broken = _cut(fbm(size, 6, 3, rng), 0.25, 0.6)                 # creases fade out along their length
        if axis == 0:
            crease = np.maximum(crease, line[:, None] * broken)
            fold += (sign * line)[:, None] * broken
        else:
            crease = np.maximum(crease, line[None, :] * broken)
            fold += (sign * line)[None, :] * broken
    crumple = 1 - np.abs(2 * fbm(size, 12, 4, rng) - 1)
    bleach = _cut(fbm(size, 3, 4, rng), 0.55, 0.9)
    dirt = _cut(fbm(size, 5, 4, rng) + 0.2 * fbm(size, 30, 3, rng), 0.6, 0.98)
    debris = _speckle(size, m, 0.008, 0.5, rng) * dirt
    mildew = _speckle(size, m, 0.003, 0.5, rng) * _cut(fbm(size, 8, 3, rng), 0.7, 0.95)

    height = 0.00015 * weave * strand[:, None] + 0.0015 * fold + 0.0012 * crumple + 0.0002 * grain + 0.0003 * debris
    value = 0.52 * (0.94 + 0.12 * weave) * (0.95 + 0.1 * grain) * (1 + 0.4 * bleach) * (1 - 0.15 * crease)
    value = value * (1 - 0.35 * dirt) * (1 - 0.5 * debris) * (1 - 0.6 * mildew)
    return height, np.repeat(value[..., None], 3, axis=-1)


# --------------------------------------------------------------------------- building facades
# The tower and club walls are mapped like the east wall (world-anchored, V up from the ground), so a
# tile of two storeys keeps the slab lips of the towers (``towers.FLOOR_H``, ``towers.LIP_H``) on the
# same rows of every tile: rain washes the dirt off the lips and down the wall below them. Along the
# walls the towers stand anywhere, so nothing else lines up with the bays. The textures are neutral
# brightness multipliers; the building materials give the tile, paint or concrete its colour.
FACADE_FLOOR = 3.2
FACADE_TILE_METRES = 2 * FACADE_FLOOR
FACADE_LEDGES = (FACADE_FLOOR - 0.15, 2 * FACADE_FLOOR - 0.15)      # undersides of the 0.3 m slab lips


def _facade_weather(size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Shared facade grime: dirt runs below the slab lips, soot, and rust bled from the bolts of removed
    brackets and signs (``bolts``), with the rivulets the runs split into."""
    m = FACADE_TILE_METRES
    px = m / size
    y_m = _height_rows(size, m)
    rivulets = _ramp(streak_noise(size, int(m / 0.015), 4, rng), 0.35, 0.85)
    ledge = np.zeros((size, 1), dtype=np.float32)
    for h in FACADE_LEDGES:
        ledge = np.maximum(ledge, (np.abs(y_m - h) < 1.5 * px).astype(np.float32))
    spill = _cut(fbm(size, 24, 3, rng), 0.5, 0.95)[:1] * (0.4 + 0.6 * _cut(fbm(size, 5, 2, rng), 0.2, 0.9)[:1])
    dirt = np.clip(hanging_runs(ledge * spill, 0.9 / px) * (0.25 + rivulets), 0.0, 1.0)
    band = np.clip(hanging_runs(ledge, 0.25 / px), 0.0, 1.0) * (0.6 + 0.4 * _cut(fbm(size, 16, 3, rng), 0.2, 0.9))
    soot = _cut(fbm(size, 4, 5, rng) + 0.15 * fbm(size, 32, 3, rng), 0.55, 0.95)
    bolts = np.zeros((size, size), dtype=np.float32)
    for _ in range(int(rng.integers(6, 11))):
        cx, cy = rng.uniform(0, size), rng.uniform(0, size)
        gap = rng.uniform(0.06, 0.16) / px
        for dx in ((-gap / 2, gap / 2) if rng.random() < 0.6 else (0.0,)):
            _stamp(bolts, cx + dx, cy, 0.008 / px, soft=1.5)
    rust = np.clip(hanging_runs(bolts * rng.uniform(0.5, 1.0), 0.3 / px) * (0.3 + rivulets), 0.0, 1.0)
    # Rain-stained columns running the height of the wall, wide enough to read from across the street.
    streaks = _cut(streak_noise(size, int(m / 0.35), 2, rng), 0.55, 0.97) * (0.6 + 0.4 * rivulets)
    return {"dirt": dirt, "band": band, "soot": soot, "rust": rust, "bolts": bolts, "rivulets": rivulets,
            "streaks": streaks}


def _weathered(rgb: np.ndarray, w: dict[str, np.ndarray], dirt=(0.2, 0.19, 0.17), strength: float = 1.0) -> np.ndarray:
    rgb = rgb * ((1 - 0.35 * strength * w["soot"]) * (1 - 0.35 * strength * w["streaks"]))[..., None]
    rgb = _mix(rgb, dirt, 0.6 * strength * w["dirt"] + 0.25 * strength * w["band"])
    rgb = _mix(rgb, (0.4, 0.17, 0.06), 0.55 * w["rust"])
    return _mix(rgb, (0.12, 0.05, 0.025), w["bolts"])


def facade_tile(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Tower clad in 45 x 95 mm glazed tiles in stretcher bond: a glaze tone per tile, thinner glaze at the
    edges, dirty grout, odd replacement tiles, patches where the tiles fell off and bared the combed
    mortar bed, lime leaching from the joints, dirt runs below the slab lips and rust from old bolts."""
    m = FACADE_TILE_METRES
    px = m / size
    cols, rows = 64, 128                                               # 100 x 50 mm modules with 5 mm joints
    pos = (np.arange(size, dtype=np.float32) + 0.5) / size
    r = np.floor(pos * rows).astype(np.int64)[:, None]
    fy = (pos * rows - np.floor(pos * rows))[:, None]
    cx = pos[None, :] * cols + 0.5 * (r % 2)                           # odd rows shift half a tile
    c = np.floor(cx).astype(np.int64) % cols
    fx = cx - np.floor(cx)
    joint_d = np.minimum(np.minimum(fx, 1 - fx) * (m / cols), np.minimum(fy, 1 - fy) * (m / rows))
    grout = _ramp(0.0025 + 0.5 * px - joint_d, 0.0, px)
    edge = _ramp(0.007 - joint_d, 0.0, 0.004) * (1 - grout)
    tile_id = rng.random((rows, cols), dtype=np.float32)
    tid = tile_id[r, c]
    swap = (tid < 0.025).astype(np.float32)                            # replacement tiles that do not match
    tone = np.where(swap > 0, 0.48 + 0.3 * np.modf(tid * 97.0)[0], 0.6 + 0.1 * (tid - 0.5))
    warm = (np.modf(tid * 7.31)[0] - 0.5) * 0.04 + swap * (np.modf(tid * 53.0)[0] - 0.5) * 0.12
    # Tiles come off in clusters; a tile is either there or not.
    lost_field = fbm(size, 6, 4, rng) + 0.2 * fbm(size, 30, 3, rng)
    centre_r = np.clip(((r + 0.5) / rows * size).astype(np.int64), 0, size - 1)
    centre_c = (((c + 0.5 - 0.5 * (r % 2)) / cols * size).astype(np.int64)) % size
    lost = (lost_field[centre_r, centre_c] > np.quantile(lost_field[::8, ::8], 0.975)).astype(np.float32)
    comb = 0.5 + 0.5 * np.cos(math.tau * (np.arange(size)[:, None] + 0.5) * px / 0.008)
    grain = _grain(size, rng)
    mottle = fbm(size, 20, 4, rng)
    craze = _cut(fbm(size, 40, 3, rng), 0.85, 0.97)
    w = _facade_weather(size, rng)
    lime = np.clip(hanging_runs(grout * _cut(fbm(size, 12, 3, rng), 0.9, 0.98), 0.15 / px), 0.0, 1.0) * (0.3 + w["rivulets"])

    tile_h = 0.0015 * _ramp(joint_d - 0.0025, 0.0, 0.002)
    height = (tile_h * (1 - lost) - 0.004 * lost + 0.0004 * lost * comb + 0.0002 * grain * lost
              + 0.00005 * mottle * (1 - lost))
    glaze = tone * (0.96 + 0.08 * mottle) * (1 - 0.12 * edge) * (1 - 0.06 * craze)
    rgb = np.stack([glaze * (1 + warm), glaze, glaze * (1 - warm)], axis=-1)
    rgb = _mix(rgb, (0.3, 0.29, 0.27), grout)
    bed = (0.34 * (0.85 + 0.3 * grain) * (0.9 + 0.1 * comb))
    rgb = _mix(rgb, np.repeat(bed[..., None], 3, axis=-1), lost)
    rgb = _weathered(rgb, w)
    rgb = _mix(rgb, (0.7, 0.7, 0.68), 0.45 * lime)
    return height, rgb


def facade_paint(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Painted render: a chalky top coat peeling in flakes to an older coat and, in places, the bare float-
    finished render, lifting flake edges, rectangles repainted over graffiti, map cracks in the render,
    black mould hanging from the slab lips, dirt runs and rust from old bolts."""
    m = FACADE_TILE_METRES
    px = m / size
    grain = _grain(size, rng)
    trowel = fbm(size, 10, 4, rng)
    mottle = fbm(size, 20, 4, rng)
    chalk = fbm(size, 6, 4, rng)
    _f1, _f2, flake_id = worley(size, int(m / 0.02), rng)              # flakes ~2 cm break the peel edges
    peel_field = fbm(size, 5, 5, rng) + 0.25 * fbm(size, 36, 3, rng) + 0.1 * (flake_id - 0.5)
    repaint = np.zeros((size, size), dtype=np.float32)
    shade = np.ones((size, size), dtype=np.float32)
    for _ in range(int(rng.integers(2, 4))):
        bw, bh = rng.uniform(0.6, 2.2) / px, rng.uniform(0.4, 1.4) / px
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        idx, dx, dy = _window(size, x, y, bw / 2 + 2, bh / 2 + 2)
        inside = ((np.abs(dx) < bw / 2) & (np.abs(dy) < bh / 2)).astype(np.float32)
        repaint[idx] = np.maximum(repaint[idx], inside)
        shade[idx] = np.where(inside > 0, rng.choice((0.9, 0.95, 1.05, 1.1)), shade[idx])
    top_lost = _cut(peel_field, 0.8, 0.805) * (1 - repaint)
    old_lost = _cut(peel_field, 0.93, 0.935) * (1 - repaint)
    rim = (_cut(peel_field, 0.78, 0.8) * (1 - top_lost)) * (1 - repaint)
    crack_f1, crack_f2, _ = worley(size, int(m / 0.35), rng)
    crack = _ramp(0.015 - (crack_f2 - crack_f1), 0.0, 0.015) * _cut(fbm(size, 4, 3, rng), 0.55, 0.85)
    w = _facade_weather(size, rng)
    mould = np.clip(w["dirt"] * 1.3 + 0.5 * w["band"], 0.0, 1.0) * _cut(fbm(size, 8, 3, rng), 0.2, 0.8)

    height = (0.0004 * trowel + 0.0002 * grain + 0.0003 * (1 - top_lost) + 0.0002 * (1 - old_lost)
              + 0.0004 * rim - 0.0008 * crack)
    render = 0.34 * (0.85 + 0.3 * trowel) + 0.04 * (grain - 0.5)
    old = 0.47 * (0.92 + 0.16 * mottle)
    top = 0.66 * (0.9 + 0.2 * chalk) * (0.95 + 0.1 * mottle) * shade
    value = top * (1 - top_lost) + (old * (1 - old_lost) + render * old_lost) * top_lost
    value = value * (1 + 0.12 * rim) * (1 - 0.5 * crack)
    warmth = 0.02 * (old_lost * top_lost) - 0.01 * top_lost * (1 - old_lost)
    rgb = np.stack([value * (1 + warmth), value, value * (1 - warmth)], axis=-1)
    rgb = _mix(rgb, (0.05, 0.06, 0.045), 0.55 * mould)
    rgb = _weathered(rgb, w, strength=0.6)
    return height, rgb


def facade_precast(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Precast cladding panels in an exposed-aggregate finish, 1.6 m wide and a storey high with their
    horizontal joints at sill height: a tone per panel, stones of mixed colour in a grey matrix, sealant
    joints gone black, chipped arrises, rusty lifting anchors, lime from the joints, dirt runs below the
    slab lips and the joints, and soot."""
    m = FACADE_TILE_METRES
    px = m / size
    pw = 1.6
    cols = round(m / pw)
    joints_h = (0.6, 0.6 + FACADE_FLOOR)
    y_m = _height_rows(size, m)
    x_m = ((np.arange(size, dtype=np.float32) + 0.5) * px)[None, :]
    shift = rng.uniform(0, pw)
    row = ((y_m >= joints_h[0]) & (y_m < joints_h[1])).astype(np.int64)
    col = (np.floor((x_m - shift) / pw).astype(np.int64)) % cols
    panel = row * cols + col
    dy = np.min([np.minimum(np.abs(y_m - h), m - np.abs(y_m - h)) for h in joints_h], axis=0)
    t = (x_m - shift) % pw
    dx = np.minimum(t, pw - t)
    joint_d = np.minimum(dx, dy)
    joint = _ramp(0.009 - joint_d, 0.0, px)
    arris = _ramp(0.02 - joint_d, 0.0, 0.01) * (1 - joint)
    n = 2 * cols
    tone = rng.uniform(0.9, 1.1, n).astype(np.float32)
    warmth = rng.uniform(-0.015, 0.02, n).astype(np.float32)
    stone_f1, stone_f2, stone_id = worley(size, int(m / 0.012), rng)  # stones ~1 cm
    stone = _ramp(stone_f2 - stone_f1, 0.05, 0.25) * (stone_id < 0.7)
    stone_tone = 0.3 + 0.5 * np.modf(stone_id * 7.31)[0]
    stone_warm = (np.modf(stone_id * 13.7)[0] - 0.5) * 0.2
    grain = _grain(size, rng)
    mottle = fbm(size, 16, 4, rng)
    chips = _cut(fbm(size, 30, 3, rng), 0.9, 0.97) * arris
    anchors = np.zeros((size, size), dtype=np.float32)
    rusty = np.zeros((size, size), dtype=np.float32)
    for top in (joints_h[1], joints_h[0] + m):                         # two lifting anchors near each panel top
        y = (1 - ((top - 0.3) % m) / m) * size
        for k in range(cols):
            left = shift + k * pw
            for ax in (left + 0.35, left + pw - 0.35):
                _stamp(anchors, (ax / px) % size, y, 0.018 / px, soft=1.5)
                if rng.random() < 0.45:
                    _stamp(rusty, (ax / px) % size, y, 0.012 / px, value=float(rng.uniform(0.5, 1.0)), soft=1.5)
    w = _facade_weather(size, rng)
    seep = (np.min([np.abs(y_m - h) for h in joints_h], axis=0) < 1.5 * px).astype(np.float32)
    joint_dirt = np.clip(hanging_runs(seep * _cut(fbm(size, 30, 3, rng), 0.4, 0.95)[:1], 0.7 / px), 0.0, 1.0) * (0.25 + w["rivulets"])
    lime = np.clip(hanging_runs(seep * _cut(fbm(size, 14, 3, rng), 0.88, 0.97)[:1], 0.12 / px), 0.0, 1.0) * (0.3 + w["rivulets"])
    rust = np.clip(hanging_runs(rusty, 0.35 / px) * (0.3 + w["rivulets"]), 0.0, 1.0)

    height = 0.0015 * stone * (0.5 + stone_id) + 0.0002 * grain - 0.006 * joint - 0.0015 * chips
    matrix = 0.5 * tone[panel] * (0.9 + 0.2 * mottle) + 0.04 * (grain - 0.5)
    value = matrix * (1 - stone) + stone_tone * tone[panel] * stone
    tint = warmth[panel] + stone_warm * stone
    rgb = np.stack([value * (1 + tint), value, value * (1 - tint)], axis=-1)
    rgb = rgb * (1 - 0.25 * chips)[..., None]
    rgb = _mix(rgb, (0.04, 0.04, 0.042), joint)
    rgb = _mix(rgb, (0.38, 0.37, 0.35), anchors * (1 - rusty))
    rgb = _mix(rgb, (0.2, 0.19, 0.17), 0.55 * joint_dirt)
    rgb = _mix(rgb, (0.42, 0.18, 0.06), 0.6 * rust)
    rgb = _mix(rgb, (0.14, 0.06, 0.03), rusty)
    rgb = _mix(rgb, (0.7, 0.7, 0.68), 0.4 * lime)
    rgb = _weathered(rgb, w)
    return height, rgb


def facade_concrete(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Board-formed in-situ concrete of the older blocks: 16 cm boards with staggered butt joints, a tone
    and grain print per board, form-tie plugs on a grid, bug holes, mortar patches over old repairs,
    spalls baring rusty rebar, map cracks with lime runs, heavy black mould below the slab lips and soot."""
    m = FACADE_TILE_METRES
    px = m / size
    y_m = _height_rows(size, m)
    x = np.arange(size, dtype=np.float32) + 0.5
    n_rows = round(m / 0.16)
    bh = size / n_rows
    brow = np.minimum((np.arange(size) // bh).astype(np.int64), n_rows - 1)
    v_in = ((np.arange(size) + 0.5) % bh)[:, None]
    # Butt joints every 1.2-3 m, staggered from board to board.
    seg = np.zeros((size, size), dtype=np.int64)
    u_in = np.zeros((size, size), dtype=np.float32)
    u_len = np.zeros((size, size), dtype=np.float32)
    count = 0
    for k in range(n_rows):
        lengths: list[float] = []
        while sum(lengths) < m - 1.2:
            lengths.append(rng.uniform(1.2, 3.0))
        rest = m - sum(lengths)
        if rest > 0.3:
            lengths.append(rest)
        else:
            lengths[-1] += rest
        cum = np.concatenate([[0.0], np.cumsum(lengths)]) / m * size
        cum[-1] = size
        start = rng.uniform(0, size)
        shifted = (x - start) % size
        s = np.searchsorted(cum, shifted, side="right") - 1
        rows_k = brow == k
        seg[rows_k] = count + s
        u_in[rows_k] = shifted - cum[s]
        u_len[rows_k] = cum[s + 1] - cum[s]
        count += len(lengths)
    tone = rng.uniform(0.88, 1.12, count).astype(np.float32)
    grain_k = rng.uniform(0.3, 1.0, count).astype(np.float32)
    phase = rng.integers(0, size, count)
    board_joint = np.minimum(np.minimum(v_in, bh - v_in), np.minimum(u_in, u_len - u_in)) * px
    joint = _ramp(0.003 - board_joint, 0.0, 0.002)
    lines = (0.65 * streak_noise(size, int(m / 0.006), 6, rng) + 0.35 * streak_noise(size, int(m / 0.02), 4, rng)).T
    warp = (fbm(size, 5, 3, rng) - 0.5) * 40 + phase[seg]
    row_idx = (np.arange(size)[:, None] + warp).astype(np.int64) % size
    lines = _ramp(np.take_along_axis(lines, row_idx, axis=0), 0.35, 0.75)
    ties = np.zeros((size, size), dtype=np.float32)
    tc, tr = round(m / 0.6), round(m / 0.48)
    for i in range(tc):
        for j in range(tr):
            _stamp(ties, (i + 0.5) * size / tc, (j + 0.5) * size / tr, 0.014 / px, soft=1.2)
    grain = _grain(size, rng)
    cloud = fbm(size, 3, 5, rng)
    mottle = fbm(size, 20, 4, rng)
    pit_f1, _, pit_id = worley(size, int(m / 0.03), rng)
    pit = _ramp(0.06 + 0.8 * pit_id - pit_f1, 0.0, 0.05) * (pit_id < 0.1) * _cut(fbm(size, 10, 3, rng), 0.5, 0.9)
    patch = _ramp(fbm(size, 7, 4, rng) + 0.3 * (fbm(size, 40, 2, rng) - 0.5), 0.78, 0.8)
    crack_n = fbm(size, 4, 6, rng)
    crack = _ramp(0.0015 - np.abs(crack_n - 0.5), 0.0, 0.0015) * _cut(fbm(size, 3, 3, rng), 0.55, 0.85)
    spall_field = fbm(size, 6, 4, rng) + 0.15 * fbm(size, 48, 3, rng)
    spall = _cut(spall_field, 0.988, 0.995) * (1 - patch)
    agg_f1, agg_f2, agg_id = worley(size, int(m / 0.025), rng)
    stone = _ramp(agg_f2 - agg_f1, 0.05, 0.16) * (agg_id < 0.5)
    rebar = (np.abs((np.arange(size)[:, None] + 0.5) % (0.2 / px) - 0.1 / px) < 0.006 / px) * spall
    w = _facade_weather(size, rng)
    lime = np.clip(hanging_runs(crack * _cut(fbm(size, 10, 3, rng), 0.5, 0.8), 0.16 / px), 0.0, 1.0) * (0.3 + w["rivulets"])
    rust = np.clip(hanging_runs(rebar.astype(np.float32), 0.4 / px), 0.0, 1.0) * (0.25 + w["rivulets"]) * (1 - spall)
    mould = np.clip(1.4 * w["dirt"] + 0.6 * w["band"], 0.0, 1.0)

    height = (0.0004 * grain_k[seg] * lines + 0.0003 * grain + 0.0006 * cloud - 0.0008 * joint - 0.002 * ties
              - 0.002 * pit - 0.0012 * crack + 0.0004 * patch * (1 - patch) - 0.008 * spall
              + 0.0015 * spall * stone)
    albedo = 0.6 * tone[seg] * (0.82 + 0.36 * cloud) * (0.92 + 0.16 * mottle) + 0.05 * (grain - 0.5)
    albedo = albedo * (1 - 0.12 * grain_k[seg] * lines) * (1 - 0.3 * joint) * (1 - 0.5 * pit) * (1 - 0.45 * crack)
    albedo = albedo * (1 - patch) + patch * 0.66 * (0.95 + 0.1 * mottle)
    stone_tone = 0.32 + 0.3 * np.modf(agg_id * 7.31)[0]
    albedo = albedo * (1 - spall) + spall * (0.4 * (1 - stone) + stone_tone * stone)
    albedo = albedo * (1 - 0.5 * ties) + 0.38 * 0.5 * ties
    rgb = np.repeat(albedo[..., None], 3, axis=-1)
    rgb = _mix(rgb, (0.12, 0.05, 0.025), rebar.astype(np.float32))
    rgb = _mix(rgb, (0.03, 0.035, 0.03), 0.65 * mould)
    rgb = _mix(rgb, (0.4, 0.17, 0.06), 0.6 * rust)
    rgb = _mix(rgb, (0.7, 0.7, 0.68), 0.45 * lime)
    rgb = _weathered(rgb, w, strength=0.7)
    return height, rgb


@dataclass(frozen=True)
class Surface:
    build: Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]]
    metres: float = TILE_METRES          # square covered by one tile
    size: int = SIZE


# New surfaces go at the end: the per-name RNG stream is keyed on the position.
SURFACES: dict[str, Surface] = {
    "asphalt": Surface(asphalt),
    "dirt-gravel": Surface(dirt_gravel),
    "concrete-floor": Surface(concrete_floor),
    "broken-concrete": Surface(broken_concrete, PROP_TILE_METRES, SIZE // 2),
    "rust-scale": Surface(rust_scale, PROP_TILE_METRES, SIZE // 2),
    "burnt-paint": Surface(burnt_paint),
    "cast-concrete": Surface(cast_concrete, WALL_TILE_METRES),
    "pallet-planks": Surface(pallet_planks),
    "plywood-sheets": Surface(plywood_sheets, PLY_TILE_METRES),
    "corrugated-tin": Surface(corrugated_tin),
    "roof-zinc": Surface(roof_zinc),
    "roof-rust": Surface(roof_rust),
    "tarp-weave": Surface(tarp_weave),
    "facade-tile": Surface(facade_tile, FACADE_TILE_METRES),
    "facade-paint": Surface(facade_paint, FACADE_TILE_METRES),
    "facade-precast": Surface(facade_precast, FACADE_TILE_METRES),
    "facade-concrete": Surface(facade_concrete, FACADE_TILE_METRES),
}


# --------------------------------------------------------------------------- maps and PNG


def normal_map(height: np.ndarray, metres: float = TILE_METRES) -> np.ndarray:
    """Unit tangent-space normals (x along U, y along V; V runs up the image) from a periodic height field."""
    px = metres / height.shape[0]
    dhdu = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2 * px)
    dhdv = -(np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / (2 * px)
    n = np.stack([-dhdu, -dhdv, np.ones_like(height)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def _png(path: Path, rgb8: np.ndarray) -> None:
    h, w, _ = rgb8.shape
    raw = b"".join(b"\x00" + rgb8[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def surface_maps(name: str, size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(albedo sRGB uint8, normal uint8) for one surface; deterministic per name and size."""
    surface = SURFACES[name]
    size = size or surface.size
    rng = np.random.default_rng([SEED, list(SURFACES).index(name)])
    height, linear = surface.build(size, rng)
    albedo = np.round(_linear_to_srgb(linear) * 255).astype(np.uint8)
    normal = np.round((normal_map(height, surface.metres) * 0.5 + 0.5) * 255).astype(np.uint8)
    return albedo, normal


def write_textures(out_dir: Path = OUTPUT_DIR, size: int | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in SURFACES:
        albedo, normal = surface_maps(name, size)
        for kind, image in (("albedo", albedo), ("normal", normal)):
            path = out_dir / f"{name}-{kind}.png"
            _png(path, image)
            written.append(path)
    return written


if __name__ == "__main__":
    for p in write_textures():
        print(p)
