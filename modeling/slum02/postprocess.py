"""Postprocess the merged slum02 manifest (Task 14).

Runs after ``pipeline.merge_bundles`` on the unified apply document:

* ``FrooxEngine.PBS_Metallic`` providers (``mat_material_Slum02_<name>_<8hex>``)
  become ``PBS_VertexColorMetallic`` (``vc``/``neon`` kinds) or
  ``FresnelMaterial`` (``holo`` kinds) following ``materials.MATERIALS``.
* A ``textures`` Slot carries one ``NoiseTexture`` per ``materials.NOISES``
  entry; vertex-colour materials point at ``tex-noise-<noise>`` and every holo
  points at ``tex-noise-holo``.
* Each ``*_scroll`` holo material gets two ``Panner2D`` drivers (near/far
  texture offsets) on the ``textures`` Slot; each ``ad-NN-panel`` Slot gets a
  ``Spinner`` on its ``Rotation``.
* One ``Light`` per ``layout["lights"]`` entry (Spot adds ``SpotAngle``),
  ``BoxCollider`` slots for the brief's collider list, ``TextRenderer``
  (or banner image) slots for ``layout["signs"]`` and the east-wall image mural (a textured
  ``QuadMesh`` just in front of the wall face).
* The Nova AR ad sprite sheets: a quad on every holo ad showing one frame of its
  sheet every ten seconds (``ad_sprite_slots``).

Everything added by this module uses stable keys and is skipped when already
present, so ``postprocess`` is idempotent.
"""
from __future__ import annotations

import math
import re
from typing import Any, NamedTuple

from modeling.slum02.ads import FRAME_D, HOLO_GAP, HOLO_T, THIN_D
from modeling.slum02.geometry import rotate_xyz
from modeling.slum02.layout import COLUMN_BASE_Y, _residual, _to_world
from modeling.slum02.nightlife import SETBACK as CLUB_SETBACK
from modeling.slum02.materials import MATERIALS, NOISES

# Measured on 2026-09-26 (artifacts/slum02/probe-vertex-color.json): the exporter
# copies FLOAT_COLOR/POINT values verbatim - no sRGB encode, no clamp.
VERTEX_COLOR_SPACE = "Linear"

_MATERIAL_KEY = re.compile(r"mat_material_Slum02_(.+)_[0-9a-f]{8}$")
_AD_PANEL_NAME = re.compile(r"ad-\d{2}-panel")

PBS_METALLIC = "FrooxEngine.PBS_Metallic"
VC_METALLIC = "FrooxEngine.PBS_VertexColorMetallic"
FRESNEL = "FrooxEngine.FresnelMaterial"

# The four PBS_Metallic fields carried over verbatim into the converted material.
_CARRIED_FIELDS = ("AlbedoColor", "Metallic", "Smoothness", "EmissiveColor")

_QUATERNION_DECIMALS = 8
_POSITION_DECIMALS = 3

# Group slots appended to the root children, in order.
GROUP_SLOTS = ("textures", "lights", "colliders", "signs")


def material_name(component_key: str) -> str | None:
    """Parse ``mat_material_Slum02_<name>_<8hex>`` back into the palette name."""
    match = _MATERIAL_KEY.fullmatch(component_key)
    return match.group(1) if match else None


def convert_material(component: dict[str, Any], name: str) -> dict[str, Any]:
    """Convert one exported PBS_Metallic component into its runtime material."""
    spec = MATERIALS[name]
    if spec.kind == "holo":
        emission = list(spec.emission)
        return {
            "key": component["key"],
            "type": FRESNEL,
            "fields": {
                "NearColor": [c * 0.35 for c in emission] + [0.25],
                "FarColor": [min(1.0, c * 1.2) for c in emission] + [0.85],
                "Exponent": 1.6,
                "GammaCurve": 1.0,
                "BlendMode": "Additive",
                "Sidedness": "Double",
                "ZWrite": "Off",
                "UseVertexColors": False,
                "NearTexture": "$component:tex-noise-holo",
                "FarTexture": "$component:tex-noise-holo",
                "NearTextureScale": list(spec.texture_scale),
                "FarTextureScale": list(spec.texture_scale),
            },
        }
    fields = {k: component.get("fields", {})[k] for k in _CARRIED_FIELDS if k in component.get("fields", {})}
    fields.update(
        {
            "VertexColorTarget": "Albedo",
            "VertexColorInterpolationSpace": VERTEX_COLOR_SPACE,
            "AlphaHandling": "Opaque",
            "Culling": "Back",
            "TextureScale": list(spec.texture_scale),
        }
    )
    if spec.surface:
        fields["AlbedoTexture"] = f"$component:tex-{spec.surface}-albedo"
        fields["NormalMap"] = f"$component:tex-{spec.surface}-normal"
        fields["NormalScale"] = spec.normal_scale
    elif spec.noise:
        fields["AlbedoTexture"] = f"$component:tex-noise-{spec.noise}"
    return {"key": component["key"], "type": VC_METALLIC, "fields": fields}


SURFACE_TEXTURE_DIR = "textures-v1"   # relative to the unified manifest (content/slum02)

# East-wall mural: worlds/images/inagaki.webp converted to PNG (1774 x 887, 2:1).
# The wall face is at x = 9.2 (formwork fins reach 9.195); the full-height
# pilasters at z = +-8 leave +-7.7 m clear, and the centre stubs end at 1.7 m.
MURAL_KEY = "tex-east-wall-mural"
MURAL_TEXTURE = f"{SURFACE_TEXTURE_DIR}/east-wall-mural.png"
MURAL_SIZE = (15.0, 7.5)
MURAL_POSITION = (9.18, 4.95, 0.0)


def surface_texture_slots(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """One StaticTexture2D Slot per baked ground-surface map, and its texture asset.

    Each texture gets its own Slot (several same-type providers on one Slot would have no
    immutable identity: the URL moves to resdb when the world is saved).
    """
    slots = []
    for surface in sorted({spec.surface for spec in MATERIALS.values() if spec.surface}):
        for kind in ("albedo", "normal"):
            key = f"tex-{surface}-{kind}"
            manifest.setdefault("assets", {})[key] = {"kind": "texture", "source": f"{SURFACE_TEXTURE_DIR}/{surface}-{kind}.png"}
            slots.append({
                "slot": {"key": f"texslot-{surface}-{kind}", "name": f"Slum02_Surface_{surface}_{kind}",
                         "position": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
                "components": [{
                    "key": key,
                    "type": "FrooxEngine.StaticTexture2D",
                    "fields": {"URL": f"$asset:{key}", "IsNormalMap": kind == "normal",
                               "WrapModeU": "Repeat", "WrapModeV": "Repeat",
                               "FilterMode": "Anisotropic", "AnisotropicLevel": 8, "MipMaps": True},
                }],
            })
    return slots


def _noise_component(name: str) -> dict[str, Any]:
    n = NOISES[name]
    return {
        "key": f"tex-noise-{name}",
        "type": "FrooxEngine.NoiseTexture",
        # Six same-type components share the textures Slot; the seed is the
        # immutable per-noise distinction the validator asks for.
        "identityFields": ["Seed"],
        "fields": {
            "Size": [n.size, n.size],
            "Seed": n.seed,
            "Monochrome": True,
            "MonochromeMin": [n.low, n.low, n.low, 1.0],
            "MonochromeMax": [n.high, n.high, n.high, 1.0],
            "Bias": n.bias,
            "Gain": n.gain,
            "FilterMode": "Anisotropic",
            "WrapModeU": "Repeat",
            "WrapModeV": "Repeat",
            "Mipmaps": True,
        },
    }


def texture_slot() -> dict[str, Any]:
    """The ``textures`` Slot carrying every engine-side NoiseTexture."""
    return {
        "slot": {"key": "textures", "name": "Slum02_Textures",
                 "position": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
        "components": [_noise_component(name) for name in NOISES],
    }


def _yaw_quaternion(degrees: float) -> list[float]:
    """Y-axis quaternion for a yaw in degrees (layout's convention)."""
    half = math.radians(degrees) / 2.0
    return [0.0, round(math.sin(half), _QUATERNION_DECIMALS), 0.0,
            round(math.cos(half), _QUATERNION_DECIMALS)]


def _yaw(x: float, z: float, degrees: float) -> tuple[float, float]:
    """Rotate a local XZ offset into world by a yaw in degrees (layout._yaw)."""
    a = math.radians(degrees)
    return x * math.cos(a) + z * math.sin(a), -x * math.sin(a) + z * math.cos(a)


def _euler_quaternion(rotation_deg: list[float]) -> list[float]:
    """Quaternion of ``geometry.rotate_xyz`` (X, then Y, then Z about the world axes), in degrees."""
    qx, qy, qz = ([math.sin(math.radians(a) / 2) * (k == i) for k in range(3)] + [math.cos(math.radians(a) / 2)]
                  for i, a in enumerate(rotation_deg))

    def mul(a: list[float], b: list[float]) -> list[float]:
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]

    return [round(c, _QUATERNION_DECIMALS) for c in mul(qz, mul(qy, qx))]


def _direction_quaternion(d: tuple[float, float, float]) -> list[float]:
    """Quaternion rotating local +Y onto the normalised direction ``d``."""
    x, y, z = d
    cos_a = max(-1.0, min(1.0, y))
    if cos_a > 1.0 - 1e-9:
        return [0.0, 0.0, 0.0, 1.0]
    ax, ay, az = z, 0.0, -x  # +Y x d
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm < 1e-9:  # d ~ -Y: flip about X
        return [1.0, 0.0, 0.0, 0.0]
    s = math.sqrt((1.0 - cos_a) / 2.0) / norm
    return [round(ax * s, _QUATERNION_DECIMALS), round(ay * s, _QUATERNION_DECIMALS),
            round(az * s, _QUATERNION_DECIMALS), round(math.sqrt((1.0 + cos_a) / 2.0), _QUATERNION_DECIMALS)]


def _box_collider(key: str, size: list[float]) -> dict[str, Any]:
    return {
        "key": key,
        "type": "FrooxEngine.BoxCollider",
        "fields": {"Enabled": True, "Type": "Static", "CharacterCollider": True,
                   "Offset": [0.0, 0.0, 0.0], "Size": size},
    }


def light_slots(layout: dict[str, Any]) -> list[dict[str, Any]]:
    """One ``FrooxEngine.Light`` Slot per ``layout["lights"]`` entry."""
    slots: list[dict[str, Any]] = []
    for l in layout["lights"]:
        fields: dict[str, Any] = {
            "LightType": l["type"],
            "Intensity": l["intensity"],
            "Color": list(l["color"]),
            "Range": l["range"],
            "ShadowType": l["shadow"],
        }
        if l["type"] == "Spot":
            fields["SpotAngle"] = l["spot_angle"]
        number = l["id"].removeprefix("light-")
        slots.append({
            "slot": {"key": l["id"], "name": f"Light {number}",
                     "position": list(l["position"]), "rotation": list(l["rotation"]),
                     "scale": [1, 1, 1]},
            "components": [{"key": f"{l['id']}-light", "type": "FrooxEngine.Light", "fields": fields}],
        })
    return slots


def _static_box(key: str, name: str, center: list[float], size: list[float],
                rotation_deg: float = 0.0, quaternion: list[float] | None = None) -> dict[str, Any]:
    return {
        "slot": {"key": key, "name": name,
                 "position": [round(c, _POSITION_DECIMALS) for c in center],
                 "rotation": quaternion or _yaw_quaternion(rotation_deg), "scale": [1, 1, 1]},
        "components": [_box_collider(f"{key}-box", size)],
    }


# Plaza machinery collider boxes in machine-local coordinates (the machine built upright at the
# origin; centre offset and box extents). The layout pose moves box and machine together.
MACHINE_COLLIDERS: dict[str, tuple[list[float], list[float]]] = {
    # press: bed, uprights, crown and flywheel guard from the bed bottom (y 0.47) up; the open
    # control door and the hanging hose stick out past it
    "press": ([0.2, 3.22, 0.03], [3.6, 5.5, 2.15]),
    # conveyor: rails x -3..3.3, motor/gearbox to z 1.4, belt low over collapsed end
    "conveyor": ([0.15, 0.55, 0.4], [6.3, 1.15, 2.0]),
    # tank (built on the street surface): shell, saddles, heads and nozzle; the leaning ladder,
    # the cover lying beside it and the riser pipe stay outside
    "tank": ([-0.04, 1.02, 0.12], [1.8, 1.9, 4.75]),
}

# Burnt car: body 4.2 x 1.8 plus bumper/plate and wheel hubs.
CAR_COLLIDER = ([0.0, 0.75, 0.0], [4.4, 1.5, 2.0])

# Stall counter: plywood top at 0.9 m on stacked crates, on the lane side.
STALL_COUNTER_HEIGHT = 0.9


def collider_slots(layout: dict[str, Any]) -> list[dict[str, Any]]:
    """Static CharacterCollider boxes for the brief's collider list."""
    slots: list[dict[str, Any]] = [
        _static_box("collider-ground", "Ground Collider", [0.0, 0.0, 0.0], [80.0, 0.2, 80.0]),
    ]
    # Layout footprints/sizes are extents along world X/Z before the residual yaw (the generators
    # swap their local axes for side-facing fronts), so the boxes turn by the residual only.
    for t in layout["towers"]:
        slots.append(_static_box(
            f"collider-{t['id']}", f"{t['id']} Collider",
            [t["center"][0], t["height"] / 2.0, t["center"][1]],
            [t["footprint"][0], t["height"], t["footprint"][1]], _residual(t["rotation"])))
    wall = layout["east_wall"]
    slots.append(_static_box(
        "collider-east-wall", "East Wall Collider",
        [wall["center"][0], wall["size"][1] / 2.0, wall["center"][2]], list(wall["size"])))
    for c in layout["clubs"]:
        # The ground-floor shopfront is recessed under the upper floors: the box stops at it.
        sx, sz = c["size"]
        axis, sign = (0, -1.0) if c["front"] == "-x" else (0, 1.0) if c["front"] == "+x" else \
            (1, -1.0) if c["front"] == "-z" else (1, 1.0)
        size, shift = [sx, sz], [0.0, 0.0]
        size[axis] -= CLUB_SETBACK
        shift[axis] = -sign * CLUB_SETBACK / 2
        wx, wz = _to_world(c, shift[0], shift[1])
        slots.append(_static_box(
            f"collider-{c['id']}", f"{c['id']} Collider",
            [wx, c["height"] / 2.0, wz], [size[0], c["height"], size[1]], _residual(c["rotation"])))
    for s in layout["stalls"]:
        # Counter box in stall-local coords: plywood top + crates on the lane side.
        w, d = s["size"]
        local = (0.0, STALL_COUNTER_HEIGHT / 2.0, d / 2 - 0.2 - 0.26)
        ox, oz = _yaw(local[0], local[2], s["rotation"])
        slots.append(_static_box(
            f"collider-{s['id']}", f"{s['id']} Counter Collider",
            [s["center"][0] + ox, local[1], s["center"][1] + oz],
            [w - 0.55, STALL_COUNTER_HEIGHT, 0.6], s["rotation"]))
    for s in layout["shacks"]:
        slots.append(_static_box(
            f"collider-{s['id']}", f"{s['id']} Collider",
            [s["center"][0], s["height"] / 2.0, s["center"][1]],
            [s["size"][0], s["height"], s["size"][1]], _residual(s["rotation"])))
    feats = layout["plaza_features"]
    for m in feats["machines"]:
        kind = m["kind"]
        local, size = MACHINE_COLLIDERS[kind]
        rx, ry, rz = (math.radians(a) for a in m["rotation"])
        center = [c + p for c, p in zip(rotate_xyz(local, rx, ry, rz), m["position"])]
        slots.append(_static_box(
            f"collider-plaza-{kind}", f"Plaza {kind.capitalize()} Collider",
            center, size, quaternion=_euler_quaternion(m["rotation"])))
    cx, cz, cyaw = feats["car"]
    (lx, ly, lz), size = CAR_COLLIDER
    ox, oz = _yaw(lx, lz, cyaw)
    slots.append(_static_box(
        "collider-plaza-car", "Plaza Car Collider", [cx + ox, ly, cz + oz], size, cyaw))
    # Columns tilt towards their layout heading (up to resting on a tower); the box follows the shaft.
    base_y = COLUMN_BASE_Y
    for k, (x, z, tilt_deg, height, heading_deg) in enumerate(feats["columns"]):
        broken = k == 4
        shaft = height * 0.5 if broken else height - base_y
        t, h = math.radians(tilt_deg), math.radians(heading_deg)
        d = (math.cos(h) * math.sin(t), math.cos(t), math.sin(h) * math.sin(t))
        mid = (x + d[0] * shaft / 2.0, base_y + d[1] * shaft / 2.0, z + d[2] * shaft / 2.0)
        slots.append({
            "slot": {"key": f"collider-column-{k + 1:02d}", "name": f"Column {k + 1:02d} Collider",
                     "position": [round(c, _POSITION_DECIMALS) for c in mid],
                     "rotation": _direction_quaternion(d), "scale": [1, 1, 1]},
            "components": [_box_collider(f"collider-column-{k + 1:02d}-box", [0.55, shaft + 0.3, 0.55])],
        })
    return slots


def banner_asset(banner: str) -> str:
    """Asset key (also the PNG stem in ``SURFACE_TEXTURE_DIR``) of a sign banner image."""
    return "sign-" + banner.replace("_", "-")


SIGN_BANNER_DEPTH = 0.018       # banner quad this far behind the sign anchor: 2 mm off the board face


def sign_slots(layout: dict[str, Any], manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """TextRenderer slots for ``layout["signs"]``; a sign with a ``banner`` shows that image instead,
    on an unlit quad. Stall banners fit the existing board without changing their source aspect;
    club banners fill the board sized by nightlife, behind its neon edge tube."""
    slots: list[dict[str, Any]] = []
    for s in layout["signs"]:
        number = s["id"].removeprefix("sign-")
        if "banner" not in s:
            slots.append({
                "slot": {"key": s["id"], "name": f"Sign {number}",
                         "position": list(s["position"]), "rotation": _yaw_quaternion(s["rotation"]),
                         "scale": [1, 1, 1]},
                "components": [{
                    "key": f"sign-text-{number}",
                    "type": "FrooxEngine.TextRenderer",
                    "fields": {
                        "Text": s["text"],
                        "Size": s["size"],
                        "Color": list(s["color"]),
                        "HorizontalAlign": "Center",
                        "VerticalAlign": "Middle",
                    },
                }],
            })
            continue
        asset = banner_asset(s["banner"])
        manifest.setdefault("assets", {})[asset] = {"kind": "texture", "source": f"{SURFACE_TEXTURE_DIR}/{asset}.png"}
        # Stall anchors already sit 1 cm in front of the board; club anchors need the inset.
        bh = s["bannerWidth"] / s["aspect"] if "bannerWidth" in s else s["size"] + 0.35
        depth = SIGN_BANNER_DEPTH if s["target"].startswith("club-") else 0.0
        dx, dz = _yaw(0.0, -depth, s["rotation"])
        x, y, z = s["position"]
        key = s["id"]
        slots.append({
            # A QuadMesh shows its face towards its local -Z: turn half round from the sign's facing.
            "slot": {"key": key, "name": f"Sign {number}",
                     "position": [round(x + dx, _POSITION_DECIMALS + 1), y, round(z + dz, _POSITION_DECIMALS + 1)],
                     "rotation": _yaw_quaternion(s["rotation"] + 180.0), "scale": [1, 1, 1]},
            "components": [
                *([{"key": f"root-{key}", "type": "FrooxEngine.ObjectRoot"}] if s.get("itemRoot") else []),
                # Preserve the former text component and its contents, but stop rendering it.
                *([{"key": f"sign-text-{number}", "type": "FrooxEngine.TextRenderer",
                    "fields": {"Enabled": False}}] if s.get("retainText") else []),
                {"key": f"tex-{key}", "type": "FrooxEngine.StaticTexture2D",
                 "fields": {"URL": f"$asset:{asset}", "WrapModeU": "Clamp", "WrapModeV": "Clamp",
                            "FilterMode": "Anisotropic", "AnisotropicLevel": 8, "MipMaps": True,
                            **({"PreferredProfile": "sRGB"} if "bannerWidth" in s or s.get("bannerFrames") else {})}},
                {"key": f"mat-{key}", "type": "FrooxEngine.UnlitMaterial",
                 "fields": {"Texture": f"$component:tex-{key}", "TintColor": [1.0, 1.0, 1.0, 1.0],
                            "BlendMode": "Opaque", "Sidedness": "Front"}},
                {"key": f"mesh-{key}", "type": "FrooxEngine.QuadMesh",
                 "fields": {"Size": [round(bh * s["aspect"], 4), round(bh, 4)], "UVScale": [1.0, 1.0],
                            "UVOffset": [0.0, 0.0], "ScaleUVWithSize": False, "DualSided": False}},
                {"key": f"renderer-{key}", "type": "FrooxEngine.MeshRenderer",
                 "fields": {"Mesh": f"$component:mesh-{key}", "Materials": [f"$component:mat-{key}"],
                            "ShadowCastMode": "Off"}},
                *([
                    {"key": f"atlas-{key}", "type": "FrooxEngine.AtlasInfo",
                     "fields": {"GridSize": [s["bannerFrames"], 1], "GridFrames": s["bannerFrames"]}},
                    {"key": f"animator-{key}", "type": "FrooxEngine.UVAtlasAnimator",
                     "fields": {"AtlasInfo": f"$component:atlas-{key}",
                                "ScaleField": f"$member:mat-{key}.TextureScale",
                                "OffsetField": f"$member:mat-{key}.TextureOffset"}},
                    {"key": f"clock-{key}", "type": "FrooxEngine.TimeIntDriver",
                     "fields": {"Scale": 1.0 / s["bannerSeconds"], "Repeat": s["bannerFrames"],
                                "PingPong": False, "Target": f"$member:animator-{key}.Frame"}},
                ] if s.get("bannerFrames") else []),
            ],
        })
    return slots


def mural_slots(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """The east-wall mural Slot, and its texture asset.

    One alpha-blended quad facing the plaza (-X). It casts no shadow, so the
    floodlight does not paint a copy of it onto the wall just behind.
    """
    manifest.setdefault("assets", {})[MURAL_KEY] = {"kind": "texture", "source": MURAL_TEXTURE}
    return [{
        "slot": {"key": "east-wall-mural", "name": "Slum02_EastWallMural",
                 "position": list(MURAL_POSITION), "rotation": _yaw_quaternion(90.0), "scale": [1, 1, 1]},
        "components": [
            {"key": "east-wall-mural-root", "type": "FrooxEngine.ObjectRoot"},
            {"key": MURAL_KEY, "type": "FrooxEngine.StaticTexture2D",
             "fields": {"URL": f"$asset:{MURAL_KEY}", "WrapModeU": "Clamp", "WrapModeV": "Clamp",
                        "FilterMode": "Anisotropic", "AnisotropicLevel": 8, "MipMaps": True}},
            {"key": "mat-east-wall-mural", "type": "FrooxEngine.PBS_Metallic",
             "fields": {"AlbedoTexture": f"$component:{MURAL_KEY}", "BlendMode": "Alpha",
                        "Metallic": 0.0, "Smoothness": 0.3}},
            {"key": "mesh-east-wall-mural", "type": "FrooxEngine.QuadMesh",
             "fields": {"Size": list(MURAL_SIZE)}},
            {"key": "renderer-east-wall-mural", "type": "FrooxEngine.MeshRenderer",
             "fields": {"Mesh": "$component:mesh-east-wall-mural", "Materials": ["$component:mat-east-wall-mural"],
                        "ShadowCastMode": "Off"}},
        ],
    }]


# Nova AR ad sprite sheets on every holo ad: docs_draft/images/nova/creative/nova_sprite_NN.png
# (written to textures-v1 by ``modeling.slum02.ad_sprites``), ten 512 x 256 frames in a 2 x 5 grid
# read left to right from the top row, a new frame every ten seconds. The ads take the 24 sheets in
# layout order; the six ads past the 24th reuse sheets 01-06 with the frames shifted by
# ``AD_SPRITE_ROLL`` (``-r5`` files), so a reused sheet never shows what its first ad shows. Each ad
# has its own ``ad-NN-sprite`` Slot under its holo Slot (the panel Slot for spinning floats, so the
# Spinner carries it round) with the texture, material and timed atlas animation, and a quad across
# the full 2:1 canvas in front of the holo face; floats also get one behind the frame, so they read
# unmirrored from both sides. The street ads over the two club entrances show the clubs' own
# creative instead (``AD_SPRITE_CLUBS``: docs_draft/images/nova/creative/dollhouse0N.png, four 2:1
# frames in a 2 x 2 grid), on the same clock.
AD_SPRITE_SHEETS = 24
AD_SPRITE_GRID = (2, 5)
AD_SPRITE_FRAMES = 10
AD_SPRITE_SECONDS = 10.0                    # per frame
AD_SPRITE_ASPECT = 2.0                      # frame width / height
AD_SPRITE_ROLL = 5                          # frame shift of a reused sheet
AD_SPRITE_GAP = 0.004                       # quad clearance off the holo face / the frame back
AD_SPRITE_CLUBS = {"club-01": "dollhouse01", "club-02": "dollhouse02"}   # mount -> creative
CLUB_SPRITE_GRID = (2, 2)
CLUB_SPRITE_FRAMES = 4


class AdSprite(NamedTuple):
    asset: str                  # asset key, also the PNG stem in ``SURFACE_TEXTURE_DIR``
    source: str                 # PNG stem in the delivered creative folder
    shift: int                  # frame k shows source frame k + shift
    grid: tuple[int, int]
    frames: int


def ad_sprite(index: int, spec: dict[str, Any]) -> AdSprite:
    """The sprite sheet of the ``index``-th ad (0-based, layout order)."""
    creative = AD_SPRITE_CLUBS.get(spec.get("mount", ""))
    if creative:
        return AdSprite(f"ad-sprite-{creative}", creative, 0, CLUB_SPRITE_GRID, CLUB_SPRITE_FRAMES)
    sheet, shift = index % AD_SPRITE_SHEETS + 1, index // AD_SPRITE_SHEETS * AD_SPRITE_ROLL % AD_SPRITE_FRAMES
    return AdSprite(f"ad-sprite-nova-{sheet:02d}" + (f"-r{shift}" if shift else ""), f"nova_sprite_{sheet:02d}",
                    shift, AD_SPRITE_GRID, AD_SPRITE_FRAMES)


def ad_sprite_slots(manifest: dict[str, Any], layout: dict[str, Any]) -> None:
    """Add each ad's sprite Slot (texture, material, atlas animation, quads) under its holo Slot.
    Ads missing from the manifest are skipped."""
    for index, spec in enumerate(layout["ads"]):
        ad_id = spec["id"]
        name = f"{ad_id}-panel" if spec["anim"] == "spin" else ad_id
        node = next((n for n in _walk(manifest) if n.get("slot", {}).get("name") == name), None)
        if node is None:
            continue
        sprite = ad_sprite(index, spec)
        asset = sprite.asset
        key = f"{ad_id}-sprite"
        # An existing holder keeps its actual sheet; layout order must not add
        # unrelated legacy images (or resurrect a retired path) during staging.
        if not any(c.get("slot", {}).get("key") == key for c in node.get("children", [])):
            manifest.setdefault("assets", {})[asset] = {"kind": "texture", "source": f"{SURFACE_TEXTURE_DIR}/{asset}.png"}
        holder = _ensure_child(node, {
            "slot": {"key": key, "name": f"{ad_id} Sprite",
                     "position": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
            "components": [
                {"key": f"tex-{key}", "type": "FrooxEngine.StaticTexture2D",
                 "fields": {"URL": f"$asset:{asset}", "WrapModeU": "Clamp", "WrapModeV": "Clamp",
                            "FilterMode": "Anisotropic", "AnisotropicLevel": 8, "MipMaps": True}},
                # Additive like the holo faces: the dark backgrounds of the frames let the night through.
                # TextureScale / TextureOffset are driven by the animator, so they are not declared.
                {"key": f"mat-{key}", "type": "FrooxEngine.UnlitMaterial",
                 "fields": {"Texture": f"$component:tex-{key}", "TintColor": [1.0, 1.0, 1.0, 1.0],
                            "BlendMode": "Additive", "Sidedness": "Front", "ZWrite": "Off"}},
                {"key": f"atlas-{key}", "type": "FrooxEngine.AtlasInfo",
                 "fields": {"GridSize": list(sprite.grid), "GridFrames": sprite.frames}},
                {"key": f"animator-{key}", "type": "FrooxEngine.UVAtlasAnimator",
                 "fields": {"AtlasInfo": f"$component:atlas-{key}",
                            "ScaleField": f"$member:mat-{key}.TextureScale",
                            "OffsetField": f"$member:mat-{key}.TextureOffset"}},
                {"key": f"clock-{key}", "type": "FrooxEngine.TimeIntDriver",
                 "fields": {"Scale": 1.0 / AD_SPRITE_SECONDS, "Repeat": sprite.frames, "PingPong": False,
                            "Target": f"$member:animator-{key}.Frame"}},
            ],
        })
        w, h = spec["size"]
        qw = min(w, h * AD_SPRITE_ASPECT)
        if spec["kind"] == "float":
            sides = (("front", THIN_D / 2 + HOLO_GAP + HOLO_T + AD_SPRITE_GAP, 180.0),
                     ("back", -THIN_D / 2 - AD_SPRITE_GAP, 0.0))
        else:                       # wall and street ads face away from the wall only
            sides = (("front", FRAME_D / 2 + HOLO_GAP + HOLO_T + AD_SPRITE_GAP, 180.0),)
        # A QuadMesh shows its face towards its local -Z: the front quad turns half round from the
        # panel's facing (local +Z at the spec yaw), the back quad keeps the yaw.
        for side, depth, turn in sides:
            x, z = _yaw(0.0, depth, spec["rotation"])
            quad = f"{key}-{side}"
            _ensure_child(holder, {
                "slot": {"key": quad, "name": f"{ad_id} Sprite {side}",
                         "position": [round(x, _POSITION_DECIMALS + 1), 0.0, round(z, _POSITION_DECIMALS + 1)],
                         "rotation": _yaw_quaternion(spec["rotation"] + turn), "scale": [1, 1, 1]},
                "components": [
                    {"key": f"mesh-{quad}", "type": "FrooxEngine.QuadMesh",
                     "fields": {"Size": [round(qw, 4), round(qw / AD_SPRITE_ASPECT, 4)], "UVScale": [1.0, 1.0],
                                "UVOffset": [0.0, 0.0], "ScaleUVWithSize": False, "DualSided": False}},
                    {"key": f"renderer-{quad}", "type": "FrooxEngine.MeshRenderer",
                     "fields": {"Mesh": f"$component:mesh-{quad}", "Materials": [f"$component:mat-{key}"],
                                "ShadowCastMode": "Off"}},
                ],
            })

    # Explicit migration config only: retain every legacy declaration while staging
    # the native layers. No shared settings, registry or source files are written.
    from modeling.slum02.ar_runtime import extend_configured_manifest
    extended = extend_configured_manifest(manifest, layout)
    if extended is not manifest:
        manifest.clear()
        manifest.update(extended)


def _walk(node: dict[str, Any]):
    yield node
    for child in node.get("children", []):
        yield from _walk(child)


def _find_node(manifest: dict[str, Any], slot_key: str) -> dict[str, Any] | None:
    for node in _walk(manifest):
        if node.get("slot", {}).get("key") == slot_key:
            return node
    return None


def _ensure_group(manifest: dict[str, Any], key: str, name: str) -> dict[str, Any]:
    """Return the root-level group Slot ``key``, creating it once."""
    for child in manifest.get("children", []):
        if child.get("slot", {}).get("key") == key:
            return child
    node = {"slot": {"key": key, "name": name,
                     "position": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
            "children": []}
    manifest.setdefault("children", []).append(node)
    return node


def _ensure_child(group: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    key = node["slot"]["key"]
    for child in group.setdefault("children", []):
        if child.get("slot", {}).get("key") == key:
            return child
    group["children"].append(node)
    return node


def _ensure_component(node: dict[str, Any], component: dict[str, Any]) -> None:
    components = node.setdefault("components", [])
    if not any(c.get("key") == component["key"] for c in components):
        components.append(component)


def _convert_materials(manifest: dict[str, Any]) -> None:
    for node in _walk(manifest):
        components = node.get("components")
        if not components:
            continue
        for i, component in enumerate(components):
            if component.get("type") != PBS_METALLIC:
                continue
            name = material_name(str(component.get("key", "")))
            if name is None:
                continue
            components[i] = convert_material(component, name)


def drive_components(manifest: dict[str, Any], layout: dict[str, Any]) -> None:
    """Add Panner2D drivers for scroll holo materials and Spinners on ad panels.

    Mutates ``manifest`` in place. Panners live on the ``textures`` Slot (two
    per scroll material: ``NearTextureOffset`` at [0, 0.35] and
    ``FarTextureOffset`` at [0, 0.2]); spinners are added to each exporter
    child Slot named ``ad-NN-panel`` driving ``Rotation`` at [0, 30, 0].
    """
    scroll_keys: list[str] = []
    panel_slots: list[dict[str, Any]] = []
    for node in _walk(manifest):
        if _AD_PANEL_NAME.fullmatch(str(node.get("slot", {}).get("name", ""))):
            panel_slots.append(node)
        for component in node.get("components", []):
            name = material_name(str(component.get("key", "")))
            if name and name.endswith("_scroll") and name in MATERIALS:
                key = component["key"]
                if key not in scroll_keys:
                    scroll_keys.append(key)
    textures = _find_node(manifest, "textures")
    if textures is None:
        textures = texture_slot()
        manifest.setdefault("children", []).append(textures)
    for key in scroll_keys:
        for suffix, member, speed in (("near", "NearTextureOffset", [0.0, 0.35]),
                                       ("far", "FarTextureOffset", [0.0, 0.2])):
            _ensure_component(textures, {
                "key": f"panner-{key}-{suffix}",
                "type": "FrooxEngine.Panner2D",
                # Same-type drivers share the textures Slot; the driven member is
                # the immutable distinction the validator asks for.
                "identityFields": ["_target"],
                "fields": {"_target": f"$member:{key}.{member}", "_speed": speed, "_repeat": [1.0, 1.0]},
            })
    for node in panel_slots:
        slot_key = node["slot"]["key"]
        _ensure_component(node, {
            "key": f"spinner-{slot_key}",
            "type": "FrooxEngine.Spinner",
            "fields": {"_target": f"$slot-member:{slot_key}.Rotation", "_speed": [0.0, 30.0, 0.0]},
        })
        # The Spinner owns Rotation at runtime; keep it out of managed fields so
        # re-apply does not fight the driver (live verified on Reso_6B34: without
        # this, each apply rewrote the four panel rotations and never converged
        # to zero writes).
        node["slot"]["managedFields"] = ["position", "scale"]


def postprocess(manifest: dict[str, Any], layout: dict[str, Any]) -> dict[str, Any]:
    """Convert materials and add textures, drives, lights, colliders and signs."""
    _convert_materials(manifest)
    textures = _ensure_group(manifest, "textures", "Slum02_Textures")
    for name in NOISES:
        _ensure_component(textures, _noise_component(name))
    for node in surface_texture_slots(manifest):
        _ensure_child(textures, node)
    drive_components(manifest, layout)
    lights = _ensure_group(manifest, "lights", "Slum02_Lights")
    for node in light_slots(layout):
        _ensure_child(lights, node)
    colliders = _ensure_group(manifest, "colliders", "Slum02_Colliders")
    for node in collider_slots(layout):
        _ensure_child(colliders, node)
    signs = _ensure_group(manifest, "signs", "Slum02_Signs")
    for node in sign_slots(layout, manifest) + mural_slots(manifest):
        _ensure_child(signs, node)
    ad_sprite_slots(manifest, layout)
    return manifest
