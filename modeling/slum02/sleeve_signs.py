"""Replace embedded tower neon strips with fitted, double-sided delivered sleeve signs.

The delivered PNGs contain a left and right design, used on opposite faces without
resampling. Original tower mesh files remain intact; only the three old sign boxes
are removed from copied meshes. Mounting arms and every other triangle are retained.
Run from the project directory with ``uv run python -m modeling.slum02.sleeve_signs``.
The generated apply file is a scoped patch using the shared slum02 state: never use
``--prune`` with it. The main slum02 manifest also retains these sign declarations.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from modeling.slum02 import geometry as g
from modeling.slum02.towers import build_tower

PROJECT = Path(__file__).resolve().parents[2]
CONTENT = PROJECT / "content/slum02"
DELIVERY = PROJECT.parents[1] / "docs_draft/images/nova/tatekan"
OUTPUT = CONTENT / "sleeve-signs-v1"
FILENAMES = (
    "12_samurais_loan_redone.png", "13_silver_rescue_redone.png", "14_talisman.png",
    "15_rikutoin_exorcism_redone.png", "16_machina_legal_redone.png", "17_fake.png",
    "18_nuro_kids.png", "19_fortress.png", "20_jugondo.png",
)
OLD_PARTS = ("neon-strip-back", "neon-strip-face--1", "neon-strip-face-1")
# Metres along the owning facade's outward normal. Keep height, yaw and image size.
# Wall trim reaches 0.20 m; fins near 16/18/19 reach 0.35 m, and the stair next
# to 20 reaches 1.18 m. Leave a small clearance beyond those observed extents.
# 15 must also clear the adjacent tower-10 facade. 18 slides along its wall to
# avoid bridge-02 instead of using an unnecessarily long outward bracket.
STANDOFF_METERS = {12: 0.35, 13: 0.35, 14: 0.35, 15: 1.15, 16: 0.50,
                   17: 0.35, 18: 0.50, 19: 0.50, 20: 1.30}
LATERAL_METERS = {18: 2.10}


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def walk(node: dict):
    yield node
    for child in node.get("children", []):
        yield from walk(child)


def position_key(p) -> tuple:
    return tuple(round(float(v), 4) for v in p)


def without_old_sign(mesh: dict, parts: list) -> tuple[dict, dict]:
    """Remove exact corner-matched triangles, never an approximate spatial region."""
    corners = {p.name: {position_key(v) for v in p.vertices} for p in parts if p.name in OLD_PARTS}
    assert set(corners) == set(OLD_PARTS)
    vertices = mesh["vertices"]
    positions = [position_key(v["position"][a] for a in "xyz") for v in vertices]
    removed = Counter()
    result = copy.deepcopy(mesh)
    expected_retained = []
    for source, target in zip(mesh["submeshes"], result["submeshes"], strict=True):
        assert source["$type"] == "trianglesFlat"
        kept = []
        indices = source["vertexIndices"]
        for i in range(0, len(indices), 3):
            tri = indices[i:i + 3]
            hits = [name for name, pts in corners.items() if all(positions[k] in pts for k in tri)]
            assert len(hits) <= 1
            if hits:
                removed[hits[0]] += 1
            else:
                kept.extend(tri)
        target["vertexIndices"] = kept
        expected_retained.append(kept)
    assert removed == Counter({name: 12 for name in OLD_PARTS}), removed
    used = sorted({i for sm in result["submeshes"] for i in sm["vertexIndices"]})
    remap = {old: new for new, old in enumerate(used)}
    result["vertices"] = [vertices[i] for i in used]
    for sm, original_indices in zip(result["submeshes"], expected_retained, strict=True):
        sm["vertexIndices"] = [remap[i] for i in original_indices]
        # Unrelated vertex attributes, triangle ordering and material indices must survive.
        assert all(result["vertices"][new] == vertices[old]
                   for new, old in zip(sm["vertexIndices"], original_indices, strict=True))
    return result, dict(removed)


def sign_mesh(width: float, height: float, image_width: int, half: int,
              standoff: float = 0.0, lateral: float = 0.0) -> dict:
    vertices, groups = [], [[], []]

    def quad(points, normal, uvs, group):
        start = len(vertices)
        for p, uv in zip(points, uvs, strict=True):
            vertices.append({"position": dict(zip("xyz", p)), "normal": dict(zip("xyz", normal)),
                             "uvs": [{"$type": "2D", "uv": dict(zip("xy", uv))}]})
        groups[group].extend(start + i for i in (0, 1, 2, 0, 2, 3))

    box = g.box("housing", (0, 0, 0), (width, height, 0.16), "frame")
    for face in box.faces:
        points = [box.vertices[i] for i in face]
        ab = [points[1][i] - points[0][i] for i in range(3)]
        ac = [points[2][i] - points[0][i] for i in range(3)]
        n = [ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0]]
        length = math.sqrt(sum(x*x for x in n))
        quad(points, [x / length for x in n], [(0, 0), (0, 1), (1, 1), (1, 0)], 0)
    x, y = width / 2, height / 2
    # One center gutter pixel is omitted; both designs retain their original pixels.
    for side, low, high in ((-1, 0, half / image_width), (1, (image_width-half) / image_width, 1)):
        points = [(-side*x, -y, side*0.081), (-side*x, y, side*0.081),
                  (side*x, y, side*0.081), (side*x, -y, side*0.081)]
        # The -Z face reads left-to-right from -X to +X; reverse the +Z face.
        points.reverse()
        quad(points, [0, 0, side], [(low, 0), (low, 1), (high, 1), (high, 0)], 1)
    # Extend the existing 0.30 m facade arms to the translated housing. For a
    # lateral move, the diagonal ends outside the image's inner edge; only the
    # depth-centred stub enters the housing, so neither image can be covered.
    if standoff > 0.22:
        length = standoff - 0.22
        cx = -width / 2 + 0.17 - standoff / 2
        for y_arm in (-height * 0.3, height * 0.3):
            arms = [g.box("extension", (cx, y_arm, 0), (length, 0.05, 0.05), "frame")]
            if lateral:
                arms = [g.beam("extension", (-width/2 + 0.28 - standoff, y_arm, -lateral),
                               (-width/2 - 0.06, y_arm, 0), 0.05, 0.05, "frame"),
                        g.box("stub", (-width/2, y_arm, 0), (0.16, 0.05, 0.05), "frame")]
            for arm in arms:
                for face in arm.faces:
                    points = [arm.vertices[i] for i in face]
                    ab = [points[1][i] - points[0][i] for i in range(3)]
                    ac = [points[2][i] - points[0][i] for i in range(3)]
                    n = [ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0]]
                    size = math.sqrt(sum(v*v for v in n))
                    quad(points, [v / size for v in n], [(0, 0), (0, 1), (1, 1), (1, 0)], 0)
    # Cross products must agree with the explicit outward normals on every triangle.
    for indices in groups:
        for i in range(0, len(indices), 3):
            a, b, c = [vertices[k] for k in indices[i:i+3]]
            ab = [b["position"][k]-a["position"][k] for k in "xyz"]
            ac = [c["position"][k]-a["position"][k] for k in "xyz"]
            cross = [ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0]]
            assert sum(cross[j]*a["normal"][k] for j,k in enumerate("xyz")) > 0
    return {"vertices": vertices, "submeshes": [{"$type": "trianglesFlat", "vertexIndices": v} for v in groups]}


def prepare() -> dict:
    manifest_path = CONTENT / "slum02.json"
    manifest = json.loads(manifest_path.read_text())
    state = json.loads((PROJECT / ".resoloop/slum02/state/slum02.json").read_text())
    layout = json.loads((CONTENT / "layout.json").read_text())
    previous_path = OUTPUT / "preparation.json"
    previous = ({entry["tower"]: entry for entry in json.loads(previous_path.read_text())["signs"]}
                if previous_path.exists() else {})
    candidates = []
    for spec in layout["towers"]:
        assembly = build_tower(spec)
        if any(p.name == "neon-strip-back" for p in assembly.parts):
            candidates.append((spec, assembly))
    assert len(candidates) == len(FILENAMES) == 9
    OUTPUT.mkdir(exist_ok=True)
    patch = {"schemaVersion": "1", "ownership": copy.deepcopy(manifest["ownership"]),
             "slot": {"key": manifest["slot"]["key"], "name": manifest["slot"]["name"]},
             "assets": {}, "children": [], "cameras": {}}
    report = {"signs": [], "sourceManifestSha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
    for (spec, assembly), filename in zip(candidates, FILENAMES, strict=True):
        tower = next(n for n in walk(manifest) if n.get("slot", {}).get("name") == spec["id"])
        sector = next(n for n in manifest["children"] if tower in n.get("children", []))
        component = next(c for c in tower["components"] if c["type"] == "FrooxEngine.StaticMesh")
        asset_key = component["fields"]["URL"].removeprefix("$asset:")
        baseline = previous.get(spec["id"])
        source = CONTENT / (baseline["originalMesh"] if baseline else manifest["assets"][asset_key]["source"])
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest().upper()
        expected_hash = baseline["originalMeshSha256"] if baseline else state["assets"][asset_key]["sourceHash"]
        assert source_hash == expected_hash, f"Original tower mesh changed: {source}"
        original_url = baseline["originalMeshUrl"] if baseline else state["assets"][asset_key]["url"]
        old_mesh = json.loads(source.read_text())
        edited, removed = without_old_sign(old_mesh, assembly.parts)
        edited_path = OUTPUT / f"{spec['id']}-without-neon.mesh.json"
        dump(edited_path, edited)
        patch["assets"][asset_key] = {"kind": "mesh", "source": str(edited_path.relative_to(CONTENT))}

        back = next(p for p in assembly.parts if p.name == "neon-strip-back")
        yaw = math.radians(spec["rotation"])
        local = [g.rotate_y(p, -yaw) for p in back.vertices]
        lo = [min(p[i] for p in local) for i in range(3)]
        hi = [max(p[i] for p in local) for i in range(3)]
        h = hi[1] - lo[1]
        image = Image.open(DELIVERY / filename)
        iw, ih = image.size
        half = iw // 2
        width = h * half / ih
        standoff = STANDOFF_METERS[int(filename[:2])]
        center = g.rotate_y(((lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]+width/2+standoff), yaw)
        angle = yaw - math.pi / 2
        lateral = LATERAL_METERS.get(int(filename[:2]), 0.0)
        shift = g.rotate_y((0, 0, lateral), angle)
        center = tuple(center[i] + shift[i] for i in range(3))
        rotation = [0, math.sin(angle/2), 0, math.cos(angle/2)]
        key = f"sleeve-{filename[:2]}"
        mesh_path = OUTPUT / f"{key}.mesh.json"
        dump(mesh_path, sign_mesh(width, h, iw, half, standoff, lateral))
        shutil.copyfile(DELIVERY / filename, OUTPUT / filename)
        patch["assets"][f"mesh-{key}"] = {"kind": "mesh", "source": str(mesh_path.relative_to(CONTENT))}
        patch["assets"][f"tex-{key}"] = {"kind": "texture", "source": f"sleeve-signs-v1/{filename}"}
        sign = {"slot": {"key": key, "name": f"Sleeve {filename[:-4]}", "position": list(center),
                         "rotation": rotation, "scale": [1, 1, 1]},
                "components": [
                    {"key": f"root-{key}", "type": "FrooxEngine.ObjectRoot"},
                    {"key": f"mesh-{key}", "type": "FrooxEngine.StaticMesh", "fields": {"URL": f"$asset:mesh-{key}"}},
                    {"key": f"tex-{key}", "type": "FrooxEngine.StaticTexture2D", "fields": {
                        "URL": f"$asset:tex-{key}", "WrapModeU": "Clamp", "WrapModeV": "Clamp",
                        "FilterMode": "Anisotropic", "AnisotropicLevel": 8, "MipMaps": True}},
                    {"key": f"frame-{key}", "type": "FrooxEngine.PBS_Metallic", "fields": {
                        "AlbedoColor": [0.12, 0.13, 0.14, 1], "Metallic": 0.75, "Smoothness": 0.4}},
                    {"key": f"image-{key}", "type": "FrooxEngine.UnlitMaterial", "fields": {
                        "Texture": f"$component:tex-{key}", "TintColor": [1, 1, 1, 1],
                        "TextureScale": [1, 1], "TextureOffset": [0, 0], "Sidedness": "Front",
                        "BlendMode": "Opaque", "ZWrite": "On"}},
                    {"key": f"renderer-{key}", "type": "FrooxEngine.MeshRenderer", "fields": {
                        "Mesh": f"$component:mesh-{key}", "Materials": [f"$component:frame-{key}", f"$component:image-{key}"]}},
                ]}
        tower_patch = {"slot": {k: tower["slot"][k] for k in ("key", "name")},
                       "components": [copy.deepcopy(component)], "children": [sign]}
        sector_patch = next((n for n in patch["children"] if n["slot"]["key"] == sector["slot"]["key"]), None)
        if sector_patch is None:
            sector_patch = {"slot": {k: sector["slot"][k] for k in ("key", "name")}, "children": []}
            patch["children"].append(sector_patch)
        sector_patch["children"].append(tower_patch)
        world_center = [center[i] + assembly.origin[i] for i in range(3)]
        normal = g.rotate_y((0, 0, 1), angle)
        for side, label in ((-1, "front"), (1, "rear")):
            patch["cameras"][f"{key}-{label}"] = {
                "position": [world_center[i]+normal[i]*side*h*0.32 for i in range(3)],
                "target": world_center, "fieldOfView": 120, "width": 640, "height": 1440}
        report["signs"].append({"key": key, "file": filename, "tower": spec["id"],
                                "width": width, "height": h, "position": world_center,
                                "standoff": standoff, "lateral": lateral,
                                "removedTriangles": removed, "originalMesh": str(source.relative_to(CONTENT)),
                                "originalMeshUrl": original_url, "originalMeshSha256": source_hash,
                                "sourceSha256": hashlib.sha256((DELIVERY / filename).read_bytes()).hexdigest()})
    dump(CONTENT / "sleeve-signs-v1.apply.json", patch)
    dump(OUTPUT / "preparation.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2))
