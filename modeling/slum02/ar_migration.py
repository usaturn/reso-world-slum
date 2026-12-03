"""Source-only AR inventory and NON-APPLY migration preparation.

This module never imports the normal generator, SDK, or deployment pipeline.
The preview is an intentions report, NOT a resoloop apply document.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
from typing import Any, Sequence
import uuid

from .ar_atlas import _output_parent, _preflight_output, write_generated_file
from .ar_schedule import default_mode, state_at

REGISTRY_PATH = Path("content/slum02/ar-ads-displays-v1.json")
# Protect the dedicated entrance players even if either ID or mount was renamed.
EXCLUDED_IDS = {"ad-29", "ad-30"}
EXCLUDED_MOUNTS = {"club-01", "club-02"}
MODE_ASSIGNMENT = "displayID-mod-3-dissolve"  # default_mode: crossfade / dissolve / neon-wipe
OFFLINE = {"liveVerified": False, "applied": False, "runtimeStatus": "blocked_missing_dll"}


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _excluded(ad: dict[str, Any]) -> bool:
    return ad["id"] in EXCLUDED_IDS or ad.get("mount") in EXCLUDED_MOUNTS


def _ad_order(key: str) -> tuple[int, str]:
    match = re.fullmatch(r"ad-(\d+)", key)
    return (int(match[1]) if match else 10**20, key)


def _validate_registry(registry: dict[str, Any]) -> None:
    if registry.get("schemaVersion") != 1:
        raise ValueError("Unsupported registry schema")
    numeric_ids, keys = set(), set()
    for record in registry["displays"]:
        key, display = record["stableKey"], record["displayID"]
        if not re.fullmatch(r"D\d{2,}", display) or key in keys or int(display[1:]) in numeric_ids:
            raise ValueError("Ambiguous registry identity")
        keys.add(key)
        numeric_ids.add(int(display[1:]))
        if record["sides"] not in (["front"], ["front", "back"]):
            raise ValueError("Invalid display sides")
        if record["status"] not in ("source_only", "needs_review", "retired"):
            raise ValueError("Invalid display status")
    next_id = registry["nextDisplayID"]
    if type(next_id) is not int or next_id < max((display_id + 1 for display_id in numeric_ids), default=0):
        raise ValueError("nextDisplayID would reuse a reserved ID")
    if any("displayID" in record for record in registry["excluded"]):
        raise ValueError("Excluded records cannot receive IDs")


def build_registry(ads: Sequence[dict[str, Any]], previous: dict[str, Any] | None) -> dict[str, Any]:
    """Append IDs in numeric source-key order; never renumber or reuse retired IDs."""
    if previous is not None:
        _validate_registry(previous)
    result = deepcopy(previous) if previous is not None else {
        "schemaVersion": 1, "displays": [], "excluded": [], "nextDisplayID": 0,
        "modeAssignment": MODE_ASSIGNMENT,
    }
    specs = {ad["id"]: ad for ad in ads}
    if len(specs) != len(ads):
        raise ValueError("Duplicate layout stable keys")
    records = {d["stableKey"]: d for d in result["displays"]}
    for key, record in records.items():
        record["status"] = "retired" if key not in specs or _excluded(specs[key]) else "source_only"
    result["excluded"] = [
        {"stableKey": key, "reason": "protected dedicated club entrance player (ID or mount)"}
        for key, ad in sorted(specs.items(), key=lambda pair: _ad_order(pair[0])) if _excluded(ad)
    ]
    for key, ad in sorted(specs.items(), key=lambda pair: _ad_order(pair[0])):
        if _excluded(ad):
            continue
        if key not in records:
            record = {
                "stableKey": key, "displayID": f"D{result['nextDisplayID']:02d}",
                "mode": default_mode(result["nextDisplayID"]), "sides": ["front", "back"] if ad.get("kind") == "float" else ["front"],
                "status": "source_only",
            }
            result["displays"].append(record)
            result["nextDisplayID"] += 1
    _validate_registry(result)
    return result


def assign_initial_modes(registry: dict[str, Any]) -> dict[str, Any]:
    """One-time default_mode (DisplayID % 3) assignment: rewrite only active `crossfade` records.

    A registry that already has `modeAssignment` is returned unchanged (a copy), so
    user-chosen modes are never overwritten by a second call. The input is not modified.
    """
    result = deepcopy(registry)
    if "modeAssignment" in result:
        return result
    for record in result["displays"]:
        if record["status"] != "retired" and record["mode"] == "crossfade":
            record["mode"] = default_mode(int(record["displayID"][1:]))
    result["modeAssignment"] = MODE_ASSIGNMENT
    return result


def _walk(node: dict[str, Any], ancestors: tuple[dict[str, Any], ...] = ()):
    yield node, ancestors
    for child in node.get("children", []):
        yield from _walk(child, (*ancestors, node))


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


def _same_exported_position(declared: Any, source: Any) -> bool:
    """Blender locations round to binary32; accept equality at that precision only."""
    if not isinstance(declared, list) or not isinstance(source, list) or len(declared) != 3 or len(source) != 3:
        return False
    return struct.pack("!3f", *declared) == struct.pack("!3f", *source)


def inventory_from_manifest(layout: dict[str, Any], manifest: dict[str, Any],
                            registry: dict[str, Any]) -> dict[str, Any]:
    """Resolve exact sprite identity plus ancestry and reference structure, not names alone.

    All observations are copies of declarations. Missing/ambiguous structures stay
    unknown. Referencing a component does not make its other users migration targets.
    """
    _validate_registry(registry)
    nodes = list(_walk(manifest))
    slots: dict[str, list] = {}
    components: dict[str, list] = {}
    users: dict[str, set[str]] = {}
    dependencies: dict[str, set[str]] = {}
    for node, ancestors in nodes:
        slots.setdefault(node.get("slot", {}).get("key", ""), []).append((node, ancestors))
        for component in node.get("components", []):
            components.setdefault(component["key"], []).append(component)
            for ref in _strings(component.get("fields", {})):
                if ref.startswith(("$component:", "$member:")):
                    target = ref.split(":", 1)[1].split(".", 1)[0]
                    users.setdefault(target, set()).add(component["key"])
                    dependencies.setdefault(component["key"], set()).add(target)
    assets = manifest.get("assets", {})
    spec_by_key = {s["id"]: s for s in layout["ads"]}
    displays, intentions = [], set()
    owned = manifest.get("ownership", {}).get("key") == "slum02" and manifest.get("slot", {}).get("name") == "Slum02_Slum"

    for record in registry["displays"]:
        key = record["stableKey"]
        if record["status"] == "retired" or key not in spec_by_key or _excluded(spec_by_key[key]):
            continue
        spec = spec_by_key[key]
        sprite_key = f"{key}-sprite"
        item: dict[str, Any] = {
            **deepcopy(record), "layout": deepcopy(spec), "matchStatus": "needs_review",
            "sprite": None, "parent": None, "ancestors": [], "faces": [], "materials": [],
            "textures": [], "drivers": [], "relatedComponents": [], "preserveSharedComponentKeys": [],
            "unknown": ["live existence/duplicates/inactive or runtime-generated instances",
                        "runtime world transform and effective inherited Active/Enabled",
                        "runtime image decoding/compression, drive/render order and current frame"],
        }
        problems: list[str] = []
        matches = slots.get(sprite_key, [])
        if len(matches) != 1:
            problems.append(f"sprite stable key: expected one declaration, found {len(matches)}")
        else:
            holder, ancestors = matches[0]
            item["sprite"] = deepcopy(holder)
            item["ancestors"] = [deepcopy(n.get("slot", {})) for n in ancestors]
            parent = ancestors[-1] if ancestors else {}
            item["parent"] = deepcopy(parent.get("slot", {}))
            expected_parent_name = key + ("-panel" if spec.get("anim") == "spin" else "")
            if not owned or not any(n.get("slot", {}).get("key") == "sector-ads" for n in ancestors):
                problems.append("ownership or ads-sector ancestry not established")
            if (parent.get("slot", {}).get("name") != expected_parent_name
                    or not _same_exported_position(parent.get("slot", {}).get("position"), spec.get("position"))):
                problems.append("layout/parent name and local position do not agree")
            if not re.fullmatch(r"ad-\d+", key):
                problems.append("unrecognized advertisement stable key")
            local = {c["key"] for c in holder.get("components", [])}

            def component(ckey: str, ctype: str, allowed: set[str]) -> dict[str, Any] | None:
                found = components.get(ckey, [])
                if len(found) != 1 or ckey not in allowed or found[0].get("type") != f"FrooxEngine.{ctype}":
                    problems.append(f"missing/ambiguous or misplaced {ctype}: {ckey}")
                    return None
                return deepcopy(found[0])

            material = component(f"mat-{sprite_key}", "UnlitMaterial", local)
            texture = component(f"tex-{sprite_key}", "StaticTexture2D", local)
            if material:
                material["referencedBy"] = sorted(users.get(material["key"], ()))
                item["materials"].append(material)
                if material.get("fields", {}).get("Texture") != f"$component:tex-{sprite_key}":
                    problems.append("sprite material/texture reference mismatch")
            if texture:
                asset_ref = texture.get("fields", {}).get("URL", "")
                asset_key = asset_ref.removeprefix("$asset:")
                asset = assets.get(asset_key)
                item["textures"].append({"component": texture, "assetKey": asset_key, "asset": deepcopy(asset)})
                if (not asset_ref.startswith("$asset:")
                        or not re.fullmatch(r"ad-sprite-nova-(?:0[1-9]|1\d|2[0-4])(?:-r\d+)?", asset_key)
                        or asset != {"kind": "texture", "source": f"textures-v1/{asset_key}.png"}):
                    problems.append("texture is not a verified legacy nova sprite declaration")
            expected_sides = ["front", "back"] if spec.get("kind") == "float" else ["front"]
            if record["sides"] != expected_sides:
                problems.append("registry/layout sides differ; manual review required")
            face_keys = {f"{sprite_key}-{side}" for side in expected_sides}
            if {n.get("slot", {}).get("key") for n in holder.get("children", [])} != face_keys:
                problems.append("sprite face set differs from layout")
            for side in expected_sides:
                face_key = f"{sprite_key}-{side}"
                found = slots.get(face_key, [])
                if len(found) != 1 or not found[0][1] or found[0][1][-1] is not holder:
                    problems.append(f"missing/ambiguous or misplaced face: {face_key}")
                    continue
                face = found[0][0]
                face_local = {c["key"] for c in face.get("components", [])}
                renderer = component(f"renderer-{face_key}", "MeshRenderer", face_local)
                mesh = component(f"mesh-{face_key}", "QuadMesh", face_local)
                if renderer and (renderer.get("fields", {}).get("Materials") != [f"$component:mat-{sprite_key}"]
                                 or renderer.get("fields", {}).get("Mesh") != f"$component:mesh-{face_key}"):
                    problems.append(f"face renderer references differ: {face_key}")
                item["faces"].append({"side": side, "slot": deepcopy(face.get("slot", {})),
                                      "renderer": renderer, "mesh": mesh})
            item["drivers"] = deepcopy([c for c in holder.get("components", [])
                                         if c.get("type") in ("FrooxEngine.AtlasInfo", "FrooxEngine.UVAtlasAnimator", "FrooxEngine.TimeIntDriver")])
            # Record parent geometry and any directly referenced providers/drivers.
            # These are preservation observations, never extra mutation targets.
            related = set()
            for c in parent.get("components", []):
                related.add(c["key"])
                for ref in _strings(c.get("fields", {})):
                    if ref.startswith("$component:"):
                        related.add(ref.split(":", 1)[1])
            for ckey in sorted(related):
                for c in components.get(ckey, []):
                    item["relatedComponents"].append(deepcopy(c))
            related_refs = {f"$member:{ckey}." for ckey in related}
            for ckey, entries in components.items():
                for c in entries:
                    if c.get("type") == "FrooxEngine.Panner2D" and any(
                            ref.startswith(prefix) for ref in _strings(c.get("fields", {})) for prefix in related_refs):
                        item["relatedComponents"].append(deepcopy(c))
            if not problems:
                item["matchStatus"] = "source_only"
                # External users retain their providers AND those providers' dependencies.
                # Traversal is observational: it must not expand the replacement boundary.
                local_keys = {c["key"] for n, _ in _walk(holder) for c in n.get("components", [])}
                shared = {ckey for ckey in local_keys if users.get(ckey, set()) - local_keys}
                while True:
                    expanded = shared | {dep for ckey in shared for dep in dependencies.get(ckey, ()) if dep in local_keys}
                    if expanded == shared:
                        break
                    shared = expanded
                item["preserveSharedComponentKeys"] = sorted(shared)
                intentions.update(local_keys - shared)
        item["unknown"].extend(problems)
        displays.append(item)
    excluded = []
    for record in registry["excluded"]:
        key = record["stableKey"]
        excluded.append({**deepcopy(record), "layout": deepcopy(spec_by_key.get(key)),
                         "declarations": [deepcopy(n) for n, _ in slots.get(f"{key}-sprite", [])]})
    return {
        "schemaVersion": 1, "kind": "ar-ads-source-inventory", **OFFLINE,
        "observationSource": "offline layout and manifest only; null/absent fields are not runtime defaults",
        "displays": displays, "excluded": excluded,
        "outOfScopeSigns": deepcopy(layout.get("signs", [])),
        "intentComponentKeys": sorted(intentions),
        "counts": {"candidates": len(displays), "excluded": len(excluded),
                   "sourceMatched": sum(d["matchStatus"] == "source_only" for d in displays),
                   "needsReview": sum(d["matchStatus"] == "needs_review" for d in displays)},
    }


def _read_registry(path: Path) -> bytes | None:
    with _output_parent(path, create=False) as parent:
        if parent is None:
            return None
        return _read_at(parent, path.name)


def _read_at(parent: int, name: str) -> bytes | None:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise FileExistsError("Registry is not a regular file")
        return stream.read()


def save_registry(path: Path, registry: dict[str, Any], *, previous_bytes: bytes | None,
                  backup_dir: Path) -> None:
    """Compare the loaded bytes, back up the old version, then replace via a sibling temp.

    Directory flock serializes cooperating preparers. O_NOFOLLOW is used for
    every ancestor and the registry itself; a stale snapshot never overwrites.
    """
    _validate_registry(registry)
    if previous_bytes is not None:
        previous = json.loads(previous_bytes)
        _validate_registry(previous)
        new = {d["stableKey"]: d for d in registry["displays"]}
        # The only allowed mode rewrite: the one-time crossfade -> default_mode assignment.
        first_assignment = "modeAssignment" not in previous and registry.get("modeAssignment") == MODE_ASSIGNMENT
        if previous.get("modeAssignment") != registry.get("modeAssignment") and not first_assignment:
            raise ValueError("modeAssignment must be preserved")
        for old in previous["displays"]:
            kept = new.get(old["stableKey"])
            if kept is None or kept["displayID"] != old["displayID"]:
                raise ValueError("Existing display identity/settings must be preserved")
            if kept["mode"] != old["mode"] and not (
                    first_assignment and old["mode"] == "crossfade"
                    and kept["mode"] == default_mode(int(old["displayID"][1:]))):
                raise ValueError("Existing display identity/settings must be preserved")
        if registry["nextDisplayID"] < previous["nextDisplayID"]:
            raise ValueError("Reserved ID range must not shrink")
        old_keys = {d["stableKey"] for d in previous["displays"]}
        if any(int(d["displayID"][1:]) < previous["nextDisplayID"]
               for d in registry["displays"] if d["stableKey"] not in old_keys):
            raise ValueError("Reserved IDs must not be reused")
    data = _json_bytes(registry)
    with _output_parent(path, create=True) as parent:
        assert parent is not None
        fcntl.flock(parent, fcntl.LOCK_EX)
        if _read_at(parent, path.name) != previous_bytes:
            raise FileExistsError(f"Registry changed since reading: {path}")
        if previous_bytes == data:
            return
        if previous_bytes is None:
            fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=parent)
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            return
        write_generated_file(backup_dir / f"{path.stem}-{_sha(previous_bytes)}.json", previous_bytes)
        temp_name = f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            fd = os.open(temp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=parent)
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if _read_at(parent, path.name) != previous_bytes:
                raise FileExistsError(f"Registry changed before replacement: {path}")
            os.replace(temp_name, path.name, src_dir_fd=parent, dst_dir_fd=parent)
            os.fsync(parent)
        finally:
            try:
                os.unlink(temp_name, dir_fd=parent)
            except FileNotFoundError:
                pass


def prepare_migration(project_root: Path, atlas_report: Path, output_dir: Path, *,
                      backup_dir: Path) -> dict[str, Any]:
    """Write immutable source inventory/intentions and the persistent ID registry only."""
    project_root = project_root.absolute()
    sources = {
        "layout": project_root / "content/slum02/layout.json",
        "manifest": project_root / "content/slum02/slum02.json",
        "atlasReport": atlas_report.absolute(),
    }
    raw = {name: path.read_bytes() for name, path in sources.items()}
    layout, manifest, atlas = (json.loads(raw[name]) for name in ("layout", "manifest", "atlasReport"))
    path = project_root / REGISTRY_PATH
    previous_bytes = _read_registry(path)
    previous = json.loads(previous_bytes) if previous_bytes is not None else None
    registry = build_registry(layout["ads"], previous)
    inventory = inventory_from_manifest(layout, manifest, registry)
    statuses = {d["stableKey"]: d["matchStatus"] for d in inventory["displays"]}
    for record in registry["displays"]:
        if record["stableKey"] in statuses:
            record["status"] = statuses[record["stableKey"]]
    for record in inventory["displays"]:
        record["status"] = record["matchStatus"]
    provenance = {name: {"path": str(sources[name]), "sha256": _sha(data)} for name, data in raw.items()}
    provenance["registry"] = {"path": str(path), "sha256": _sha(_json_bytes(registry))}
    inventory["sources"] = provenance
    intentions = [{
        "stableKey": d["stableKey"], "displayID": d["displayID"], "mode": d["mode"],
        "sides": d["sides"], "status": d["matchStatus"],
        "intent": "preserve parent/transform/face geometry/drivers; consider shared-atlas two-layer sprite replacement after live verification",
        "scope": f"{d['stableKey']}-sprite only; no wholesale removal; shared providers and other users excluded",
        "preserveSharedComponentKeys": d["preserveSharedComponentKeys"],
        "calculationAtZero": [asdict(layer) for layer in state_at(int(d["displayID"][1:]), 0.0, d["mode"]).layers],
    } for d in inventory["displays"] if d["matchStatus"] == "source_only"]
    preview = {
        "schemaVersion": 1, "kind": "ar-ads-migration-preview", **OFFLINE,
        "format": "intentions only; not a resoloop apply document",
        "sources": provenance, "counts": inventory["counts"], "intentions": intentions,
        "excluded": registry["excluded"], "retired": [d for d in registry["displays"] if d["status"] == "retired"],
        "atlas": {key: atlas.get(key) for key in ("pixelVerified", "frameCount", "inputs", "outputs", "frames")},
        "nextSteps": ["Obtain DLL through a separately authorized environment change; inspect actual APIs/ports through Reflection/metadata",
                      "Re-observe every live device, duplicate, inactive instance and shared reference; resolve every unknown",
                      "Verify exclusion, drive/render timing, multi-user behavior, transforms, compression and VRAM on an isolated copy",
                      "Only then design and review a separate apply document; this preview cannot be applied"],
    }
    legacy_assets = sorted(k for k in manifest.get("assets", {}) if k.startswith("ad-sprite-nova-"))
    readme = (
        "# AR ads offline migration preparation — NON-APPLY\n\n"
        "liveVerified: false / applied: false / runtimeStatus: blocked_missing_dll\n\n"
        f"Source candidates: {inventory['counts']['candidates']}; protected entrances: {inventory['counts']['excluded']}; "
        f"source matches: {inventory['counts']['sourceMatched']}; needs review: {inventory['counts']['needsReview']}. "
        "These are declaration counts, NOT applied-world counts.\n\n"
        "## Sources and preservation\n\n"
        "layout.json and slum02.json remain the current generator output. Normal pipeline, postprocess, ad_sprites, "
        "existing Flux/images/state and simulation.json are unchanged; no automatic switch occurs. "
        "inventory.json records declared local slots, ordered faces/materials, images and drivers. "
        "Absent Active/Enabled and world-space values are unknown, not assumed defaults. "
        "Names alone never establish a device. Missing or ambiguous keys/parents/references require review. "
        "Entrance IDs ad-29/ad-30 and mounts club-01/club-02, dedicated dollhouse01/dollhouse02 players, "
        "and all yatai signs remain outside replacement scope. Shared material users are observations only.\n\n"
        "## Legacy reference candidates (not deletion candidates)\n\n"
        "The 24 original nova sheet families and their shifted variants below are assets referenced by the old declarations. "
        "Their per-device materials, shared holo providers and every external user must be re-observed before any later change. "
        "No material or image is removed or modified here.\n\n"
        + "\n".join(f"- `{key}`" for key in legacy_assets) + "\n\n"
        "## Before any future live migration\n\n"
        "DLL remains unavailable. No SDK/live commands were run. Live duplicates, inactive or runtime-generated objects, "
        "effective Active/Enabled, world transforms and current driver values are unobserved. "
        "After separately authorized DLL setup: inspect API/node/port metadata; verify ownership and all live references; "
        "preserve Spinner/Panner and parent/transform/face orientation, size and order; test clock/exclusion under "
        "both visible layers, drive/render order, FPS, multi-user synchronization, texture alpha/compression/quality and VRAM. "
        "Use an isolated world copy before proposing a separately reviewed live change.\n\n"
        "migration-preview.json is a custom intentions report, not a resoloop apply document. "
        "Do not pass it to apply. Changed inputs require a fresh report output directory. "
        "The registry preserves all allocated IDs/modes and retired IDs; updates compare the loaded bytes, "
        "back up the previous content to the caller's backup directory and replace from a sibling temporary file.\n"
    ).encode("utf-8")
    pending = [(output_dir / "inventory.json", _json_bytes(inventory)),
               (output_dir / "migration-preview.json", _json_bytes(preview)),
               (output_dir / "README.md", readme)]
    for target, data in pending:
        _preflight_output(target, data)
    save_registry(path, registry, previous_bytes=previous_bytes, backup_dir=backup_dir)
    for target, data in pending:
        write_generated_file(target, data)
    return preview


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    args = parser.parse_args()
    result = prepare_migration(Path.cwd(), args.atlas_report, args.output, backup_dir=args.backup_dir)
    print(json.dumps({"kind": result["kind"], **result["counts"], **OFFLINE}, ensure_ascii=False))
    print(f"NON-APPLY reports: {args.output}; registry: {REGISTRY_PATH}")


if __name__ == "__main__":
    main()
