"""Offline AR staging and typed ProtoGraph source generation. No world/state writes.

New gates initialize closed. ARAds locally Drives mux.Index, animator.Frame,
material.TintColor and renderer.Enabled (plus, for neon-wipe, the layer
MaskOffset, scan-line TextureOffset and its visibility; for dissolve, the layer
AlphaCutoff), combining
PlaybackEnabled with each item's MigrationEnabled. Both faces share one
DisplayID and one A/B state.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

from .ar_atlas import _output_parent, write_generated_file
from .ar_migration import _excluded, _strings, inventory_from_manifest
from .ar_schedule import (DISSOLVE_MASK_OFFSET, DISSOLVE_MASK_SCALE, MODES, NEON_LINE_COLOR, NEON_MARGIN,
                          NEON_MASK_SCALE, neon_mask_offset)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "content/slum02/ar-runtime-v1.json"
MUX_TYPE = "[FrooxEngine]FrooxEngine.AssetMultiplexer<[FrooxEngine]FrooxEngine.ITexture2D>"
# Layer material members an effect may set; a rebuild drops them and re-declares the current mode's.
EFFECT_MATERIAL_KEYS = ("MaskTexture", "MaskScale", "MaskOffset", "MaskMode", "AlphaCutoff")
# UnlitMaterial defaults observed on undeclared materials (MaskMode values from Reflection).
MATERIAL_DEFAULTS = {"MaskMode": "MultiplyAlpha", "AlphaCutoff": 0.5}


def _walk(node: dict[str, Any]):
    yield node
    for child in node.get("children", []):
        yield from _walk(child)


def _node(key: str, name: str, *, components=(), children=()) -> dict[str, Any]:
    return {"slot": {"key": key, "name": name, "position": [0, 0, 0],
                     "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
            "components": list(components), "children": list(children)}


def _value(key: str, kind: str, value: Any, *, initialize_only: bool = False) -> dict[str, Any]:
    # Reflected, assembly-qualified closed generics (unqualified names do not resolve).
    # User-editable saved settings initialize once; immutable DisplayID stays managed.
    fields_key = "initialFields" if initialize_only else "fields"
    return {"key": key, "type": f"[FrooxEngine]FrooxEngine.ValueField<{kind}>", fields_key: {"Value": value}}


def extend_runtime_manifest(manifest: dict[str, Any], layout: dict[str, Any],
                            registry: dict[str, Any], *, enabled_keys: Sequence[str],
                            retired_keys: Sequence[str] = ()) -> dict[str, Any]:
    """Copy the matched declaration and add closed native layers.

    enabled_keys selects staging, NOT live migration permission. Unmatched, protected,
    retired and ambiguous identities fail closed. The caller owns registry allocation.
    retired_keys (a subset of enabled_keys) additionally drops that device's legacy sprite
    parts once the AR layers exist; a device already stripped is rebuilt from its kept
    face Slots and AR layer, so a rerun yields the same declaration.
    """
    if (isinstance(retired_keys, str) or len(set(retired_keys)) != len(retired_keys)
            or not set(retired_keys) <= set(enabled_keys)):
        raise ValueError("retired_keys must be distinct and a subset of enabled_keys")
    retired = set(retired_keys)
    result = deepcopy(manifest)
    if not enabled_keys:
        return result
    if isinstance(enabled_keys, str) or len(set(enabled_keys)) != len(enabled_keys):
        raise ValueError("enabled_keys must contain distinct stable keys")
    if (manifest.get("ownership", {}).get("key") != "slum02"
            or manifest.get("slot", {}).get("name") != "Slum02_Slum"):
        raise ValueError("AR staging requires the verified slum02 ownership root")

    # Inventory expects legacy faces only. Ignore ONLY our layer children at their
    # exact holder boundary for matching; later insertion compares their full content.
    source = deepcopy(manifest)
    registered = {d["stableKey"] for d in registry["displays"]}
    for node in _walk(source):
        holder_key = node.get("slot", {}).get("key", "")
        ad = holder_key.removesuffix("-sprite")
        if holder_key == f"{ad}-sprite" and ad in registered:
            node["children"] = [c for c in node.get("children", [])
                                if c.get("slot", {}).get("key") not in {f"{ad}-ar-a", f"{ad}-ar-b", f"{ad}-ar-line"}]
    inventory = inventory_from_manifest(layout, source, registry)
    matched = {d["stableKey"]: d for d in inventory["displays"] if d["matchStatus"] == "source_only"}
    unmatched = set(enabled_keys) - matched.keys() - retired
    if unmatched:
        raise ValueError(f"Unverified/protected staging keys: {sorted(unmatched)}")

    nodes: dict[str, dict[str, Any]] = {}
    components: dict[str, dict[str, Any]] = {}
    for node in _walk(result):
        key = node["slot"]["key"]
        if key in nodes:
            raise ValueError(f"Ambiguous Slot key: {key}")
        nodes[key] = node
        for component in node.get("components", []):
            if component["key"] in components:
                raise ValueError(f"Ambiguous Component key: {component['key']}")
            components[component["key"]] = component

    def add_component(parent, component):
        key = component["key"]
        if key in components:
            if components[key] not in parent.get("components", []) or components[key] != component:
                raise ValueError(f"Staging Component conflict: {key}")
            return
        parent.setdefault("components", []).append(component)
        components[key] = component

    def add_node(parent, child):
        key = child["slot"]["key"]
        if key in nodes:
            if nodes[key] not in parent.get("children", []) or nodes[key] != child:
                raise ValueError(f"Staging Slot conflict: {key}")
            return
        for descendant in _walk(child):
            dkey = descendant["slot"]["key"]
            if dkey in nodes:
                raise ValueError(f"Staging Slot collision: {dkey}")
            nodes[dkey] = descendant
            for component in descendant.get("components", []):
                if component["key"] in components:
                    raise ValueError(f"Staging Component collision: {component['key']}")
                components[component["key"]] = component
        parent.setdefault("children", []).append(child)

    textures = nodes.get("textures")
    if textures is None or textures["slot"]["name"] != "Slum02_Textures":
        raise ValueError("Missing verified textures group")
    providers = []
    for i in range(6):
        asset = f"ar-runtime-atlas-{i}"
        declaration = {"kind": "texture", "source": f"ar-atlas-v1/ar-atlas-{i:02d}.png"}
        assets = result.setdefault("assets", {})
        if asset in assets and assets[asset] != declaration:
            raise ValueError(f"Staging asset conflict: {asset}")
        assets[asset] = declaration
        providers.append(_node(f"ar-runtime-texture-slot-{i}", f"AR Shared Atlas {i}", components=[{
            "key": f"ar-runtime-texture-{i}", "type": "FrooxEngine.StaticTexture2D",
            "fields": {"URL": f"$asset:{asset}", "WrapModeU": "Clamp", "WrapModeV": "Clamp",
                       "FilterMode": "Anisotropic", "AnisotropicLevel": 8, "MipMaps": True},
        }]))
    # One shared set of effect textures (never per device): Clamp, no mipmaps. The dissolve
    # noise is an alpha-only mask: uncompressed and linear so A and 1 - A stay complementary.
    noise = {"Uncompressed": True, "PreferredProfile": "Linear"}
    for name, source, label, extra in (
            ("mask-a", "mask-a", "AR Neon Mask A", {}), ("mask-b", "mask-b", "AR Neon Mask B", {}),
            ("neon-line", "neon-line", "AR Neon Line", {}),
            ("dissolve-a", "dissolve-a-v2", "AR Dissolve Noise A", noise),
            ("dissolve-b", "dissolve-b-v2", "AR Dissolve Noise B", noise)):
        asset = f"ar-runtime-{name}"
        declaration = {"kind": "texture", "source": f"ar-effects-v1/{source}.png"}
        assets = result.setdefault("assets", {})
        if asset in assets and assets[asset] != declaration:
            raise ValueError(f"Staging asset conflict: {asset}")
        assets[asset] = declaration
        providers.append(_node(f"ar-runtime-{name}-slot", label, components=[{
            "key": f"ar-runtime-{name}", "type": "FrooxEngine.StaticTexture2D",
            "fields": {"URL": f"$asset:{asset}", "WrapModeU": "Clamp", "WrapModeV": "Clamp",
                       "FilterMode": "Bilinear", "MipMaps": False, **extra},
        }]))
    resources = _node("ar-runtime-resources", "AR Runtime Shared Resources", components=[{
        "key": "ar-runtime-atlas-info", "type": "FrooxEngine.AtlasInfo",
        "fields": {"GridSize": [8, 5], "GridFrames": 40},
    }], children=providers)
    existing = nodes.get("ar-runtime-resources")
    if existing is None:
        add_node(textures, resources)
    else:
        # A deployed shared set may only grow: same holder, and every provider either
        # matches exactly or is added (new effect textures).
        if (existing not in textures.get("children", []) or existing["slot"] != resources["slot"]
                or existing.get("components") != resources["components"]):
            raise ValueError("Staging Slot conflict: ar-runtime-resources")
        for provider in providers:
            add_node(existing, provider)
    add_node(result, _node("ar-runtime-controller", "AR Runtime Controller (closed)", children=[
        _node(f"ar-runtime-{key}-slot", name,
              components=[_value(f"ar-runtime-{key}", kind, value, initialize_only=True)])
        for key, name, kind, value in [
            ("use-test-clock", "UseTestClock", "bool", False),
            ("test-seconds", "TestSeconds", "double", 0.0),
            ("playback-enabled", "PlaybackEnabled", "bool", False),
        ]
    ]))

    def legacy_keys(ad, sides):
        return ({f"{p}-{ad}-sprite" for p in ("tex", "mat", "atlas", "animator", "clock")}
                | {f"renderer-{ad}-sprite-{side}" for side in sides})

    def rebuild_item(ad):
        # Same input as the pre-retirement item, from the kept face Slots and AR layer A.
        record = next((d for d in registry["displays"] if d["stableKey"] == ad), None)
        spec = next((a for a in layout["ads"] if a["id"] == ad), None)
        holder = nodes.get(f"{ad}-sprite")
        material = components.get(f"{ad}-ar-a-material")
        if (record is None or record.get("status") == "retired" or spec is None or _excluded(spec)
                or holder is None or material is None
                or record["sides"] != (["front", "back"] if spec.get("kind") == "float" else ["front"])):
            raise ValueError(f"Cannot rebuild retired device: {ad}")
        if any(c["key"] in legacy_keys(ad, record["sides"]) for n in _walk(holder) for c in n.get("components", [])):
            raise ValueError(f"Partially retired device: {ad}")
        faces = []
        for side in record["sides"]:
            slot, renderer = nodes.get(f"{ad}-sprite-{side}"), components.get(f"{ad}-ar-a-{side}-renderer")
            if slot is None or renderer is None or slot not in holder.get("children", []):
                raise ValueError(f"Cannot rebuild retired device face: {ad}-{side}")
            faces.append({"side": side, "slot": deepcopy(slot["slot"]), "renderer": {"fields": deepcopy(renderer["fields"])}})
        fields = {k: v for k, v in material["fields"].items() if k not in EFFECT_MATERIAL_KEYS}
        for layer_key in (f"{ad}-ar-a", f"{ad}-ar-b", f"{ad}-ar-line"):  # rebuilt below for the current mode
            old = nodes.get(layer_key)
            if old is not None:
                holder["children"] = [c for c in holder["children"] if c is not old]
                for descendant in _walk(old):
                    del nodes[descendant["slot"]["key"]]
                    for component in descendant.get("components", []):
                        del components[component["key"]]
        return {"displayID": record["displayID"], "mode": record["mode"], "materials": [{"fields": fields}], "faces": faces}

    for ad in sorted(enabled_keys):
        item = matched[ad] if ad in matched else rebuild_item(ad)
        mode = item["mode"]
        if mode not in MODES:
            raise ValueError(f"Unknown effect mode for {ad}: {mode!r}")
        holder = nodes[f"{ad}-sprite"]
        roots = [c for c in holder.get("components", []) if c["type"] == "FrooxEngine.ObjectRoot"]
        if len(roots) > 1:
            raise ValueError(f"Ambiguous ObjectRoot at {ad}")
        if not roots:
            add_component(holder, {"key": f"{ad}-ar-object-root", "type": "FrooxEngine.ObjectRoot"})
        add_component(holder, _value(f"{ad}-ar-display-id", "int", int(item["displayID"][1:])))
        add_component(holder, _value(f"{ad}-ar-migration-enabled", "bool", False, initialize_only=True))
        for layer in ("a", "b"):
            key = f"{ad}-ar-{layer}"
            # Legacy material remains untouched, including every external/shared user.
            material_fields = deepcopy(item["materials"][0].get("fields", {}))
            for derived in ("Texture", "TintColor", "TextureScale", "TextureOffset"):
                material_fields.pop(derived, None)
            # Texture is driven by the mux; declaring it would pin material identity to atlas 0.
            initial = {"TintColor": [1, 1, 1, 0]}
            # Apply writes only declared members of an existing material, so every mode declares
            # MaskTexture and MaskMode (and, unless driven, AlphaCutoff): a registry mode change
            # then removes the former effect's mask instead of leaving it in the world.
            if mode == "neon-wipe":
                # MaskTexture is a fixed reference (not driven); only MaskOffset is driven.
                material_fields.update(MaskTexture=f"$component:ar-runtime-mask-{layer}",
                                       MaskScale=list(NEON_MASK_SCALE), MaskMode="MultiplyAlpha",
                                       AlphaCutoff=MATERIAL_DEFAULTS["AlphaCutoff"])
                initial["MaskOffset"] = [neon_mask_offset(-NEON_MARGIN), 0]  # display: boundary off the face
            elif mode == "dissolve":
                # Fixed noise (A = n, B = 1 - n) clipped at the driven AlphaCutoff; scale/offset are
                # pinned so values left by a former neon-wipe cannot shift the noise.
                material_fields.update(MaskTexture=f"$component:ar-runtime-dissolve-{layer}",
                                       MaskScale=list(DISSOLVE_MASK_SCALE), MaskOffset=list(DISSOLVE_MASK_OFFSET),
                                       MaskMode="AlphaClip")
                initial["AlphaCutoff"] = 1.0  # hidden until the Flux drives it
            else:
                material_fields.update(MaskTexture=None, **MATERIAL_DEFAULTS)
            layer_components = [
                {"key": f"{key}-material", "type": "FrooxEngine.UnlitMaterial", "fields": material_fields,
                 "initialFields": initial},
                {"key": f"{key}-mux", "type": MUX_TYPE,
                 "fields": {"Assets": [f"$component:ar-runtime-texture-{i}" for i in range(6)],
                            "Target": f"$member:{key}-material.Texture"}, "initialFields": {"Index": 0}},
                {"key": f"{key}-animator", "type": "FrooxEngine.UVAtlasAnimator",
                 "fields": {"AtlasInfo": "$component:ar-runtime-atlas-info",
                            "ScaleField": f"$member:{key}-material.TextureScale",
                            "OffsetField": f"$member:{key}-material.TextureOffset"}, "initialFields": {"Frame": 0}},
            ]
            faces = []
            for face in item["faces"]:
                face_key = f"{key}-{face['side']}"
                slot = deepcopy(face["slot"])
                slot.update(key=face_key, name=f"{slot['name']} AR {layer.upper()}")
                renderer_fields = deepcopy(face["renderer"].get("fields", {}))
                renderer_fields.pop("Enabled", None)
                renderer_fields["Materials"] = [f"$component:{key}-material"]
                # Reuse the existing QuadMesh: size, UV and face order remain authoritative.
                faces.append({"slot": slot, "components": [{
                    "key": f"{face_key}-renderer", "type": "FrooxEngine.MeshRenderer",
                    "fields": renderer_fields, "initialFields": {"Enabled": False},
                }]})
            if len(item["faces"]) > 1:
                layer_components.append({
                    "key": f"{key}-visible", "type": "[FrooxEngine]FrooxEngine.ValueMultiDriver<bool>",
                    "fields": {"Drives": [f"$member:{key}-{face['side']}-renderer.Enabled" for face in item["faces"]]},
                    "initialFields": {"Value": False},
                })
            add_node(holder, _node(key, f"{ad} AR Layer {layer.upper()}", components=layer_components, children=faces))
        if mode != "neon-wipe":
            continue
        key = f"{ad}-ar-line"
        line_fields = deepcopy(item["materials"][0].get("fields", {}))
        for derived in ("Texture", "TintColor", "TextureScale", "TextureOffset"):
            line_fields.pop(derived, None)
        # The line texture is a fixed reference; only its TextureOffset is driven.
        line_fields.update(BlendMode="Additive", Texture="$component:ar-runtime-neon-line",
                           TintColor=list(NEON_LINE_COLOR))
        line_components = [{"key": f"{key}-material", "type": "FrooxEngine.UnlitMaterial", "fields": line_fields,
                            "initialFields": {"TextureOffset": [0.5 + NEON_MARGIN, 0]}}]
        faces = []
        for face in item["faces"]:
            face_key = f"{key}-{face['side']}"
            slot = deepcopy(face["slot"])
            slot.update(key=face_key, name=f"{slot['name']} AR Line")
            renderer_fields = deepcopy(face["renderer"].get("fields", {}))
            renderer_fields.pop("Enabled", None)
            renderer_fields["Materials"] = [f"$component:{key}-material"]
            faces.append({"slot": slot, "components": [{
                "key": f"{face_key}-renderer", "type": "FrooxEngine.MeshRenderer",
                "fields": renderer_fields, "initialFields": {"Enabled": False},
            }]})
        if len(item["faces"]) > 1:
            line_components.append({
                "key": f"{key}-visible", "type": "[FrooxEngine]FrooxEngine.ValueMultiDriver<bool>",
                "fields": {"Drives": [f"$member:{key}-{face['side']}-renderer.Enabled" for face in item["faces"]]},
                "initialFields": {"Value": False},
            })
        add_node(holder, _node(key, f"{ad} AR Scan Line", components=line_components, children=faces))
    if retired:
        remove: set[str] = set()
        for ad in retired:
            if ad in matched:
                remove |= legacy_keys(ad, [f["side"] for f in matched[ad]["faces"]])
        retire_legacy(result, remove)
    # Follow the existing unified pipeline's measured +20% parser headroom.
    # This is a per-document authoring budget, not a world/shared setting.
    if "limits" in result:
        from .pipeline import _count_json_nodes
        measured = _count_json_nodes({k: v for k, v in result.items() if k != "limits"})
        result["limits"]["expandedNodes"] = max(result["limits"]["expandedNodes"], math.ceil(measured * 1.2))
    return result


def retire_legacy(result: dict[str, Any], remove: set[str]) -> None:
    """Drop legacy display parts only if nothing outside the dropped set references them."""
    all_components = [c for n in _walk(result) for c in n.get("components", [])]
    remove = remove & {c["key"] for c in all_components}
    for c in all_components:
        if c["key"] in remove:
            continue
        for value in (c.get("fields", {}), c.get("initialFields", {})):
            for ref in _strings(value):
                if ref.startswith(("$component:", "$member:")) and ref.split(":", 1)[1].split(".", 1)[0] in remove:
                    raise ValueError(f"Legacy display part {ref} is still used by {c['key']}")
    for node in _walk(result):
        if any(c["key"] in remove for c in node.get("components", [])):
            node["components"] = [c for c in node["components"] if c["key"] not in remove]
    used = {ref for c in all_components if c["key"] not in remove
            for value in (c.get("fields", {}), c.get("initialFields", {})) for ref in _strings(value)}
    for c in all_components:
        ref = c.get("fields", {}).get("URL", "")
        if (c["key"] in remove and c["type"] == "FrooxEngine.StaticTexture2D"
                and ref.startswith("$asset:") and ref not in used):
            result.get("assets", {}).pop(ref.removeprefix("$asset:"), None)


def make_flux_artifacts(registry: dict[str, Any], *, enabled_keys: Sequence[str]) -> dict[str, str]:
    """Generate typed source + stable bindings; never generate serialized nodes.

    Each output Drive is local per evaluating user. There are no entry impulses,
    counters or shared derived state. Native visibility fanout is used for floats.
    Saved settings remain authoritative inputs, including one shared clock gate.
    The registry mode reaches ARState as a constant Mode (index in MODES). Only
    neon-wipe devices bind AMask/BMask/LineOffset/LineVisible (4 more bindings) and
    only dissolve devices bind ACutoff/BCutoff (2 more bindings).
    """
    import re

    if isinstance(enabled_keys, str) or len(set(enabled_keys)) != len(enabled_keys):
        raise ValueError("enabled_keys must contain distinct stable keys")
    entries = registry["displays"]
    by_key = {entry["stableKey"]: entry for entry in entries}
    if len(by_key) != len(entries) or len({e["displayID"] for e in entries}) != len(entries):
        raise ValueError("Ambiguous registry identities")
    selected = []
    for key in enabled_keys:
        item = by_key.get(key)
        if (item is None or item.get("status") == "retired" or key in {"ad-29", "ad-30"}
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", key)
                or not re.fullmatch(r"D[0-9]+", item["displayID"])
                or item.get("sides") not in (["front"], ["front", "back"])):
            raise ValueError(f"Unverified graph identity: {key}")
        if item.get("mode") not in MODES:
            raise ValueError(f"Unknown effect mode for {key}: {item.get('mode')!r}")
        selected.append(item)
    selected.sort(key=lambda item: int(item["displayID"][1:]))
    headers = ["// Local presentation: output Drives evaluate for each local user.",
               "// No impulses or synchronized derived state; one shared WorldTimeDouble.",
               "module ARAds", "in UseTestClock: bool", "in TestSeconds: double",
               "in PlaybackEnabled: bool"]
    bindings = {
        name: {"target": f"$member:ar-runtime-{key}.Value", "mode": "source"}
        for name, key in [("UseTestClock", "use-test-clock"), ("TestSeconds", "test-seconds"),
                          ("PlaybackEnabled", "playback-enabled")]
    }
    body = ["    Time = if UseTestClock then TestSeconds else WorldTimeDouble;"]
    for item in selected:
        key, prefix = item["stableKey"], item["displayID"]
        headers += [f"in {prefix}ID: int", f"in {prefix}Migration: bool"]
        bindings[f"{prefix}ID"] = {"target": f"$member:{key}-ar-display-id.Value", "mode": "source"}
        bindings[f"{prefix}Migration"] = {"target": f"$member:{key}-ar-migration-enabled.Value", "mode": "source"}
        mode = MODES.index(item["mode"])
        body += [f"    {prefix}State = ARState(DisplayID={prefix}ID, TimeSeconds=Time, Mode={mode});",
                 f"    {prefix}Gate = if PlaybackEnabled then {prefix}Migration else false;"]
        for layer in ("A", "B"):
            native = f"{key}-ar-{layer.lower()}"
            visible_target = f"{native}-visible.Value" if len(item["sides"]) > 1 else f"{native}-front-renderer.Enabled"
            for suffix, kind, target in [("Atlas", "int", f"{native}-mux.Index"),
                                          ("Frame", "int", f"{native}-animator.Frame"),
                                          ("Tint", "colorX", f"{native}-material.TintColor"),
                                          ("Visible", "bool", visible_target)]:
                port = f"{prefix}{layer}{suffix}"
                headers.append(f"out {port}: {kind}")
                bindings[port] = {"target": f"$member:{target}", "mode": "drive"}
                value = f"{prefix}State.{layer}{suffix}"
                if suffix == "Visible":
                    value = f"if {prefix}Gate then {value} else false"
                body.append(f"    {port} = {value};")
        if item["mode"] == "dissolve":
            for layer in ("A", "B"):
                port = f"{prefix}{layer}Cutoff"
                headers.append(f"out {port}: float")
                bindings[port] = {"target": f"$member:{key}-ar-{layer.lower()}-material.AlphaCutoff", "mode": "drive"}
                body.append(f"    {port} = {prefix}State.{layer}Cutoff;")
            continue
        if item["mode"] != "neon-wipe":
            continue
        line = f"{key}-ar-line"
        line_visible = f"{line}-visible.Value" if len(item["sides"]) > 1 else f"{line}-front-renderer.Enabled"
        for suffix, kind, target in [("AMask", "float2", f"{key}-ar-a-material.MaskOffset"),
                                      ("BMask", "float2", f"{key}-ar-b-material.MaskOffset"),
                                      ("LineOffset", "float2", f"{line}-material.TextureOffset"),
                                      ("LineVisible", "bool", line_visible)]:
            port = f"{prefix}{suffix}"
            headers.append(f"out {port}: {kind}")
            bindings[port] = {"target": f"$member:{target}", "mode": "drive"}
            value = f"{prefix}State.{suffix}"
            if suffix == "LineVisible":
                value = f"if {prefix}Gate then {value} else false"
            body.append(f"    {port} = {value};")
    manifest = {"schemaVersion": "1", "projectDirectory": ".", "parent": "$slot:ar-runtime-controller",
                "worldState": "../.resoloop/slum02/state/slum02.json",
                "deployState": "../.resoloop/slum02/flux/ar-ads.json",
                "modules": [{"name": "ar-ads", "source": "ARAds.pg", "module": "ARAds", "bindings": bindings}]}
    return {"ARAds.pg": "\n".join(headers + ["use ARState", "where {"] + body + ["}", ""]),
            "ar-ads.flux.json": json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"}


def _read_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_bytes())
    if config.get("schemaVersion") != 1 or not isinstance(config.get("enabled_keys"), list):
        raise ValueError("Invalid AR runtime config")
    retired = config.get("retired_keys", [])
    if not isinstance(retired, list) or not set(retired) <= set(config["enabled_keys"]) or len(set(retired)) != len(retired):
        raise ValueError("retired_keys must be a list of distinct enabled_keys")
    return config


def extend_configured_manifest(manifest: dict[str, Any], layout: dict[str, Any]) -> dict[str, Any]:
    """Normal generator opt-in; an empty config does not even load the registry."""
    config = _read_config(CONFIG_PATH)
    if not config["enabled_keys"]:
        return manifest
    registry = json.loads((CONFIG_PATH.parent / config["registry"]).read_bytes())
    return extend_runtime_manifest(manifest, layout, registry, enabled_keys=config["enabled_keys"],
                                   retired_keys=config.get("retired_keys", []))


def write_native_candidate(config_path: Path, output: Path) -> dict[str, Any]:
    """Write a new candidate and provenance, preserving every source and checkpoint.

    Asset declarations stay unchanged. Local relative assets are read-only symlink
    references in the new output directory, not copied/re-encoded image providers.
    Typed Flux artifacts share the same input hashes and immutable output boundary.
    """
    config_path = config_path.absolute()
    config = _read_config(config_path)
    paths = {name: (config_path.parent / config[name]).absolute() for name in ("layout", "manifest", "registry")}
    paths["config"] = config_path
    raw = {name: path.read_bytes() for name, path in paths.items()}
    if json.loads(raw["config"]) != config:
        raise ValueError("Config changed while reading inputs")
    inputs = {name: json.loads(raw[name]) for name in ("layout", "manifest", "registry")}
    candidate = extend_runtime_manifest(inputs["manifest"], inputs["layout"], inputs["registry"],
                                        enabled_keys=config["enabled_keys"],
                                        retired_keys=config.get("retired_keys", []))
    if any(path.read_bytes() != raw[name] for name, path in paths.items()):
        raise ValueError("Inputs changed while preparing candidate; re-observe into a new directory")
    # Keep original relative declarations resolvable from NEW_DIRECTORY without
    # rewriting any legacy asset source, copying geometry, or touching the project.
    links: dict[str, str] = {}
    for asset in candidate.get("assets", {}).values():
        source = asset.get("source", "")
        relative = Path(source)
        if not source or urlsplit(source).scheme or relative.is_absolute():
            continue
        if ".." in relative.parts or relative.parts[0] in {"slum02.json", "inputs.json"}:
            raise ValueError(f"Cannot safely stage relative asset path: {source}")
        target = paths["manifest"].parent / relative
        if not target.is_file():
            raise FileNotFoundError(target)
        links[str(relative)] = str(target)
    provenance = {"kind": "ar-runtime-native-staging", "applied": False, "liveGate": "closed",
                  "enabled_keys": config["enabled_keys"],
                  "retired_keys": config.get("retired_keys", []), "assetBase": str(paths["manifest"].parent),
                  "assetLinks": links,
                  "sources": {name: {"path": str(path), "sha256": hashlib.sha256(raw[name]).hexdigest()}
                              for name, path in paths.items()}}
    output = output.absolute()
    with _output_parent(output, create=True) as parent:
        assert parent is not None
        os.mkdir(output.name, dir_fd=parent)  # Never reuse/overwrite any existing output directory.
    for source, target in links.items():
        path = output / source
        with _output_parent(path, create=True) as parent:
            assert parent is not None
            os.symlink(target, path.name, dir_fd=parent)
    for name, value in (("slum02.json", candidate), ("inputs.json", provenance)):
        write_generated_file(output / name, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())
    graph = make_flux_artifacts(inputs["registry"], enabled_keys=config["enabled_keys"])
    flux_source = Path(__file__).resolve().parents[2] / "flux"
    for name in ("ARState.pg", "protograph.toml"):
        graph[name] = (flux_source / name).read_text(encoding="utf-8")
    for name, content in graph.items():
        write_generated_file(output / "flux" / name, content.encode("utf-8"))
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_native_candidate(args.config, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
