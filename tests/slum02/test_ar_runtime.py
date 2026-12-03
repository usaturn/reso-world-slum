"""S: staging the wrong item/ID/drive target silently damages existing displays."""
from copy import deepcopy
import json

import pytest

from tests.slum02.test_ar_migration import _fixture


def _walk(node):
    yield node
    for child in node.get("children", []):
        yield from _walk(child)


def test_runtime_extension_preserves_scope_identity_and_bindings(tmp_path):
    # Breaks caught: name-only scope, per-face IDs, per-item image duplication,
    # wrong mux/UV targets, open gates, managed derived fields, legacy resurrection,
    # source mutation, renumbering after layout reorder and unsafe proposal overwrite.
    # This is a frozen hand-authored fixture, not a listing of current project files.
    from modeling.slum02 import ar_runtime
    from modeling.slum02.ar_migration import build_registry
    from modeling.slum02.postprocess import ad_sprite_slots

    layout, manifest = _fixture()
    manifest["assets"]["ad-sprite-dollhouse01"] = {"kind": "texture", "source": "textures-v1/ad-sprite-dollhouse01.png"}
    for node in _walk(manifest):
        for component in node.get("components", []):
            if component["key"] == "tex-ad-29-sprite":
                component["fields"]["URL"] = "$asset:ad-sprite-dollhouse01"
    manifest["children"].append({"slot": {"key": "textures", "name": "Slum02_Textures"},
                                 "components": [{"key": "preserved-panner", "type": "FrooxEngine.Panner2D",
                                                 "fields": {"_target": "$member:unrelated.NearTextureOffset"}}]})
    extra = dict(layout["ads"][1], id="ad-31")
    extra_parent = json.loads(json.dumps(manifest["children"][0]["children"][1]).replace("ad-01", "ad-31"))
    manifest["children"][0]["children"].append(extra_parent)
    layout["ads"].append(extra)
    registry = build_registry(layout["ads"], None)
    # D00 crossfade, D01 dissolve (default). Make the two-sided D01 a neon-wipe device.
    assert [d["mode"] for d in registry["displays"]] == ["crossfade", "dissolve", "neon-wipe"]
    next(d for d in registry["displays"] if d["stableKey"] == "ad-02")["mode"] = "neon-wipe"
    original = deepcopy((manifest, layout, registry))
    result = ar_runtime.extend_runtime_manifest(manifest, layout, registry, enabled_keys=["ad-02", "ad-01"])
    assert (manifest, layout, registry) == original
    old_nodes = {n["slot"]["key"]: n for n in _walk(manifest)}
    nodes = {n["slot"]["key"]: n for n in _walk(result)}
    components = {c["key"]: c for n in nodes.values() for c in n.get("components", [])}
    # No existing transform, parent, mesh, ordered renderer binding, clock or shared user changes.
    for key, old in old_nodes.items():
        assert nodes[key]["slot"] == old["slot"]
        assert [c for c in nodes[key].get("components", []) if c["key"] in
                {c["key"] for c in old.get("components", [])}] == old.get("components", [])
        assert [c["slot"]["key"] for c in nodes[key].get("children", []) if c["slot"]["key"] in old_nodes] == [
            c["slot"]["key"] for c in old.get("children", [])]
    assert result["assets"] | manifest["assets"] == result["assets"]
    providers = [c for c in components.values() if c["key"].startswith("ar-runtime-texture-")]
    assert len(providers) == 6
    assert len({c["fields"]["URL"] for c in providers}) == 6
    for i in range(6):
        provider = components[f"ar-runtime-texture-{i}"]
        assert provider["type"] == "FrooxEngine.StaticTexture2D"
        assert provider in nodes[f"ar-runtime-texture-slot-{i}"]["components"]
        assert provider["fields"]["URL"] == f"$asset:ar-runtime-atlas-{i}"
    assert nodes["ar-runtime-resources"] in nodes["textures"]["children"]
    assert components["ar-runtime-atlas-info"]["fields"] == {"GridSize": [8, 5], "GridFrames": 40}
    # S: managing these defaults on every apply silently loses the user's saved
    # clock, playback and migration settings. Initialize them only on creation;
    # DisplayID below remains authoritative managed configuration, not user state.
    for key, default in {
        "ar-runtime-use-test-clock": False,
        "ar-runtime-test-seconds": 0.0,
        "ar-runtime-playback-enabled": False,
        "ad-01-ar-migration-enabled": False,
        "ad-02-ar-migration-enabled": False,
    }.items():
        assert "Value" not in components[key].get("fields", {}), f"{key} would reset saved state on reapply"
        assert components[key].get("initialFields") == {"Value": default}
    # One shared effect set (never per device); mask/line parts only on neon-wipe devices.
    # S: a compressed or sRGB-converted dissolve mask silently breaks the complementary
    # noise (most texels drop out mid-transition); it must stay uncompressed and linear.
    noise = {"Uncompressed": True, "PreferredProfile": "Linear"}
    for key, source, texture_fields in [("mask-a", "mask-a", {}), ("mask-b", "mask-b", {}),
                                        ("neon-line", "neon-line", {}),
                                        ("dissolve-a", "dissolve-a-v2", noise), ("dissolve-b", "dissolve-b-v2", noise)]:
        assert [c["key"] for n in _walk(result) for c in n.get("components", [])].count(f"ar-runtime-{key}") == 1
        effect = components[f"ar-runtime-{key}"]
        assert effect["type"] == "FrooxEngine.StaticTexture2D"
        assert effect["fields"] == {"URL": f"$asset:ar-runtime-{key}", "FilterMode": "Bilinear",
                                    "WrapModeU": "Clamp", "WrapModeV": "Clamp", "MipMaps": False} | texture_fields
        assert result["assets"][f"ar-runtime-{key}"] == {"kind": "texture", "source": f"ar-effects-v1/{source}.png"}
        assert any(effect in n.get("components", []) and n in nodes["ar-runtime-resources"]["children"]
                   for n in nodes.values())
    assert not any(k.startswith("ad-01-ar-line") for k in nodes | components)
    for layer in ("a", "b"):
        plain = components[f"ad-01-ar-{layer}-material"]
        assert not {"MaskScale", "MaskOffset"} & plain["fields"].keys()
        assert not any(k.startswith("Mask") or k == "AlphaCutoff" for k in plain["initialFields"])
        wipe = components[f"ad-02-ar-{layer}-material"]
        assert wipe["fields"]["MaskTexture"] == f"$component:ar-runtime-mask-{layer}"
        assert wipe["fields"]["MaskScale"] == [0.5, 1] and wipe["fields"]["MaskMode"] == "MultiplyAlpha"
        assert "MaskOffset" not in wipe["fields"] and "MaskOffset" in wipe["initialFields"]
        # S: Texture is mux-driven; declaring it breaks identity on reapply.
        assert "Texture" not in wipe["fields"] and "Texture" not in wipe["initialFields"]
    line_material = components["ad-02-ar-line-material"]
    assert line_material["fields"]["Texture"] == "$component:ar-runtime-neon-line"  # fixed, undriven
    assert line_material["fields"]["BlendMode"] == "Additive"
    assert "TextureOffset" not in line_material["fields"] and "TextureOffset" in line_material["initialFields"]
    assert nodes["ad-02-ar-line"] in nodes["ad-02-sprite"]["children"]
    assert components["ad-02-ar-line-visible"]["fields"]["Drives"] == [
        f"$member:ad-02-ar-line-{s}-renderer.Enabled" for s in ("front", "back")]
    for side in ("front", "back"):
        line_renderer = components[f"ad-02-ar-line-{side}-renderer"]
        assert line_renderer["fields"]["Materials"] == ["$component:ad-02-ar-line-material"]
        assert line_renderer["fields"]["Mesh"] == f"$component:mesh-ad-02-sprite-{side}"
        assert line_renderer["initialFields"]["Enabled"] is False and "Enabled" not in line_renderer["fields"]
    for ad, display, sides in [("ad-01", 0, ["front"]), ("ad-02", 1, ["front", "back"])]:
        holder = nodes[f"{ad}-sprite"]
        roots = [c for c in holder["components"] if c["type"] == "FrooxEngine.ObjectRoot"]
        assert len(roots) == 1
        assert components[f"{ad}-ar-display-id"]["fields"]["Value"] == display
        for layer in ("a", "b"):
            key = f"{ad}-ar-{layer}"
            assert nodes[key] in holder["children"]
            mat, mux, animator = (components[f"{key}-{suffix}"] for suffix in ("material", "mux", "animator"))
            assert mux["fields"]["Assets"] == [f"$component:ar-runtime-texture-{i}" for i in range(6)]
            assert mux["fields"]["Target"] == f"$member:{key}-material.Texture"
            assert mux["initialFields"]["Index"] == 0 and "Index" not in mux["fields"]
            assert animator["fields"] == {"AtlasInfo": "$component:ar-runtime-atlas-info",
                                           "ScaleField": f"$member:{key}-material.TextureScale",
                                           "OffsetField": f"$member:{key}-material.TextureOffset"}
            assert animator["initialFields"]["Frame"] == 0 and "Frame" not in animator["fields"]
            assert mat["initialFields"]["TintColor"] == [1, 1, 1, 0]
            assert not {"TintColor", "Texture", "TextureScale", "TextureOffset"} & mat["fields"].keys()
            # S: a declared Texture reference is saved as an identity selector; after the
            # mux switches it, reapply fails to resolve and creates duplicate materials.
            assert "Texture" not in mat["initialFields"]
            if len(sides) > 1:
                visibility = components[f"{key}-visible"]
                assert visibility["type"] == "[FrooxEngine]FrooxEngine.ValueMultiDriver<bool>"
                assert visibility["fields"]["Drives"] == [f"$member:{key}-{side}-renderer.Enabled" for side in sides]
                assert visibility["initialFields"] == {"Value": False}
            for side in sides:
                face = nodes[f"{key}-{side}"]
                source = old_nodes[f"{ad}-sprite-{side}"]
                for attr in ("position", "rotation", "scale"):
                    assert face["slot"][attr] == source["slot"][attr]
                renderer = components[f"{key}-{side}-renderer"]
                assert renderer["fields"]["Mesh"] == f"$component:mesh-{ad}-sprite-{side}"
                assert renderer["fields"]["Materials"] == [f"$component:{key}-material"]
                assert "Enabled" not in renderer["fields"]
                assert renderer["initialFields"]["Enabled"] is False
                assert not any(c["type"] == "FrooxEngine.ObjectRoot" for c in face["components"])
    for key in ("ad-29-sprite", "ad-30-sprite", "ad-31-sprite", "yatai-sign"):
        assert nodes[key] == old_nodes[key]
    assert ar_runtime.extend_runtime_manifest(result, layout, registry, enabled_keys=["ad-01", "ad-02"]) == result
    reordered = dict(layout, ads=list(reversed(layout["ads"])))
    assert ar_runtime.extend_runtime_manifest(manifest, reordered, registry, enabled_keys=["ad-01", "ad-02"]) == result
    # Retirement drops only the retired device's legacy display parts (and its now unused
    # image); a rerun must not resurrect them or change the AR layers, even on a mode change.
    unique = deepcopy(manifest)
    unique["assets"]["ad-sprite-nova-02"] = {"kind": "texture", "source": "textures-v1/ad-sprite-nova-02.png"}
    next(c for n in _walk(unique) for c in n.get("components", []) if c["key"] == "tex-ad-02-sprite"
         )["fields"]["URL"] = "$asset:ad-sprite-nova-02"
    both = ["ad-01", "ad-02"]
    staged = ar_runtime.extend_runtime_manifest(unique, layout, registry, enabled_keys=both)
    retired = ar_runtime.extend_runtime_manifest(unique, layout, registry, enabled_keys=both, retired_keys=["ad-02"])
    legacy_parts = {f"{p}-ad-02-sprite" for p in ("tex", "mat", "atlas", "animator", "clock")} | {
        f"renderer-ad-02-sprite-{s}" for s in ("front", "back")}
    expected = deepcopy(staged)
    del expected["assets"]["ad-sprite-nova-02"]
    for node in _walk(expected):
        if "components" in node:
            node["components"] = [c for c in node["components"] if c["key"] not in legacy_parts]
    assert retired == expected  # ad-01 (shared with the stall), ad-29/30/31 and meshes untouched
    assert ar_runtime.extend_runtime_manifest(retired, layout, registry, enabled_keys=both,
                                              retired_keys=["ad-02"]) == retired
    crossfade = deepcopy(registry)
    next(d for d in crossfade["displays"] if d["stableKey"] == "ad-02")["mode"] = "crossfade"
    changed = ar_runtime.extend_runtime_manifest(retired, layout, crossfade, enabled_keys=both, retired_keys=["ad-02"])
    assert not any(k.startswith("ad-02-ar-line") for n in _walk(changed) for k in
                   [n["slot"]["key"]] + [c["key"] for c in n.get("components", [])])
    # S: apply writes only declared members of an existing material. Leaving neon-wipe or
    # dissolve must declare an empty MaskTexture and the default MaskMode/AlphaCutoff, or the
    # world keeps the mask and hides the layer while diff and the verifier still pass.
    def effect_fields(manifest_):
        materials = {c["key"]: c for n in _walk(manifest_) for c in n.get("components", [])}
        return [({k: v for k, v in materials[f"ad-02-ar-{layer}-material"]["fields"].items()
                  if k.startswith("Mask") or k == "AlphaCutoff"},
                 materials[f"ad-02-ar-{layer}-material"]["initialFields"]) for layer in ("a", "b")]
    assert effect_fields(changed) == [({"MaskTexture": None, "MaskMode": "MultiplyAlpha", "AlphaCutoff": 0.5},
                                       {"TintColor": [1, 1, 1, 0]})] * 2
    assert ar_runtime.extend_runtime_manifest(unique, layout, crossfade, enabled_keys=both,
                                              retired_keys=["ad-02"]) == changed
    assert ar_runtime.extend_runtime_manifest(changed, layout, registry, enabled_keys=both,
                                              retired_keys=["ad-02"]) == retired
    # neon-wipe -> dissolve: the noise mask fixes MaskScale/MaskOffset (no neon-wipe leftovers)
    # and its driven AlphaCutoff only initializes; dissolve -> crossfade resets like above.
    dissolve = deepcopy(registry)
    next(d for d in dissolve["displays"] if d["stableKey"] == "ad-02")["mode"] = "dissolve"
    dissolved = ar_runtime.extend_runtime_manifest(retired, layout, dissolve, enabled_keys=both,
                                                   retired_keys=["ad-02"])
    assert not any(k.startswith("ad-02-ar-line") for n in _walk(dissolved) for k in
                   [n["slot"]["key"]] + [c["key"] for c in n.get("components", [])])
    assert effect_fields(dissolved) == [
        ({"MaskTexture": f"$component:ar-runtime-dissolve-{layer}", "MaskMode": "AlphaClip",
          "MaskScale": [1, 1], "MaskOffset": [0, 0]}, {"TintColor": [1, 1, 1, 0], "AlphaCutoff": 1}) for layer in "ab"]
    assert ar_runtime.extend_runtime_manifest(unique, layout, dissolve, enabled_keys=both,
                                              retired_keys=["ad-02"]) == dissolved
    assert ar_runtime.extend_runtime_manifest(dissolved, layout, crossfade, enabled_keys=both,
                                              retired_keys=["ad-02"]) == changed
    assert ar_runtime.extend_runtime_manifest(dissolved, layout, registry, enabled_keys=both,
                                              retired_keys=["ad-02"]) == retired
    for bad in (["ad-01"], ["ad-31"]):  # shared material / not enabled
        with pytest.raises(ValueError):
            ar_runtime.extend_runtime_manifest(unique, layout, registry, enabled_keys=both, retired_keys=bad)
    broken = deepcopy(retired)
    next(n for n in _walk(broken) if n["slot"]["key"] == "ad-02-sprite")["children"] = []
    with pytest.raises(ValueError):
        ar_runtime.extend_runtime_manifest(broken, layout, registry, enabled_keys=both, retired_keys=["ad-02"])
    # A later persistent allocation is not capped at the known 28, nor per-face.
    grown_manifest, grown_layout, grown_registry = deepcopy((manifest, layout, registry))
    added = json.loads(json.dumps(extra_parent).replace("ad-31", "ad-32"))
    grown_manifest["children"][0]["children"].append(added)
    grown_layout["ads"].append(dict(extra, id="ad-32"))
    grown_registry["displays"].append({"stableKey": "ad-32", "displayID": "D28", "mode": "neon-wipe",
                                        "sides": ["front"], "status": "source_only"})
    grown_registry["nextDisplayID"] = 29
    grown = ar_runtime.extend_runtime_manifest(grown_manifest, grown_layout, grown_registry,
                                                enabled_keys=["ad-32", "ad-02", "ad-01"])
    grown_nodes = {n["slot"]["key"]: n for n in _walk(grown)}
    for key in ("ad-01-sprite", "ad-02-sprite", "ad-29-sprite", "ad-30-sprite"):
        assert grown_nodes[key] == nodes[key]
    assert next(c for c in grown_nodes["ad-32-sprite"]["components"]
                if c["key"] == "ad-32-ar-display-id")["fields"]["Value"] == 28
    # Single-sided neon-wipe: the line renderer is driven directly (no fan-out driver).
    grown_components = {c["key"]: c for n in _walk(grown) for c in n.get("components", [])}
    assert "ad-32-ar-line-visible" not in grown_components
    assert grown_components["ad-32-ar-line-front-renderer"]["initialFields"]["Enabled"] is False
    bogus = deepcopy(grown_registry)
    bogus["displays"][-1]["mode"] = "wipe"
    with pytest.raises(ValueError):
        ar_runtime.extend_runtime_manifest(grown_manifest, grown_layout, bogus, enabled_keys=["ad-32"])
    # Stable binding safety: graph consumers must select this device, not another
    # face/session, and generated growth must retain the persisted D28 identity.
    graph_registry = deepcopy(grown_registry)
    next(d for d in graph_registry["displays"] if d["stableKey"] == "ad-01")["mode"] = "dissolve"
    artifacts = ar_runtime.make_flux_artifacts(graph_registry, enabled_keys=["ad-32", "ad-02", "ad-01"])
    binding = json.loads(artifacts["ar-ads.flux.json"])["modules"][0]["bindings"]
    assert binding["D28ID"] == {"target": "$member:ad-32-ar-display-id.Value", "mode": "source"}
    assert binding["D01AVisible"] == {"target": "$member:ad-02-ar-a-visible.Value", "mode": "drive"}
    assert binding["D00AVisible"] == {"target": "$member:ad-01-ar-a-front-renderer.Enabled", "mode": "drive"}
    assert binding["D28BFrame"] == {"target": "$member:ad-32-ar-b-animator.Frame", "mode": "drive"}
    assert all(value["target"].startswith("$member:") for value in binding.values())
    # Effect outputs drive only the effect parts of the same device; the registry mode
    # reaches ARState as a constant and every visibility output stays behind the gate.
    assert binding["D01AMask"] == {"target": "$member:ad-02-ar-a-material.MaskOffset", "mode": "drive"}
    assert binding["D01BMask"] == {"target": "$member:ad-02-ar-b-material.MaskOffset", "mode": "drive"}
    assert binding["D01LineOffset"] == {"target": "$member:ad-02-ar-line-material.TextureOffset", "mode": "drive"}
    assert binding["D01LineVisible"] == {"target": "$member:ad-02-ar-line-visible.Value", "mode": "drive"}
    assert binding["D28LineVisible"] == {"target": "$member:ad-32-ar-line-front-renderer.Enabled", "mode": "drive"}
    assert binding["D00ACutoff"] == {"target": "$member:ad-01-ar-a-material.AlphaCutoff", "mode": "drive"}
    assert binding["D00BCutoff"] == {"target": "$member:ad-01-ar-b-material.AlphaCutoff", "mode": "drive"}
    assert len(binding) == 3 + 3 * 10 + 2 * 4 + 2  # neon-wipe adds exactly 4, dissolve 2 per device
    source = artifacts["ARAds.pg"]
    for prefix, mode in (("D00", 3), ("D01", 2), ("D28", 2)):
        assert f"{prefix}State = ARState(DisplayID={prefix}ID, TimeSeconds=Time, Mode={mode});" in source
    visible_ports = [name for name in binding if name.endswith("Visible")]
    assert len(visible_ports) == 3 * 2 + 2
    for port in visible_ports:
        assert f"    {port} = if {port[:3]}Gate then {port[:3]}State.{port[3:]} else false;" in source
    with pytest.raises(ValueError):
        ar_runtime.make_flux_artifacts(bogus, enabled_keys=["ad-32"])
    # Removed layouts fail closed rather than silently selecting a similarly named device.
    with pytest.raises(ValueError):
        ar_runtime.extend_runtime_manifest(manifest, dict(layout, ads=[extra]), registry, enabled_keys=["ad-01"])
    with pytest.raises(ValueError):
        ar_runtime.extend_runtime_manifest(manifest, layout, registry, enabled_keys=["ad-29"])
    assert ar_runtime.extend_runtime_manifest(manifest, layout, registry, enabled_keys=[]) == manifest

    # Real config consumer: default generation remains legacy; opt-in re-generation retains staging.
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"schemaVersion": 1, "enabled_keys": [], "registry": "registry.json"}))
    (tmp_path / "registry.json").write_text(json.dumps(registry))
    previous_config = ar_runtime.CONFIG_PATH
    try:
        ar_runtime.CONFIG_PATH = config
        legacy = deepcopy(manifest)
        ad_sprite_slots(legacy, layout)
        assert not any(n["slot"]["key"].startswith("ad-01-ar-") for n in _walk(legacy))
        config.write_text(json.dumps({"schemaVersion": 1, "enabled_keys": ["ad-01", "ad-02"],
                                      "registry": "registry.json", "layout": "layout.json", "manifest": "manifest.json"}))
        staged = deepcopy(result)
        ad_sprite_slots(staged, reordered)
        assert staged == result
        (tmp_path / "layout.json").write_text(json.dumps(layout))
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        for asset in result["assets"].values():
            asset_path = tmp_path / asset["source"]
            asset_path.parent.mkdir(parents=True, exist_ok=True)
            asset_path.write_bytes(b"local native fixture asset")
        out = tmp_path / "proposal"
        ar_runtime.write_native_candidate(config, out)
        saved = {p: p.read_bytes() for p in (config, tmp_path / "registry.json", tmp_path / "manifest.json")}
        assert json.loads((out / "slum02.json").read_text()) == result
        assert json.loads((out / "inputs.json").read_text())["applied"] is False
        with pytest.raises(FileExistsError):
            ar_runtime.write_native_candidate(config, out)
        assert {p: p.read_bytes() for p in saved} == saved
        # S: a full regeneration reaches the pipeline entry; dropping the config's retired_keys
        # there silently resurrects the retired device's legacy display parts.
        config.write_text(json.dumps({"schemaVersion": 1, "enabled_keys": both, "retired_keys": ["ad-02"],
                                      "registry": "registry.json"}))
        regenerated = deepcopy(manifest)
        ad_sprite_slots(regenerated, layout)
        assert not legacy_parts & {c["key"] for n in _walk(regenerated) for c in n.get("components", [])}
        assert regenerated == ar_runtime.extend_runtime_manifest(manifest, layout, registry, enabled_keys=both,
                                                                 retired_keys=["ad-02"])
    finally:
        ar_runtime.CONFIG_PATH = previous_config
