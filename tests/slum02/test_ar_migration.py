"""S: wrong scope/ID reuse or stale registry writes silently damage playback/ownership."""
from copy import deepcopy
import json

import pytest


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _fixture():
    ads = [
        {"id": "ad-02", "kind": "float", "anim": "spin", "mount": "tower-02",
         "position": [2, 3, 4], "rotation": 45, "size": [2, 1], "material": "holo_cyan"},
        {"id": "ad-01", "kind": "wall", "anim": "none", "mount": "tower-01",
         "position": [1, 12.919, 4], "rotation": 90, "size": [2, 1], "material": "holo_cyan"},
        # F∩S: protect the user's dedicated club players by both stable ID and mount,
        # even when the other identifying field has changed.
        {"id": "ad-29", "kind": "street", "anim": "none", "mount": "renamed-club",
         "position": [3, 3, 4], "rotation": 0, "size": [2, 1], "material": "holo_cyan"},
        {"id": "ad-30", "kind": "street", "anim": "none", "mount": "club-02",
         "position": [4, 3, 4], "rotation": 0, "size": [2, 1], "material": "holo_cyan"},
    ]
    manifest = {"schemaVersion": "1", "ownership": {"key": "slum02"},
                "slot": {"key": "root", "name": "Slum02_Slum"}, "assets": {},
                "children": [{"slot": {"key": "sector-ads", "name": "広告"}, "children": []}]}
    for spec in ads:
        key = spec["id"] + "-sprite"
        asset = "ad-sprite-dollhouse02" if spec["id"] == "ad-30" else "ad-sprite-nova-01"
        manifest["assets"][asset] = {"kind": "texture", "source": f"textures-v1/{asset}.png"}
        holder = {"slot": {"key": key, "name": "広告 表示", "position": [0, 0, 0],
                           "rotation": [0, 0, 0, 1], "scale": [1, 1, 1], "active": False},
                  "components": [
                      {"key": f"tex-{key}", "type": "FrooxEngine.StaticTexture2D",
                       "fields": {"URL": f"$asset:{asset}"}},
                      {"key": f"mat-{key}", "type": "FrooxEngine.UnlitMaterial",
                       "fields": {"Texture": f"$component:tex-{key}", "BlendMode": "Additive"}},
                      {"key": f"atlas-{key}", "type": "FrooxEngine.AtlasInfo",
                       "fields": {"GridSize": [2, 5], "GridFrames": 10}},
                      {"key": f"animator-{key}", "type": "FrooxEngine.UVAtlasAnimator",
                       "fields": {"AtlasInfo": f"$component:atlas-{key}",
                                  "ScaleField": f"$member:mat-{key}.TextureScale",
                                  "OffsetField": f"$member:mat-{key}.TextureOffset"}},
                      {"key": f"clock-{key}", "type": "FrooxEngine.TimeIntDriver",
                       "fields": {"Scale": .1, "Repeat": 10,
                                  "Target": f"$member:animator-{key}.Frame"}}], "children": []}
        for side in (["front", "back"] if spec["kind"] == "float" else ["front"]):
            face = f"{key}-{side}"
            holder["children"].append({
                "slot": {"key": face, "name": "裏面" if side == "back" else "前面",
                         "position": [0, 0, -.03 if side == "back" else .08],
                         "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
                "components": [
                    {"key": f"mesh-{face}", "type": "FrooxEngine.QuadMesh", "fields": {"Size": [2, 1]}},
                    {"key": f"renderer-{face}", "type": "FrooxEngine.MeshRenderer",
                     "fields": {"Mesh": f"$component:mesh-{face}", "Materials": [f"$component:mat-{key}"],
                                "Enabled": False}}]})
        parent = {"slot": {"key": "object-" + spec["id"],
                            "name": spec["id"] + ("-panel" if spec["anim"] == "spin" else ""),
                            "position": spec["position"], "scale": [1, 1, 1]},
                  "children": [holder], "components": []}
        if spec["id"] == "ad-01":
            # Observed Blender export precision, independently specified.
            parent["slot"]["position"] = [1, 12.918999671936035, 4]
        if spec["anim"] == "spin":
            parent["components"].append({"key": "spin-02", "type": "FrooxEngine.Spinner",
                                         "fields": {"_target": "$slot-member:object-ad-02.Rotation"}})
        manifest["children"][0]["children"].append(parent)
    # Similar names and a shared material do NOT extend the mutation boundary to a stall.
    manifest["children"].append({"slot": {"key": "yatai-sign", "name": "ad-01 Sprite 看板"},
                                  "components": [{"key": "stall-renderer", "type": "FrooxEngine.MeshRenderer",
                                                  "fields": {"Materials": ["$component:mat-ad-01-sprite"]}}]})
    return {"ads": ads, "signs": [{"id": "yatai-sign", "banner": "yatai-01-junk"}]}, manifest


def test_preparation_preserves_exclusions_ids_and_source(tmp_path):
    # Breaks caught: name-only target selection, ID renumbering/reuse, loss of settings,
    # shared-material scope expansion, false live success and overwriting a newer registry.
    from modeling.slum02.ar_migration import (
        assign_initial_modes, build_registry, inventory_from_manifest, prepare_migration, save_registry,
    )

    layout, manifest = _fixture()
    original = deepcopy((layout, manifest))
    registry = build_registry(layout["ads"], None)
    by_key = {d["stableKey"]: d for d in registry["displays"]}
    # New records receive DisplayID % 3 (crossfade/dissolve/neon-wipe) once; a new registry is born assigned.
    assert registry["modeAssignment"] == "displayID-mod-3-dissolve"
    assert [d["mode"] for d in registry["displays"]] == ["crossfade", "dissolve"]
    assert {k: d["displayID"] for k, d in by_key.items()} == {"ad-01": "D00", "ad-02": "D01"}
    assert by_key["ad-02"]["sides"] == ["front", "back"]
    assert {d["stableKey"] for d in registry["excluded"]} == {"ad-29", "ad-30"}
    assert all("displayID" not in d for d in registry["excluded"])
    by_key["ad-01"]["mode"] = "custom-preserved"
    registry = deepcopy(registry)
    registry["displays"] = list(by_key.values())
    assert build_registry(list(reversed(layout["ads"])), registry) == registry
    # S: different strings can alias the same playback ID and silently break exclusion.
    aliased = deepcopy(registry)
    aliased["displays"][1]["displayID"] = "D000"  # Other device already owns D00.
    with pytest.raises(ValueError):
        build_registry(layout["ads"], aliased)
    extra = dict(layout["ads"][0], id="ad-31")
    grown = build_registry([extra, *layout["ads"]], registry)
    assert {d["stableKey"]: d["displayID"] for d in grown["displays"]} == {
        "ad-01": "D00", "ad-02": "D01", "ad-31": "D02"}
    reduced = build_registry([layout["ads"][0], extra], grown)
    assert next(d for d in reduced["displays"] if d["stableKey"] == "ad-01")["status"] == "retired"
    fourth = build_registry([extra, dict(extra, id="ad-32")], reduced)
    assert next(d for d in fourth["displays"] if d["stableKey"] == "ad-32")["displayID"] == "D03"
    protected_mount = build_registry([dict(extra, mount="club-01")], registry)
    assert "ad-31" not in {d["stableKey"] for d in protected_mount["displays"]}

    inventory = inventory_from_manifest(layout, manifest, registry)
    assert {d["stableKey"] for d in inventory["displays"]} == {"ad-01", "ad-02"}
    item = next(d for d in inventory["displays"] if d["stableKey"] == "ad-01")
    assert item["matchStatus"] == "source_only"
    assert item["sprite"]["slot"]["active"] is False
    assert item["faces"][0]["renderer"]["fields"]["Enabled"] is False
    assert "stall-renderer" in item["materials"][0]["referencedBy"]
    assert "stall-renderer" not in inventory["intentComponentKeys"]
    # A local provider used by a stall (and its texture dependency) must survive.
    assert "mat-ad-01-sprite" not in inventory["intentComponentKeys"]
    assert "tex-ad-01-sprite" not in inventory["intentComponentKeys"]
    assert item["unknown"]  # Runtime world transform/Active/Enabled must not be fabricated.
    broken = deepcopy(manifest)
    broken["children"][0]["children"].append(deepcopy(broken["children"][0]["children"][1]))
    ambiguous = inventory_from_manifest(layout, broken, registry)
    assert next(d for d in ambiguous["displays"] if d["stableKey"] == "ad-01")["matchStatus"] == "needs_review"
    wrong = deepcopy(manifest)
    wrong["children"][0]["children"][1]["slot"]["position"] = [999, 0, 0]
    assert next(d for d in inventory_from_manifest(layout, wrong, registry)["displays"]
                if d["stableKey"] == "ad-01")["matchStatus"] == "needs_review"
    assert (layout, manifest) == original

    # Initial assignment: once, only crossfade records, user modes/IDs/state kept.
    legacy = deepcopy(registry)
    del legacy["modeAssignment"]
    legacy["displays"] += [
        {"stableKey": "ad-40", "displayID": "D03", "mode": "crossfade", "sides": ["front"], "status": "source_only"},
        {"stableKey": "ad-41", "displayID": "D05", "mode": "crossfade", "sides": ["front"], "status": "retired"},
        {"stableKey": "ad-42", "displayID": "D04", "mode": "glitch", "sides": ["front"], "status": "needs_review"},
    ]
    legacy["nextDisplayID"] = 6
    for d in legacy["displays"][:2]:
        d["mode"] = "crossfade"
    legacy["displays"][0]["mode"] = "custom-preserved"
    legacy_snapshot = deepcopy(legacy)
    assigned = assign_initial_modes(legacy)
    assert legacy == legacy_snapshot
    assert assigned["modeAssignment"] == "displayID-mod-3-dissolve"
    assert [d["mode"] for d in assigned["displays"]] == [
        "custom-preserved", "dissolve", "crossfade", "crossfade", "glitch"]
    assert [{k: v for k, v in d.items() if k != "mode"} for d in assigned["displays"]] == [
        {k: v for k, v in d.items() if k != "mode"} for d in legacy["displays"]]
    assert assign_initial_modes(assigned) == assigned
    reassigned = deepcopy(assigned)  # a later user edit is never overwritten by a second call
    reassigned["displays"][2]["mode"] = "crossfade"
    assert assign_initial_modes(reassigned) == reassigned
    # save_registry allows the one-time rewrite, then rejects any later mode change.
    save_path = tmp_path / "mode-registry.json"
    legacy_bytes = (json.dumps(legacy, ensure_ascii=False, indent=2) + "\n").encode()
    save_path.write_bytes(legacy_bytes)
    # First assignment may not change a user's mode or choose a non-default value.
    for tweak in (lambda r: r["displays"][0].update(mode="crossfade"),
                  lambda r: r["displays"][2].update(mode="neon-wipe")):
        wrong = deepcopy(assigned)
        tweak(wrong)
        with pytest.raises(ValueError):
            save_registry(save_path, wrong, previous_bytes=legacy_bytes, backup_dir=tmp_path / "mode-backups")
    save_registry(save_path, assigned, previous_bytes=legacy_bytes, backup_dir=tmp_path / "mode-backups")
    after_assign = save_path.read_bytes()
    assert json.loads(after_assign) == assigned
    for tweak in (lambda r: r["displays"][1].update(mode="neon-wipe"),
                  lambda r: r["displays"][3].update(mode="glitch"),
                  lambda r: r.pop("modeAssignment")):
        changed = deepcopy(assigned)
        tweak(changed)
        with pytest.raises(ValueError):
            save_registry(save_path, changed, previous_bytes=after_assign, backup_dir=tmp_path / "mode-backups")
        assert save_path.read_bytes() == after_assign
    root = tmp_path / "project"
    lp, mp = root / "content/slum02/layout.json", root / "content/slum02/slum02.json"
    report = tmp_path / "atlas-report.json"
    _write_json(lp, layout)
    _write_json(mp, manifest)
    _write_json(report, {"schemaVersion": 1, "pixelVerified": True, "frameCount": 240,
                         "inputs": [], "outputs": [], "frames": []})
    preserved = {p: p.read_bytes() for p in (lp, mp, report)}
    out, backups = tmp_path / "reports-v1", tmp_path / "backups"
    preview = prepare_migration(root, report, out, backup_dir=backups)
    assert preview["applied"] is False and preview["liveVerified"] is False
    assert preview["runtimeStatus"] == "blocked_missing_dll"
    assert {d["stableKey"] for d in preview["intentions"]} == {"ad-01", "ad-02"}
    rp = root / "content/slum02/ar-ads-displays-v1.json"
    first = rp.read_bytes()
    outputs = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (rp, *out.iterdir())}
    assert prepare_migration(root, report, out, backup_dir=backups) == preview
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in outputs} == outputs
    _write_json(lp, dict(layout, ads=[*layout["ads"], extra]))
    prepare_migration(root, report, tmp_path / "reports-v2", backup_dir=backups)
    assert first in [p.read_bytes() for p in backups.iterdir()]
    loaded = rp.read_bytes()
    latest = json.loads(loaded)
    assert next(d for d in latest["displays"] if d["stableKey"] == "ad-31")["displayID"] == "D02"
    legitimate = build_registry([*layout["ads"], extra, dict(extra, id="ad-32")], latest)
    save_registry(rp, legitimate, previous_bytes=loaded, backup_dir=backups)
    assert json.loads(rp.read_bytes())["nextDisplayID"] == 4
    intervening = rp.read_bytes()
    with pytest.raises(FileExistsError):
        save_registry(rp, legitimate, previous_bytes=loaded, backup_dir=backups)
    assert rp.read_bytes() == intervening
    link = tmp_path / "registry-link.json"
    link.symlink_to(rp)
    with pytest.raises((FileExistsError, OSError)):
        save_registry(link, legitimate, previous_bytes=intervening, backup_dir=backups)
    assert rp.read_bytes() == intervening
    # A changed source cannot silently replace an immutable report set.
    with pytest.raises(FileExistsError):
        prepare_migration(root, report, out, backup_dir=backups)
    assert rp.read_bytes() == intervening
    _write_json(lp, layout)
    assert {p: p.read_bytes() for p in preserved} == preserved
