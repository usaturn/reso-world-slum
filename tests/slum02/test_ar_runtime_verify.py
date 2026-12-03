"""S: incomplete/wrong runtime observations must never become a success claim."""
from copy import deepcopy


def test_runtime_verdict_rejects_wrong_or_missing_observations():
    # Removing completeness, reference, time, effect or value comparisons must fail here.
    # Hand-derived t=5.3 (q=0, transition p=0.3): A is the current frame, B the next.
    from modeling.slum02 import ar_runtime_verify

    registry = {"displays": [
        {"stableKey": "ad-01", "displayID": "D00", "mode": "crossfade", "status": "source_only"},
        {"stableKey": "ad-02", "displayID": "D01", "mode": "glitch", "status": "source_only"},
        {"stableKey": "ad-03", "displayID": "D02", "mode": "neon-wipe", "status": "source_only"},
        {"stableKey": "ad-04", "displayID": "D03", "mode": "dissolve", "status": "source_only"},
        {"stableKey": "ad-31", "displayID": "D28", "mode": "crossfade", "status": "source_only"},  # user-changed
        {"stableKey": "ad-09", "displayID": "D08", "mode": "glitch", "status": "retired"},
    ]}

    def layer(atlas, frame, tint, visible, mask=None, cutoff=None):
        value = {"atlasIndex": atlas, "frame": frame, "tint": tint, "visible": visible,
                 "reference": f"$component:ar-runtime-texture-{atlas}", "sample": "sample-1", "timeSeconds": 5.3}
        if mask is not None:
            value["maskOffset"] = [mask, 0.0]
        if cutoff is not None:
            value["alphaCutoff"] = cutoff
        return value

    def display(display_id, a, b, line=None):
        value = {"displayID": display_id, "migrationEnabled": True, "layers": {"a": a, "b": b}}
        if line is not None:
            value["line"] = line
        return value

    observation = {
        "schemaVersion": 2,
        "provenance": {"kind": "runtime_observation", "session": "frozen-session", "sample": "sample-1"},
        "clock": {"useTestClock": True, "testSeconds": 5.3, "frozen": True, "sample": "sample-1"},
        "playbackEnabled": True,
        "displays": {
            # crossfade: sheet 0, alpha 1-p / p.
            "ad-01": display("D00", layer(0, 0, [1, 1, 1, .7], True), layer(0, 1, [1, 1, 1, .3], True)),
            # glitch: g=floor(6p)=1, j=(5+5+0)%6=4 > 1 -> current only, j%3=1 faint cyan.
            "ad-02": display("D01", layer(0, 10, [.8, 1, 1, 1], True), layer(0, 11, [1, 1, 1, 0], False)),
            # neon-wipe: e=.3, e'=.28, mask (1-e')/2=.36, line .5-e'=.22.
            "ad-03": display("D02", layer(0, 20, [1, 1, 1, 1], True, .36), layer(0, 21, [1, 1, 1, 1], True, .36),
                             {"offset": [.22, 0.0], "visible": True, "sample": "sample-1", "timeSeconds": 5.3}),
            # dissolve: sheet 3, both white; AlphaCutoff current p=.3, next 1-p=.7.
            "ad-04": display("D03", layer(0, 30, [1, 1, 1, 1], True, cutoff=.3),
                             layer(0, 31, [1, 1, 1, 1], True, cutoff=.7)),
            # D28: sheet (28+0)%24=4 -> atlas 1 frames 0/1.
            "ad-31": display("D28", layer(1, 0, [1, 1, 1, .7], True), layer(1, 1, [1, 1, 1, .3], True)),
        },
    }
    verdict = ar_runtime_verify.verify_runtime_sample(observation, time_seconds=5.3, registry=registry)
    assert verdict["status"] == "pass", verdict["problems"]
    assert verdict["runtimeVerified"] is False

    layer_corruptions = [
        ("ad-01", "a", "reference", "$component:unrelated"), ("ad-01", "a", "atlasIndex", 5),
        ("ad-01", "b", "frame", 2), ("ad-01", "b", "frame", None), ("ad-01", "b", "frame", True),
        ("ad-01", "a", "tint", [1, 1, 1, .71]), ("ad-01", "a", "tint", [1, 1, 1, float("nan")]),
        ("ad-01", "b", "visible", False), ("ad-01", "b", "sample", "other-sample"),
        ("ad-01", "b", "timeSeconds", 5.31),
        ("ad-02", "a", "tint", [1, 1, 1, 1]), ("ad-02", "b", "tint", [1, 1, 1, 1e-7]),
        ("ad-02", "b", "visible", True),
        ("ad-03", "a", "maskOffset", [.37, 0.0]), ("ad-03", "b", "maskOffset", [.36, .1]),
        ("ad-03", "b", "maskOffset", None), ("ad-01", "a", "maskOffset", [.36, 0.0]),
        ("ad-04", "a", "alphaCutoff", .31), ("ad-04", "b", "alphaCutoff", None), ("ad-01", "a", "alphaCutoff", .3),
    ]
    for key, name, field, value in layer_corruptions:
        bad = deepcopy(observation)
        target = bad["displays"][key]["layers"][name]
        if value is None and field in ("maskOffset", "alphaCutoff"):
            target.pop(field)
        else:
            target[field] = value
        assert ar_runtime_verify.verify_runtime_sample(bad, time_seconds=5.3, registry=registry)["status"] != "pass", (
            key, name, field, value)
    for mutate in [
        lambda o: o["displays"]["ad-03"]["line"].update(offset=[.23, 0.0]),
        lambda o: o["displays"]["ad-03"]["line"].update(visible=False),
        lambda o: o["displays"]["ad-03"]["line"].update(sample="other-sample"),
        lambda o: o["displays"]["ad-03"]["line"].update(timeSeconds=5.0),
        lambda o: o["displays"]["ad-03"].pop("line"),
        lambda o: o["displays"]["ad-01"].update(line=deepcopy(o["displays"]["ad-03"]["line"])),
        lambda o: o["displays"].pop("ad-31"),
        lambda o: o["displays"].update(extra=deepcopy(o["displays"]["ad-01"])),
        lambda o: o["displays"]["ad-01"]["layers"].pop("b"),
        lambda o: o["clock"].update(frozen=False),
        lambda o: o["clock"].update(testSeconds=6),
        lambda o: o["provenance"].update(kind="offline_calculation"),
        lambda o: o["displays"]["ad-01"].update(migrationEnabled=False),
        lambda o: o.update(playbackEnabled=None),
        lambda o: o.update(schemaVersion=1),
    ]:
        bad = deepcopy(observation)
        mutate(bad)
        assert ar_runtime_verify.verify_runtime_sample(bad, time_seconds=5.3, registry=registry)["status"] != "pass"
    # The registry mode is the expected effect: unknown or missing modes never pass.
    for mode in ("wipe", None):
        bad_registry = deepcopy(registry)
        bad_registry["displays"][0]["mode"] = mode
        if mode is None:
            bad_registry["displays"][0].pop("mode")
        assert ar_runtime_verify.verify_runtime_sample(observation, time_seconds=5.3, registry=bad_registry)[
            "status"] != "pass"
    assert ar_runtime_verify.verify_runtime_sample({}, time_seconds=5.3, registry=registry)["status"] != "pass"
