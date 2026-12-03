"""Pure two-layer AR playback (revision 1) and an OFFLINE (sheet, frame) exclusion audit.

Run: uv run python -m modeling.slum02.ar_schedule --output FILE
No world, SDK, clock, image input or network is consulted by the schedule.
Sheet/frame indices are zero-based. Returned layers are in physical A, B order.
flux/ARState.pg implements the same expressions: floating-point operations in the same
order and types; integer remainders are reduced in a different order to the same values.
ARState.pg hard-codes the effect constants below (glitch steps and colours, neon margin,
MaskScale): change them there together with this module.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

# Transition effects (Spec 9). Initial assignment is DisplayID % 3 over DEFAULT_MODES,
# recorded once in the registry; glitch is used only when the registry names it.
# Constants here are the single Python place for effect tuning values;
# flux/ARState.pg repeats them as literals and must be changed with them.
MODES = ("crossfade", "glitch", "neon-wipe", "dissolve")  # index = ARState Mode
DEFAULT_MODES = ("crossfade", "dissolve", "neon-wipe")      # by DisplayID % 3
FRAME_SECONDS = 6.0            # one frame: 5 s display + 1 s transition (Spec 7)
DISPLAY_SECONDS = 5.0
FRAMES_PER_SHEET = 10
SHEET_COUNT = 24
WHITE = (1.0, 1.0, 1.0, 1.0)
HIDDEN = (1.0, 1.0, 1.0, 0.0)  # every hidden layer carries alpha 0 (additive blending)
GLITCH_STEPS = 6               # 1/6-second steps of the 1-second transition
GLITCH_COLORS = (WHITE, (0.8, 1.0, 1.0, 1.0), (1.0, 0.8, 1.0, 1.0))  # by j % 3: white, faint cyan/magenta
NEON_MARGIN = 0.05             # e' = -MARGIN + e * (1 + 2 * MARGIN): boundary leaves the face
NEON_MASK_SCALE = (0.5, 1.0)   # MaskScale of both layer materials (MaskOffset follows it)
NEON_LINE_COLOR = (0.3, 1.0, 1.0, 1.0)  # scan line TintColor (cyan)
# dissolve: AlphaClip on complementary shared noise (A = n, B = 1 - n), unscaled.
DISSOLVE_MASK_SCALE = (1.0, 1.0)
DISSOLVE_MASK_OFFSET = (0.0, 0.0)


def neon_mask_offset(edge: float) -> float:
    """MaskOffset.x placing the half-white mask boundary (mask u = 0.5) at face x = edge."""
    return 0.5 - NEON_MASK_SCALE[0] * edge


def default_mode(display_id: int) -> str:
    if not isinstance(display_id, int) or isinstance(display_id, bool) or display_id < 0:
        raise ValueError("display_id must be a nonnegative integer")
    return DEFAULT_MODES[display_id % 3]


@dataclass(frozen=True, slots=True)
class LayerState:
    layer: int
    sheet: int
    frame: int
    atlas_index: int
    atlas_frame: int
    tint: tuple[float, float, float, float]
    visible: bool
    mask_offset: float | None  # MaskOffset.x (y is always 0); neon-wipe only
    alpha_cutoff: float | None  # AlphaCutoff; dissolve only (a hidden layer keeps 1)

    @property
    def alpha(self) -> float:
        return self.tint[3]


@dataclass(frozen=True, slots=True)
class LineState:
    visible: bool
    offset: float  # scan line TextureOffset.x (y is always 0)


@dataclass(frozen=True, slots=True)
class Playback:
    layers: tuple[LayerState, LayerState]
    line: LineState | None  # neon-wipe only


def _layer(layer: int, cell: tuple[int, int], tint: tuple[float, float, float, float],
           visible: bool, mask_offset: float | None, alpha_cutoff: float | None) -> LayerState:
    sheet, frame = cell
    return LayerState(layer, sheet, frame, sheet // 4, sheet % 4 * 10 + frame,
                      tint if visible else HIDDEN, visible, mask_offset, alpha_cutoff)


def state_at(display_id: int, time_seconds: float, mode: str) -> Playback:
    """Calculate playback solely from a nonnegative ID, finite elapsed time and effect.

    q = floor(t/6) numbers frames; [0,5) of each frame displays the current frame,
    [5,6) transitions to the next one. Physical layers alternate with q parity, so
    the layer that appears keeps its cell as the next frame's current layer and a
    layer changes cell only when it becomes hidden.
    """
    if not isinstance(display_id, int) or isinstance(display_id, bool) or display_id < 0:
        raise ValueError("display_id must be a nonnegative integer")
    if (isinstance(time_seconds, bool) or not isinstance(time_seconds, (int, float))
            or not math.isfinite(time_seconds) or time_seconds < 0):
        raise ValueError("time_seconds must be finite and nonnegative")
    if mode not in MODES:
        raise ValueError(f"Unknown effect mode: {mode!r}")
    # Same double operations as ARState.pg: q is floor(t/6) and 6q is exact.
    q = math.floor(time_seconds / FRAME_SECONDS)
    u = time_seconds - q * FRAME_SECONDS          # [0, 6)
    f = q % FRAMES_PER_SHEET
    k = (q - f) // FRAMES_PER_SHEET
    sheet = (display_id + k) % SHEET_COUNT
    current = (sheet, f)
    following = (sheet, f + 1) if f < FRAMES_PER_SHEET - 1 else ((sheet + 1) % SHEET_COUNT, 0)
    transition = u >= DISPLAY_SECONDS
    p = u - DISPLAY_SECONDS if transition else 0.0  # [0, 1)
    current_tint, current_visible = WHITE, True
    next_tint, next_visible = HIDDEN, False
    masks: tuple[float | None, float | None] = (None, None)
    cutoffs: tuple[float | None, float | None] = (None, None)  # (current, next)
    line = None
    if mode == "crossfade":
        current_tint, next_tint = (1.0, 1.0, 1.0, 1.0 - p), (1.0, 1.0, 1.0, p)
        current_visible, next_visible = 1.0 - p > 0, p > 0
    elif mode == "glitch":
        if transition:
            g = min(math.floor(p * GLITCH_STEPS), GLITCH_STEPS - 1)
            j = (5 * g + 5 * display_id + 3 * q) % GLITCH_STEPS
            colour = GLITCH_COLORS[j % 3]
            if j <= g:
                current_visible, next_tint, next_visible = False, colour, True
            else:
                current_tint = colour
    elif mode == "neon-wipe":  # A shows x > e', B shows x < e' (fixed shared masks).
        e = p if q % 2 == 0 else 1.0 - p
        edge = -NEON_MARGIN + e * (1.0 + 2.0 * NEON_MARGIN)
        mask = neon_mask_offset(edge)
        a_visible, b_visible = e < 1.0, e > 0.0
        current_visible, next_visible = (a_visible, b_visible) if q % 2 == 0 else (b_visible, a_visible)
        next_tint = WHITE
        masks = (mask, mask)
        line = LineState(p > 0, 0.5 - edge)
    else:  # dissolve: current keeps mask >= p, next mask >= 1 - p (complementary noise).
        next_tint, next_visible = WHITE, p > 0
        cutoffs = (p, 1.0 - p)  # the hidden next layer (p = 0) gets cutoff 1
    current_layer = q % 2
    layers = {
        current_layer: _layer(current_layer, current, current_tint, current_visible,
                              masks[current_layer], cutoffs[0]),
        1 - current_layer: _layer(1 - current_layer, following, next_tint, next_visible,
                                  masks[1 - current_layer], cutoffs[1]),
    }
    return Playback((layers[0], layers[1]), line)


def _audit_times() -> list[float]:
    def neighbours(time: float) -> list[float]:
        return [t for t in (math.nextafter(time, -math.inf), time, math.nextafter(time, math.inf)) if t >= 0]

    times = {tick / 100 for tick in range(12001)}  # 0..120 s: 20 frames and two sheet boundaries
    for q in range(242):                            # one full 24-sheet cycle (1440 s) and its wrap
        base = q * FRAME_SECONDS
        for boundary in (base, base + DISPLAY_SECONDS):
            times.update(neighbours(boundary))
        times.update((base + 2.5, base + 5.5))
        for step in range(1, GLITCH_STEPS):
            times.update(neighbours(base + DISPLAY_SECONDS + step / GLITCH_STEPS))
    for time in (1439.5, 1440.0, 98767.0, 3.0):
        times.update(neighbours(time))
    return sorted(times)


def audit_schedule() -> dict[str, Any]:
    """Sample actual returned layers of every effect; only D00..D23 join the exclusion.

    A layer is in use when visible. Each D00..D23 device contributes the union of
    its visible (sheet, frame) cells over all effects, so any assignment of
    effects (initial or user-changed) is covered. Counts are per sampled time,
    not an analytical proof and never a claim about Resonite's drive timing.
    """
    times = _audit_times()
    collisions = invalid_layers = state_checks = 0
    visible_counts = {mode: 0 for mode in MODES}
    for time in times:
        owners: dict[tuple[int, int], set[int]] = {}
        for display in range(48):
            for mode in MODES:
                playback = state_at(display, time, mode)
                state_checks += 1
                visible = [layer for layer in playback.layers if layer.visible]
                visible_counts[mode] += len(visible)
                neon, dissolve = mode == "neon-wipe", mode == "dissolve"
                problems = (
                    not 1 <= len(visible) <= (1 if mode == "glitch" else 2)
                    or (playback.line is None) is neon
                    or any(not (0 <= layer.sheet < SHEET_COUNT and 0 <= layer.frame < FRAMES_PER_SHEET
                                and layer.atlas_index == layer.sheet // 4
                                and layer.atlas_frame == layer.sheet % 4 * 10 + layer.frame
                                and all(0 <= c <= 1 for c in layer.tint)
                                and (layer.alpha > 0) is layer.visible
                                and (layer.mask_offset is None) is not neon
                                and (layer.alpha_cutoff is None) is not dissolve
                                and (layer.alpha_cutoff is None or 0 <= layer.alpha_cutoff <= 1
                                     and (layer.visible or layer.alpha_cutoff == 1)))
                           for layer in playback.layers)
                )
                invalid_layers += problems
                if display < 24:
                    for layer in visible:
                        owners.setdefault((layer.sheet, layer.frame), set()).add(display)
        collisions += sum(len(owner) > 1 for owner in owners.values())
    return {
        "schemaVersion": 2, "auditKind": "offline_sampled_calculation",
        "timing": {"frameSeconds": FRAME_SECONDS, "displaySeconds": DISPLAY_SECONDS,
                   "framesPerSheet": FRAMES_PER_SHEET, "sheetCount": SHEET_COUNT},
        "modes": list(MODES),
        "timeRangeSeconds": [times[0], times[-1]], "timeSampleCount": len(times),
        "displayCount": 48, "displayStateChecks": state_checks, "layerStateChecks": state_checks * 2,
        "visibleLayerCounts": visible_counts,
        "denseSampling": {"stepSeconds": 0.01, "rangeSeconds": [0.0, 120.0]},
        "boundarySampling": {"frames": 242, "frameBoundaries": True, "transitionStarts": True,
                             "glitchStepBoundaries": True, "nextafterBeforeAndAfter": True,
                             "midpointsSeconds": [2.5, 5.5],
                             "extraTimesSeconds": [1439.5, 1440.0, 98767.0, 3.0]},
        "collisionCount": collisions, "invalidLayerCount": invalid_layers,
        "exclusionVerified": collisions == 0 and invalid_layers == 0,
        "exclusionScope": "D00..D23; visible layers of all effects; same (sheet, frame) on two devices",
        "unrestrictedScope": "D24+; duplicates of D00..D23 permitted",
        "runtimeVerified": False, "liveVerified": False, "applied": False,
        "runtimeUnverified": ["drive/render order", "multiple users", "FPS tolerance", "effect appearance"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_schedule()
    # Reuse the existing immutable-output boundary without adding an image
    # dependency to imports/callers of the pure state_at calculation.
    from .ar_atlas import write_generated_file

    data = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_generated_file(args.output, data)
    print(f"OFFLINE audit: {report['displayStateChecks']} display states, "
          f"{report['layerStateChecks']} layers, {report['timeSampleCount']} times")
    print(f"Time range (seconds): {report['timeRangeSeconds']}; 0.01 s for 0..120 s, then every "
          "frame/transition/glitch-step boundary of a full 1440 s cycle with nextafter neighbours")
    print(f"Effects: {', '.join(MODES)}; visible layers per effect: {report['visibleLayerCounts']}")
    print(f"Collisions (D00..D23, same sheet and frame): {report['collisionCount']}; "
          f"invalid layers: {report['invalidLayerCount']}; report: {args.output}")
    print("runtimeVerified=false; drive/render order, multiple users, FPS tolerance and appearance unverified")
    if not report["exclusionVerified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
