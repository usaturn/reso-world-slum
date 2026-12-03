"""S: catch plausible-looking duplicate ads, wrong effects/frames and stateful playback."""
from __future__ import annotations

import math
import random

import pytest

WHITE, CYAN, MAGENTA, HIDDEN = (1, 1, 1, 1), (0.8, 1, 1, 1), (1, 0.8, 1, 1), (1, 1, 1, 0)


def _neighbours(time):
    return [t for t in (math.nextafter(time, -math.inf), time, math.nextafter(time, math.inf)) if t >= 0]


def _cells(playback):
    return [((layer.sheet, layer.frame), layer.tint, layer.visible) for layer in playback.layers]


def test_schedule_exclusion_and_order_across_boundaries():
    # Breaks caught: two D00..D23 devices showing the same (sheet, frame), a visible
    # layer re-textured, glitch showing both/neither layer, wrong effect values or
    # wipe direction, boundaries off by one representable double, skipped/reversed
    # sheets or frames, and call-history dependence (jumps must give the same result).
    from modeling.slum02.ar_schedule import MODES, default_mode, state_at

    # Initial assignment by DisplayID % 3; glitch stays available only when named explicitly.
    assert [default_mode(i) for i in range(6)] == ["crossfade", "dissolve", "neon-wipe"] * 2
    times = {tick / 100 for tick in range(1201)}        # frames 0..1: display and transition
    times |= {54 + tick / 100 for tick in range(1202)}  # sheet boundary 59.0..60.01 and after
    for q in range(245):                                 # one 24-sheet cycle (1440 s) and wrap
        for boundary in (6.0 * q, 6.0 * q + 5.0):
            times.update(_neighbours(boundary))
        times.update((6.0 * q + 2.5, 6.0 * q + 5.5))
    for q in (0, 1, 9, 10, 239, 240, 16461):             # glitch steps, large forward time
        for step in range(7):
            times.update(_neighbours(6.0 * q + 5.0 + step / 6))
    times.update((1439.5, 1440.0, 98767.0, 3.0))
    ordered_times = sorted(times)
    displays = (*range(24), 24, 27, 28, 47)
    replay = {}
    for time in ordered_times:
        q = math.floor(time / 6)
        u = time - 6 * q
        assert 0 <= u < 6
        k, f = divmod(q, 10)
        owners: dict[tuple[int, int], set[int]] = {}
        for display in displays:
            sheet = (display + k) % 24
            expected = ((sheet, f), (sheet, f + 1) if f < 9 else ((sheet + 1) % 24, 0))
            for mode in MODES:
                playback = state_at(display, time, mode)
                layers = playback.layers
                assert tuple(layer.layer for layer in layers) == (0, 1)
                current, following = layers[q % 2], layers[1 - q % 2]
                assert ((current.sheet, current.frame), (following.sheet, following.frame)) == expected
                for layer in layers:
                    assert layer.atlas_index == layer.sheet // 4
                    assert layer.atlas_frame == layer.sheet % 4 * 10 + layer.frame
                    assert all(0 <= c <= 1 for c in layer.tint) and layer.alpha == layer.tint[3]
                    # Hidden layers carry no light (additive blending); visible ones some.
                    assert (layer.alpha > 0) is layer.visible
                    assert (layer.mask_offset is None) is (mode != "neon-wipe")
                    assert (layer.alpha_cutoff is None) is (mode != "dissolve")
                assert (playback.line is None) is (mode != "neon-wipe")
                visible = [layer for layer in layers if layer.visible]
                if u < 5:  # display: only the current frame, white, on every effect
                    assert visible == [current] and current.tint == WHITE
                    assert playback.line is None or playback.line.visible is False
                elif mode == "glitch":
                    assert len(visible) == 1
                else:  # the next frame appears exactly when the transition has started
                    assert len(visible) == (2 if u > 5 else 1)
                    assert current.visible
                    assert playback.line is None or playback.line.visible is (u > 5)
                if display < 24:
                    for layer in visible:
                        owners.setdefault((layer.sheet, layer.frame), set()).add(display)
        assert all(len(owner) <= 1 for owner in owners.values()), (time, owners)
        replay[time] = tuple(state_at(d, time, m) for d in (47, 0, 24, 23, 3) for m in MODES)

    # A layer may change its cell only while it becomes hidden; the incoming frame's
    # layer keeps its texture/UV across the frame boundary. Glitch ends on the next frame.
    for q in range(1, 245):
        before_time, exact_time = math.nextafter(6.0 * q, -math.inf), 6.0 * q
        for display in (0, 9, 23, 28):
            for mode in MODES:
                before = state_at(display, before_time, mode).layers
                exact = state_at(display, exact_time, mode).layers
                for old, new in zip(before, exact):
                    if (old.sheet, old.frame) != (new.sheet, new.frame):
                        assert not new.visible
                    if new.visible:
                        assert old.visible and (old.sheet, old.frame) == (new.sheet, new.frame)
                if mode == "glitch":
                    assert [layer.layer for layer in before if layer.visible] == [q % 2]

    # Hand-derived crossfade: q=0 (A current), q=1 (B current), sheet boundary and full cycle.
    half = (1, 1, 1, .5)
    assert _cells(state_at(0, 5.5, "crossfade")) == [((0, 0), half, True), ((0, 1), half, True)]
    assert _cells(state_at(0, 11.25, "crossfade")) == [((0, 2), (1, 1, 1, .25), True),
                                                       ((0, 1), (1, 1, 1, .75), True)]
    assert _cells(state_at(0, 59.5, "crossfade")) == [((1, 0), half, True), ((0, 9), half, True)]
    assert _cells(state_at(23, 59.5, "crossfade")) == [((0, 0), half, True), ((23, 9), half, True)]
    assert _cells(state_at(0, 60.0, "crossfade")) == [((1, 0), WHITE, True), ((1, 1), HIDDEN, False)]
    assert _cells(state_at(0, 1439.5, "crossfade")) == [((0, 0), half, True), ((23, 9), half, True)]
    assert _cells(state_at(0, 1440.0, "neon-wipe"))[0] == ((0, 0), WHITE, True)
    for time in (5.0, math.nextafter(5.0, -math.inf)):
        assert _cells(state_at(0, time, "crossfade")) == [((0, 0), WHITE, True), ((0, 1), HIDDEN, False)]
    assert 0 < state_at(0, math.nextafter(5.0, math.inf), "crossfade").layers[1].alpha < 1e-12

    # Hand-derived glitch from j = (5g + 5*ID + 3q) % 6, shown = next if j <= g.
    # q of opposite parity (0, 15) makes the 3q term matter.
    glitch_cases = (
        (1, 0.0, (False, MAGENTA), (False, CYAN), (False, WHITE), (True, MAGENTA), (True, CYAN),
         (True, WHITE)),  # q=0: j = (5g + 5) % 6
        (7, 90.0, (False, MAGENTA), (True, CYAN), (True, WHITE), (False, MAGENTA), (True, CYAN),
         (True, WHITE)),  # q=15, k=1: j = (5g + 35 + 45) % 6 = (5g + 2) % 6
    )
    # The transition starts at u = 5 exactly (5 <= u < 6): D00, q=0 has j=0 at g=0.
    assert _cells(state_at(0, 5.0, "glitch")) == [((0, 0), HIDDEN, False), ((0, 1), WHITE, True)]
    assert _cells(state_at(0, math.nextafter(5.0, -math.inf), "glitch")) == [
        ((0, 0), WHITE, True), ((0, 1), HIDDEN, False)]
    cells = {1: ((1, 0), (1, 1)), 7: ((8, 6), (8, 5))}  # (layer A, layer B): q=0 A current, q=15 B current
    for display, base, *steps in glitch_cases:
        a_cell, b_cell = cells[display]
        next_layer = 1 if base == 0.0 else 0
        for step, (shows_next, colour) in enumerate(steps):
            layers = _cells(state_at(display, base + 5 + (step + .5) / 6, "glitch"))
            shown = next_layer if shows_next else 1 - next_layer
            expected = [(a_cell, HIDDEN, False), (b_cell, HIDDEN, False)]
            expected[shown] = (expected[shown][0], colour, True)
            assert layers == expected, (display, step)

    # Hand-derived neon-wipe: e' = -0.05 + 1.1e, MaskOffset.x = (1 - e')/2, line x = 0.5 - e'.
    neon = (  # time, A, B, mask, line offset, line visible
        (3.0, ((2, 0), WHITE, True), ((2, 1), HIDDEN, False), .525, .55, False),
        (5.25, ((2, 0), WHITE, True), ((2, 1), WHITE, True), .3875, .275, True),
        (9.0, ((2, 2), HIDDEN, False), ((2, 1), WHITE, True), -.025, -.55, False),
        (11.25, ((2, 2), WHITE, True), ((2, 1), WHITE, True), .1125, -.275, True),
    )
    for time, a, b, mask, line, line_visible in neon:
        playback = state_at(2, time, "neon-wipe")
        assert _cells(playback) == [a, b]
        assert [layer.mask_offset for layer in playback.layers] == pytest.approx([mask, mask])
        assert playback.line.offset == pytest.approx(line) and playback.line.visible is line_visible
    # Hand-derived dissolve: AlphaClip on complementary noise (A = n, B = 1 - n). The current
    # layer's cutoff is p and the next one's 1 - p, so their visible texels complement each
    # other; a hidden layer keeps cutoff 1. Both stay white while visible.
    dissolve = (  # time, A, B, A cutoff, B cutoff (D01: sheet 1)
        (3.0, ((1, 0), WHITE, True), ((1, 1), HIDDEN, False), 0.0, 1.0),
        (5.0, ((1, 0), WHITE, True), ((1, 1), HIDDEN, False), 0.0, 1.0),
        (5.25, ((1, 0), WHITE, True), ((1, 1), WHITE, True), .25, .75),
        (9.0, ((1, 2), HIDDEN, False), ((1, 1), WHITE, True), 1.0, 0.0),
        (11.25, ((1, 2), WHITE, True), ((1, 1), WHITE, True), .75, .25),
    )
    for time, a, b, a_cutoff, b_cutoff in dissolve:
        playback = state_at(1, time, "dissolve")
        assert _cells(playback) == [a, b] and playback.line is None
        assert [layer.alpha_cutoff for layer in playback.layers] == pytest.approx([a_cutoff, b_cutoff])
    # Direction alternates with q: even q moves the boundary left->right, odd right->left.
    for base, sign in ((0.0, 1), (6.0, -1), (60.0, 1), (1434.0, -1)):
        lines = [state_at(5, base + 5 + p, "neon-wipe").line.offset for p in (.1, .5, .9)]
        assert sign * (lines[0] - lines[1]) > 0 and sign * (lines[1] - lines[2]) > 0

    # Explicit order: D00 shows sheets 0..23 then wraps, frames 0..9 in each; D05 starts at 5.
    order = [(s % 24, f) for s in range(25) for f in range(10)]
    for display in (0, 5):
        for q in range(250):
            for mode in MODES:
                shown = [l for l in state_at(display, 6 * q + 2.5, mode).layers if l.visible]
                assert [(l.sheet, l.frame) for l in shown] == [((order[q][0] + display) % 24, order[q][1])]

    with pytest.raises(ValueError):
        state_at(0, 1.0, "wipe")

    # Jump forward/backward, not merely consecutive ticks; no hidden counters.
    random.Random(47).shuffle(ordered_times)
    for time in ordered_times + list(reversed(ordered_times)):
        assert tuple(state_at(d, time, m) for d in (47, 0, 24, 23, 3) for m in MODES) == replay[time]
