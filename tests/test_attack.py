"""The rhythm part's attack pattern, on synthetic strikes whose timing and damping are known."""
import numpy as np

from acousmatic import attack
from acousmatic.audio import SR


def strike(n, tau, f0=110.0):
    t = np.arange(n) / SR
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8)) \
        + sum(np.sin(2 * np.pi * f0 * 1.5 * k * t) / k for k in range(1, 6))
    env = np.exp(-t / tau) * np.minimum(1, t / 0.003)
    return np.tanh(2.5 * tone * env) * 0.3


def part(bpm, pattern, bars=6):
    """A distorted power chord struck on the pattern: m = damped fast (a chug), R = left to ring."""
    beat = 60 / bpm
    step = beat / 4
    y = np.zeros(int((bars * 4 + 2) * beat * SR))
    truth = {}
    for b in range(bars):
        for i, c in enumerate(pattern):
            if c == ".":
                continue
            t = beat + (b * 16 + i) * step
            nxt = next((j for j in range(i + 1, 16) if pattern[j] != "."), 16)
            s = strike(int((nxt - i) * step * SR), 0.025 if c == "m" else 1.2)
            y[int(t * SR):int(t * SR) + len(s)] += s
            truth[b * 16 + i] = c
    beats = beat + np.arange(-1, bars * 4 + 2) * beat
    grid = np.concatenate([np.linspace(beats[i], beats[i + 1], 4, endpoint=False) for i in range(len(beats) - 1)])
    g_of = {k: int(np.argmin(np.abs(grid - (beat + k * step)))) for k in truth}
    return y, grid, {g_of[k]: c for k, c in truth.items()}


def test_strikes_land_on_the_grid_and_the_fall_tells_chugs_from_rings():
    y, grid, truth = part(170, "m.mmm.mmR.......")
    r = attack.rhythm_part(y, grid)
    found = set(r["hits"]) & set(truth)
    assert set(r["hits"]) <= set(truth)                 # nothing struck where nothing was
    assert len(found) >= 0.9 * len(truth)
    assert all((g in r["muted"]) == (truth[g] == "m") for g in found)


def test_a_chug_on_a_still_ringing_chord_can_be_missed():
    # the known limit, kept honest: through a distortion a chug struck while the chord before it
    # still rings at the same level hardly changes the band's energy
    y, grid, truth = part(100, "m.m.mmR...m.R...")
    r = attack.rhythm_part(y, grid)
    after_ring = [g for g in truth if truth.get(g - 4) == "R"]
    assert after_ring and sum(g in r["hits"] for g in after_ring) < len(after_ring)


def test_the_record_keeps_strikes_and_falls_not_a_verdict():
    y, grid, _ = part(140, "mmmmR...mmmmR...")
    rec = attack.record_form(attack.rhythm_part(y, grid))
    assert rec["hits"] and len(rec["fall_db_per_s"]) == len(rec["hits"])
    assert "muted" not in rec and "trust" in rec and "other stem" in rec["heard_on"]


def test_a_part_too_quiet_to_judge_is_left_out():
    grid = np.arange(0, 10, 0.125)
    assert attack.rhythm_part(np.zeros(SR * 10), grid) is None
    y, grid, _ = part(120, "R.......R.......")
    assert attack.rhythm_part(y * 1e-3, grid, ref_rms=0.3) is None
    assert attack.record_form(None) is None
