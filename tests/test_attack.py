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


CHORDS = {"C": (0, 4, 7), "F": (5, 9, 0), "G": (7, 11, 2), "Am": (9, 0, 4)}


def chord_strike(n, name, tau=0.6):
    t = np.arange(n) / SR
    tone = sum(np.sin(2 * np.pi * 130.81 * 2 ** (pc / 12) * k * t) / k ** 1.5
               for pc in CHORDS[name] for k in (1, 2, 3))
    return 0.1 * tone * np.exp(-t / tau) * np.minimum(1, t / 0.003)


def progression(bpm, strikes, bars=4):
    """strikes: (16th within the song, chord) pairs, each ringing to the next. Returns the audio,
    the grid, and the spans per-beat chords would report (a change shows on the first beat
    whose whole length is the new chord)."""
    beat = 60 / bpm
    step = beat / 4
    y = np.zeros(int((bars * 4 + 2) * beat * SR))
    for i, (k, name) in enumerate(strikes):
        nxt = strikes[i + 1][0] if i + 1 < len(strikes) else bars * 16
        s = chord_strike(int((nxt - k) * step * SR), name)
        t0 = int((beat + k * step) * SR)
        y[t0:t0 + len(s)] += s
    beats = beat + np.arange(-1, bars * 4 + 2) * beat
    grid = np.concatenate([np.linspace(beats[i], beats[i + 1], 4, endpoint=False) for i in range(len(beats) - 1)])
    g0 = int(np.argmin(np.abs(grid - beat)))
    spans, prev = [], None
    for b in range(bars * 4):
        name = [c for k, c in strikes if k <= b * 4][-1]
        if name != prev:
            root, q = CHORDS[name][0], ("m" if name.endswith("m") else "")
            spans.append({"name": name, "root": root, "quality": q, "start": float(beat + b * beat)})
            prev = name
    return y, grid, spans, g0


def test_a_pushed_change_lands_on_the_strike_before_the_beat():
    # C on beat 1; F pushed an 8th ahead of bar 2; G on bar 3's downbeat; Am on bar 4's
    # (the old chord is struck inside the window too, so the first strike there isn't the answer)
    strikes = [(0, "C"), (6, "C"), (12, "C"), (14, "F"), (22, "F"), (29, "F"), (32, "G"), (38, "G"),
               (45, "G"), (48, "Am"), (54, "Am")]
    y, grid, spans, g0 = progression(120, strikes)
    hits = [g0 + k for k, _ in strikes]
    ch = {c["to"]: c for c in attack.changes_on(y, spans, hits, grid)}
    assert ch["F"]["g"] == g0 + 14 and ch["F"]["push_16ths"] == 2
    assert ch["G"]["g"] == g0 + 32 and ch["G"]["push_16ths"] == 0
    assert ch["Am"]["g"] == g0 + 48 and ch["Am"]["push_16ths"] == 0


def test_a_change_no_strike_carries_is_said_so():
    strikes = [(0, "C"), (16, "F"), (32, "G")]
    y, grid, spans, g0 = progression(120, strikes)
    hits = [g0, g0 + 16]                     # the G is never struck where we heard strikes
    ch = {c["to"]: c for c in attack.changes_on(y, spans, hits, grid)}
    assert ch["F"]["g"] == g0 + 16 and ch["G"]["g"] is None and ch["G"]["push_16ths"] is None
    assert "changes" not in attack.record_form({"hits": hits})     # not benchmarked well enough for records
    assert attack.changes_on(y, spans, [], grid) == [] and attack.changes_on(y, spans[:1], hits, grid) == []

