"""The rhythm part's attack pattern: where the harmonic instruments strike, and how.

Heard on the `other` stem (whatever isn't lead, bass or drums: on most rock records
that's the rhythm guitars, but keys and synths land there too, and the record can't
tell them apart). For each strike (found in 80 Hz-4 kHz, where a pick's attack still
shows), snapped to the 16th grid:

  - when it lands, and
  - whether it's cut short or left to ring: how fast the low mids (80 Hz-1.5 kHz, where
    a chug and a chord's body sit) fall after the strike.
    A palm-muted chug falls about 12 dB in 120 ms (the same line `instruments.other`
    uses to call chugs); a ringing chord barely moves. When the next strike comes
    sooner than 120 ms, the fall is measured up to it and judged as a rate.

What goes in a record (`record_form`) is the strikes and each one's measured fall, not
a muted/ringing verdict: on The Slip the verdict on the mix never matched the one on the
isolated guitars (0 of 24, bench/RESULTS.md), and those songs hardly palm-mute, so it
isn't benchmarked yet. The verdict stays here for the bench and the tests.

"Muted" here means the sound is stopped fast. That's what a palm mute does, but so
does a staccato chord, a gated synth, or a hand on the strings, and it can't tell
those apart. Benchmarked on the isolated guitars of The Slip (bench/attack.py).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .audio import SR
from .instruments import FINE_HOP, _band, _env_db, _hits

BAND = (80.0, 1500.0)        # where the fall is measured
ONSET_BAND = (80.0, 4000.0)  # where strikes are found: a pick's attack reaches past the body
MUTED_DB_PER_S = 100.0      # 12 dB in 120 ms
WINDOW_S = 0.12
MIN_WINDOW_S = 0.04
DELTA = 0.12
MIN_GAP_S = 0.06

METHOD = ("DSP: onsets on the other stem in 80 Hz-4 kHz, snapped to the 16th grid; "
          "muted when 80 Hz-1.5 kHz falls faster than 12 dB per 120 ms after the strike")


def falls(yb: np.ndarray, times: np.ndarray) -> list[float]:
    """For each strike, how fast the band falls after it (dB per second), up to the next
    strike or WINDOW_S, whichever comes first."""
    out = []
    for i, t in enumerate(times):
        nxt = times[i + 1] if i + 1 < len(times) else t + WINDOW_S
        w = min(WINDOW_S, 0.9 * (nxt - t))
        if w < MIN_WINDOW_S:
            out.append(float("nan"))
            continue
        a = int(t * SR)
        seg = yb[a: a + int(w * SR) + 128]
        if len(seg) < int(w * SR):
            out.append(float("nan"))
            continue
        e = _env_db(seg)
        peak = float(e[: int(0.015 * SR / FINE_HOP) + 1].max())
        end = float(e[min(len(e) - 1, int(w * SR / FINE_HOP))])
        out.append((peak - end) / w)
    return out


def rhythm_part(other_y: np.ndarray, grid: np.ndarray, ref_rms: float = 0.0) -> Optional[Dict]:
    """{"hits": grid indices, "muted": the ones cut short, "fall_db_per_s": per hit} or None
    when there's too little in the stem to judge."""
    level = float(np.sqrt(np.mean(other_y ** 2))) if len(other_y) else 0.0
    if level < 1e-4 or (ref_rms and level < ref_rms * 10 ** (-24 / 20)):
        return None
    times = np.asarray(_hits(other_y, ONSET_BAND[0], ONSET_BAND[1], delta=DELTA, min_gap_s=MIN_GAP_S), dtype=float)
    if not len(times):
        return {"hits": [], "muted": [], "method": METHOD}
    yb = _band(other_y, *BAND)
    rates = falls(yb, times)
    slots: Dict[int, float] = {}
    for t, r in zip(times, rates):
        g = int(np.argmin(np.abs(grid - t)))
        if g not in slots or (np.isnan(slots[g]) and not np.isnan(r)):
            slots[g] = r
    hits = sorted(slots)
    muted = [g for g in hits if not np.isnan(slots[g]) and slots[g] >= MUTED_DB_PER_S]
    return {"hits": hits, "muted": muted,
            "fall_db_per_s": [None if np.isnan(slots[g]) else round(slots[g], 1) for g in hits],
            "method": METHOD}


TRUST = ("Strikes: F 0.70-0.73 against the isolated guitars of two songs from The Slip; synths and keys "
         "on the same stem strike too. Fall rates are measurements; a muted-or-ringing call isn't made yet "
         "(not benchmarked on palm-muted material).")


def record_form(rp: Optional[Dict]) -> Optional[Dict]:
    """What a record keeps: the strikes, each one's fall, how it was heard, and how far to trust it."""
    if rp is None:
        return None
    return {"hits": rp["hits"], "fall_db_per_s": rp.get("fall_db_per_s", []),
            "heard_on": "the other stem: guitars, keys and synths, whatever isn't lead, bass or drums",
            "trust": TRUST}
