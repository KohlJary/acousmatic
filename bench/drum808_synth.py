"""The 808 fit on kicks with known settings.

Kicks are rendered by the model at random panel settings (anywhere on the knobs, not only
at the positions the search steps through), then processed with tools the model doesn't
use: re-pitched by polyphase resampling, saturated with arctan rather than tanh, a little
noise, and some trimmed with a fade. Then `drum808.fit` reads each one back.

This checks the search, not the model: kicks from a real machine are the other half
(bench/drum808.md).

python bench/drum808_synth.py [N]
"""
import sys
import time
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from acousmatic import drum808 as D

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
rng = np.random.default_rng(808)
rows = []
t0 = time.time()
for i in range(N):
    dec, ton, acc = rng.uniform(0, 10), rng.uniform(0, 10), rng.uniform(0, 1)
    semis = float(rng.integers(-7, 8))
    drive = float(rng.choice([0, 0, 0, 2, 5]))
    y = D.render(dec, ton, acc, 0.0)
    if semis:
        r = Fraction(2 ** (semis / 12)).limit_denominator(200)
        y = resample_poly(y, r.denominator, r.numerator)
    if drive:
        y = np.arctan(drive * y) / np.arctan(drive)
    if rng.random() < 0.3:   # trimmed, with a short fade
        n = int(len(y) * rng.uniform(0.3, 0.7))
        y = y[:n] * np.r_[np.ones(n - 441), np.linspace(1, 0, 441)]
    y = y + rng.standard_normal(len(y)) * 3e-4
    f = D.fit(y, D.MODEL_SR)
    rows.append((dec, ton, semis, drive, f))
    f["_accent"] = acc
el = time.time() - t0


def share(x, tol):
    return f"{100 * np.mean(np.abs(np.array(x)) <= tol):.0f}%"


de = [f["decay"] - d for d, t, s, dr, f in rows]
te = [f["tone"] - t for d, t, s, dr, f in rows]
te_clean = [f["tone"] - t for d, t, s, dr, f in rows if dr == 0]
se = [f["retuned_semitones"] - s for d, t, s, dr, f in rows]
sat = [(dr > 0) == (f["drive"] >= 1.0) for d, t, s, dr, f in rows]
print(f"{N} kicks, {el / N:.1f} s each")
print(f"Decay: mean error {np.mean(np.abs(de)):.2f} knob units; within one knob unit {share(de, 1.0)}")
print(f"Tone: mean error {np.mean(np.abs(te)):.2f}; within one unit {share(te, 1.0)} "
      f"(unsaturated {share(te_clean, 1.0)}, mean {np.mean(np.abs(te_clean)):.2f})")
print(f"Re-tuning: mean error {np.mean(np.abs(se)):.2f} semitones; within 0.5 st {share(se, 0.5)}")
print(f"Saturated or not, said right: {100 * np.mean(sat):.0f}%")
ae = [f["accent"] - f["_accent"] for *_, f in rows]
print(f"Accent (0-1): mean error {np.mean(np.abs(ae)):.2f}; within 0.25 {share(ae, 0.25)}")
print(f"Fit called close: {100 * np.mean([f['fit'] == 'close' for *_, f in rows]):.0f}%")
