"""Synthetic drum kits and voices with known answers, for the instrument tests."""
import numpy as np

from acousmatic import drum808
from acousmatic.audio import SR

rng = np.random.default_rng(7)


def _t(d):
    return np.arange(int(d * SR)) / SR


def kit_kick():
    t = _t(0.35)
    f = 60 + 60 * np.exp(-t / 0.01)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.045)
    beater = rng.standard_normal(len(t)) * np.exp(-t / 0.002) * 0.5
    from scipy.signal import butter, sosfilt
    beater = sosfilt(butter(2, [2000 / (SR / 2), 6000 / (SR / 2)], btype="band", output="sos"), beater)
    return body + beater


def kick_808():
    import librosa
    y = drum808.render(decay=7.5, tone=2.5, semitones=-2)
    return librosa.resample(y, orig_sr=drum808.MODEL_SR, target_sr=SR)


def snare_hit():
    t = _t(0.25)
    return 0.6 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.04) + rng.standard_normal(len(t)) * np.exp(-t / 0.06) * 0.5


def clap_hit():
    t = _t(0.25)
    y = np.zeros(len(t))
    for k, d in enumerate((0.0, 0.009, 0.019, 0.03)):
        a = int(d * SR)
        n = int(0.006 * SR)
        y[a:a + n] += rng.standard_normal(n) * np.exp(-np.arange(n) / (0.0015 * SR))
    tail = rng.standard_normal(len(t)) * np.exp(-np.maximum(t - 0.03, 0) / 0.05) * 0.3 * (t > 0.03)
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(2, [900 / (SR / 2), 7000 / (SR / 2)], btype="band", output="sos"), y + tail) * 2


def hat(open_=False):
    t = _t(0.4 if open_ else 0.1)
    from scipy.signal import butter, sosfilt
    n = rng.standard_normal(len(t)) * np.exp(-t / (0.12 if open_ else 0.012))
    return sosfilt(butter(4, 7000 / (SR / 2), btype="high", output="sos"), n) * 0.5


def pattern(kick, snr, hat_fn, bpm=100, bars=8, jitter_ms=0.0, vel_sd_db=0.0):
    """Kick on 1 and 3, snare/clap on 2 and 4, hats on 8ths."""
    s16 = 15 / bpm
    n = int((bars * 16 + 8) * s16 * SR)
    y = np.zeros(n)
    def put(x, slot):
        t = slot * s16 + rng.normal(0, jitter_ms / 1000) if jitter_ms else slot * s16
        a = max(0, int(t * SR))
        g = 10 ** (rng.normal(0, vel_sd_db) / 20) if vel_sd_db else 1.0
        x = x if not jitter_ms else x * (1 + 0.15 * rng.standard_normal())   # each played hit a little different
        y[a:a + len(x)] += g * x[: n - a]
    for b in range(bars):
        for s in (0, 8):
            put(kick, b * 16 + s)
        for s in (4, 12):
            put(snr, b * 16 + s)
        for s in range(0, 16, 2):
            put(hat_fn(), b * 16 + s)
    return y


def sung(seconds=8.0):
    """Held notes with light vibrato, voice-like harmonics."""
    notes = [220, 247, 262, 294, 330, 294, 262, 247]
    out = []
    for f in notes:
        t = _t(seconds / len(notes))
        ff = f * (1 + 0.006 * np.sin(2 * np.pi * 5.5 * t))
        ph = 2 * np.pi * np.cumsum(ff) / SR
        y = sum(np.sin(k * ph) / k for k in range(1, 8))
        out.append(y * np.minimum(1, t / 0.03) * np.minimum(1, (t[-1] - t) / 0.03))
    return 0.2 * np.concatenate(out)


def spoken(seconds=8.0):
    """Short voiced syllables whose pitch glides, with breaks between."""
    out = []
    total = 0
    while total < seconds:
        d = rng.uniform(0.08, 0.16)
        t = _t(d)
        f0 = rng.uniform(150, 220)
        ff = f0 * (1 + rng.uniform(-0.25, 0.25) * t / d)
        ph = 2 * np.pi * np.cumsum(ff) / SR
        y = sum(np.sin(k * ph) / k for k in range(1, 8)) * np.hanning(len(t))
        gap = np.zeros(int(rng.uniform(0.03, 0.08) * SR))
        out += [y, gap]
        total += d + len(gap) / SR
    return 0.2 * np.concatenate(out)


def screamed(seconds=8.0):
    from scipy.signal import butter, sosfilt
    t = _t(seconds)
    n = rng.standard_normal(len(t))
    n = sosfilt(butter(2, [300 / (SR / 2), 4000 / (SR / 2)], btype="band", output="sos"), n)
    ph = 2 * np.pi * np.cumsum(180 * (1 + 0.1 * np.sin(2 * np.pi * 0.7 * t))) / SR
    buzz = np.tanh(4 * np.sin(ph)) * 0.25
    return 0.3 * (n * 2 + buzz) * (0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 1.3 * t)))
