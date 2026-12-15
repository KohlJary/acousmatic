"""Which settings made this 808 kick.

The TR-808 bass drum is a bridged-T resonator struck by a pulse. Its front-panel knobs
are Tone and Decay (and Level); its pitch is set inside the machine, near 50 Hz. So
a kick is read as:
- Decay: how fast it dies away, from the slope of its envelope (not where the file
  ends: samples are often trimmed).
- Tone: how much click there is in the first few milliseconds (the Tone knob opens a
  filter on the attack).
- Re-tuning: its pitch against a stock 808's ~51 Hz, in semitones (modern 808s are
  usually re-pitched to the song's key).
- Saturation: how much of the body is in the overtones (a stock 808 is nearly a sine).
- Glide: the pitch at the start against the pitch it settles to.
Knob positions come from calibration against Michael Fischer's TR-808 set (1994),
sampled from a real unit at knob positions 0, 2.5, 5, 7.5 and 10. No model of any
kind is learned: measurements, and a monotone mapping read off those samples.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

STOCK_F0 = 51.5
CAL_PATH = Path(__file__).with_name("drum808_calibration.json")


def _mono(path):
    import subprocess
    y, sr = None, None
    try:
        y, sr = sf.read(str(path), always_2d=True)
        y = y.mean(axis=1)
    except Exception:
        from .audio import decode
        st = decode(Path(path), 44100)
        y, sr = st.mean(axis=0), 44100
    return y.astype(np.float64), sr


def _envelope_db(y, sr, hop=64, win=256):
    n = 1 + max(0, len(y) - win) // hop
    env = np.array([np.sqrt(np.mean(y[i * hop:i * hop + win] ** 2)) for i in range(n)])
    return 20 * np.log10(env + 1e-12), hop / sr


def _f0(seg, sr, fmin=25.0, fmax=200.0):
    """Pitch by autocorrelation (a kick's body is near-sinusoidal)."""
    if len(seg) < int(sr / fmin) * 3:
        return None
    seg = seg - seg.mean()
    ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
    lo, hi = int(sr / fmax), int(sr / fmin)
    if hi >= len(ac):
        return None
    k = lo + int(np.argmax(ac[lo:hi]))
    if 0 < k < len(ac) - 1:   # parabolic refinement, kept only when it stays within a lag
        a, b, c = ac[k - 1], ac[k], ac[k + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
        if abs(d) <= 1:
            k = k + d
    return sr / k if k > 0 and ac[int(round(k))] > 0 else None


def measure(y, sr) -> Dict[str, Optional[float]]:
    y = np.asarray(y, dtype=np.float64)
    y = y / (np.abs(y).max() + 1e-12)
    db, dt = _envelope_db(y, sr)
    pk = int(np.argmax(db))
    rel = db - db[pk]
    # decay: seconds to fall 40 dB, from the slope between -3 and -35 dB (trim-proof)
    after = rel[pk:]
    idx = np.where((after < -3) & (after > -35))[0]
    if len(idx) >= 3:
        t = idx * dt
        slope = np.polyfit(t, after[idx], 1)[0]
        decay40 = float(40.0 / -slope) if slope < 0 else None
    else:
        decay40 = None
    # pitch: settled (from 40 ms) and early (5-30 ms)
    start = pk * 64
    body = y[start + int(0.04 * sr): start + int(0.04 * sr) + int(0.12 * sr)]
    f_body = _f0(body, sr)
    early = y[start + int(0.005 * sr): start + int(0.035 * sr)]
    f_early = _f0(early, sr, fmin=30)
    # click: share of spectral magnitude above 300 Hz in the 20 ms from where the sound
    # starts (magnitude: in power the 51 Hz body swamps it). This reads the Tone knob the
    # same at every Decay on the reference set.
    on = int(np.argmax(np.abs(y) > 0.01))
    n20 = int(0.02 * sr)
    head = y[on:on + n20]
    head = head * np.hanning(len(head))
    S = np.abs(np.fft.rfft(head, n=8192))
    f = np.fft.rfftfreq(8192, 1 / sr)
    # the line scales with the kick's pitch (300 Hz on a stock 808 at ~51 Hz), so re-pitching
    # doesn't read as more or less click
    pitch_ok = bool(f_body) and decay40 is not None and decay40 >= 0.2   # too short to ring: no pitch to trust
    cut = 300.0 * ((f_body / STOCK_F0) if pitch_ok else 1.0)
    click = float(S[f > cut].sum() / (S.sum() + 1e-12))
    # saturation: energy at 2f, 3f against f in the body
    sat = None
    if f_body:
        B = np.abs(np.fft.rfft(body * np.hanning(len(body)), n=1 << 16)) ** 2
        fb = np.fft.rfftfreq(1 << 16, 1 / sr)
        def band(h):
            return B[(fb > h * f_body * 0.94) & (fb < h * f_body * 1.06)].sum()
        sat = float(10 * np.log10((band(2) + band(3) + 1e-12) / (band(1) + 1e-12)))
    return {"decay40_s": decay40, "click": round(click, 4),
            "f0_hz": round(f_body, 2) if f_body and pitch_ok else None,
            "f0_early_hz": round(f_early, 2) if f_early else None,
            "overtones_db": round(sat, 1) if sat is not None and pitch_ok else None,
            "length_s": round(len(y) / sr, 3)}


KNOBS = [0.0, 2.5, 5.0, 7.5, 10.0]


def calibrate(folder: Path, out: Path = CAL_PATH) -> Dict:
    """Read Fischer's BD files (BDttdd.WAV: tone, decay) and keep, per knob position,
    the median of what was measured."""
    code = {"00": 0.0, "25": 2.5, "50": 5.0, "75": 7.5, "10": 10.0}
    rows = []
    for p in sorted(Path(folder).glob("BD*.WAV")):
        y, sr = _mono(p)
        m = measure(y, sr)
        rows.append({"file": p.name, "tone": code[p.stem[2:4]], "decay": code[p.stem[4:6]], **m})
    cal = {"decay": {}, "tone": {}, "f0": float(np.median([r["f0_hz"] for r in rows if r["f0_hz"]])),
           "overtones_db": float(np.median([r["overtones_db"] for r in rows if r["overtones_db"] is not None])),
           "rows": rows}
    for k in KNOBS:
        d = [r["decay40_s"] for r in rows if r["decay"] == k and r["decay40_s"]]
        t = [r["click"] for r in rows if r["tone"] == k]
        cal["decay"][str(k)] = float(np.median(d))
        cal["tone"][str(k)] = float(np.median(t))
    out.write_text(json.dumps(cal, indent=1))
    return cal


def _knob(value, table, log=False):
    xs = np.array([float(table[str(k)]) for k in KNOBS])
    ks = np.array(KNOBS)
    if log:
        xs, value = np.log(xs), np.log(max(value, 1e-6))
    order = np.argsort(xs)
    xs, ks = xs[order], ks[order]
    if value <= xs[0]:
        return float(ks[0]), value < xs[0] - 0.25 * (xs[1] - xs[0])
    if value >= xs[-1]:
        return float(ks[-1]), value > xs[-1] + 0.25 * (xs[-1] - xs[-2])
    return float(np.interp(value, xs, ks)), False


def read_settings(y, sr, cal: Optional[Dict] = None) -> Dict:
    cal = cal or json.loads(CAL_PATH.read_text())
    m = measure(y, sr)
    out: Dict = {"measured": m}
    semis = 12 * np.log2(m["f0_hz"] / cal["f0"]) if m["f0_hz"] else 0.0
    if m["decay40_s"]:
        k, beyond = _knob(m["decay40_s"], cal["decay"], log=True)
        out["decay_as_heard"] = round(k * 2) / 2
        # a sampler pitches by playing faster or slower, which also shortens or stretches
        # the ring by the same ratio: the 808's own Decay, if that's how it was re-pitched
        k0, beyond = _knob(m["decay40_s"] * 2 ** (semis / 12), cal["decay"], log=True)
        out["decay"] = round(k0 * 2) / 2
        if beyond:
            out["decay_note"] = ("rings longer than a stock 808 can" if k == 10 else "shorter than a stock 808 can")
    extra = (m["overtones_db"] - cal["overtones_db"]) if m["overtones_db"] is not None else 0.0
    if extra >= 15:
        out["tone"] = None
        out["tone_note"] = "unreadable: saturation's overtones cover the click the Tone knob sets"
    else:
        k, beyond = _knob(m["click"], cal["tone"])
        out["tone"] = round(k * 2) / 2
        if beyond and k == 10:
            out["tone_note"] = "more click than a stock 808 makes (layered, or processed)"
    if m["f0_hz"]:
        semis = 12 * np.log2(m["f0_hz"] / cal["f0"])
        out["retuned_semitones"] = round(float(semis), 1)
        names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        midi = 69 + 12 * np.log2(m["f0_hz"] / 440.0)
        r = int(round(midi))
        out["pitch"] = f"{names[r % 12]}{r // 12 - 1} ({m['f0_hz']} Hz, {int(round(100 * (midi - r))):+d} cents)"
    if m["f0_early_hz"] and m["f0_hz"]:
        out["glide_semitones"] = round(float(12 * np.log2(m["f0_early_hz"] / m["f0_hz"])), 1)
    if m["overtones_db"] is not None:
        extra = m["overtones_db"] - cal["overtones_db"]
        out["saturation"] = ("none (as stock)" if extra < 6 else "light" if extra < 15 else
                             "heavy" if extra < 25 else "very heavy")
        out["overtones_vs_stock_db"] = round(float(extra), 1)
    return out


# ---------------------------------------------------------------------------
# Analysis by synthesis: a model 808 kick, and the settings whose sound matches
# ---------------------------------------------------------------------------
#
# The model: the bridged-T resonator rings as a damped sine near 51 Hz; the trigger pulse
# that strikes it bends the pitch up for the first few milliseconds (more with Accent) and
# leaks through as a click, which the Tone knob's filter lets through or not. How long
# Decay rings and how much click Tone lets through are read off the real unit's samples
# (the calibration above), so a knob means here what it meant on the machine. After the
# machine: re-pitching the way a sampler does it (faster playback: higher and shorter),
# saturation (tanh drive), and the sample's own length (trimmed or faded).
# A kick is read by searching for the settings whose rendering sounds most like it.

MODEL_SR = 44100
_TONE_GAIN = None


def _cal():
    return json.loads(CAL_PATH.read_text())


def _decay_s(knob: float, cal: Dict) -> float:
    xs = np.log([float(cal["decay"][str(k)]) for k in KNOBS])
    return float(np.exp(np.interp(knob, KNOBS, xs)))


def _click_wave(n, sr):
    """The trigger pulse as it leaks through: a 1 ms pulse, high-passed (it rides on the
    resonator's own swing), so it lives above the body."""
    k = int(0.001 * sr)
    p = np.zeros(n)
    p[:k] = np.sin(np.pi * np.arange(k) / k)
    p[:k] -= p[:k].mean()
    return p


def _stock(decay: float, tone_gain: float, accent: float, sr: int, n: int, cal: Dict) -> np.ndarray:
    t = np.arange(n) / sr
    f0 = cal["f0"]
    tau = _decay_s(decay, cal) / np.log(100.0)          # amplitude falls 40 dB in decay40
    bend = (0.04 + 0.12 * accent) * np.exp(-t / 0.006)  # the pitch dip at the start
    phase = 2 * np.pi * np.cumsum(f0 * (1 + bend)) / sr
    attack = np.minimum(1.0, t / 0.0005)
    # Accent strikes harder: everything louder (the level is normalised away) and the
    # pitch bent further at the start, which is what's left to hear of it
    return np.sin(phase) * np.exp(-t / tau) * attack + tone_gain * _click_wave(n, sr)


def _tone_gains(cal: Dict) -> np.ndarray:
    """The click level per Tone position that makes the model measure what the machine's
    samples measured (at Decay 5, where the reference set's Tone reads are steadiest)."""
    global _TONE_GAIN
    if _TONE_GAIN is not None:
        return _TONE_GAIN
    sr, n = MODEL_SR, int(0.5 * MODEL_SR)
    gains = []
    for k in KNOBS:
        target = float(cal["tone"][str(k)])
        lo, hi = 0.0, 4.0
        for _ in range(30):
            g = 0.5 * (lo + hi)
            c = measure(_stock(5.0, g, 0.5, sr, n, cal), sr)["click"]
            lo, hi = (g, hi) if c < target else (lo, g)
        gains.append(0.5 * (lo + hi))
    _TONE_GAIN = np.maximum.accumulate(np.array(gains))   # more Tone never means less click
    return _TONE_GAIN


def render(decay: float = 5.0, tone: float = 5.0, accent: float = 0.5, semitones: float = 0.0,
           drive: float = 0.0, length_s: Optional[float] = None, sr: int = MODEL_SR,
           cal: Optional[Dict] = None) -> np.ndarray:
    """An 808 kick at these settings: Decay and Tone 0-10 as on the panel, Accent 0-1,
    then re-pitched by a sampler, saturated, cut to length."""
    cal = cal or _cal()
    gain = float(np.interp(tone, KNOBS, _tone_gains(cal)))
    ratio = 2 ** (semitones / 12)
    out_n = int((length_s if length_s else min(4.0, 1.6 * _decay_s(decay, cal) / ratio + 0.05)) * sr)
    n0 = int(np.ceil(out_n * ratio)) + 2
    y = _stock(decay, gain, accent, sr, n0, cal)
    if ratio != 1.0:   # a sampler playing it faster or slower
        y = np.interp(np.arange(out_n) * ratio, np.arange(n0), y)
    else:
        y = y[:out_n]
    if drive > 0:
        y = np.tanh(drive * y) / np.tanh(drive)
    return y / (np.abs(y).max() + 1e-12)


# --- what the search compares --------------------------------------------------------

_HOP = 64


def _onset(y):
    return int(np.argmax(np.abs(y) > 0.01 * np.abs(y).max()))


def _bands(seg, sr, n=8192, fade_in=True):
    """Log magnitude in sixth-octave bands, 25 Hz to 12 kHz, relative to the loudest.
    The attack's window doesn't fade in: a click in the first millisecond is the point."""
    if len(seg) < 16:
        return None
    w = np.hanning(len(seg)) if fade_in else np.hanning(2 * len(seg))[len(seg):]
    S = np.abs(np.fft.rfft(seg * w, n=n))
    f = np.fft.rfftfreq(n, 1 / sr)
    edges = 25.0 * 2 ** (np.arange(0, 52) / 6)
    edges = edges[edges < 12000]
    b = np.array([S[(f >= lo) & (f < hi)].mean() if ((f >= lo) & (f < hi)).any() else 0.0
                  for lo, hi in zip(edges[:-1], edges[1:])])
    db = 20 * np.log10(b + 1e-9)
    return np.maximum(db - db.max(), -60.0)


def features(y, sr) -> Dict:
    y = np.asarray(y, dtype=np.float64)
    y = y[_onset(y):]
    y = y / (np.abs(y).max() + 1e-12)
    db, _ = _envelope_db(y, sr, hop=_HOP, win=256)
    return {"env": np.maximum(db - db.max(), -60.0),
            "head": _bands(y[: int(0.025 * sr)], sr, fade_in=False),
            "body": _bands(y[int(0.025 * sr): int(0.15 * sr)], sr)}


def distance(a: Dict, b: Dict) -> float:
    """How unlike two kicks sound, in dB: the envelope over the target's own length (a
    trimmed sample says nothing past its end), the attack's spectrum, the body's."""
    n = min(len(a["env"]), len(b["env"]))
    parts = [float(np.mean(np.abs(a["env"][:n] - b["env"][:n])))]
    for k, w in (("head", 1.0), ("body", 0.6)):
        if a[k] is not None and b[k] is not None and len(a[k]) == len(b[k]):
            # where the target has something to say (within 40 dB of its loudest band)
            m = a[k] > -40
            parts.append(w * float(np.mean(np.abs(a[k][m] - b[k][m]))) if m.any() else 0.0)
    return float(np.mean(parts))


GRID = {"decay": np.arange(0, 10.01, 0.5), "tone": np.arange(0, 10.01, 0.5),
        "accent": np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
        "drive": np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0])}


def fit(y, sr, cal: Optional[Dict] = None) -> Dict:
    """The settings whose rendering sounds most like this kick: seeded from the direct
    measurements, then a coordinate search over the panel's positions and the processing
    after it, until nothing moves."""
    cal = cal or _cal()
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1) if y.shape[1] <= 2 else y.mean(axis=0)
    if sr != MODEL_SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=MODEL_SR)
        sr = MODEL_SR
    target = features(y, sr)
    seed = read_settings(y, sr, cal)
    length = (len(y) - _onset(y)) / sr
    p = {"decay": seed.get("decay", 5.0), "tone": seed.get("tone") if seed.get("tone") is not None else 5.0,
         "accent": 0.5, "semitones": seed.get("retuned_semitones", 0.0), "drive": 0.0}
    sat = seed.get("overtones_vs_stock_db")
    if sat is not None and sat >= 6:
        p["drive"] = 2.0 if sat < 15 else 4.0
    cache = {}

    def cost(q):
        key = tuple(round(float(q[k]), 3) for k in ("decay", "tone", "accent", "semitones", "drive"))
        if key not in cache:
            cache[key] = distance(target, features(render(**q, length_s=length, cal=cal), sr))
        return cache[key]

    # with a pitch measured, the search refines it; without one (too short to ring), it
    # looks across the whole range a sampler is likely to have used
    pitched = seed.get("retuned_semitones") is not None
    span = 1.5 if pitched else 12.0
    best = cost(p)
    for round_ in range(4):
        moved = False
        for name in ("semitones", "decay", "drive", "tone", "accent"):
            if name == "semitones":
                c0, sp = p["semitones"], (span if round_ == 0 else 1.0)
                grid = np.round(np.arange(c0 - sp, c0 + sp + 0.01, 0.5 if sp > 2 else 0.25), 2)
            else:
                grid = GRID[name]
            for v in grid:
                q = {**p, name: float(v)}
                c = cost(q)
                if c < best - 1e-6:
                    best, p, moved = c, q, True
        if not moved:
            break
    quality = "close" if best < 2.5 else "rough" if best < 5 else "poor: probably not an 808, or heavily processed"
    out = {"decay": p["decay"], "tone": p["tone"], "accent": p["accent"],
           "retuned_semitones": p["semitones"], "drive": p["drive"],
           "fit_db": round(best, 2), "fit": quality, "renders": len(cache)}
    if "pitch" in seed:
        out["pitch"] = seed["pitch"]
    else:   # too short to ring for a direct read: the pitch the search settled on
        hz = cal["f0"] * 2 ** (p["semitones"] / 12)
        midi = 69 + 12 * np.log2(hz / 440.0)
        out["pitch"] = f"{librosa_name(int(round(midi)))} ({hz:.1f} Hz, from the fit: too short to ring for a direct read)"
    if seed.get("glide_semitones") is not None:
        out["glide_semitones"] = seed["glide_semitones"]
    out["departures"] = departures(out, seed, y, sr, cal)
    out["measured"] = seed["measured"]
    return out


def librosa_name(midi: int) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[midi % 12]}{midi // 12 - 1}"


def departures(fitd: Dict, seed: Dict, y, sr, cal: Dict) -> List[str]:
    """Where this kick is not a stock 808, in words."""
    d = []
    s = fitd.get("retuned_semitones")
    if s is not None and abs(s) >= 0.5:
        d.append(f"re-tuned {s:+.1f} semitones" + (f" (to {fitd['pitch'].split(' ')[0]})" if fitd.get("pitch") else ""))
    if fitd["drive"] >= 1.0:
        d.append("saturated" + (" heavily" if fitd["drive"] >= 4 else ""))
    if seed.get("decay_note"):
        d.append(seed["decay_note"])
    if fitd["tone"] == 10.0 and fitd["drive"] < 1.0 and seed["measured"]["click"] > 1.5 * float(cal["tone"]["10.0"]):
        d.append("more click than a stock 808 makes at full Tone (layered, or processed)")
    g = fitd.get("glide_semitones")
    if g is not None and g >= 2.0:
        d.append(f"a pitch drop at the start of {g:.0f} semitones, more than an 808's own (a later 808-style patch)")
    m = seed["measured"]
    if m.get("decay40_s") and m.get("length_s"):
        ring = m["decay40_s"] / (2 ** ((s or 0) / 12))
        if m["length_s"] < 0.6 * ring:
            d.append(f"cut short at {m['length_s']:.2f}s, before it rang out")
    if fitd["fit"].startswith("poor"):
        d.append("the model can't make this sound; treat the settings as the nearest 808, not what made it")
    return d
