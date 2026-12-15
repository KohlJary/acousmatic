"""What each instrument is: measured per hit and per part, no model.

- Kick: an 808-style boom or a drumkit kick. An 808 rings: a pitched low tone that is
  still near full level 150 ms after the hit (and well above whatever was sounding just
  before it: a held bass under a short kick isn't an 808), often with its pitch falling. A
  kit kick thumps: the low end falls 15 dB or more within 150 ms, with a beater's click
  (2-5 kHz) in the first milliseconds. The low end is read from the whole mix, because a
  long 808 is sustained enough that harmonic/percussive separation hands it to the bass.
- Snare or clap: a clap is several hands, a few milliseconds apart: three or more bursts
  in the first 35 ms of the hit, with little drum tone under them. A snare is one burst
  (or a roll's several) over a drum's tone.
- Hats: open (rings past 120 ms) or closed (gone within 80 ms).
- Programmed or played: how far hits sit from a strict grid (fitted to the hits
  themselves, a few bars at a time), how alike their levels are, and how alike their
  spectra are (identical hits are one sample, played again).
- The lead: held notes (sung, or an instrument: pitch alone can't tell them apart), spoken or rapped (pitch moving, notes too short
  to hold), screamed (loud, noisy, little steady pitch).
- The bass: plucked (each note dies away) or sustained (holds its level, as a synth does).
- The other parts: clean (clear partials with quiet between them) or rough and dense
  (distortion fills the gaps, and so does a big ensemble: the measure can't tell those
  apart), and palm-muted chugs (short, damped low notes, on a rough part).

Every verdict comes with the numbers it was made from; where the evidence is thin it
says so instead of guessing.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .audio import SR

FINE_HOP = 32           # ~1.5 ms at SR: hit timing and claps need finer than an STFT frame
MAX_HITS = 96


def _band(y, lo=None, hi=None, sr=SR):
    nyq = sr / 2
    if lo and hi:
        sos = butter(4, [lo / nyq, min(hi / nyq, 0.99)], btype="band", output="sos")
    elif hi:
        sos = butter(4, hi / nyq, btype="low", output="sos")
    else:
        sos = butter(4, lo / nyq, btype="high", output="sos")
    return sosfiltfilt(sos, y)


def _env_db(y, hop=FINE_HOP, win=128):
    """RMS envelope in dB with a fine hop."""
    n = 1 + max(0, len(y) - win) // hop
    if n <= 0:
        return np.full(1, -120.0)
    idx = np.arange(n)[:, None] * hop + np.arange(win)[None, :]
    idx = np.minimum(idx, len(y) - 1)
    return 20 * np.log10(np.sqrt(np.mean(y[idx] ** 2, axis=1)) + 1e-9)


def _hits(y, lo, hi, delta=0.15, min_gap_s=0.06) -> np.ndarray:
    """Onset times in a band, refined to the fine envelope: the moment the band's energy
    first reaches half its peak (in dB: within 6 dB) in the 40 ms after the frame onset."""
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    rows = (f >= (lo or 0)) & (f < (hi or SR / 2))
    E = S[rows].sum(axis=0)
    d = np.maximum(0.0, np.diff(E, prepend=E[0]))
    pos = d[d > 0]
    if not len(pos):
        return np.zeros(0)
    env = np.minimum(d / (np.percentile(pos, 99.5) + 1e-12), 1.0)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=256, units="time",
                                    delta=delta, wait=int(min_gap_s * SR / 256), normalize=False)
    yb = _band(y, lo, hi)
    out = []
    for t in on:
        a = max(0, int((t - 0.03) * SR))
        seg = yb[a: a + int(0.07 * SR)]
        e = _env_db(seg, hop=8, win=32)
        if len(e) < 3:
            continue
        pk = int(np.argmax(e))
        k = int(np.argmax(e[: pk + 1] >= e[pk] - 6))
        out.append(a / SR + k * 8 / SR)
    return np.array(sorted(set(np.round(out, 4))))


def _spread(times: np.ndarray, n=MAX_HITS) -> np.ndarray:
    if len(times) <= n:
        return times
    return times[np.linspace(0, len(times) - 1, n).astype(int)]


def _f0(seg, fmin=28.0, fmax=160.0):
    if len(seg) < int(SR / fmin) * 2:
        return None
    seg = seg - seg.mean()
    ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
    lo, hi = int(SR / fmax), int(SR / fmin)
    if hi >= len(ac) or ac[0] <= 0:
        return None
    k = lo + int(np.argmax(ac[lo:hi]))
    if ac[k] / ac[0] < 0.5:        # not periodic enough to call a pitch
        return None
    return SR / k


# -- kick ------------------------------------------------------------------------------

def kick(drums, mix, times) -> Optional[Dict]:
    times = _spread(times)
    if len(times) < 4:
        return None
    low = _band(mix, None, 160)
    low_d = _band(drums, None, 160)
    top = _band(drums, 2000, 5000)
    drops, lifts, drops_d, f0s, glides, clicks, longs = [], [], [], [], [], [], []
    for i, t in enumerate(times):
        nxt = times[i + 1] if i + 1 < len(times) else t + 1.0
        a = int(t * SR)
        span = min(nxt - t, 0.6)
        seg = low[a: a + int(span * SR)]
        if len(seg) < int(0.16 * SR):
            continue
        e = _env_db(seg)
        pk = int(np.argmax(e[: int(0.03 * SR / FINE_HOP) + 1]))
        at150 = int(0.15 * SR / FINE_HOP)
        drops.append(float(e[pk] - e[min(at150, len(e) - 1)]))
        # how far the low end at 150 ms stands above what sounded just before the hit: a
        # bass that was already holding fills the low end after a short kick too
        pre = low[max(0, a - int(0.04 * SR)): max(0, a - int(0.005 * SR))]
        pre_db = 20 * np.log10(np.sqrt(np.mean(pre ** 2)) + 1e-9) if len(pre) else -120.0
        lifts.append(float(e[min(at150, len(e) - 1)] - pre_db))
        ed = _env_db(low_d[a: a + int(span * SR)])
        pd = int(np.argmax(ed[: int(0.03 * SR / FINE_HOP) + 1]))
        drops_d.append(float(ed[pd] - ed[min(at150, len(ed) - 1)]))
        f_body = _f0(seg[int(0.05 * SR): int(0.15 * SR)])
        f_early = _f0(seg[int(0.004 * SR): int(0.04 * SR)], fmin=35, fmax=250)
        if f_body:
            f0s.append(f_body)
            if f_early:
                glides.append(12 * np.log2(f_early / f_body))
        # click: the beater (or an 808's Tone) in 2-5 kHz, its first 5 ms against the low end's first 50 ms
        c = top[a: a + int(0.005 * SR)]
        b = seg[: int(0.05 * SR)]
        clicks.append(float(10 * np.log10((np.mean(c ** 2) + 1e-12) / (np.mean(b ** 2) + 1e-12))))
        longs.append(span >= 0.35)
    if len(drops) < 4:
        return None
    drop = float(np.median(drops))
    pitched = len(f0s) >= 0.5 * len(drops)
    lift = float(np.median(lifts))
    drop_d = float(np.median(drops_d))
    ev = {"hits_measured": len(drops), "low_end_drop_150ms_db": round(drop, 1),
          "low_end_150ms_over_before_hit_db": round(lift, 1), "drum_stem_drop_150ms_db": round(drop_d, 1),
          "pitch_hz": round(float(np.median(f0s)), 1) if pitched else None,
          "pitch_drop_semitones": round(float(np.median(glides)), 1) if pitched and len(glides) >= 3 else None,
          "click_db": round(float(np.median(clicks)), 1)}
    if drop <= 8 and lift < 6:
        # the long low end is the bass carrying on; the kick itself is read off the drum stem
        kind = ("a short kick over a bass that holds" if drop_d >= 12 else
                "a kick under a bass that holds: too entwined with it to say how long the kick itself rings")
        if drop_d >= 12 and ev["click_db"] > -25:
            kind += ", with a click on the attack"
    elif drop <= 8 and pitched:
        kind = "808-style: a long pitched boom"
        if ev["pitch_hz"]:
            kind += f" around {librosa.hz_to_note(ev['pitch_hz'], unicode=False)}"
    elif drop >= 15:
        kind = "drumkit kick: a short thump" + (", with a beater's click" if ev["click_db"] > -25 else "")
    else:
        kind = "between: a kick with a longer low tail than a kit's (a tuned or layered kick, or a short 808)"
    return {"kind": kind, "evidence": ev}


# -- snare / clap ------------------------------------------------------------------------

def _bursts(seg) -> int:
    """Separate rises in the 1-8 kHz envelope within the first 35 ms: a clap's hands."""
    e = _env_db(seg, hop=16, win=48)
    n = int(0.035 * SR / 16)
    e = e[: n + 1]
    if len(e) < 5:
        return 0
    floor = e.max() - 20
    peaks, last_trough = 0, e[0]
    rising = False
    for i in range(1, len(e)):
        if e[i] > e[i - 1]:
            if not rising and e[i] - last_trough >= 0 and e[i] > floor:
                rising = True
        else:
            if rising and e[i - 1] - last_trough >= 4 and e[i - 1] > floor:
                peaks += 1
                last_trough = e[i]
            rising = False
            last_trough = min(last_trough, e[i])
    return peaks


def snare(drums, times) -> Optional[Dict]:
    times = _spread(times)
    if len(times) < 4:
        return None
    hi = _band(drums, 1000, 8000)
    body = _band(drums, 150, 300)
    bursts, tone = [], []
    for t in times:
        a = max(0, int((t - 0.003) * SR))
        seg = hi[a: a + int(0.06 * SR)]
        if len(seg) < int(0.04 * SR):
            continue
        bursts.append(_bursts(seg))
        bb = body[a: a + int(0.06 * SR)]
        tone.append(float(10 * np.log10((np.mean(bb ** 2) + 1e-12) / (np.mean(seg ** 2) + 1e-12))))
    if len(bursts) < 4:
        return None
    clap_share = float(np.mean(np.array(bursts) >= 3))
    ev = {"hits_measured": len(bursts), "median_bursts": float(np.median(bursts)),
          "share_with_3plus_bursts": round(clap_share, 2), "body_vs_noise_db": round(float(np.median(tone)), 1)}
    # a clap is hands, not a drum: several bursts and little body under them (a snare roll
    # or a flam has bursts too, over a drum's tone)
    if clap_share >= 0.6 and ev["body_vs_noise_db"] <= -14:
        kind = "clap: several bursts a few milliseconds apart"
    elif clap_share >= 0.6:
        kind = "snare, with rolls or flams: several strokes close together over the drum's tone"
    elif clap_share <= 0.2:
        kind = "snare: one burst" + (", with the drum's tone under it" if ev["body_vs_noise_db"] > -12 else "")
    else:
        kind = "snare and clap together, or a clap on some hits"
    return {"kind": kind, "evidence": ev}


# -- hats --------------------------------------------------------------------------------

def hats(drums, times) -> Optional[Dict]:
    times = _spread(times)
    if len(times) < 4:
        return None
    hi = _band(drums, 6000, 10500)
    rings = []
    for i, t in enumerate(times):
        nxt = times[i + 1] if i + 1 < len(times) else t + 0.5
        a = int(t * SR)
        seg = hi[a: a + int(min(nxt - t, 0.5) * SR)]
        if len(seg) < int(0.05 * SR):
            continue
        e = _env_db(seg)
        pk = int(np.argmax(e[: int(0.01 * SR / FINE_HOP) + 1]))
        below = np.where(e[pk:] < e[pk] - 20)[0]
        rings.append((below[0] * FINE_HOP / SR) if len(below) else len(seg) / SR)
    if len(rings) < 4:
        return None
    r = np.array(rings)
    open_share = float(np.mean(r >= 0.12))
    closed_share = float(np.mean(r <= 0.08))
    ev = {"hits_measured": len(r), "median_ring_ms": int(round(1000 * float(np.median(r)))),
          "open_share": round(open_share, 2), "closed_share": round(closed_share, 2)}
    if closed_share >= 0.7:
        kind = "closed hats (or a tight shaker)"
    elif open_share >= 0.5:
        kind = "open hats or ride: they ring"
    else:
        kind = "closed hats with some open ones"
    return {"kind": kind, "evidence": ev}


# -- programmed or played ----------------------------------------------------------------

def feel(drums, times_by_part: Dict[str, np.ndarray], tempo: float) -> Optional[Dict]:
    """Timing against a strict grid fitted to the hits, a few bars at a time; levels and
    spectra hit to hit."""
    if not tempo or tempo <= 0:
        return None
    sixteenth = 15.0 / tempo
    allt = np.sort(np.concatenate([t for t in times_by_part.values() if len(t)] or [np.zeros(0)]))
    if len(allt) < 16:
        return None
    resid = []
    win = 8 * 4 * sixteenth * 2     # two bars
    t0 = allt[0]
    while t0 < allt[-1]:
        sel = allt[(allt >= t0) & (allt < t0 + win)]
        t0 += win
        if len(sel) < 6:
            continue
        # integer slots from the nominal 16th, then a least-squares straight grid through them
        k = np.round((sel - sel[0]) / sixteenth)
        if len(np.unique(k)) < 3:
            continue
        A = np.vstack([k, np.ones_like(k)]).T
        (period, off), *_ = np.linalg.lstsq(A, sel, rcond=None)
        if abs(period / sixteenth - 1) > 0.08:
            continue
        resid.extend(sel - (k * period + off))
    if len(resid) < 12:
        return None
    resid = np.abs(np.array(resid))
    timing_ms = float(np.median(resid) * 1000)
    # levels and spectra hit to hit, on the kick if there are enough (most often one sample),
    # else the busiest part
    part = "kick" if len(times_by_part.get("kick", [])) >= 8 else max(times_by_part, key=lambda p: len(times_by_part[p]))
    ts = _spread(times_by_part[part], 48)
    levels, specs = [], []
    for t in ts:
        seg = drums[int(t * SR): int(t * SR) + int(0.04 * SR)]
        if len(seg) < int(0.03 * SR):
            continue
        levels.append(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9))
        S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=2048))
        specs.append(np.log(S[:600] + 1e-6))
    level_sd = float(np.std(levels)) if levels else None
    sim = None
    if len(specs) >= 4:
        X = np.array(specs)
        X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-9)
        C = (X @ X.T) / X.shape[1]
        sim = float(np.median(C[np.triu_indices(len(X), 1)]))
    ev = {"hits_timed": int(len(resid)), "median_off_grid_ms": round(timing_ms, 1),
          "level_sd_db": round(level_sd, 1) if level_sd is not None else None,
          "hit_similarity": round(sim, 3) if sim is not None else None, "part_for_levels": part}
    tight = timing_ms <= 2.5
    loose = timing_ms >= 5.0
    same = (level_sd is not None and level_sd <= 1.0) and (sim is not None and sim >= 0.9)
    if tight and same:
        kind = "programmed: hits on a strict grid, alike in level and sound (one sample, played again)"
    elif tight:
        kind = "programmed or quantised: on a strict grid, with some variation between hits"
    elif loose and not same:
        kind = "played: hits push and pull around the beat, and no two are quite alike"
    elif loose:
        kind = "loose timing with identical hits: programmed with swing or humanised"
    else:
        kind = "between: close to the grid, not locked to it"
    return {"kind": kind, "evidence": ev}


# -- the lead -----------------------------------------------------------------------------

def voice(lead, track: Optional[Dict]) -> Optional[Dict]:
    """Sung, spoken/rapped or screamed, from the lead stem's pitch track (pYIN, kept from
    the lead line) and its noisiness, over the frames where the lead is loud."""
    if not track or track.get("f0") is None:
        return None
    f0, vprob, hop = track["f0"], track["vprob"], track["hop"]
    rms = librosa.feature.rms(y=lead, frame_length=2048, hop_length=hop)[0]
    n = min(len(rms), len(f0))
    rms, f0, vprob = rms[:n], f0[:n], vprob[:n]
    if n == 0 or rms.max() <= 0:
        return None
    db = 20 * np.log10(rms + 1e-9)
    loud = db > db.max() - 25
    if loud.sum() < 0.03 * n or loud.sum() * hop / SR < 4.0:
        return {"kind": "little or no lead to judge", "evidence": {"loud_seconds": round(float(loud.sum() * hop / SR), 1)}}
    voiced = loud & np.isfinite(f0) & (vprob >= 0.3)
    voiced_share = float(voiced.sum() / loud.sum())
    # held notes: voiced runs of 200 ms or more whose pitch stays within half a semitone of their median
    midi = librosa.hz_to_midi(np.where(voiced, f0, np.nan))
    held = 0
    runs = 0
    i = 0
    min_len = int(0.2 * SR / hop)
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        seg = midi[i:j]
        runs += 1
        # split the run where the pitch steps (a new note) and count the steady pieces
        start = 0
        for k in range(1, len(seg) + 1):
            if k == len(seg) or abs(seg[k] - np.median(seg[start:k])) > 0.6:
                if k - start >= min_len and np.std(seg[start:k]) < 0.35:
                    held += k - start
                start = k
        i = j
    held_share = float(held / max(voiced.sum(), 1))
    S = np.abs(librosa.stft(lead, n_fft=2048, hop_length=hop))[:, :n]
    fq = librosa.fft_frequencies(sr=SR, n_fft=2048)
    flat = librosa.feature.spectral_flatness(S=S[(fq >= 200) & (fq < 5000)])[0]   # the voice's band
    noisiness = float(np.median(flat[loud]))
    ev = {"loud_seconds": round(float(loud.sum() * hop / SR), 1), "pitched_share": round(voiced_share, 2),
          "held_note_share": round(held_share, 2), "noisiness": round(noisiness, 3)}
    if voiced_share < 0.35 and noisiness >= 0.08:
        kind = "screamed or heavily distorted: loud, noisy, little steady pitch"
    elif held_share >= 0.35:
        kind = "held notes: sung, or a lead instrument holding its pitch"
    elif held_share <= 0.15 and voiced_share >= 0.3:
        kind = "spoken or rapped: the pitch moves and rarely settles on a note"
    else:
        kind = "between sung and spoken (or a lead instrument bending its notes)"
    return {"kind": kind, "evidence": ev}


# -- the bass -----------------------------------------------------------------------------

def bass(bass_y, bass_notes: List[Dict]) -> Optional[Dict]:
    """Plucked or sustained: on notes of 250 ms or more, how far the level falls from the
    note's start to 80% of the way through it."""
    long = [n for n in bass_notes if n["end"] - n["start"] >= 0.25]
    if len(long) < 6:
        return None
    falls = []
    for n in long[:200]:
        a, b = int(n["start"] * SR), int(n["end"] * SR)
        seg = bass_y[a:b]
        e = _env_db(seg, hop=256, win=1024)
        if len(e) < 6:
            continue
        head = float(np.max(e[: max(2, len(e) // 5)]))
        tail = float(e[int(0.8 * (len(e) - 1))])
        falls.append(head - tail)
    if len(falls) < 6:
        return None
    fall = float(np.median(falls))
    ev = {"notes_measured": len(falls), "median_fall_db": round(fall, 1)}
    if fall >= 6:
        kind = "plucked: each note dies away (a bass guitar, or a synth with a plucked envelope)"
    elif fall <= 3:
        kind = "sustained: notes hold their level (a synth bass, or a bowed or organ bass)"
    else:
        kind = "between plucked and sustained"
    return {"kind": kind, "evidence": ev}


# -- the other parts (guitars, keys, pads) -------------------------------------------------

def other(other_y, ref_rms: float = 0.0) -> Optional[Dict]:
    """Distortion from the noise between the partials; chugs
    from short, damped onsets in the low mids."""
    level = float(np.sqrt(np.mean(other_y ** 2)))
    if level < 1e-4 or (ref_rms and level < ref_rms * 10 ** (-24 / 20)):   # too little there to judge
        return None
    S = np.abs(librosa.stft(other_y, n_fft=2048, hop_length=512))
    rms = S.sum(axis=0)
    loud = rms > np.percentile(rms, 50)
    f = librosa.fft_frequencies(sr=SR, n_fft=2048)
    # distortion: the noise it adds between the partials, as flatness in 200 Hz-5 kHz.
    # A clean saw chord (a low power chord) measures under 0.01 there, the same chord through a tanh drive 0.04.
    band = (f >= 200) & (f < 5000)
    flat = float(np.median(librosa.feature.spectral_flatness(S=S[band][:, loud])[0]))
    low_hits = _hits(other_y, 80, 400, delta=0.12, min_gap_s=0.08)
    dur = len(other_y) / SR
    rate = len(low_hits) / max(dur, 1e-9)
    damped = []
    lowb = _band(other_y, 80, 400)
    for t in _spread(low_hits, 64):
        seg = lowb[int(t * SR): int(t * SR) + int(0.2 * SR)]
        if len(seg) < int(0.15 * SR):
            continue
        e = _env_db(seg)
        damped.append(float(e[: int(0.01 * SR / FINE_HOP) + 1].max() - e[int(0.12 * SR / FINE_HOP)]))
    ev = {"noisiness": round(flat, 4),
          "low_mid_onsets_per_s": round(rate, 2),
          "low_mid_fall_120ms_db": round(float(np.median(damped)), 1) if damped else None}
    words = []
    if flat >= 0.02:
        words.append("rough and dense: distorted, or many instruments at once (noise between the partials)")
    elif flat <= 0.01:
        words.append("clean")
    else:
        words.append("lightly driven or bright")
    # chugs are a distorted guitar's (a kit's toms and snare body leak into the low mids too)
    if words[0].startswith("rough") and rate >= 3.0 and damped and np.median(damped) >= 12:
        words.append("palm-muted chugs in the low mids")
    return {"kind": "; ".join(words), "evidence": ev}


def _kicks_only(d, times):
    """A low-band onset is a kick when the low end carries it: a snare's body and noise
    reach below 150 Hz too, but there they're the smaller part of the hit."""
    lo, hi = _band(d, 30, 150), _band(d, 1000, 5000)
    keep = []
    for t in times:
        a = int(t * SR)
        el = np.mean(lo[a: a + int(0.04 * SR)] ** 2)
        eh = np.mean(hi[a: a + int(0.04 * SR)] ** 2)
        if el >= eh:
            keep.append(t)
    return np.array(keep)


def all_parts(st, mix_mono, tempo, bass_notes, lead_track) -> Dict:
    """Every part's verdict, for the record."""
    d = st.drums
    t_kick = _kicks_only(d, _hits(d, 30, 150, delta=0.1))
    t_snare = _hits(d, 1000, 5000, delta=0.15)
    t_hat = _hits(d, 6000, 11000, delta=0.2, min_gap_s=0.05)
    # a kick's harmonics reach the snare band: snares that land on a kick need their own peak
    t_snare = np.array([t for t in t_snare if not len(t_kick) or np.min(np.abs(t_kick - t)) > 0.02])
    out = {}
    for name, fn in (("kick", lambda: kick(d, mix_mono, t_kick)),
                     ("snare", lambda: snare(d, t_snare)),
                     ("hats", lambda: hats(d, t_hat)),
                     ("drums_feel", lambda: feel(d, {"kick": t_kick, "snare": t_snare, "hats": t_hat}, tempo)),
                     ("lead", lambda: voice(st.lead, lead_track)),
                     ("bass", lambda: bass(st.bass, bass_notes)),
                     ("other", lambda: other(st.other, float(np.sqrt(np.mean(mix_mono ** 2)))))):
        r = fn()
        if r:
            out[name] = r
    if out.get("kick", {}).get("kind", "").startswith("808") and out.get("bass", {}).get("kind", "").startswith("plucked"):
        out["bass"]["kind"] = "the 808 itself, most likely: its notes boom and die away under the kick"
    return out
