"""Written against sung: a vocal take next to the melody she wrote, note by note, by ear.

A pitch line on a dry vocal (pYIN in the voice's range, C2 to about C6), laid against her
MIDI, the sung line. For every note she wrote it says what was sung: the right note, the
right note an octave off, a different note (how many semitones sharp or flat), or nothing;
and when it started against when she wrote it. Then the bars to punch in, with their times.

How it lines up: a take can sit a little early or late as a whole, so one offset is found
first (within `align` seconds, the shift that lands the most notes on their pitch class,
octave errors forgiven so they can't pull the line out of place), and said. Timing is then
read per note against that offset.

How far to trust it: pYIN on a dry voice is good to well within a semitone; on a mix it
isn't, so a full mix should go through `isolate` (the lead stem), which is rougher. A note
sung legato on the same pitch as the one before has no onset to hear: its timing is left
unsaid. Words aren't heard yet; a note sung on the wrong word still counts as sung.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .audio import SR

HOP = 256
FMIN, FMAX = 65.0, 1100.0
IN_TUNE = 50          # cents: the right note
MIN_VOICED = 0.3      # share of a note's middle that must be voiced to count as sung
TIMING_MS = 80        # an onset further than this from where she wrote it is early or late
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def name(m: int) -> str:
    return f"{NAMES[m % 12]}{m // 12 - 1}"


@dataclass
class Written:
    midi: int
    start: float      # seconds
    dur: float        # seconds
    beat: float       # beats from the start
    bar: int          # 1-based


def read_midi(path, beats_per_bar: Optional[int] = None) -> List[Written]:
    """Her melody from a MIDI file: one line (the highest note where notes start together),
    in seconds by the file's tempo map, with bars from its time signature (or 4)."""
    import mido
    mf = mido.MidiFile(str(path))
    tpb = mf.ticks_per_beat
    events = []   # (tick, kind, value)
    for tr in mf.tracks:
        tick = 0
        for msg in tr:
            tick += msg.time
            if msg.is_meta and msg.type == "set_tempo":
                events.append((tick, "tempo", msg.tempo))
            elif msg.is_meta and msg.type == "time_signature":
                events.append((tick, "sig", msg.numerator))
            elif msg.type == "note_on" and msg.velocity > 0 and msg.channel != 9:
                events.append((tick, "on", msg.note))
            elif (msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)) and msg.channel != 9:
                events.append((tick, "off", msg.note))
    events.sort(key=lambda e: (e[0], {"tempo": 0, "sig": 1, "off": 2, "on": 3}[e[1]]))
    tempos = [(0, 500000)] + [(t, v) for t, k, v in events if k == "tempo"]
    num = beats_per_bar or next((v for _, k, v in events if k == "sig"), 4)

    def secs(tick: int) -> float:
        s, last_t, last_v = 0.0, 0, 500000
        for t, v in tempos:
            if t > tick:
                break
            s += (t - last_t) / tpb * last_v / 1e6
            last_t, last_v = t, v
        return s + (tick - last_t) / tpb * last_v / 1e6

    open_: Dict[int, int] = {}
    raw = []
    for t, k, v in events:
        if k == "on":
            open_[v] = t
        elif k == "off" and v in open_:
            raw.append((open_.pop(v), t, v))
    by_start: Dict[int, tuple] = {}
    for a, b, m in raw:
        if a not in by_start or m > by_start[a][2]:
            by_start[a] = (a, b, m)
    line = sorted(by_start.values())
    out = []
    for i, (a, b, m) in enumerate(line):
        if i + 1 < len(line):
            b = min(b, line[i + 1][0])   # one voice: a note ends where the next starts
        beat = a / tpb
        out.append(Written(m, secs(a), secs(b) - secs(a), beat, int(beat // num + 1e-6) + 1))
    if not out:
        raise ValueError(f"no notes in {path}")
    return out


def pitch_line(y: np.ndarray, sr: int = SR):
    """(times, midi, voiced, sounding) for a mono vocal: midi is fractional, nan where
    unvoiced; sounding is where there's sound at all (a consonant is sounding, not voiced)."""
    import librosa
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    f0, voiced, _ = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR, hop_length=HOP, frame_length=2048)
    f0 = _octave_check(y, f0, voiced)
    midi = np.where(voiced, librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), np.nan)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    rms = np.pad(rms, (0, max(0, len(f0) - len(rms))))[:len(f0)]
    sounding = rms > 0.1 * (np.percentile(rms, 95) or 1.0)
    return librosa.times_like(f0, sr=SR, hop_length=HOP), midi, voiced.astype(bool), sounding


def _octave_check(y: np.ndarray, f0: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """pYIN's smoothing can track a leap upward an octave low (the subharmonic has a period
    too). A voice at f has energy at f, 3f, 5f; one tracked an octave low has almost none at
    its odd 'harmonics'. Those frames are moved up an octave."""
    import librosa
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    f0 = f0.copy()
    n = min(S.shape[1], len(f0))

    def at(col, f):
        k = int(round(f / freqs[1]))
        return float(S[max(0, k - 1):k + 2, col].max()) if k + 1 < len(freqs) else 0.0
    for i in range(n):
        f = f0[i]
        if not voiced[i] or not np.isfinite(f) or 2 * f > FMAX:
            continue
        odd = sum(at(i, f * h) for h in (1, 3, 5))
        even = sum(at(i, f * h) for h in (2, 4, 6))
        if even > 0 and odd < 0.1 * even:
            f0[i] = 2 * f
    return f0


def _heard(times, midi, voiced, a: float, b: float):
    sel = (times >= a) & (times <= b)
    if not sel.any():
        return None, 0.0
    v = voiced[sel]
    share = float(v.mean())
    return (float(np.median(midi[sel][v])) if v.any() else None), share


def _onset(times, midi, voiced, n: Written, offset: float, heard: float, prev: Optional[Written],
           sounding=None):
    """When the sung note started, against where she wrote it (seconds); None when unheard."""
    t0 = n.start + offset
    a, b = t0 - 0.25, t0 + min(0.5 * n.dur, 0.3)
    if prev is not None:
        a = max(a, prev.start + offset + 0.5 * prev.dur)
    sel = np.where((times >= a) & (times <= b))[0]
    near = [i for i in sel if voiced[i] and abs(midi[i] - heard) <= 0.5]
    if not near:
        return None
    i = near[0]
    if i == sel[0] and i > 0 and voiced[i - 1] and abs(midi[i - 1] - heard) <= 0.5:
        return None   # already sounding when the window opened: legato on one pitch, no onset to hear
    # a syllable starts with its consonant, and a scoop into the note is its attack: step back
    # through frames that sound, unvoiced or gliding in, but not the note before still held
    if sounding is not None:
        def attack(j):
            if not sounding[j]:
                return False
            if not voiced[j]:
                return True
            return abs(midi[j] - heard) <= 2 and (prev is None or abs(midi[j] - prev.midi) > 0.5)
        while i - 1 >= max(sel[0], 0) and attack(i - 1):
            i -= 1
    return float(times[i] - t0)


def _judge(notes: Sequence[Written], times, midi, voiced, offset: float, timing_ms: float, sounding=None):
    rows = []
    for i, n in enumerate(notes):
        heard, share = _heard(times, midi, voiced, n.start + offset + 0.15 * n.dur, n.start + offset + 0.85 * n.dur)
        row: Dict[str, Any] = {"n": i + 1, "bar": n.bar, "beat": round(n.beat, 3), "wrote": name(n.midi),
                               "midi": n.midi, "at": round(n.start + offset, 3), "voiced": round(share, 2)}
        if heard is None or share < MIN_VOICED:
            row.update(heard=None, verdict="unsung", ok=False)
            rows.append(row)
            continue
        cents = (heard - n.midi) * 100
        octs = int(round(cents / 1200))
        rest = cents - 1200 * octs
        row.update(heard=name(int(round(heard))), cents=round(cents, 1))
        if abs(cents) <= IN_TUNE:
            pitch = "right"
        elif octs and abs(rest) <= IN_TUNE:
            pitch = f"octave {'up' if octs > 0 else 'down'}" + (f" x{abs(octs)}" if abs(octs) > 1 else "")
        else:
            semis = int(round(cents / 100))
            pitch = f"{abs(semis)} semitone{'s' if abs(semis) != 1 else ''} {'sharp' if semis > 0 else 'flat'}"
        dt = _onset(times, midi, voiced, n, offset, heard, notes[i - 1] if i else None, sounding)
        timing = None if dt is None else ("on time" if abs(dt) * 1000 <= timing_ms
                                          else f"{abs(dt) * 1000:.0f} ms {'late' if dt > 0 else 'early'}")
        row.update(pitch=pitch, onset_ms=None if dt is None else round(dt * 1000), timing=timing or "unheard")
        row["ok"] = pitch == "right" and timing in (None, "on time")
        row["verdict"] = "ok" if row["ok"] else ", ".join(x for x in (pitch if pitch != "right" else "",
                                                                         timing if timing not in (None, "on time") else "") if x)
        rows.append(row)
    return rows


def _align(notes, times, midi, voiced, align: float, step: float = 0.01) -> float:
    """The whole take's offset: the shift that lands most notes on their pitch class."""
    if align <= 0:
        return 0.0
    best, key = 0.0, None
    for d in sorted(np.arange(-align, align + 1e-9, step), key=abs):
        hits, close = 0, 0.0
        for n in notes:
            h, share = _heard(times, midi, voiced, n.start + d + 0.15 * n.dur, n.start + d + 0.85 * n.dur)
            if h is None or share < MIN_VOICED:
                continue
            c = abs(((h - n.midi) * 100 + 600) % 1200 - 600)
            hits += c <= IN_TUNE
            close += max(0.0, 1 - c / 600) * share
        k = (hits, close)
        if key is None or k > key:
            best, key = float(d), k
    return best


def compare(notes: Sequence[Written], y: np.ndarray, sr: int = SR, offset: Optional[float] = None,
            align: float = 0.5, timing_ms: float = TIMING_MS) -> Dict[str, Any]:
    times, midi, voiced, sounding = pitch_line(y, sr)
    if offset is None:
        offset = _align(notes, times, midi, voiced, align)
        # then the take's own feel: if it sits behind or ahead throughout, that's where it
        # sits, not a late note each time (the median onset, from notes with one to hear)
        dts = [r["onset_ms"] for r in _judge(notes, times, midi, voiced, offset, timing_ms, sounding)
               if r.get("onset_ms") is not None]
        if len(dts) >= 3:
            offset += float(np.median(dts)) / 1000
    rows = _judge(notes, times, midi, voiced, offset, timing_ms, sounding)
    bars: Dict[int, Dict[str, Any]] = {}
    for r, n in zip(rows, notes):
        b = bars.setdefault(r["bar"], {"bar": r["bar"], "ok": 0, "of": 0, "misses": [],
                                       "start": n.start + offset, "end": n.start + offset + n.dur})
        b["of"] += 1
        b["ok"] += r["ok"]
        b["end"] = max(b["end"], n.start + offset + n.dur)
        if not r["ok"]:
            b["misses"].append(f"{r['wrote']} (note {r['n']}): {r['verdict']}")
    punch = []
    for b in sorted(bars.values(), key=lambda b: b["bar"]):
        if b["ok"] == b["of"]:
            continue
        if punch and punch[-1]["bars"][1] == b["bar"] - 1:
            p = punch[-1]
            p["bars"][1], p["end"] = b["bar"], round(b["end"], 3)
            p["why"] += b["misses"]
        else:
            punch.append({"bars": [b["bar"], b["bar"]], "start": round(b["start"], 3), "end": round(b["end"], 3),
                          "why": list(b["misses"])})
    return {"offset": round(offset, 3), "notes": rows, "ok": sum(r["ok"] for r in rows), "of": len(rows),
            "bars": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items() if k != "misses"}
                     for b in sorted(bars.values(), key=lambda b: b["bar"])],
            "punch_in": punch}


def load_vocal(path, isolate: bool = False) -> np.ndarray:
    """A vocal file as mono at SR; `isolate` takes the lead stem out of a mix first (rougher)."""
    import librosa
    from .audio import SR_HI, decode
    stereo = decode(Path(path))
    if isolate:
        from .stems import separate
        return separate(stereo).lead
    return librosa.resample(stereo.mean(axis=0), orig_sr=SR_HI, target_sr=SR)


def render(res: Dict[str, Any]) -> str:
    out = [f"# Written against sung", "",
           f"{res['ok']} of {res['of']} notes as written (the take sits {res['offset'] * 1000:+.0f} ms against the MIDI).", ""]
    if res["punch_in"]:
        out += ["## Punch in", ""]
        for p in res["punch_in"]:
            a, b = p["bars"]
            out.append(f"- bar{'s' if a != b else ''} {a}{f'-{b}' if a != b else ''} "
                       f"({_t(p['start'])}-{_t(p['end'])}): " + "; ".join(p["why"]))
        out.append("")
    else:
        out += ["Nothing to punch in.", ""]
    out += ["## Note by note", "", "| # | bar | wrote | heard | pitch | timing |", "|---|---|---|---|---|---|"]
    for r in res["notes"]:
        out.append(f"| {r['n']} | {r['bar']} | {r['wrote']} | {r.get('heard') or '-'} | "
                   f"{r.get('pitch', 'unsung')} | {r.get('timing', '-')} |")
    return "\n".join(out) + "\n"


def _t(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:05.2f}"
