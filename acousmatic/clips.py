"""A record as clips: its lead, bass, drums and chords as MIDI, the way a studio clip is.

So a record can be read like something she wrote: the same files (960 ticks a beat, one
part per file, drums as General MIDI drum notes on channel 1, as Orphic's clips are) and
the same piano roll, a bar at a time (X a note, = held, . silence), with one addition:
"?" starts a note the record wasn't sure of. Bars of 4/4 only; a bar range keeps it short.

How far to trust it: the drums are the strong part. Lead and bass are pitch tracking on
separated stems, so they're approximate, and notes under MIN_CONFIDENCE are left out
(as in the style sheet). The chords are template matches on chroma, written as plain
voicings from the root (not the record's voicing); an unclear chord is marked "?".
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .harmony import QUALITIES
from .style import MIN_CONFIDENCE

TPB = 960
UNSURE = 0.5
DRUM_NOTES = {"kick": 36, "snare": 38, "hat": 42}     # as Orphic's song.DRUM_NOTES
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

Note = Tuple[float, float, int, float]   # start (beats from the first bar), length (beats), midi, confidence


def _name(m: int) -> str:
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def _bar_starts(rec) -> Dict[int, int]:
    """Bar number -> its first grid index (16ths), for 4/4 bars."""
    rh = rec["rhythm"]
    m = rh.get("meter") or 4
    return {b["n"]: (rh["downbeat_index"] + (b["n"] - 1) * m + 1) * 4
            for b in rh.get("bars") or [] if len(b["beats"]) == 4}


def parts(rec, first: int, last: int) -> Dict[str, List[Note]]:
    starts = _bar_starts(rec)
    bars = [b for b in range(first, last + 1) if b in starts]
    if not bars:
        raise ValueError(f"no bars of 4/4 in {first}-{last}")
    g_first = starts[bars[0]]
    g_end = starts[bars[-1]] + 16
    out: Dict[str, List[Note]] = {}
    for p in ("lead", "bass"):
        out[p] = [((n["g0"] - g_first) / 4, max(1, n["g1"] - n["g0"]) / 4, n["midi"], n.get("confidence", 1.0))
                  for n in (rec.get("notes") or {}).get(p) or []
                  if g_first <= n["g0"] < g_end and n.get("confidence", 1.0) >= MIN_CONFIDENCE]
    out["drums"] = [((g - g_first) / 4, 0.25, DRUM_NOTES[d], 1.0)
                    for d in DRUM_NOTES for g in (rec.get("drums") or {}).get(d, []) if g_first <= g < g_end]
    t0 = rec["rhythm"]["bars"][bars[0] - 1]["start"]
    t1 = rec["rhythm"]["bars"][bars[-1] - 1]["end"]
    beat = (t1 - t0) / (len(bars) * 4)
    chords = []
    spans = sorted(rec["harmony"].get("chord_spans") or [], key=lambda c: c["start"])
    for i, c in enumerate(spans):
        end = spans[i + 1]["start"] if i + 1 < len(spans) else c.get("end", t1)
        a, b = max(c["start"], t0), min(end, t1)
        if b <= a or c.get("root") is None:
            continue
        ivs = QUALITIES.get(c.get("quality") or "", (0, 4, 7))
        start = round((a - t0) / beat * 4) / 4
        length = max(0.25, round((b - a) / beat * 4) / 4)
        conf = 1.0 if c.get("clear", True) else 0.0
        chords += [(start, length, 48 + c["root"] + iv, conf) for iv in ivs]
    out["chords"] = chords
    out["_names"] = [(round(max(0.0, (c["start"] - t0) / beat), 2), c.get("name", "?") + ("" if c.get("clear", True) else "?"))
                     for i, c in enumerate(spans)
                     if c["start"] < t1 - 1e-3 and (i + 1 == len(spans) or spans[i + 1]["start"] > t0 + 1e-3)]
    return out


def save(notes: List[Note], path: Path, meter: int = 4) -> Path:
    import mido
    mid = mido.MidiFile(ticks_per_beat=TPB)
    trk = mido.MidiTrack()
    mid.tracks.append(trk)
    trk.append(mido.MetaMessage("time_signature", numerator=meter, denominator=4, time=0))
    evs = []
    for s, ln, m, conf in notes:
        a, b = int(round(s * TPB)), int(round((s + ln) * TPB))
        vel = 96 if conf >= UNSURE else 64
        evs.append((a, 1, mido.Message("note_on", channel=0, note=m, velocity=vel)))
        evs.append((b, 0, mido.Message("note_off", channel=0, note=m, velocity=0)))
    last = 0
    for t, _, msg in sorted(evs, key=lambda e: (e[0], e[1])):
        trk.append(msg.copy(time=t - last))
        last = t
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))
    return path


def roll(notes: List[Note], bar: int, meter: int = 4, drums: bool = False) -> List[str]:
    """One bar of one part, as Orphic's clip roll draws it, with ? for an unsure start."""
    a, b = (bar - 1) * meter, bar * meter
    inbar = [n for n in notes if n[0] < b - 1e-9 and n[0] + n[1] > a + 1e-9]
    label = {v: k for k, v in DRUM_NOTES.items()}
    lines = []
    for m in sorted({n[2] for n in inbar}, reverse=True):
        cells = ["."] * (meter * 4)
        for s, ln, mm, conf in (x for x in inbar if x[2] == m):
            st, en = int(round((s - a) * 4)), int(round((s + ln - a) * 4))
            for c in range(max(0, st), min(len(cells), max(en, st + 1))):
                cells[c] = "=" if c != st else ("X" if conf >= UNSURE else "?")
        lines.append(f"  {(label.get(m, _name(m)) if drums else _name(m)):>5} |{''.join(cells)}|")
    return lines


def write(rec, first: int, last: int, out: Path) -> Dict:
    out = Path(out)
    ps = parts(rec, first, last)
    files = {}
    for p in ("lead", "bass", "drums", "chords"):
        if ps[p]:
            files[p] = save(ps[p], out / f"{p}.mid").name
    title = ((rec.get("source") or {}).get("tags") or {}).get("title") or "this record"
    nbars = last - first + 1
    L = [f"# {title}, bars {first}-{last}, as clips", "",
         "Piano rolls a bar at a time, the way the studio shows a clip: X a note, = held, . silence, "
         f"? a note the record wasn't sure of (under {UNSURE} confidence). Drums are the strong part; "
         "lead and bass are approximate; chords are plain voicings from the root, ? if unclear.",
         "Files: " + ", ".join(f"{p}.mid" for p in files), ""]
    head = "1   2   3   4   "
    for i in range(nbars):
        held = [n for t, n in ps["_names"] if t <= i * 4]
        names = " ".join(held[-1:] + [n for t, n in ps["_names"] if i * 4 < t < (i + 1) * 4])
        L.append(f"bar {first + i}" + (f"  {names}" if names else ""))
        for p in ("lead", "bass", "drums"):
            rows = roll(ps[p], i + 1, drums=(p == "drums"))
            if rows:
                L.append(f"  {p}")
                L.append(f"         {head}")
                L += rows
        L.append("")
    (out / "clips.md").write_text("\n".join(L))
    return {"files": files, "bars": [first, last], "dir": str(out)}
