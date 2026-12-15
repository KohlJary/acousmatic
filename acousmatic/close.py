"""A closeness check: a riff (a MIDI clip) against every record it can see.

For writing in a style without copying a song. Deterministic: no audio, no model.

  - Too close: the riff's line as interval-and-rhythm steps (each note to the next: how
    many semitones, how many 16ths later), so a transposed or shifted copy still counts,
    slid along every record's bass and lead lines. Where most of its steps match a
    passage (TOO_CLOSE of them, on a riff of at least MIN_STEPS), it says so plainly,
    with the song, the part and the bars.
  - Vocabulary: with a style sheet, which of the album's cells the clip's drum bars are
    (kick cell 3), and with --chords, which of its harmonic moves the progression uses.

Records' lines are pitch tracking on separated stems, so a match can be missed where
the record's line is rough; a flag is evidence, not a ruling. A clip's line is its
lowest note at each onset (a riff, not its chords) unless --voice high.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .style import MIN_CONFIDENCE, core

TOO_CLOSE = 0.8          # 10 of 12 steps, 8 of 10
MIN_STEPS = 6            # shorter than this, every riff shares its shape with something
SHOW = 5
GM_DRUMS = {"kick": {35, 36}, "snare": {38, 39, 40}, "hat": {42, 44, 46}}   # 37 is a rim, not a snare
MARK = {"kick": "K", "snare": "S", "hat": "h"}

Step = Tuple[int, int]   # (semitones to the next note, 16ths to the next note)


def read_clip(path, voice: str = "low", drums_clip: bool = False) -> Dict:
    """{"line": [(step16, midi)], "drums": {name: {step16}}, "steps_per_bar"} from a MIDI file.
    Drums are notes on channel 10, or every note when drums_clip (the studio writes a drum
    clip as General MIDI drum notes on channel 1)."""
    import mido
    mf = mido.MidiFile(str(path))
    per16 = mf.ticks_per_beat / 4
    num = 4
    on: Dict[int, List[int]] = defaultdict(list)
    drums: Dict[str, set] = {k: set() for k in GM_DRUMS}
    for tr in mf.tracks:
        tick = 0
        for msg in tr:
            tick += msg.time
            if msg.is_meta and msg.type == "time_signature":
                num = msg.numerator
            if msg.type == "note_on" and msg.velocity > 0:
                s = int(round(tick / per16))
                if msg.channel == 9 or drums_clip:
                    for name, keys in GM_DRUMS.items():
                        if msg.note in keys:
                            drums[name].add(s)
                else:
                    on[s].append(msg.note)
    pick = min if voice == "low" else max
    line = [(s, pick(ns)) for s, ns in sorted(on.items())]
    return {"line": line, "drums": drums, "steps_per_bar": num * 4}


def steps(line: Sequence[Tuple[int, int]]) -> List[Step]:
    return [(b[1] - a[1], b[0] - a[0]) for a, b in zip(line, line[1:])]


def _record_lines(rec) -> Dict[str, List[Tuple[int, int]]]:
    notes = rec.get("notes") or {}
    return {p: [(n["g0"], n["midi"]) for n in sorted(notes.get(p) or [], key=lambda n: n["g0"])
                if n.get("confidence", 1) >= MIN_CONFIDENCE]
            for p in ("bass", "lead")}


def _bar_at(rec, g) -> Optional[int]:
    """The bar a grid index falls in, as text.py counts them."""
    rh = rec["rhythm"]
    m = rh.get("meter") or 4
    for b in rh.get("bars") or []:
        g0 = (rh["downbeat_index"] + (b["n"] - 1) * m + 1) * 4
        if g0 <= g < g0 + len(b["beats"]) * 4:
            return b["n"]
    return None


def matches(riff: List[Step], recs, title_of) -> List[Dict]:
    """Every record passage, per part, ranked by how many of the riff's steps it shares."""
    m = len(riff)
    out = []
    for rec in recs:
        for part, line in _record_lines(rec).items():
            st = steps(line)
            best = None
            for i in range(0, max(0, len(st) - m) + 1):
                same = sum(1 for a, b in zip(riff, st[i:i + m]) if a == b)
                if best is None or same > best[0]:
                    best = (same, i)
            if best and best[0]:
                same, i = best
                g_from, g_to = line[i][0], line[min(i + m, len(line) - 1)][0]
                out.append({"song": title_of(rec), "part": part, "shared_steps": same, "of": m,
                            "bars": [_bar_at(rec, g_from), _bar_at(rec, g_to)]})
    return sorted(out, key=lambda x: -x["shared_steps"])


def _cells(drums: Dict[str, set], per_bar: int) -> Dict[str, List[str]]:
    if per_bar != 16:
        return {}
    last = max((s for v in drums.values() for s in v), default=-1)
    out = {}
    for name, hits in drums.items():
        if hits:
            out[name] = ["".join(MARK[name] if b * 16 + i in hits else "." for i in range(16))
                         for b in range(last // 16 + 1)]
    return out


def check(clip: Dict, recs, title_of, sheet: Optional[Dict] = None, chords: Optional[str] = None) -> Dict:
    riff = steps(clip["line"])
    out: Dict = {"riff_steps": len(riff)}
    if len(clip["line"]) >= 2:
        found = matches(riff, recs, title_of)
        out["closest"] = found[:SHOW]
        if len(riff) < MIN_STEPS:
            out["verdict"] = (f"too short to judge: {len(riff)} steps (at least {MIN_STEPS}); "
                              "a riff this short shares its shape with something everywhere")
        else:
            close = [f for f in found if f["shared_steps"] / f["of"] >= TOO_CLOSE]
            out["too_close"] = close
            out["verdict"] = ("too close: " + "; ".join(
                f"shares {f['shared_steps']} of {f['of']} steps with {f['song']} ({f['part']}, bars "
                f"{f['bars'][0]}-{f['bars'][1]})" for f in close[:3])) if close else \
                (f"clear: no passage shares {int(TOO_CLOSE * 100)}% of its steps "
                 f"(the nearest shares {found[0]['shared_steps']} of {found[0]['of']})" if found else "clear")
    if sheet:
        vocab = []
        cells = _cells(clip["drums"], clip["steps_per_bar"])
        for name, bars in cells.items():
            known = [c["pattern"] for c in (sheet.get("rhythm_cells") or {}).get(name, [])]
            for b, cell in enumerate(bars, 1):
                if cell in known:
                    vocab.append(f"bar {b}: {name} cell {known.index(cell) + 1}")
        if chords:
            seq = [core(c) for c in chords.replace("-", " ").split()]
            seq = [c for c in seq if c]
            moves = {m["pattern"]: k for k, ms in (sheet.get("harmonic_moves") or {}).items() for m in ms}
            for k in (4, 3, 2):
                for i in range(len(seq) - k + 1):
                    mv = "-".join(seq[i:i + k])
                    if mv in moves:
                        vocab.append(f"chords {i + 1}-{i + k}: the {mv} move")
        out["vocabulary"] = vocab
    return out


def render(res: Dict) -> str:
    L = [res.get("verdict", "no line in the clip to compare")]
    for f in res.get("closest", []):
        L.append(f"- {f['song']}, {f['part']}, bars {f['bars'][0]}-{f['bars'][1]}: {f['shared_steps']} of {f['of']} steps")
    if res.get("vocabulary") is not None:
        L.append("Vocabulary: " + ("; ".join(res["vocabulary"]) if res["vocabulary"] else "none of the sheet's cells or moves"))
    L.append("A flag is evidence, not a ruling: the records' lines are pitch tracking on separated stems.")
    return "\n".join(L) + "\n"


def title_of(rec) -> str:
    t = (rec.get("source") or {}).get("tags") or {}
    return t.get("title") or Path(rec.get("_path", "?")).parent.name
