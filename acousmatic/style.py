"""A style sheet per album: what an album does, read off its listening records.

Deterministic, from records already made (`acousmatic listen`); nothing is heard
again and no model is involved. For every song on the album it reads, bar by bar:

  - rhythm cells: each bar's 16-step pattern for kick, snare and hats, and for the
    rhythm part (where guitars, keys and synths strike, from records that have it),
    and the ones that recur;
  - harmonic moves: the chord changes as Roman numerals, so they hold in any key
    (two, three and four chords in a row, repeats folded, colour like maj7 or
    sus2 folded too, so VImaj7 counts as VI);
  - riff shapes: the bass's and lead's notes in each bar as intervals from the
    chord's root under them, on the 16-step grid, plus contour, register,
    notes per bar, and how much is short against held;
  - ranges: tempos, keys and modes, meters, section lengths, and each song's form.

How far to trust it: the drums are the strongest part. Bass and lead are pitch
tracking on separated stems, so they are approximate, and notes below
MIN_CONFIDENCE are left out. "Short" means a note shorter than a 16th; that's
length, not technique (a palm mute and a staccato pick look the same here).
Only bars of 4/4 (16 steps) give rhythm cells and riff shapes.

The style sheet is the reader's to write in too: `notes` in an existing sheet is
kept when the sheet is made again.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

SCHEMA = 1
MIN_CONFIDENCE = 0.3
TOP = 8
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
DRUMS = (("kick", "K"), ("snare", "S"), ("hat", "h"))
PARTS = DRUMS + (("rhythm_part", "P"),)   # the rhythm part: where guitars, keys and synths strike
CORE = re.compile(r"^[b#]?(?:VII|VI|IV|V|III|II|I|vii|vi|iv|v|iii|ii|i)(?:o|°|\+)?")


def load(paths) -> list[dict]:
    """Records from record.json files or the directories holding them."""
    out = []
    for p in paths:
        p = Path(p)
        f = p / "record.json" if p.is_dir() else p
        if not f.is_file():
            raise FileNotFoundError(f"no record.json at {p}")
        rec = json.loads(f.read_text())
        if "rhythm" not in rec or "harmony" not in rec:
            raise ValueError(f"{f} isn't a listening record")
        rec["_path"] = str(f)
        out.append(rec)
    return out


def _title(rec) -> str:
    t = (rec.get("source") or {}).get("tags") or {}
    return t.get("title") or Path((rec.get("source") or {}).get("file") or rec["_path"]).stem


def _bars(rec):
    """(bar number, first grid index, steps) for each bar, as text.py lays them out."""
    rh = rec["rhythm"]
    m = rh.get("meter") or 4
    for b in rh.get("bars") or []:
        bi = rh["downbeat_index"] + (b["n"] - 1) * m
        g0 = (bi + 1) * 4
        yield b, g0, len(b["beats"]) * 4


def _root_at(spans, t):
    """The chord root (pitch class) sounding at time t, or None."""
    root = None
    for c in spans:
        if c["start"] <= t + 1e-3:
            root = c.get("root")
        else:
            break
    return root


def _contour(midis) -> str:
    return "".join("/" if b > a else "\\" if b < a else "-" for a, b in zip(midis, midis[1:]))


def bar_parts(rec):
    """Per 16-step bar: drum cells, and bass/lead notes as (step, interval from root, length)."""
    spans = sorted(rec["harmony"].get("chord_spans") or [], key=lambda c: c["start"])
    notes = rec.get("notes") or {}
    drums = rec.get("drums") or {}
    rows = []
    for b, g0, steps in _bars(rec):
        if steps != 16:
            continue
        row = {"bar": b["n"], "cells": {}, "parts": {}}
        part = (rec.get("rhythm_part") or {}).get("hits", [])
        for name, mark in PARTS:
            src = part if name == "rhythm_part" else drums.get(name, [])
            hits = {g - g0 for g in src if g0 <= g < g0 + 16}
            if hits:
                row["cells"][name] = "".join(mark if i in hits else "." for i in range(16))
        for part in ("bass", "lead"):
            got = []
            for n in notes.get(part) or []:
                if not (g0 <= n["g0"] < g0 + 16) or n.get("confidence", 1) < MIN_CONFIDENCE:
                    continue
                root = _root_at(spans, n["start"])
                iv = None if root is None else (n["midi"] - root) % 12
                got.append((n["g0"] - g0, iv, max(1, n["g1"] - n["g0"]), n["midi"]))
            if got:
                row["parts"][part] = got
        rows.append(row)
    return rows


def _shape(notes) -> str:
    """A riff's shape: each note's step and its interval from the chord root ("?": no chord)."""
    return " ".join(f"{'?' if iv is None else iv}@{s + 1}" for s, iv, _, _ in notes)


def _top(counter: Counter, where: dict, n=TOP, min_count=2, unit="bars"):
    return [{"pattern": k, unit: c, "songs": sorted(where[k])}
            for k, c in counter.most_common() if c >= min_count][:n]


def core(roman: str | None) -> str | None:
    """A Roman numeral without its colour (VImaj7, VIsus2 and VI5 are all VI); None for no chord."""
    m = CORE.match(roman or "")
    return m.group(0) if m else None


def _moves(spans) -> list[str]:
    seq = []
    for c in sorted(spans, key=lambda c: c["start"]):
        r = core(c.get("roman"))
        if r and (not seq or seq[-1] != r):
            seq.append(r)
    return seq


def style_sheet(recs: list[dict], keep_notes: list | None = None) -> dict:
    if not recs:
        raise ValueError("no records")
    tags = [((r.get("source") or {}).get("tags") or {}) for r in recs]
    albums = sorted({t.get("album") for t in tags if t.get("album")})
    artists = sorted({t.get("artist") for t in tags if t.get("artist")})

    cells = {name: Counter() for name, _ in PARTS}
    cell_songs = {name: defaultdict(set) for name, _ in PARTS}
    shapes = {p: Counter() for p in ("bass", "lead")}
    shape_songs = {p: defaultdict(set) for p in ("bass", "lead")}
    part_stats = {p: {"midis": [], "per_bar": [], "short": 0, "notes": 0, "intervals": Counter(),
                      "contours": Counter()} for p in ("bass", "lead")}
    moves = {k: Counter() for k in (2, 3, 4)}
    move_songs = {k: defaultdict(set) for k in (2, 3, 4)}
    songs, tempos, keys, meters, section_bars = [], [], Counter(), Counter(), []
    bars16 = 0

    for rec in recs:
        title = _title(rec)
        rh, h = rec["rhythm"], rec["harmony"]
        rows = bar_parts(rec)
        bars16 += len(rows)
        for row in rows:
            for name, cell in row["cells"].items():
                cells[name][cell] += 1
                cell_songs[name][cell].add(title)
            for part, ns in row["parts"].items():
                st = part_stats[part]
                shapes[part][_shape(ns)] += 1
                shape_songs[part][_shape(ns)].add(title)
                st["per_bar"].append(len(ns))
                st["notes"] += len(ns)
                st["short"] += sum(1 for _, _, ln, _ in ns if ln <= 1)
                st["midis"] += [m for *_, m in ns]
                st["intervals"].update(iv for _, iv, _, _ in ns if iv is not None)
                if len(ns) >= 3:
                    st["contours"][_contour([m for *_, m in ns])] += 1
        seq = _moves(h.get("chord_spans") or [])
        for k in (2, 3, 4):
            for i in range(len(seq) - k + 1):
                mv = "-".join(seq[i:i + k])
                moves[k][mv] += 1
                move_songs[k][mv].add(title)
        key = (h.get("key") or {}).get("name")
        sections = (rec.get("form") or {}).get("sections") or []
        section_bars += [s["bars"] for s in sections if s.get("bars")]
        if rh.get("tempo"):
            tempos.append(float(rh["tempo"]))
        if key:
            keys[key] += 1
        meters[rh.get("meter")] += 1
        songs.append({"title": title, "record": rec["_path"],
                      "sha256": (rec.get("source") or {}).get("sha256"),
                      "tempo": round(float(rh["tempo"]), 1) if rh.get("tempo") else None,
                      "meter": rh.get("meter"), "key": key,
                      "mode": (h.get("mode") or {}).get("best"),
                      "bars": len(rh.get("bars") or []),
                      "form": "".join(s.get("label", "?") for s in sections)})

    def part_summary(p):
        st = part_stats[p]
        if not st["notes"]:
            return {"notes": 0}
        lo, hi, med = min(st["midis"]), max(st["midis"]), int(median(st["midis"]))
        nm = lambda m: f"{NAMES[m % 12]}{m // 12 - 1}"
        total = sum(st["intervals"].values()) or 1
        return {"notes": st["notes"],
                "register": {"low": nm(lo), "median": nm(med), "high": nm(hi)},
                "notes_per_bar": round(median(st["per_bar"]), 1),
                "short_share": round(st["short"] / st["notes"], 2),
                "intervals_from_root": [{"semitones": iv, "share": round(c / total, 2)}
                                        for iv, c in st["intervals"].most_common(6)],
                "contours": [{"contour": k, "bars": c} for k, c in st["contours"].most_common(4) if c >= 2],
                "recurring_shapes": _top(shapes[p], shape_songs[p])}

    sheet = {
        "schema": SCHEMA,
        "album": albums[0] if len(albums) == 1 else albums,
        "artist": artists[0] if len(artists) == 1 else artists,
        "songs": songs,
        "method": (f"Deterministic, from {len(recs)} listening record(s) ({bars16} bars of 4/4 read); "
                   f"no audio heard again and no model. Notes under confidence {MIN_CONFIDENCE} left out."),
        "trust": "Drums strong. Bass and lead approximate (pitch tracking on separated stems). "
                 "The rhythm part's cells are a sketch (strikes on the other stem: F about 0.7 against isolated "
                 "guitars), and say nothing yet about muted against ringing. 'Short' is a note under a 16th: length, not technique. Harmonic moves fold chord colour "
                 "(VImaj7 and VIsus2 count as VI).",
        "rhythm_cells": {name: _top(cells[name], cell_songs[name]) for name, _ in PARTS},
        "harmonic_moves": {f"{k}_chords": _top(moves[k], move_songs[k], unit="times") for k in (2, 3, 4)},
        "riffs": {"bass": part_summary("bass"), "lead": part_summary("lead")},
        "ranges": {
            "tempo": ({"low": round(min(tempos), 1), "median": round(median(tempos), 1),
                       "high": round(max(tempos), 1)} if tempos else None),
            "keys": [{"key": k, "songs": c} for k, c in keys.most_common()],
            "meters": [{"meter": m, "songs": c} for m, c in meters.most_common() if m],
            "section_bars": ({"low": min(section_bars), "median": median(section_bars),
                              "high": max(section_bars)} if section_bars else None),
        },
        "notes": list(keep_notes or []),
    }
    return sheet


def render(sheet: dict) -> str:
    """The sheet as text to read."""
    L = [f"# Style sheet: {sheet['album'] or 'these songs'}" + (f" ({sheet['artist']})" if sheet["artist"] else ""), "",
         sheet["method"], sheet["trust"], "", "## Songs"]
    for s in sheet["songs"]:
        L.append(f"- {s['title']}: {s['tempo']} bpm, {s['meter']}/4, {s['key']}, {s['bars']} bars, form {s['form'] or '?'}")
    r = sheet["ranges"]
    L += ["", "## Ranges"]
    if r["tempo"]:
        L.append(f"- Tempo {r['tempo']['low']}–{r['tempo']['high']} bpm (median {r['tempo']['median']})")
    L.append("- Keys: " + ", ".join(f"{k['key']} ×{k['songs']}" for k in r["keys"]))
    if r["section_bars"]:
        sb = r["section_bars"]
        L.append(f"- Sections {sb['low']}–{sb['high']} bars (median {sb['median']})")
    L += ["", "## Rhythm cells (16 steps a bar; recurring ones)"]
    for name, cells in sheet["rhythm_cells"].items():
        for i, c in enumerate(cells, 1):
            L.append(f"- {name} cell {i}: `{c['pattern']}` in {c['bars']} bars ({', '.join(c['songs'])})")
    L += ["", "## Harmonic moves (Roman numerals, any key; colours like maj7 and sus2 folded)"]
    for k, mv in sheet["harmonic_moves"].items():
        for m in mv[:5]:
            L.append(f"- {m['pattern']} ×{m['times']} ({', '.join(m['songs'])})")
    for p in ("bass", "lead"):
        s = sheet["riffs"][p]
        L += ["", f"## {p.capitalize()} (approximate)"]
        if not s.get("notes"):
            L.append("- nothing clear enough to read")
            continue
        L.append(f"- Register {s['register']['low']}–{s['register']['high']} (median {s['register']['median']}); "
                 f"{s['notes_per_bar']} notes a bar; {int(s['short_share'] * 100)}% short")
        L.append("- Intervals from the root: " + ", ".join(f"{i['semitones']} ({int(i['share'] * 100)}%)"
                                                         for i in s["intervals_from_root"]))
        for i, sh in enumerate(s["recurring_shapes"][:5], 1):
            L.append(f"- shape {i}: `{sh['pattern']}` (interval@step) in {sh['bars']} bars")
    if sheet["notes"]:
        L += ["", "## Notes"] + [f"- {n}" for n in sheet["notes"]]
    return "\n".join(L) + "\n"


def write(recs, out: Path) -> dict:
    """Make (or remake) the sheet at out (style.json, with style.md beside it), keeping its notes."""
    out = Path(out)
    keep = []
    if out.is_file():
        try:
            keep = json.loads(out.read_text()).get("notes") or []
        except ValueError:
            raise ValueError(f"{out} exists and isn't a style sheet; move it first")
    sheet = style_sheet(recs, keep)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sheet, indent=1, ensure_ascii=False) + "\n")
    out.with_suffix(".md").write_text(render(sheet))
    return sheet
