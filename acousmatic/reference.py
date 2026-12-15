"""Referencing a mix: your record against a reference record, the way producers check a
mix against a song they love.

Both are listening records (a render of yours, heard like any record, and the reference).
Nothing is heard again; it's arithmetic on what the records measured, song-wide (each
section weighted by its length):

  - loudness: integrated LUFS, peak, crest (how much the peaks stand over the body);
  - balance across the bands (sub, bass, low mid, mid, presence, air): each band's share
    of the energy, as dB against the reference's;
  - stereo width per band (0 is mono, higher is wider);
  - arrangement density: notes a bar in the lead and bass lines, drum hits a bar, and
    the rhythm part's strikes a bar where both records have it.

Lines whose difference is too small to hear in a mix (under BAND_DB, WIDTH or LU) are
left out of the summary but kept in the numbers.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

BANDS = ["sub", "bass", "low_mid", "mid", "presence", "air"]
BAND_NAMES = {"sub": "sub", "bass": "bass", "low_mid": "low mids", "mid": "mids", "presence": "presence", "air": "air"}
BAND_DB = 1.5        # a band share this far off is worth saying
WIDTH = 0.08
LU = 1.0
DENSITY = 0.25       # a quarter more or less a bar


def _weighted(rec, key) -> Dict[str, float]:
    tot, acc = 0.0, {b: 0.0 for b in BANDS}
    for s in (rec.get("form") or {}).get("sections") or []:
        snd = s.get("sound") or {}
        vals = snd.get(key) or {}
        w = max(0.0, (s.get("end") or 0) - (s.get("start") or 0))
        if not vals or not w:
            continue
        tot += w
        for b in BANDS:
            acc[b] += w * float(vals.get(b) or 0.0)
    return {b: acc[b] / tot for b in BANDS} if tot else {}


def _per_bar(rec) -> Dict[str, Optional[float]]:
    bars = len((rec.get("rhythm") or {}).get("bars") or []) or None
    if not bars:
        return {}
    notes = rec.get("notes") or {}
    drums = rec.get("drums") or {}
    out = {"lead": len(notes.get("lead") or []) / bars, "bass": len(notes.get("bass") or []) / bars,
           "drums": sum(len(v) for v in drums.values()) / bars}
    if rec.get("rhythm_part"):
        out["rhythm_part"] = len(rec["rhythm_part"].get("hits") or []) / bars
    return out


def compare(mine: Dict, theirs: Dict) -> Dict:
    lm, lt = mine.get("loudness") or {}, theirs.get("loudness") or {}
    loud = {k: [lm.get(k), lt.get(k)] for k in ("integrated_lufs", "peak_dbfs", "crest_db")}
    bm, bt = _weighted(mine, "bands"), _weighted(theirs, "bands")
    balance = {b: round(10 * math.log10(bm[b] / bt[b]), 1) for b in BANDS
               if bm.get(b, 0) > 0 and bt.get(b, 0) > 0}
    wm, wt = _weighted(mine, "width"), _weighted(theirs, "width")
    width = {b: [round(wm[b], 3), round(wt[b], 3)] for b in BANDS if b in wm and b in wt}
    dm, dt = _per_bar(mine), _per_bar(theirs)
    density = {k: [round(dm[k], 2), round(dt[k], 2)] for k in dm if k in dt}

    said: List[str] = []
    a, b = loud["integrated_lufs"]
    if a is not None and b is not None and abs(a - b) >= LU:
        said.append(f"Yours is {abs(a - b):.1f} LU {'louder' if a > b else 'quieter'} ({a} against {b} LUFS).")
    a, b = loud["crest_db"]
    if a is not None and b is not None and abs(a - b) >= 2:
        said.append(f"Its peaks stand {'further' if a > b else 'less far'} over the body: crest {a} dB against {b} "
                    f"({'more dynamic' if a > b else 'more compressed'}).")
    more = [f"{BAND_NAMES[k]} {v:+.1f} dB" for k, v in balance.items() if v >= BAND_DB]
    less = [f"{BAND_NAMES[k]} {v:+.1f} dB" for k, v in balance.items() if v <= -BAND_DB]
    if more:
        said.append("More than the reference in: " + ", ".join(more) + ".")
    if less:
        said.append("Less than the reference in: " + ", ".join(less) + ".")
    wider = [f"{BAND_NAMES[k]} ({v[0]} against {v[1]})" for k, v in width.items() if v[0] - v[1] >= WIDTH]
    narrower = [f"{BAND_NAMES[k]} ({v[0]} against {v[1]})" for k, v in width.items() if v[1] - v[0] >= WIDTH]
    if wider:
        said.append("Wider in: " + ", ".join(wider) + ".")
    if narrower:
        said.append("Narrower in: " + ", ".join(narrower) + ".")
    names = {"lead": "lead notes", "bass": "bass notes", "drums": "drum hits", "rhythm_part": "rhythm-part strikes"}
    for k, (x, y) in density.items():
        if y and abs(x - y) / y >= DENSITY:
            said.append(f"{'Busier' if x > y else 'Sparser'} in {names[k]}: {x} a bar against {y}.")
    if not said:
        said.append("Close to the reference on everything measured here.")
    return {"loudness": loud, "balance_db": balance, "width": width, "per_bar": density, "said": said}


def render(res: Dict, mine_title: str, theirs_title: str) -> str:
    L = [f"# {mine_title} against {theirs_title}", ""] + [f"- {s}" for s in res["said"]]
    L += ["", "Bands (yours against the reference, dB of share): " +
          ", ".join(f"{BAND_NAMES[k]} {v:+.1f}" for k, v in res["balance_db"].items()),
          "Width (yours, reference): " + ", ".join(f"{BAND_NAMES[k]} {v[0]}/{v[1]}" for k, v in res["width"].items()),
          "A bar (yours, reference): " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in res["per_bar"].items()),
          "", "Song-wide, from the records' measurements; lead and bass counts are approximate."]
    return "\n".join(L) + "\n"
