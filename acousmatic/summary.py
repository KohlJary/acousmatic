"""What a listen heard, in a screenful, for the terminal at the end of a run."""
from __future__ import annotations

from pathlib import Path


def _mmss(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def terminal(rec: dict, out: Path) -> str:
    src, rh, h = rec["source"], rec["rhythm"], rec["harmony"]
    t = src.get("tags") or {}
    L = [""]
    title = t.get("title") or src["file"]
    L.append(title + (f" · {t['artist']}" if t.get("artist") else ""))
    k = h["key"]
    key = k["name"]
    if k.get("margin") is not None and k["margin"] < 0.03 and k.get("runner_up"):
        key += f" (or {k['runner_up']}: a near tie)"
    L.append(f"  {_mmss(src['duration'])} · {rh['tempo']:.0f} BPM · {rh['meter']}/4 · {len(rh['bars'])} bars · {key}")
    secs = rec["form"]["sections"]
    if secs and "role" in secs[0]:
        # a section with no clear role goes by its letter (same letter, same music)
        L.append("  form: " + " · ".join(f"{s['role'] if s['role'] != '?' else s['label']} {s['bars']}" for s in secs)
                 + ("  (bars; letters are sections with no clear role, the same letter is the same music)"
                    if any(s["role"] == "?" for s in secs) else "  (bars)"))
    loops = []
    for s in secs:
        for lp in s.get("theory", {}).get("loops", [])[:1]:
            loops.append((lp["times"], lp["loop"], s["start_bar"], s["end_bar"]))
    if loops:
        n, loop, a, b = max(loops, key=lambda x: x[0])
        L.append(f"  chords that loop: {loop} ×{n} (bars {a}–{b})")
    spans = [c for c in h["chord_spans"] if c.get("name") not in (None, "N")]
    tot = sum(c["beats"] for c in spans) or 1
    clear = round(100 * sum(c["beats"] for c in spans if c.get("clear", True)) / tot)
    L.append(f"  harmony read clearly for {clear}% of it" + ("" if clear >= 50 else
             " (a dense or moving texture: the chords are guesses, marked ?)"))
    cad = h.get("cadences") or []
    if cad:
        L.append("  cadences: " + "; ".join(f"bar {c['bar']} {c['kind']}" for c in cad[:4])
                 + (f" (+{len(cad) - 4} more)" if len(cad) > 4 else ""))
    inst = rec.get("instruments") or {}
    if inst:
        L.append("  what each part is:")
        for name, label in (("kick", "kick"), ("snare", "snare"), ("hats", "hats"), ("drums_feel", "drums"),
                            ("bass", "bass"), ("lead", "lead"), ("other", "the rest")):
            if name in inst:
                L.append(f"    {label:9} {inst[name]['kind']}")
    wd = rec.get("words") or {}
    if wd.get("lines"):
        L.append(f"  words: {len(wd['lines'])} lines, placed in the bars where they're sung")
    q = src.get("quality") or {}
    if q.get("note"):
        L.append(f"  source: {q['note']}")
    lo = rec["loudness"]
    if lo.get("integrated_lufs") is not None:
        L.append(f"  loudness {lo['integrated_lufs']} LUFS, crest {lo['crest_db']} dB")
    L.append("")
    L.append(f"  the whole record: {out / 'record.md'}  (bar by bar: chords, lead, bass, drums, words)")
    extras = ["record.json", "images/overview.png"]
    if (rec.get("score") or {}).get("pages"):
        extras += [rec["score"]["pages"][0], "transcription.mid"]
    L.append(f"  also: {', '.join(extras)}")
    L.append(f"  measured by signal processing in {rec.get('elapsed_s', 0):.0f}s; no model listened. "
             "Same file in, same record out.")
    return "\n".join(L)
