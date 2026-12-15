"""Listening again, closer: a few bars of a song at finer detail than the full listen.

The full listen snaps everything to 16ths and reads the spectrum a section at a time.
Zoomed in on a passage, the ears go finer:
- notes on a 32nd grid, each with when it really starts (ms off the grid), how sure the
  pitch is and how far from the note it sits (cents);
- every drum hit with its exact time: how far ahead of or behind the beat it lands;
- the chord on every beat;
- the spectrum at high resolution (about 1 Hz): the partials that make the passage's
  sound, as notes;
- a picture of the passage, and a score of it slowed to half speed, so 32nds read as 16ths.
It runs on the passage only (plus half a second each side, so the separation has
context), so it takes seconds, not minutes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import librosa
import numpy as np

from . import audio, harmony, instruments, notes, stems
from .audio import SR, SR_HI

PAD_S = 0.5
PER_BEAT = 8
SYL8 = ["", "'", "e", "e'", "&", "&'", "a", "a'"]


def _pos(g, bar_g0):
    k = g - bar_g0
    return f"{k // PER_BEAT + 1}{SYL8[k % PER_BEAT]}"


def parse_bars(s: str):
    a, _, b = s.partition("-")
    a, b = int(a), int(b or a)
    if a < 1 or b < a:
        raise ValueError(f"bars like 12-16, not {s!r}")
    return a, b


def _peaks(y, sr, n_fft=1 << 15, top=12):
    """The strongest partials across the passage: a long FFT averaged over it (about 1.3 Hz
    per bin at 44.1 kHz), peaks above 30 Hz, each named as a note with its cents."""
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    w = np.hanning(n_fft)
    frames = [y[i:i + n_fft] * w for i in range(0, len(y) - n_fft + 1, n_fft // 2)]
    P = np.mean([np.abs(np.fft.rfft(f)) ** 2 for f in frames], axis=0)
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    db = 10 * np.log10(P + 1e-20)
    from scipy.signal import find_peaks
    pk, _ = find_peaks(db, distance=max(1, int(8 / (sr / n_fft))), prominence=6)
    pk = [i for i in pk if 30 <= f[i] <= 8000]
    pk = sorted(pk, key=lambda i: -db[i])[:top]
    ref = max((db[i] for i in pk), default=0.0)
    out = []
    for i in sorted(pk, key=lambda i: f[i]):
        # parabolic interpolation for a frequency finer than the bin
        a, b, c = db[i - 1], db[i], db[i + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
        hz = float(f[i] + d * (sr / n_fft))
        midi = 69 + 12 * np.log2(hz / 440.0)
        r = int(round(midi))
        out.append({"hz": round(hz, 1), "note": librosa.midi_to_note(r, unicode=False),
                    "cents": int(round(100 * (midi - r))), "level_db": round(float(db[i] - ref), 1)})
    return out


def zoom(record_dir, bars: str, audio_path: Optional[str] = None, out_dir=None, engrave: bool = True,
         log=print) -> Dict:
    rd = Path(record_dir)
    rec = json.loads((rd / "record.json").read_text())
    b0, b1 = parse_bars(bars)
    allbars = rec["rhythm"]["bars"]
    if b0 > len(allbars):
        raise ValueError(f"the song has {len(allbars)} bars")
    b1 = min(b1, len(allbars))
    t0, t1 = allbars[b0 - 1]["start"], allbars[b1 - 1]["end"]
    src = Path(audio_path or rec["source"]["path"])
    if not src.is_file():
        raise FileNotFoundError(f"the audio isn't at {src} any more; give it with --file")
    if audio.sha256(src) != rec["source"]["sha256"]:
        raise ValueError(f"{src} isn't the file this record was made from (its hash differs)")
    out = (Path(out_dir) if out_dir else rd / "zoom" / f"bars-{b0}-{b1}").resolve()
    out.mkdir(parents=True, exist_ok=True)

    full = audio.decode(src)
    a = max(0, int((t0 - PAD_S) * SR_HI))
    b = min(full.shape[1], int((t1 + PAD_S) * SR_HI))
    seg = full[:, a:b]
    del full
    off = a / SR_HI                          # the segment's own time 0, in song time
    st = stems.separate(seg)
    meter = rec["rhythm"]["meter"]
    beats = np.array([t for bar in allbars[b0 - 1:b1] for t in bar["beats"]] + [t1])
    # the 32nd grid across the passage's own beats (each beat split in 8)
    grid = np.concatenate([np.linspace(beats[i], beats[i + 1], PER_BEAT, endpoint=False)
                           for i in range(len(beats) - 1)] + [[t1]])
    g_local = grid - off
    lead, _ = notes.line(st.lead, fmin=librosa.note_to_hz("E2"), fmax=librosa.note_to_hz("C6"), grid=g_local,
                         vthresh=0.2, min_dur=0.04)
    bass, _ = notes.line(st.bass, fmin=librosa.note_to_hz("A0"), fmax=librosa.note_to_hz("G3"), grid=g_local,
                         frame_length=4096, min_dur=0.05, vthresh=0.05, onset_band=(30, 400))

    def keep(ns):
        kept = []
        for n in ns:
            n["start"] = round(n["start"] + off, 3)
            n["end"] = round(n["end"] + off, 3)
            if not (t0 - 1e-3 <= n["start"] < t1):
                continue
            n["off_grid_ms"] = int(round(1000 * (n["start"] - grid[n["g0"]])))
            kept.append(n)
        return kept
    lead, bass = keep(lead), keep(bass)

    # every drum hit, exactly: where it lands against the nearest 16th
    d = st.drums
    sixteenths = np.concatenate([np.linspace(beats[i], beats[i + 1], 4, endpoint=False)
                                 for i in range(len(beats) - 1)] + [[t1]])
    t_kick = instruments._kicks_only(d, instruments._hits(d, 30, 150, delta=0.1)) + off
    t_snare = instruments._hits(d, 1000, 5000, delta=0.15) + off
    t_snare = np.array([t for t in t_snare if not len(t_kick) or np.min(np.abs(t_kick - t)) > 0.02])
    t_hat = instruments._hits(d, 6000, 11000, delta=0.2, min_gap_s=0.05) + off
    hits: Dict[str, List[Dict]] = {}
    for name, ts in (("kick", t_kick), ("snare", t_snare), ("hat", t_hat)):
        hs = []
        for t in ts:
            if not (t0 - 0.02 <= t < t1):
                continue
            g = int(np.argmin(np.abs(grid - t)))
            s16 = float(sixteenths[int(np.argmin(np.abs(sixteenths - t)))])
            i = int((t - off) * SR)
            lvl = 20 * np.log10(np.sqrt(np.mean(d[i: i + int(0.03 * SR)] ** 2)) + 1e-9)
            hs.append({"t": round(float(t), 4), "g": g, "ms_off_16th": round(1000 * (t - s16), 1),
                       "level_db": round(float(lvl), 1)})
        hits[name] = hs

    # the chord on every beat
    bf = librosa.time_to_frames(beats - off, sr=SR, hop_length=stems.HOP)
    per_beat, _ = harmony.chords(st.bass + st.other, st.bass, bf)
    k = rec["harmony"]["key"]
    names, _ = harmony.spelling(k["tonic_pc"], k["mode"])
    chords = []
    for i, c in enumerate(per_beat[: len(beats) - 1]):
        nm = (names[c["root"]] + (c["quality"] or "")) if c.get("root") is not None else "N"
        chords.append({"beat": i, "t": round(float(beats[i]), 3), "chord": nm, "clear": c.get("clear", True)})
    for n in lead + bass:
        n["name"] = harmony.note_name(n["midi"], names)

    mono = seg.mean(axis=0)
    spectrum = {"mix": _peaks(mono[int(PAD_S * SR_HI):len(mono) - int(PAD_S * SR_HI)], SR_HI)}
    for nm, y in (("lead", st.lead), ("bass", st.bass), ("other", st.other)):
        core = y[int((t0 - off) * SR): int((t1 - off) * SR)]
        if np.sqrt(np.mean(core ** 2)) > 1e-4:
            spectrum[nm] = _peaks(core, SR, n_fft=1 << 14, top=8)

    _picture(mono, SR_HI, off, t0, t1, beats, allbars[b0 - 1:b1], out / "passage.png",
             f"{rec['source']['tags'].get('title', rec['source']['file'])}: bars {b0}-{b1}")
    z = {"record": str(rd), "bars": [b0, b1], "start": t0, "end": t1, "meter": meter,
         "tempo_here": round(60.0 / float(np.median(np.diff(beats))), 1),
         "grid": "32nds (8 per beat)", "chords": chords, "lead": lead, "bass": bass, "drums": hits,
         "spectrum_peaks": spectrum, "picture": "passage.png",
         "method": "the full listen's methods on the passage alone, at a 32nd grid; exact hit times from the "
                   "band envelope at 1.5 ms; spectrum from 2^15-point FFTs averaged over the passage"}
    if engrave:
        try:
            z["score"] = _score(z, rec, out)
        except Exception as e:   # the zoom stands without its score
            z["score"] = {"error": f"{type(e).__name__}: {e}"}
    from .listen import _strict
    (out / "zoom.json").write_text(json.dumps(_strict(z), indent=1, allow_nan=False))
    (out / "zoom.md").write_text(render(z, rec, allbars, grid))
    log(f"zoomed in on bars {b0}-{b1} -> {out}")
    return z


def _picture(y, sr, off, t0, t1, beats, bars, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import librosa.display
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), dpi=100, sharex=True)
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=8192, hop_length=256)), ref=np.max)
    librosa.display.specshow(S, sr=sr, hop_length=256, x_axis="time", y_axis="log", ax=ax1, cmap="magma")
    ax1.set_ylim(30, 4000)
    ax1.set_title(f"{title}: fine in pitch (8192-point)")
    T = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=64)), ref=np.max)
    librosa.display.specshow(T, sr=sr, hop_length=64, x_axis="time", y_axis="hz", ax=ax2, cmap="magma")
    ax2.set_title("fine in time (512-point): hits and attacks")
    for ax in (ax1, ax2):
        for t in beats:
            ax.axvline(t - off, color="white", lw=0.4, alpha=0.5)
        for b in bars:
            ax.axvline(b["start"] - off, color="cyan", lw=1)
            ax.text(b["start"] - off + 0.02, ax.get_ylim()[1] * 0.7, str(b["n"]), color="cyan")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _score(z, rec, out: Path) -> Dict:
    """The passage at half speed: each 32nd written as a 16th, the bars twice as long."""
    import shutil
    import subprocess
    from music21 import clef, instrument, meter as m21meter, metadata, stream, tempo as m21tempo
    from .score import _part
    s = stream.Score()
    title = rec["source"]["tags"].get("title", rec["source"]["file"])
    s.insert(0, metadata.Metadata(title=f"{title}, bars {z['bars'][0]}-{z['bars'][1]} (half speed)"))
    lead = _part(z["lead"], 0, "Lead (transcribed)", instrument.Vocalist(), per_beat=4)
    bass = _part(z["bass"], 0, "Bass (transcribed)", instrument.ElectricBass(), clef.BassClef(), per_beat=4)
    for p in (lead, bass):
        p.insert(0, m21meter.TimeSignature(f"{2 * z['meter']}/4"))
        p.makeRests(fillGaps=True, inPlace=True)
        s.insert(0, p)
    # played at this tempo, the doubled note values sound at half the song's speed
    lead.insert(0, m21tempo.MetronomeMark(number=round(z["tempo_here"])))
    xml = out / "passage.musicxml"
    s.makeNotation().write("musicxml", fp=str(xml))
    s.write("midi", fp=str(out / "passage.mid"))
    pages = []
    if shutil.which("musicxml2ly") and shutil.which("lilypond"):
        ly = out / "passage.ly"
        subprocess.run(["musicxml2ly", "--no-beaming", "-o", str(ly), str(xml)], capture_output=True, timeout=120)
        if ly.exists():
            subprocess.run(["lilypond", "--png", "-dresolution=110", "-o", str(out / "passage-score"), str(ly)],
                           capture_output=True, timeout=300, cwd=out)
            pages = sorted(p.name for p in out.glob("passage-score*.png"))
        for junk in out.glob("passage.ly~"):
            junk.unlink()
    return {"musicxml": xml.name, "midi": "passage.mid", "pages": pages,
            "note": "written at half speed: a 32nd in the song is a 16th here, and a bar of the song is a bar here"}


def render(z, rec, allbars, grid) -> str:
    b0, b1 = z["bars"]
    title = rec["source"]["tags"].get("title", rec["source"]["file"])
    L = [f"# {title}: bars {b0}–{b1}, closer", "",
         f"Listened to again, these bars alone, at finer detail than the full record: a 32nd grid "
         f"(counted 1 1' 1e 1e' 1& 1&' 1a 1a'), exact hit times, the spectrum at about 1 Hz. "
         f"About {z['tempo_here']} BPM here.", ""]
    beats_per_bar = z["meter"]
    for bi, bar in enumerate(allbars[b0 - 1:b1]):
        n = bar["n"]
        g0 = bi * beats_per_bar * PER_BEAT
        g1 = g0 + len(bar["beats"]) * PER_BEAT
        L.append(f"## bar {n}")
        ch = [c for c in z["chords"] if bi * beats_per_bar <= c["beat"] < (bi + 1) * beats_per_bar]
        if ch:
            L.append("- chords by beat: " + " | ".join(f"{c['chord']}{'' if c['clear'] else '?'}" for c in ch))
        for part in ("lead", "bass"):
            ns = [x for x in z[part] if g0 <= x["g0"] < g1]
            if ns:
                L.append(f"- {part}: " + " ".join(
                    f"{x['name']}@{_pos(x['g0'], g0)}"
                    + (f"({x['off_grid_ms']:+d}ms)" if abs(x["off_grid_ms"]) >= 8 else "")
                    + (f"[{x['cents_off']:+d}c]" if abs(x["cents_off"]) >= 20 else "")
                    for x in ns))
        for part, hs in z["drums"].items():
            hs = [h for h in hs if g0 <= h["g"] < g1]
            if hs:
                L.append(f"- {part}: " + " ".join(f"{_pos(h['g'], g0)}({h['ms_off_16th']:+.0f}ms)" for h in hs))
        L.append("")
    L.append("## The spectrum here (strongest partials, low to high)")
    for nm, pk in z["spectrum_peaks"].items():
        L.append(f"- {nm}: " + ", ".join(f"{p['note']}{p['cents']:+d}c {p['hz']}Hz ({p['level_db']} dB)" for p in pk))
    L.append("")
    L.append("Notes: (+12ms) is a note or hit landing that far behind its grid line (- is ahead); "
             "[+25c] is a note sitting that far sharp of its pitch.")
    L.append(f"Picture: {z['picture']}" + (f"; score at half speed: {', '.join(z['score']['pages'])}"
                                            if (z.get('score') or {}).get('pages') else ""))
    return "\n".join(L) + "\n"
