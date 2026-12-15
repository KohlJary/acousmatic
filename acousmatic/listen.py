"""One listen: a file in, a listening record out (record.json, record.md, images, score)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from . import SCHEMA, __version__, audio, form, harmony, images, notes, rhythm, score, sound, stems, theory
from .audio import SR

METHODS = {
    "stems": "DSP: mid/side, harmonic/percussive median filtering, REPET-SIM, band crossover",
    "rhythm": "DSP: spectral-flux onsets, dynamic-programming beat tracker, low-band accent meter",
    "key": "DSP: CQT chroma, Krumhansl-Kessler profiles",
    "chords": "DSP: beat-synchronous chroma templates, Viterbi smoothing",
    "form": "DSP: Laplacian structural segmentation, k-means seed 0",
    "lead_and_bass_notes": "DSP: pYIN pitch tracking on the stems, snapped to a 16th grid",
    "drums": "DSP: band-limited onset detection on the percussive stem",
    "rhythm_part": "DSP: onsets on the other stem in 80 Hz-4 kHz, snapped to the 16th grid; the low mids' fall after each",
    "theory": "rules over the chords and notes",
    "sound": "measurements: loudness (BS.1770), spectrum, flatness, mid/side and L/R energy",
    "instruments": "DSP measurements per hit and per part (decay, pitch, bursts, ring, timing against a fitted grid, held pitch, noisiness), with fixed thresholds",
    "words": "published synced lyrics (LRCLIB), slid to the lead stem's energy; no speech recognition",
}


def _spelled_key(kk):
    _, tonic = harmony.spelling(kk["tonic_pc"], kk["mode"])
    return f"{tonic} {kk['mode']}"


def _bar_of(bars):
    starts = np.array([b["start"] for b in bars])
    def f(t):
        return int(max(1, np.searchsorted(starts, t + 1e-3)))
    return f


# Below these there's nothing to make a record of: digital silence, or a clip too short
# for the separation window. Checked before anything is written, so a refusal leaves no
# half-made record behind.
MIN_SECONDS = 1.0
SILENT_PEAK = 1e-5  # -100 dBFS


class Unheard(ValueError):
    """The input has nothing to listen to; the message says why, for a person."""


def _strict(x):
    """Non-finite numbers (a near-silent file's -inf LUFS) as null, so record.json is JSON
    every parser reads, not just Python's."""
    if isinstance(x, dict):
        return {k: _strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_strict(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return _strict(x.tolist())
    return x


def _environment():
    import platform
    import scipy
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "librosa": librosa.__version__, "scikit-learn": sklearn.__version__}


def listen(path, out_dir, keep_stems=False, engrave=True, log=print, offline=False, heard=None):
    t_start = time.time()
    a = path if isinstance(path, audio.Audio) else audio.load(path)
    if a.duration < MIN_SECONDS:
        raise Unheard(f"too short to listen to: {a.duration:.2f}s (at least {MIN_SECONDS:g}s)")
    if not np.isfinite(a.stereo).all() or float(np.max(np.abs(a.stereo))) < SILENT_PEAK:
        raise Unheard("nothing to hear: the audio is silent")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    log(f"decoded {a.duration:.0f}s")
    st = stems.separate(a.stereo)
    log("stems")
    mix = st.mid
    rh = rhythm.analyse(mix, st.drums)
    if len(rh.beats) < 2:
        raise Unheard("heard no pulse at all, so there's no grid to hang a record on")
    beat_frames = librosa.time_to_frames(rh.beats, sr=SR, hop_length=stems.HOP)
    grid = rhythm.grid(rh)
    bars = rh.bars
    bar_of = _bar_of(bars)
    log(f"rhythm: {rh.tempo} bpm, {rh.meter}/4, {len(bars)} bars")

    harm_src = st.bass + st.other
    per_beat, Cs = harmony.chords(harm_src, st.bass, beat_frames)
    spans = harmony.merge(per_beat, rh.beats)
    k = harmony.key_of(Cs.sum(axis=1))
    log(f"harmony: {k['name']}, {len(spans)} chord spans")

    secs, form_info = form.sections(mix, beat_frames, bars, rh.beats)
    secs = form.snap_phrases(secs, len(bars))
    mono_all = mix.mean(axis=0) if mix.ndim > 1 else mix
    def _sec_energy(s):
        t0, t1 = bars[s["start_bar"] - 1]["start"], bars[min(s["end_bar"], len(bars)) - 1]["end"]
        seg = mono_all[int(t0 * SR): int(t1 * SR)]
        return float(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)) if len(seg) else -120.0
    secs = form.roles(secs, [_sec_energy(s) for s in secs])
    log(f"form: {''.join(s['label'] for s in secs)} = {form.form_line(secs)}")

    lead_track = {}
    lead_notes, lead_voiced = notes.lead_line(st.lead, grid, track=lead_track)
    bass_notes, _ = notes.bass_line(st.bass, grid)
    drum_hits = notes.drums(st.drums, grid)
    from . import attack
    part = attack.record_form(attack.rhythm_part(st.other, grid, float(np.sqrt(np.mean(st.mid ** 2)))))
    from . import instruments
    inst = instruments.all_parts(st, mono_all, rh.tempo, bass_notes, lead_track)
    del lead_track
    log(f"instruments: {', '.join(inst)}")
    log(f"notes: lead {len(lead_notes)}, bass {len(bass_notes)}, drum hits {sum(len(v) for v in drum_hits.values())}")

    from . import words as W
    wd = W.words(a.tags, a.duration, a.sha256, lead=st.lead, sr=SR, offline=offline)
    for l in wd.get("lines", []):
        l["bar"] = bar_of(l["start"])
    log(f"words: {len(wd.get('lines', []))} lines ({wd.get('source')})")

    # spell everything by the key: flats in flat keys, sharps in sharp ones
    # settle the key by where the bass dwells (relative major/minor are near-ties on chroma)
    bw = np.zeros(12)
    for n in bass_notes:
        bw[n["midi"] % 12] += n["end"] - n["start"]
    if bw.sum() > 0:
        k = harmony.key_of(Cs.sum(axis=1), bass_weights=bw)
    names, tonic = harmony.spelling(k["tonic_pc"], k["mode"])
    k["tonic"], k["name"] = tonic, f"{tonic} {k['mode']}"
    for c in spans:
        if c["root"] is not None:
            c["name"] = names[c["root"]] + (c["quality"] or "")
    for n in lead_notes + bass_notes:
        n["name"] = harmony.note_name(n["midi"], names)

    for c in spans:
        c["roman"] = theory.roman(c["root"], c["quality"], k["tonic_pc"], k["mode"])
        c["borrowed"] = theory.borrowed(c["root"], c["quality"], k["tonic_pc"], k["mode"])
        c["bar"] = bar_of(c["start"])
    mode = theory.mode_of(Cs.sum(axis=1), k["tonic_pc"])

    field = sound.Field(a.stereo)
    ref_rms = float(np.sqrt(np.mean(mix ** 2)))
    stem_map = st.as_dict()
    prev = prev_st = None
    for s in secs:
        t0 = bars[s["start_bar"] - 1]["start"]; t1 = bars[s["end_bar"] - 1]["end"]
        s["start"], s["end"] = t0, t1
        s["bars"] = s["end_bar"] - s["start_bar"] + 1
        s["sound"] = field.section(t0, t1)
        s["stems"] = {n: sound.stem_section(y, t0, t1, ref_rms) for n, y in stem_map.items()}
        s["stem_character"] = {n: sound.character(n, d) for n, d in s["stems"].items()}
        s["changes"] = sound.changes(prev, s["sound"], prev_st, s["stems"]) if s["sound"] else []
        prev, prev_st = s["sound"], s["stems"]
        ss = [c for c in spans if t0 - 1e-3 <= c["start"] < t1 - 1e-3]
        names = [c["roman"] for c in ss]
        s["theory"] = {
            "key": _spelled_key(harmony.key_of(Cs[:, [i for i, t in enumerate(rh.beats[:Cs.shape[1]]) if t0 <= t < t1] or [0]].sum(axis=1))),
            "loops": theory.loops(names),
            "harmonic_rhythm_beats_per_chord": theory.harmonic_rhythm(ss),
            "melody": theory.melody([n for n in lead_notes if t0 <= n["start"] < t1], k["tonic_pc"], k["mode"]),
            "syncopation_lead": theory.syncopation([n["g0"] for n in lead_notes if t0 <= n["start"] < t1]),
            "lead_present": bool([n for n in lead_notes if t0 <= n["start"] < t1]),
        }
        img = f"images/section-{s['start_bar']:03d}-{s['label']}.png"
        images.section_stems(stem_map, t0, t1, out / img, f"{s['label']}  bars {s['start_bar']}–{s['end_bar']}")
        s["image"] = img
    log("sound and theory")

    title = a.tags.get("title") or a.path.stem
    images.overview(mix, secs, bars, out / "images/overview.png", f"{title}: spectrogram and sections")
    images.stereo_field(field, secs, bars, out / "images/stereo-field.png", f"{title}: stereo field")

    from . import quality
    spec = quality.Spectrum()
    spec.feed(a.stereo)
    container = quality.probe(a.path) if a.path.is_file() else None
    rec = {
        "schema": SCHEMA, "acousmatic": __version__,
        "source": {"file": a.path.name, "path": str(a.path.resolve()) if a.path.is_file() else str(a.path), "sha256": a.sha256, "duration": round(a.duration, 2),
                   "tags": a.tags, "quality": quality.assess(spec.read(), container, how=heard)},
        "methods": METHODS,
        # same file in, same record out holds for the same libraries: a newer librosa can
        # move a section boundary
        "environment": _environment(),
        "stems": st.bleed,
        "loudness": sound.loudness(a.stereo),
        "rhythm": {"tempo": rh.tempo, "meter": rh.meter, "meter_contrast": rh.meter_contrast,
                   "downbeat_index": rh.downbeat_index, "beats": [round(float(t), 3) for t in rh.beats],
                   "bars": bars, "local_tempo": rh.local_tempo, "carried_beats": rh.carried,
                   "tempo_candidates": rh.tempo_candidates},
        "harmony": {"key": k, "mode": mode, "chord_spans": spans,
                    "cadences": theory.cadences(spans, k["tonic_pc"], k["mode"], bar_of)},
        "form": {"sections": secs, **form_info},
        "rhythm_phase_shifted": rh.phase_shifted,
        "notes": {"lead": lead_notes, "bass": bass_notes, "lead_voiced_share": round(lead_voiced, 3)},
        "drums": drum_hits,
        **({"rhythm_part": part} if part else {}),
        "instruments": inst,
        "words": wd,
        "images": {"overview": "images/overview.png", "stereo_field": "images/stereo-field.png"},
    }
    if engrave:
        try:
            rec["score"] = score.build(rec, out)
        except Exception as e:  # the record stands without the score
            rec["score"] = {"error": f"{type(e).__name__}: {e}"}
    if keep_stems:
        (out / "stems").mkdir(exist_ok=True)
        for n, y in stem_map.items():
            sf.write(out / "stems" / f"{n}.flac", y, SR)
    rec["elapsed_s"] = round(time.time() - t_start, 1)
    rec = _strict(json.loads(json.dumps(rec, default=float)))
    (out / "record.json").write_text(json.dumps(rec, indent=1, allow_nan=False))
    from .text import render
    (out / "record.md").write_text(render(rec))
    log(f"done in {rec['elapsed_s']}s -> {out}")
    return rec


def listen_audio(stereo, out_dir, meta=None, log=print, engrave=False, heard=None):
    """A full listen to a song held in memory (live ears' full record): no file in, none
    written; the audio goes when this returns."""
    import hashlib
    meta = dict(meta or {})
    h = hashlib.sha256(np.ascontiguousarray(stereo[:, : audio.SR_HI * 30]).tobytes()).hexdigest()
    name = meta.get("title") or "live"
    a = audio.Audio(path=Path(f"live/{name}"), stereo=np.asarray(stereo, dtype=np.float32), sr=audio.SR_HI,
                    sha256=h, tags=meta)
    return listen(a, out_dir, engrave=engrave, log=log, heard=heard)
