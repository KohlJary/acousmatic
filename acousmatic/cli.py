"""acousmatic listen <file> [-o DIR] [--stems] [--no-score]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _style(a):
    from .style import load, write
    try:
        recs = load(a.records)
        albums = {((r.get("source") or {}).get("tags") or {}).get("album") for r in recs}
        if len(albums) > 1 and not a.mixed:
            names = ", ".join(sorted(str(x) for x in albums))
            sys.exit(f"acousmatic: these records are from more than one album ({names}). "
                     "A style sheet is per album; add --mixed to read them together anyway.")
        write(recs, Path(a.out))
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"acousmatic: {e}")
    print(Path(a.out).with_suffix(".md").read_text())


def _close(a):
    import json
    from . import close
    from .style import load
    paths = []
    for r in a.records:
        p = Path(r)
        if p.is_dir() and not (p / "record.json").is_file():
            paths += sorted(x.parent for x in p.rglob("record.json"))
        else:
            paths.append(p)
    if not Path(a.clip).is_file():
        sys.exit(f"acousmatic: no such clip: {a.clip}")
    try:
        recs = load(paths)
        sheet = json.loads(Path(a.style).read_text()) if a.style else None
        clip = close.read_clip(a.clip, voice=a.voice, drums_clip=a.drums)
    except (ValueError, FileNotFoundError, OSError, EOFError) as e:
        sys.exit(f"acousmatic: {e}")
    seen, uniq = set(), []
    for r in recs:   # the same song heard twice counts once
        h = (r.get("source") or {}).get("sha256") or r["_path"]
        if h not in seen:
            seen.add(h); uniq.append(r)
    recs = uniq
    if not recs:
        sys.exit("acousmatic: no records to compare against")
    res = close.check(clip, recs, close.title_of, sheet, a.chords)
    print(json.dumps(res, indent=1) if a.json else close.render(res), end="")


def _clips(a):
    from . import clips
    from .style import load
    try:
        first, last = (int(x) for x in (a.bars.split("-") + [a.bars])[:2])
        if first < 1 or last < first:
            raise ValueError
    except ValueError:
        sys.exit(f"acousmatic: --bars is a range like 12-16, not {a.bars!r}")
    try:
        rec = load([a.record])[0]
        out = Path(a.out) if a.out else Path(a.record) / "clips" / f"bars-{first}-{last}"
        clips.write(rec, first, last, out)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"acousmatic: {e}")
    print((out / "clips.md").read_text(), end="")


def _reference(a):
    import json
    from . import reference
    from .close import title_of
    from .style import load
    try:
        mine, theirs = load([a.mine, a.theirs])
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"acousmatic: {e}")
    res = reference.compare(mine, theirs)
    print(json.dumps(res, indent=1) if a.json else reference.render(res, title_of(mine), title_of(theirs)), end="")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="acousmatic", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    li = sub.add_parser("listen", help="make a listening record of a song")
    li.add_argument("file")
    li.add_argument("-o", "--out", help="output directory (default: records/<file stem>)")
    li.add_argument("--stems", action="store_true", help="also write the separated stems as FLAC")
    li.add_argument("--no-score", action="store_true", help="skip MusicXML/MIDI/engraving")
    li.add_argument("--offline", action="store_true", help="don't look up published lyrics")
    lv = sub.add_parser("live", help="listen as it plays: the computer's output, or a file at real speed")
    lv.add_argument("--file", help="play this file at real speed (else: what the computer is playing)")
    lv.add_argument("--mic", action="store_true",
                    help="a microphone instead: hear the room (a concert); runs until --max or Ctrl-C")
    lv.add_argument("--device", help="the PulseAudio/PipeWire source to record from (see: pactl list short sources)")
    lv.add_argument("-o", "--out", required=True)
    lv.add_argument("--full", action="store_true", help="also a full record at the end (audio held in memory only)")
    lv.add_argument("--max", type=float, help="stop after this many seconds")
    lv.add_argument("--fast", action="store_true", help="a file as fast as it decodes, not real speed (testing)")
    lv.add_argument("--title"); lv.add_argument("--artist")
    lv.add_argument("--events", action="store_true", help="print each second's listening as a JSON line")
    lv.add_argument("--follow-player", action="store_true",
                    help="what the media player is playing: title it from the player, stop when the track changes")
    k8 = sub.add_parser("808", help="which settings made these 808 kicks (Decay, Tone, Accent, re-tuning, saturation)")
    k8.add_argument("files", nargs="*", help="kick samples (any format ffmpeg reads)")
    k8.add_argument("--json", action="store_true", help="everything, as JSON")
    k8.add_argument("--render", metavar="OUT.wav",
                    help="instead: write an 808 kick at --decay/--tone/--accent/--semitones/--drive")
    for name, d in (("decay", 5.0), ("tone", 5.0), ("accent", 0.5), ("semitones", 0.0), ("drive", 0.0)):
        k8.add_argument(f"--{name}", type=float, default=d)
    zm = sub.add_parser("zoom", help="listen again, closer: a few bars of a record at finer detail")
    zm.add_argument("record", help="a record's directory (where record.json is)")
    zm.add_argument("--bars", required=True, help="which bars, like 12-16")
    zm.add_argument("--file", help="the audio, if it has moved since the record was made")
    zm.add_argument("-o", "--out", help="where to write it (default: RECORD/zoom/bars-A-B)")
    zm.add_argument("--no-score", action="store_true")
    st = sub.add_parser("style", help="a style sheet for an album, from its songs' listening records")
    st.add_argument("records", nargs="+", help="records' directories (or their record.json)")
    st.add_argument("-o", "--out", required=True, help="the sheet to write (style.json; style.md goes beside it)")
    st.add_argument("--mixed", action="store_true", help="allow records from more than one album")
    cl = sub.add_parser("close", help="is a riff too close to a record? (a MIDI clip against every record given)")
    cl.add_argument("clip", help="the riff, as a MIDI file")
    cl.add_argument("records", nargs="+", help="records' directories, or folders of them")
    cl.add_argument("--style", help="a style sheet (style.json): which of its cells and moves the clip uses")
    cl.add_argument("--chords", help="the clip's progression as Roman numerals, like \"i VI VII i\"")
    cl.add_argument("--voice", choices=["low", "high"], default="low", help="which note of a chord is the line")
    cl.add_argument("--drums", action="store_true", help="the clip is a drum clip (General MIDI drum notes on any channel)")
    cl.add_argument("--json", action="store_true")
    rf = sub.add_parser("reference", help="your record against a reference: loudness, band balance, width, density")
    rf.add_argument("mine", help="your record's directory (a render, heard like any record)")
    rf.add_argument("theirs", help="the reference record's directory")
    rf.add_argument("--json", action="store_true")
    ck = sub.add_parser("clips", help="a record's lead, bass, drums and chords as MIDI clips, with piano rolls")
    ck.add_argument("record", help="a record's directory (where record.json is)")
    ck.add_argument("--bars", required=True, help="which bars, like 12-16")
    ck.add_argument("-o", "--out", help="where to write them (default: RECORD/clips/bars-A-B)")
    sg = sub.add_parser("sung", help="a vocal take against the melody she wrote: note by note, and the bars to punch in")
    sg.add_argument("vocal", help="the vocal take, dry (a vocal stem); a full mix needs --isolate")
    sg.add_argument("midi", help="the melody as written, a MIDI file (one line; the top note where notes start together)")
    sg.add_argument("--offset", type=float, help="seconds the take sits against the MIDI (found when left out)")
    sg.add_argument("--timing-ms", type=float, default=80, help="how far an onset may sit from the MIDI and be on time")
    sg.add_argument("--beats-per-bar", type=int, help="bars of this many beats (default: the MIDI's time signature)")
    sg.add_argument("--isolate", action="store_true", help="the take is a mix: take the lead stem out first (rougher)")
    sg.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "style":
        return _style(a)
    if a.cmd == "close":
        return _close(a)
    if a.cmd == "clips":
        return _clips(a)
    if a.cmd == "reference":
        return _reference(a)
    import shutil
    if not shutil.which("ffmpeg") and not (a.cmd == "808" and a.render):
        sys.exit("acousmatic: it needs ffmpeg to read audio, and it isn't on your PATH. "
                 "Install it (apt install ffmpeg / brew install ffmpeg / pacman -S ffmpeg), then try again.")
    if a.cmd == "sung":
        import json
        from . import sung
        try:
            notes = sung.read_midi(a.midi, a.beats_per_bar)
            res = sung.compare(notes, sung.load_vocal(a.vocal, a.isolate), offset=a.offset, timing_ms=a.timing_ms)
        except (ValueError, OSError, RuntimeError) as e:
            sys.exit(f"acousmatic: {e}")
        print(json.dumps(res, indent=1) if a.json else sung.render(res))
        return
    if a.cmd == "808":
        return _kicks(a)
    if a.cmd == "zoom":
        from .zoom import zoom
        if not (Path(a.record) / "record.json").is_file():
            sys.exit(f"acousmatic: no record.json in {a.record} (make one first: acousmatic listen SONG -o DIR)")
        try:
            z = zoom(a.record, a.bars, audio_path=a.file, out_dir=a.out, engrave=not a.no_score,
                     log=lambda m: print(m, file=sys.stderr))
        except (ValueError, FileNotFoundError) as e:
            sys.exit(f"acousmatic: {e}")
        out = Path(a.out) if a.out else Path(a.record) / "zoom" / f"bars-{z['bars'][0]}-{z['bars'][1]}"
        print((out / "zoom.md").read_text())
        return
    if a.cmd == "live":
        import json
        from .live import listen_live
        meta = {k: v for k, v in (("title", a.title), ("artist", a.artist)) if v}
        emit = (lambda e: print(json.dumps(e), flush=True)) if a.events else None
        source = "file" if a.file else "mic" if a.mic else "monitor"
        listen_live(source, Path(a.out), path=a.file, meta=meta, full=a.full,
                    max_s=a.max, realtime=not a.fast, on_event=emit, log=lambda m: print(m, file=sys.stderr),
                    follow_player=a.follow_player, device=a.device)
        return
    if a.cmd == "listen":
        from .listen import listen
        out = Path(a.out) if a.out else Path("records") / Path(a.file).stem
        if not Path(a.file).is_file():
            sys.exit(f"acousmatic: no such file: {a.file}")
        from .listen import Unheard
        print(f"listening to {Path(a.file).name} (about a minute per two minutes of song, on a CPU)", file=sys.stderr)
        try:
            rec = listen(a.file, out, keep_stems=a.stems, engrave=not a.no_score, offline=a.offline,
                         log=lambda m: print(f"  {m}", file=sys.stderr))
        except Unheard as e:
            sys.exit(f"acousmatic: {e}")
        except RuntimeError as e:
            if "couldn't decode" not in str(e):
                raise
            sys.exit(f"acousmatic: {e}")
        from .summary import terminal
        print(terminal(rec, out))


def _kicks(a):
    import json
    from . import drum808
    if a.render:
        import soundfile as sf
        y = drum808.render(a.decay, a.tone, a.accent, a.semitones, a.drive)
        sf.write(a.render, (0.9 * y).astype("float32"), drum808.MODEL_SR)
        print(f"wrote {a.render}: Decay {a.decay}, Tone {a.tone}, Accent {a.accent}, "
              f"{a.semitones:+} semitones, drive {a.drive}")
        return
    if not a.files:
        sys.exit("acousmatic 808: give it some kick samples (or --render OUT.wav)")
    rows = []
    for f in a.files:
        if not Path(f).is_file():
            print(f"{f}: no such file", file=sys.stderr)
            continue
        y, sr = drum808._mono(f)
        if len(y) < sr * 0.03 or float(abs(y).max()) < 1e-5:
            print(f"{f}: too short or silent to read", file=sys.stderr)
            continue
        r = drum808.fit(y, sr)
        r["file"] = f
        rows.append(r)
        if not a.json:
            semis = "?" if r["retuned_semitones"] is None else f"{r['retuned_semitones']:+.1f}"
            print(f"{Path(f).name}\n  Decay {r['decay']:g}  Tone {r['tone']:g}  Accent {r['accent']:g}  "
                  f"re-tuned {semis} st  drive {r['drive']:g}   pitch {r.get('pitch', '?')}\n"
                  f"  fit: {r['fit']} ({r['fit_db']} dB apart)"
                  + "".join(f"\n  - {d}" for d in r["departures"]), flush=True)
    if a.json:
        from .listen import _strict
        print(json.dumps(_strict(rows), indent=1))


if __name__ == "__main__":
    main()
