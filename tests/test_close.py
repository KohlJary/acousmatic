"""The closeness check: a clip against records whose lines are known."""
import json

import mido
import pytest

from acousmatic import cli, close
from acousmatic.style import style_sheet


def rec(title, line, path="x", sha=None):
    """A record with a bass line [(grid index, midi)] and one 4/4 bar per 16 steps."""
    bars = [{"n": n, "start": n * 2.0, "end": n * 2.0 + 2, "beats": [0, 0, 0, 0]} for n in range(1, 40)]
    return {"source": {"tags": {"title": title, "album": "A"}, "sha256": sha or title},
            "rhythm": {"tempo": 120.0, "meter": 4, "downbeat_index": 0, "bars": bars},
            "harmony": {"key": {"name": "A minor"}, "chord_spans": []}, "form": {"sections": []},
            "notes": {"bass": [{"g0": g, "g1": g + 1, "midi": m, "start": g / 8, "confidence": 0.9} for g, m in line],
                      "lead": []},
            "drums": {"kick": [4 + i for i in range(0, 64, 4)]}, "_path": path}


RIFF = [(0, 40), (2, 40), (3, 43), (6, 45), (8, 40), (10, 47), (11, 45), (12, 43), (14, 40), (16, 38), (18, 40), (19, 43)]


def clip_file(path, line, drums=None):
    mf = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    ev = [(s * 120, mido.Message("note_on", note=m, velocity=90)) for s, m in line]
    ev += [(s * 120 + 60, mido.Message("note_off", note=m, velocity=0)) for s, m in line]
    for s in drums or []:
        ev.append((s * 120, mido.Message("note_on", channel=9, note=36, velocity=90)))
    last = 0
    for t, msg in sorted(ev, key=lambda e: e[0]):
        tr.append(msg.copy(time=t - last))
        last = t
    mf.save(path)
    return path


def song_with(riff_at, shift):
    filler = [(g, 33 + (g * 7) % 12) for g in range(4, 100, 3)]
    line = [(g, m) for g, m in filler if g < riff_at] + [(riff_at + s, m + shift) for s, m in RIFF] \
        + [(g, m) for g, m in filler if g > riff_at + 20]
    return line


def test_a_copy_is_too_close_transposed_and_moved(tmp_path):
    c = close.read_clip(clip_file(tmp_path / "c.mid", [(s + 5, m + 7) for s, m in RIFF]))
    res = close.check(c, [rec("Theirs", song_with(36, 0)), rec("Other", song_with(4, 0)[:5])], close.title_of)
    assert res["verdict"].startswith("too close") and "Theirs" in res["verdict"]
    assert res["too_close"][0]["shared_steps"] == 11 and res["too_close"][0]["of"] == 11


def test_one_changed_note_is_still_flagged_three_are_not(tmp_path):
    def changed(k):
        return [(s, m + (1 if i in range(1, 1 + 2 * k, 2) else 0)) for i, (s, m) in enumerate(RIFF)]
    r = [rec("Theirs", song_with(36, 0))]
    # each changed note alters the two steps around it
    one = close.check(close.read_clip(clip_file(tmp_path / "a.mid", changed(1))), r, close.title_of)
    assert one["verdict"].startswith("too close")
    three = close.check(close.read_clip(clip_file(tmp_path / "b.mid", changed(3))), r, close.title_of)
    assert three["verdict"].startswith("clear")


def test_a_short_riff_isnt_judged(tmp_path):
    res = close.check(close.read_clip(clip_file(tmp_path / "s.mid", RIFF[:4])), [rec("Theirs", song_with(36, 0))],
                      close.title_of)
    assert res["verdict"].startswith("too short")


def test_vocabulary_names_the_sheets_cells_and_moves(tmp_path):
    from tests.test_style import record
    sheet = style_sheet([record("One"), record("Two")])
    c = close.read_clip(clip_file(tmp_path / "d.mid", RIFF, drums=[0, 4, 8, 12]))
    res = close.check(c, [rec("Theirs", song_with(36, 0))], close.title_of, sheet, chords="i VI VII")
    assert "bar 1: kick cell 1" in res["vocabulary"]
    assert "chords 1-3: the i-VI-VII move" in res["vocabulary"]


def test_the_cli_finds_records_in_a_folder_and_counts_a_song_once(tmp_path, capsys):
    for name in ("a", "b"):
        d = tmp_path / "records" / name
        d.mkdir(parents=True)
        r = rec("Theirs", song_with(36, 0), sha="same")
        r.pop("_path")
        (d / "record.json").write_text(json.dumps(r))
    cli.main(["close", str(clip_file(tmp_path / "c.mid", RIFF)), str(tmp_path / "records")])
    out = capsys.readouterr().out
    assert out.startswith("too close") and out.count("Theirs, bass") == 1
    with pytest.raises(SystemExit, match="no such clip"):
        cli.main(["close", str(tmp_path / "nope.mid"), str(tmp_path / "records")])
