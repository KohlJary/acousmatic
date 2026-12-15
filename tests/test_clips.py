"""A record as clips: the files are the studio's kind, and the roll reads like hers."""
import mido
import pytest

from acousmatic import cli, clips, close
from tests.test_style import g0, record


def rec():
    r = record("One")
    r["notes"]["lead"] = [{"g0": g0(1, 8), "g1": g0(1, 12), "midi": 69, "start": 1.0, "confidence": 0.4}]
    for c in r["harmony"]["chord_spans"]:
        c["quality"] = "m" if c["roman"] == "i" else ""
    return r


def test_files_are_960_a_beat_on_channel_1_with_drum_notes(tmp_path):
    clips.write(rec(), 1, 2, tmp_path)
    m = mido.MidiFile(str(tmp_path / "drums.mid"))
    assert m.ticks_per_beat == 960
    ons = [x for x in m.tracks[0] if x.type == "note_on"]
    assert {x.channel for x in ons} == {0}
    assert sorted({x.note for x in ons}) == [36, 38]          # kick and snare, as Orphic writes them
    bass = mido.MidiFile(str(tmp_path / "bass.mid"))
    assert sum(1 for x in bass.tracks[0] if x.type == "note_on") == 6   # 3 a bar, 2 bars


def test_the_roll_reads_like_hers_and_marks_what_it_wasnt_sure_of(tmp_path):
    clips.write(rec(), 1, 2, tmp_path)
    md = (tmp_path / "clips.md").read_text()
    assert "bar 1  i\n" in md and "bar 2  VImaj7\n" in md      # the chord held into each bar (named as the record names it)
    assert "   A4 |........?===....|" in md                     # the unsure lead note: ?, then held
    assert "   A1 |X=....X.X.......|" in md                     # the bass on the root: X, = held
    assert " kick |X...X...X...X...|" in md


def test_close_reads_a_studio_drum_clip(tmp_path):
    clips.write(rec(), 1, 2, tmp_path)
    c = close.read_clip(tmp_path / "drums.mid", drums_clip=True)
    assert sorted(c["drums"]["kick"]) == [0, 4, 8, 12, 16, 20, 24, 28] and c["line"] == []
    assert close.read_clip(tmp_path / "drums.mid")["drums"]["kick"] == set()   # without the flag, it's a line


def test_the_cli_wants_a_bar_range(tmp_path, capsys):
    import json
    r = rec()
    r.pop("_path")
    (tmp_path / "record.json").write_text(json.dumps(r))
    cli.main(["clips", str(tmp_path), "--bars", "2-3"])
    assert "bar 2" in capsys.readouterr().out and (tmp_path / "clips" / "bars-2-3" / "bass.mid").is_file()
    with pytest.raises(SystemExit, match="range like"):
        cli.main(["clips", str(tmp_path), "--bars", "3-1"])
    with pytest.raises(SystemExit, match="no bars of 4/4"):
        cli.main(["clips", str(tmp_path), "--bars", "40-41"])
