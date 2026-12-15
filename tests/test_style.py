"""The style sheet, on synthetic records: what goes in is known, so what comes out is checked exactly."""
import json

import pytest

from acousmatic import cli
from acousmatic.style import core, load, render, style_sheet, write

BEAT = 0.5   # 120 bpm


def g0(bar, step):
    """The record's grid index for a bar (1-based) and a 16th step (0-based); downbeat_index 0."""
    return ((bar - 1) * 4 + 1) * 4 + step


def record(title, album="Synth", bars=4, key="A minor", romans=("i", "VImaj7", "VII", "i"), kick="K...K...K...K...",
           bass_steps=(0, 6, 8), conf=0.9, root=9, path="x"):
    t0 = 0.0
    bar_list = [{"n": n, "start": t0 + (n - 1) * 4 * BEAT, "end": t0 + n * 4 * BEAT,
                 "beats": [t0 + ((n - 1) * 4 + i) * BEAT for i in range(4)]} for n in range(1, bars + 1)]
    roots = {"i": root, "VI": (root + 8) % 12, "VII": (root + 10) % 12}
    spans = [{"name": r, "roman": r, "root": roots[core(r)], "start": (n - 1) * 4 * BEAT}
             for n, r in enumerate(romans[:bars], 1)]
    drums = {"kick": [g0(n, i) for n in range(1, bars + 1) for i, c in enumerate(kick) if c != "."],
             "snare": [g0(n, s) for n in range(1, bars + 1) for s in (4, 12)]}
    bass = []
    for n in range(1, bars + 1):
        span = spans[n - 1]
        for s in bass_steps:
            bass.append({"start": (n - 1) * 4 * BEAT + s * BEAT / 4, "midi": 24 + span["root"],
                         "g0": g0(n, s), "g1": g0(n, s) + (2 if s == 0 else 1), "confidence": conf})
    return {"source": {"tags": {"title": title, "album": album, "artist": "Test"}, "sha256": "0" * 64},
            "rhythm": {"tempo": 120.0, "meter": 4, "downbeat_index": 0, "bars": bar_list},
            "harmony": {"key": {"name": key}, "mode": {"best": "aeolian"}, "chord_spans": spans},
            "form": {"sections": [{"label": "A", "bars": bars}]},
            "notes": {"lead": [], "bass": bass}, "drums": drums, "_path": path}


def test_rhythm_cells_count_bars_and_name_songs():
    sheet = style_sheet([record("One"), record("Two", kick="K.K.K...K...K...")])
    kick = {c["pattern"]: c for c in sheet["rhythm_cells"]["kick"]}
    assert kick["K...K...K...K..."]["bars"] == 4 and kick["K...K...K...K..."]["songs"] == ["One"]
    assert kick["K.K.K...K...K..."]["songs"] == ["Two"]
    assert sheet["rhythm_cells"]["snare"][0] == {"pattern": "....S.......S...", "bars": 8, "songs": ["One", "Two"]}


def test_moves_are_key_free_and_fold_colour():
    a = record("One", root=9, romans=("i", "VImaj7", "VII", "i"))
    e = record("Two", root=4, key="E minor", romans=("i", "VIsus2", "VII", "i"))
    moves = {m["pattern"]: m for m in style_sheet([a, e])["harmonic_moves"]["3_chords"]}
    assert moves["i-VI-VII"]["times"] == 2 and moves["i-VI-VII"]["songs"] == ["One", "Two"]


def test_riffs_are_intervals_from_the_root_on_the_grid():
    sheet = style_sheet([record("One"), record("Two", root=4)])
    bass = sheet["riffs"]["bass"]
    # every bass note sits on its chord's root, so the shape is the steps, whatever the key
    assert bass["recurring_shapes"][0]["pattern"] == "0@1 0@7 0@9"
    assert bass["recurring_shapes"][0]["bars"] == 8
    assert bass["intervals_from_root"] == [{"semitones": 0, "share": 1.0}]
    assert bass["notes_per_bar"] == 3 and bass["short_share"] == round(16 / 24, 2)


def test_unsure_notes_are_left_out():
    sheet = style_sheet([record("One", conf=0.1)])
    assert sheet["riffs"]["bass"] == {"notes": 0}


def test_bars_not_in_four_give_no_cells():
    rec = record("Waltz")
    rec["rhythm"]["meter"] = 3
    for b in rec["rhythm"]["bars"]:
        b["beats"] = b["beats"][:3]
    sheet = style_sheet([rec])
    assert sheet["rhythm_cells"]["kick"] == [] and "0 bars" in sheet["method"]


def test_her_notes_survive_a_remake(tmp_path):
    out = tmp_path / "style.json"
    write([record("One")], out)
    s = json.loads(out.read_text())
    s["notes"] = ["the kick never lands on 3 in the verses"]
    out.write_text(json.dumps(s))
    write([record("One"), record("Two")], out)
    again = json.loads(out.read_text())
    assert again["notes"] == ["the kick never lands on 3 in the verses"] and len(again["songs"]) == 2
    md = out.with_suffix(".md").read_text()
    assert "never lands on 3" in md and "i-VI-VII" in md


def test_the_cli_reads_record_dirs_and_refuses_mixed_albums(tmp_path, capsys):
    for name, album in (("a", "One"), ("b", "One"), ("c", "Other")):
        d = tmp_path / name
        d.mkdir()
        rec = record(name, album=album)
        rec.pop("_path")
        (d / "record.json").write_text(json.dumps(rec))
    cli.main(["style", str(tmp_path / "a"), str(tmp_path / "b"), "-o", str(tmp_path / "s" / "style.json")])
    assert "# Style sheet: One (Test)" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="more than one album"):
        cli.main(["style", str(tmp_path / "a"), str(tmp_path / "c"), "-o", str(tmp_path / "t.json")])
    cli.main(["style", str(tmp_path / "a"), str(tmp_path / "c"), "--mixed", "-o", str(tmp_path / "t.json")])
    with pytest.raises(SystemExit, match="no record.json"):
        cli.main(["style", str(tmp_path / "nope"), "-o", str(tmp_path / "u.json")])


def test_a_style_sheet_that_isnt_one_is_never_overwritten(tmp_path):
    out = tmp_path / "style.json"
    out.write_text("my notes, not json")
    with pytest.raises(ValueError, match="isn't a style sheet"):
        write([record("One")], out)
    assert out.read_text() == "my notes, not json"


def test_render_says_how_far_to_trust_it():
    md = render(style_sheet([record("One")]))
    assert "Drums strong" in md and "approximate" in md
    assert load  # imported for the CLI test's path


def test_rhythm_part_cells_come_from_records_that_have_them():
    with_part = record("One")
    with_part["rhythm_part"] = {"hits": [g0(n, s) for n in range(1, 5) for s in (0, 3, 6, 10)]}
    sheet = style_sheet([with_part, record("Two")])
    assert sheet["rhythm_cells"]["rhythm_part"] == [{"pattern": "P..P..P...P.....", "bars": 4, "songs": ["One"]}]
    assert "rhythm part" in sheet["trust"] and "muted" in sheet["trust"]
