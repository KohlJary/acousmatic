"""Referencing a mix: differences that are known going in come out, and small ones stay quiet."""
import json

from acousmatic import cli, reference

FLAT = {"sub": 0.1, "bass": 0.3, "low_mid": 0.15, "mid": 0.2, "presence": 0.15, "air": 0.1}


def rec(title, lufs=-9.0, crest=11.0, bands=None, width=0.2, sections=2, bass_notes=40, bars=20):
    secs = [{"start": i * 10.0, "end": (i + 1) * 10.0,
             "sound": {"bands": dict(bands or FLAT), "width": {b: width for b in FLAT}}} for i in range(sections)]
    return {"source": {"tags": {"title": title}}, "loudness": {"integrated_lufs": lufs, "peak_dbfs": -0.3, "crest_db": crest},
            "form": {"sections": secs}, "rhythm": {"bars": [{}] * bars},
            "notes": {"lead": [{}] * 20, "bass": [{}] * bass_notes}, "drums": {"kick": [0] * 80}, "_path": title}


def test_the_same_mix_is_close_on_everything():
    assert reference.compare(rec("A"), rec("B"))["said"] == ["Close to the reference on everything measured here."]


def test_loudness_balance_width_and_density_are_said_with_their_numbers():
    darker = dict(FLAT, air=0.025, low_mid=0.3)
    res = reference.compare(rec("Mine", lufs=-14.0, crest=16.0, bands=darker, width=0.05, bass_notes=80), rec("Ref"))
    said = " ".join(res["said"])
    assert "5.0 LU quieter" in said and "more dynamic" in said
    assert "low mids +" in said and "air -" in said
    assert "Narrower in: sub (0.05 against 0.2)" in said
    assert "Busier in bass notes: 4.0 a bar against 2.0" in said
    assert res["balance_db"]["air"] < -5


def test_sections_are_weighted_by_length():
    mine = rec("Mine")
    mine["form"]["sections"][0]["end"] = 100.0          # a long first section, all bass
    mine["form"]["sections"][0]["sound"]["bands"] = dict(FLAT, bass=0.9)
    assert reference.compare(mine, rec("Ref"))["balance_db"]["bass"] > 3


def test_the_cli_prints_both_titles(tmp_path, capsys):
    for name in ("mine", "ref"):
        (tmp_path / name).mkdir()
        r = rec(name.title()); r.pop("_path")
        (tmp_path / name / "record.json").write_text(json.dumps(r | {"rhythm": {"bars": [{}] * 20}, "harmony": {}}))
    cli.main(["reference", str(tmp_path / "mine"), str(tmp_path / "ref")])
    assert capsys.readouterr().out.startswith("# Mine against Ref")
