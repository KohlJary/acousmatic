"""Inputs with nothing (or almost nothing) in them: a clear refusal or a record every parser reads."""
import json
from pathlib import Path

import numpy as np
import pytest

from acousmatic import __version__, audio, cli
from acousmatic.audio import SR_HI
from acousmatic.listen import Unheard, _strict, listen


def held(y):
    return audio.Audio(path=Path("held.wav"), stereo=np.vstack([y, y]).astype(np.float32), sr=SR_HI, sha256="0" * 64, tags={})


def test_silence_is_refused_and_leaves_nothing_behind(tmp_path):
    with pytest.raises(Unheard, match="silent"):
        listen(held(np.zeros(SR_HI * 5)), tmp_path / "out", engrave=False, offline=True, log=lambda m: None)
    assert not (tmp_path / "out").exists()


def test_a_very_short_clip_is_refused(tmp_path):
    with pytest.raises(Unheard, match="too short"):
        listen(held(np.random.default_rng(0).standard_normal(int(SR_HI * 0.02)) * 0.1), tmp_path / "out",
               engrave=False, offline=True, log=lambda m: None)


def test_record_json_is_strict_on_near_silence(tmp_path):
    hiss = np.random.default_rng(1).standard_normal(SR_HI * 4) * 1e-4
    listen(held(hiss), tmp_path / "out", engrave=False, offline=True, log=lambda m: None)

    def refuse(c):
        raise ValueError(f"non-JSON constant {c}")
    rec = json.loads((tmp_path / "out" / "record.json").read_text(), parse_constant=refuse)
    assert rec["loudness"]["integrated_lufs"] is None or np.isfinite(rec["loudness"]["integrated_lufs"])


def test_strict_maps_non_finite_numbers_to_null():
    assert _strict({"a": float("-inf"), "b": [np.float32("nan"), 1.5], "c": np.int64(3)}) == {"a": None, "b": [None, 1.5], "c": 3}


def test_cli_says_plainly_when_the_file_is_missing(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["listen", "/nonexistent/song.flac"])
    assert "no such file" in str(e.value)


def test_one_version():
    assert 'dynamic = ["version"]' in (Path(__file__).parents[1] / "pyproject.toml").read_text()
    assert __version__.count(".") == 2


def test_a_listen_ends_with_what_it_heard_on_screen(tmp_path, capsys):
    import soundfile as sf
    from test_synthetic import song
    p = tmp_path / "s.wav"
    sf.write(p, song(loops=2).T, SR_HI)
    cli.main(["listen", str(p), "-o", str(tmp_path / "out"), "--offline", "--no-score"])
    out = capsys.readouterr().out
    assert "BPM" in out and "what each part is" in out and "no model listened" in out


def test_zoom_listens_again_closer(tmp_path, capsys):
    import soundfile as sf
    from test_synthetic import song
    p = tmp_path / "s.wav"
    sf.write(p, song(loops=2).T, SR_HI)
    cli.main(["listen", str(p), "-o", str(tmp_path / "rec"), "--offline", "--no-score"])
    capsys.readouterr()
    cli.main(["zoom", str(tmp_path / "rec"), "--bars", "2-3", "--no-score"])
    out = capsys.readouterr().out
    assert "bars 2–3, closer" in out and "chords by beat" in out and "The spectrum here" in out
    z = json.loads((tmp_path / "rec" / "zoom" / "bars-2-3" / "zoom.json").read_text())
    assert z["bars"] == [2, 3] and z["spectrum_peaks"]["mix"]
    with pytest.raises(SystemExit):
        cli.main(["zoom", str(tmp_path / "rec"), "--bars", "999"])
