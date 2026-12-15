"""The 808 fit reads back settings from kicks made at known settings."""
import numpy as np
from scipy.signal import resample_poly

from acousmatic import cli, drum808 as D


def test_render_is_deterministic_and_normalised():
    a, b = D.render(5, 5), D.render(5, 5)
    assert np.array_equal(a, b) and abs(np.abs(a).max() - 1) < 1e-9


def test_fit_reads_decay_tone_and_retuning():
    y = D.render(decay=7.5, tone=2.5, accent=0.5)
    y = resample_poly(y, 100, 119)   # up 3 semitones the way a sampler does it (119/100 ~ 2^(3/12))
    f = D.fit(y, D.MODEL_SR)
    assert abs(f["decay"] - 7.5) <= 1.0
    assert abs(f["tone"] - 2.5) <= 1.0
    assert abs(f["retuned_semitones"] - 3.0) <= 0.5
    assert f["fit"] == "close"
    assert any("re-tuned" in d for d in f["departures"])


def test_saturation_is_noticed():
    y = np.arctan(5 * D.render(decay=5, tone=5)) / np.arctan(5)
    f = D.fit(y, D.MODEL_SR)
    assert f["drive"] >= 1.0 and any("saturated" in d for d in f["departures"])


def test_cli_renders_then_reads(tmp_path, capsys):
    p = tmp_path / "k.wav"
    cli.main(["808", "--render", str(p), "--decay", "2.5", "--tone", "7.5"])
    cli.main(["808", str(p)])
    out = capsys.readouterr().out
    assert "Decay 2.5" in out and "fit: close" in out
