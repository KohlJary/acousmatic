"""Records say where their audio came from and what shape it was in."""
import subprocess

import numpy as np
import pytest
import soundfile as sf

from acousmatic import audio, quality


@pytest.fixture(scope="module")
def pink(tmp_path_factory):
    d = tmp_path_factory.mktemp("q")
    rng = np.random.default_rng(0)
    n = 44100 * 8
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / 44100)
    y = np.fft.irfft(X / np.sqrt(np.maximum(f, 20)), n)
    y = 0.3 * y / np.abs(y).max()
    p = d / "pink.wav"
    sf.write(p, np.vstack([y, y]).T, 44100)
    return d, p


def read(p):
    sp = quality.Spectrum()
    sp.feed(audio.decode(p))
    return quality.assess(sp.read(), quality.probe(p))


def test_uncompressed_has_no_wall(pink):
    q = read(pink[1])
    assert q["brickwall"] is False and q["lossless_codec"] and not q["lowered_confidence"]


def test_a_128k_mp3_shows_its_wall_and_a_transcode_is_caught(pink):
    d, p = pink
    mp3, flac = d / "p.mp3", d / "p.flac"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-c:a", "libmp3lame", "-b:a", "128k", str(mp3)])
    if r.returncode != 0:
        pytest.skip("ffmpeg without an MP3 encoder")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-c:a", "flac", str(flac)], check=True)
    q = read(mp3)
    assert q["brickwall"] and 15000 <= q["bandwidth_hz"] <= 17500 and q["lowered_confidence"]
    t = read(flac)
    assert t.get("transcoded") and "transcode" in quality.summary(t)


def test_live_record_says_how_it_was_heard(pink, tmp_path):
    from acousmatic.live import listen_live
    rec = listen_live("file", tmp_path / "live", path=str(pink[1]), realtime=False, log=lambda m: None)
    assert "real speed" in rec["heard"] and rec["source_quality"]["brickwall"] is False
    assert "Source:" in (tmp_path / "live" / "live.md").read_text()
