"""What each instrument is, on synthetic kits and voices with known answers."""
import numpy as np
import pytest

from acousmatic import instruments as I, notes
from acousmatic.audio import SR, SR_HI

import synth_kits as K


def parts(y):
    tk = I._kicks_only(y, I._hits(y, 30, 150, delta=0.1))
    ts = I._hits(y, 1000, 5000, delta=0.15)
    ts = np.array([t for t in ts if np.min(np.abs(tk - t)) > 0.02])
    th = I._hits(y, 6000, 11000, delta=0.2, min_gap_s=0.05)
    return tk, ts, th


@pytest.fixture(scope="module")
def programmed():
    return K.pattern(K.kick_808(), K.clap_hit(), lambda: K.hat(False))


@pytest.fixture(scope="module")
def played():
    return K.pattern(K.kit_kick(), K.snare_hit(), lambda: K.hat(True), jitter_ms=12, vel_sd_db=2.5)


def test_808_against_a_kit_kick(programmed, played):
    assert I.kick(programmed, programmed, parts(programmed)[0])["kind"].startswith("808")
    assert I.kick(played, played, parts(played)[0])["kind"].startswith("drumkit")


def test_a_held_bass_under_a_kit_kick_is_not_an_808(played):
    t = np.arange(len(played)) / SR
    bass = 0.5 * np.sin(2 * np.pi * 55 * t)          # a synth bass holding A1 throughout
    mix = played + bass
    k = I.kick(played, mix, parts(played)[0])
    assert not k["kind"].startswith("808") and "bass that holds" in k["kind"]


def test_clap_against_snare(programmed, played):
    assert I.snare(programmed, parts(programmed)[1])["kind"].startswith("clap")
    assert I.snare(played, parts(played)[1])["kind"].startswith("snare")


def test_closed_against_open_hats(programmed, played):
    assert I.hats(programmed, parts(programmed)[2])["kind"].startswith("closed hats (")
    assert I.hats(played, parts(played)[2])["kind"].startswith("open")


def test_programmed_against_played(programmed, played):
    tk, ts, th = parts(programmed)
    assert I.feel(programmed, {"kick": tk, "snare": ts, "hats": th}, 100)["kind"].startswith("programmed")
    tk, ts, th = parts(played)
    assert I.feel(played, {"kick": tk, "snare": ts, "hats": th}, 100)["kind"].startswith("played")


@pytest.mark.parametrize("make,word", [(K.sung, "held notes"), (K.spoken, "spoken"), (K.screamed, "screamed")])
def test_voices(make, word):
    y = make()
    tr = {}
    notes.lead_line(y, np.arange(0, 9, 0.15), track=tr)
    assert I.voice(y, tr)["kind"].startswith(word)


def _notes_of(y, step=0.5):
    return [{"start": t, "end": t + step - 0.01} for t in np.arange(0, len(y) / SR - step, step)]


def test_plucked_against_sustained_bass():
    t = np.arange(int(0.5 * SR)) / SR
    pluck = np.tile(np.sin(2 * np.pi * 55 * t) * np.exp(-t / 0.1), 12)
    held = np.tile(np.sin(2 * np.pi * 55 * t) * np.minimum(1, t / 0.01), 12)
    assert I.bass(pluck, _notes_of(pluck))["kind"].startswith("plucked")
    assert I.bass(held, _notes_of(held))["kind"].startswith("sustained")


def test_distorted_against_clean():
    """A guitar-like chord (band-limited saws), clean and through a tanh drive."""
    t = np.arange(SR * 6) / SR
    chord = sum(0.1 * sum(np.sin(2 * np.pi * k * f * t) / k for k in range(1, int(10000 / f)))
                for f in (82.4, 123.5, 164.8))
    assert I.other(chord)["kind"].startswith("clean")
    assert I.other(np.tanh(10 * chord))["kind"].startswith("rough")


def test_a_full_listen_says_what_each_part_is(tmp_path):
    import librosa
    import soundfile as sf
    from acousmatic.listen import listen
    d = K.pattern(K.kick_808(), K.clap_hit(), lambda: K.hat(False), bars=10)
    v = K.sung(len(d) / SR)
    n = min(len(d), len(v))
    y = librosa.resample(0.6 * d[:n] + 1.2 * v[:n], orig_sr=SR, target_sr=SR_HI) * 0.5
    sf.write(tmp_path / "s.wav", np.vstack([y, y]).T, SR_HI)
    r = listen(tmp_path / "s.wav", tmp_path / "out", engrave=False, offline=True, log=lambda m: None)
    inst = r["instruments"]
    assert inst["kick"]["kind"].startswith("808") and inst["snare"]["kind"].startswith("clap")
    assert inst["lead"]["kind"].startswith("held notes")
    assert "What each part is" in (tmp_path / "out" / "record.md").read_text()
