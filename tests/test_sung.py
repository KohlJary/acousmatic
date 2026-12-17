"""sung: a take against the MIDI she wrote, by ear. The singer is a synthetic voice
(a harmonic tone with a little vibrato), so the answers are known."""
import json
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from acousmatic import sung
from acousmatic.audio import SR

BPM = 120
BEAT = 60 / BPM
# two bars of 4/4, half notes then quarters: (midi, beats)
MELODY = [(60, 2), (64, 2), (67, 1), (65, 1), (64, 1), (62, 1)]


def write_midi(path, melody=MELODY, bpm=BPM, num=4):
    import mido
    mf = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=num, denominator=4, time=0))
    for m, beats in melody:
        tr.append(mido.Message("note_on", note=m, velocity=90, time=0))
        tr.append(mido.Message("note_off", note=m, velocity=0, time=int(beats * 480)))
    mf.save(str(path))
    return path


def voice(notes, lead=0.5, tail=0.5, gap=0.04):
    """notes: (midi or None, start s, dur s). A voice with harmonics and vibrato; a short gap
    before each note so onsets are there to hear."""
    end = max(s + d for _, s, d in notes) + lead + tail
    y = np.zeros(int(end * SR))
    for m, s, d in notes:
        if m is None:
            continue
        a, b = int((s + lead + gap) * SR), int((s + lead + d - gap) * SR)
        t = np.arange(b - a) / SR
        f = 440 * 2 ** ((m - 69) / 12) * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t))
        ph = 2 * np.pi * np.cumsum(f) / SR
        tone = sum(0.5 / k * np.sin(k * ph) for k in range(1, 5))
        env = np.minimum(1, np.minimum(t / 0.02, (t[-1] - t) / 0.02 + 1e-9))
        y[a:b] += 0.3 * tone * env
    return y


def as_written(changes=None, shift=0.0):
    out, t = [], 0.0
    for i, (m, beats) in enumerate(MELODY):
        mm, dt = m, 0.0
        if changes and i in changes:
            mm, dt = changes[i]
        out.append((mm, t + shift + dt, beats * BEAT))
        t += beats * BEAT
    return out


@pytest.fixture
def mid(tmp_path):
    return write_midi(tmp_path / "melody.mid")


def test_read_midi_seconds_and_bars(mid):
    notes = sung.read_midi(mid)
    assert [n.midi for n in notes] == [60, 64, 67, 65, 64, 62]
    assert [n.bar for n in notes] == [1, 1, 2, 2, 2, 2]
    assert notes[2].start == pytest.approx(2.0) and notes[2].dur == pytest.approx(0.5)


def test_a_clean_take_has_nothing_to_punch_in(mid):
    res = sung.compare(sung.read_midi(mid), voice(as_written()), offset=0.5)
    assert res["ok"] == 6 and res["punch_in"] == []
    assert all(r["pitch"] == "right" for r in res["notes"])


def test_octave_wrong_note_and_silence_name_their_bar(mid):
    y = voice(as_written({2: (79, 0), 4: (66, 0), 5: (None, 0)}))
    res = sung.compare(sung.read_midi(mid), y, offset=0.5)
    by = {r["n"]: r for r in res["notes"]}
    assert by[3]["pitch"] == "octave up" and by[3]["heard"] == "G5"
    assert by[5]["pitch"] == "2 semitones sharp"
    assert by[6]["verdict"] == "unsung"
    assert by[1]["ok"] and by[2]["ok"] and by[4]["ok"]
    assert [p["bars"] for p in res["punch_in"]] == [[2, 2]]
    why = " ".join(res["punch_in"][0]["why"])
    assert "G4 (note 3): octave up" in why and "D4 (note 6): unsung" in why
    assert res["punch_in"][0]["start"] == pytest.approx(2.5, abs=0.01)


def test_a_late_entry_is_timed(mid):
    y = voice(as_written({1: (64, 0.15)}))
    res = sung.compare(sung.read_midi(mid), y, offset=0.5)
    late = res["notes"][1]
    assert late["pitch"] == "right" and "late" in late["timing"]
    assert late["onset_ms"] == pytest.approx(150, abs=30)
    assert [p["bars"] for p in res["punch_in"]] == [[1, 1]]


def test_the_take_offset_is_found_and_octave_errors_dont_steer_it(mid):
    y = voice(as_written({0: (72, 0), 1: (76, 0)}, shift=0.2), lead=0.0)   # a stem from the project start
    res = sung.compare(sung.read_midi(mid), y)
    assert res["offset"] == pytest.approx(0.24, abs=0.04)   # the synthetic voice starts each note 40 ms in
    assert [r["pitch"] for r in res["notes"][:2]] == ["octave up", "octave up"]
    assert res["ok"] == 4


def test_the_cli(mid, tmp_path):
    wav = tmp_path / "take.wav"
    sf.write(wav, voice(as_written({4: (66, 0)})), SR)
    out = subprocess.run([sys.executable, "-m", "acousmatic.cli", "sung", str(wav), str(mid), "--json"],
                         capture_output=True, text=True)
    if out.returncode and "ffmpeg" in out.stderr:
        pytest.skip("no ffmpeg")
    res = json.loads(out.stdout)
    assert res["ok"] == 5 and res["punch_in"][0]["bars"] == [2, 2]
    md = subprocess.run([sys.executable, "-m", "acousmatic.cli", "sung", str(wav), str(mid)],
                        capture_output=True, text=True).stdout
    assert "## Punch in" in md and "bar 2" in md and "2 semitones sharp" in md
