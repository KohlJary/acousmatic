"""What each instrument is, through the full listen, on synthetic songs with known parts.

Two kinds of song at several tempos: a programmed one (808 kick, clap, closed hats on a
strict grid, a sung lead) and a played one (kit kick, snare, open hats, 12 ms of timing
spread and 2.5 dB of level spread, a spoken lead). Mixed, then heard through the whole
pipeline: separation, then the instrument reads on the stems. Synthetic parts are cleaner
than records; this checks the measurements and their thresholds, not real mixes.

python bench/instruments_synth.py
"""
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))
import synth_kits as K  # noqa: E402
from acousmatic.audio import SR, SR_HI  # noqa: E402
from acousmatic.listen import listen  # noqa: E402

TRUTH = {"programmed": {"kick": "808", "snare": "clap", "hats": "closed hats (", "drums_feel": "programmed", "lead": "held notes"},
         "played": {"kick": "drumkit", "snare": "snare", "hats": "open", "drums_feel": "played", "lead": "spoken"}}
hits = {p: [0, 0] for p in TRUTH["played"]}
with tempfile.TemporaryDirectory() as td:
    for kind in TRUTH:
        for bpm in (78, 96, 112, 128, 144):
            if kind == "programmed":
                d = K.pattern(K.kick_808(), K.clap_hit(), lambda: K.hat(False), bpm=bpm, bars=12)
                v = K.sung(len(d) / SR)
            else:
                d = K.pattern(K.kit_kick(), K.snare_hit(), lambda: K.hat(True), bpm=bpm, bars=12, jitter_ms=12, vel_sd_db=2.5)
                v = K.spoken(len(d) / SR)
            n = min(len(d), len(v))
            y = librosa.resample(0.6 * d[:n] + 1.2 * v[:n], orig_sr=SR, target_sr=SR_HI) * 0.5
            p = Path(td) / f"{kind}{bpm}.wav"
            sf.write(p, np.vstack([y, y]).T, SR_HI)
            r = listen(p, Path(td) / f"o{kind}{bpm}", engrave=False, offline=True, log=lambda m: None)
            got = r["instruments"]
            line = []
            for part, want in TRUTH[kind].items():
                k = got.get(part, {}).get("kind", "(nothing)")
                ok = k.startswith(want)
                hits[part][0] += ok
                hits[part][1] += 1
                line.append(f"{part}={'ok' if ok else k}")
            print(kind, bpm, " ".join(line), flush=True)
print()
for part, (a, b) in hits.items():
    print(f"{part}: {a}/{b}")
