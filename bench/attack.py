"""Measure the rhythm part's attack pattern (acousmatic/attack.py) on songs released as multitracks.

Truth is the same detector run on the isolated guitar tracks; the estimate is it run on the
mix's `other` stem. Both use one grid (the record's own, from the mix), so the score is what
the mix and the separation cost, the way bench/multitrack.py scores drums. It doesn't measure
whether "muted" is a palm mute: the multitracks carry no such labels.

Usage: python bench/attack.py bench/letting_you.json [more songs]
Songs name their guitar tracks under "guitar" (see bench/*.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import mir_eval
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from acousmatic import attack, audio, rhythm, stems  # noqa: E402
from acousmatic.audio import SR  # noqa: E402
from multitrack import _expand, load_stems  # noqa: E402


def run(cfg):
    cfg = _expand(cfg)
    d = Path(cfg["dir"])
    files = sorted(p.name for p in d.iterdir() if p.suffix.lower() == ".flac")
    mix_hi = load_stems(d, files)
    peak = max(float(np.abs(mix_hi).max()), 1.0)
    mix_hi = mix_hi / peak
    st = stems.separate(mix_hi)
    gt = librosa.resample(load_stems(d, cfg["guitar"]) / peak, orig_sr=audio.SR_HI, target_sr=SR, res_type="soxr_hq")
    gt = (gt[0] + gt[1]) / 2
    rh = rhythm.analyse(st.mid, st.drums)
    grid = rhythm.grid(rh)
    ref = attack.rhythm_part(gt, grid)
    est = attack.rhythm_part(st.other, grid)
    out = {"song": cfg["name"], "guitar_tracks": cfg["guitar"], "tempo": rh.tempo}
    if not ref or not est:
        out["note"] = "nothing to judge (a part too quiet)"
        return out
    tr, te = grid[np.array(ref["hits"], dtype=int)], grid[np.array(est["hits"], dtype=int)]
    f, p, r = mir_eval.onset.f_measure(tr, te, window=0.05)
    both = sorted(set(ref["hits"]) & set(est["hits"]))
    rm, em = set(ref["muted"]), set(est["muted"])
    agree = sum((g in rm) == (g in em) for g in both)
    out.update({
        "hits": {"f": round(float(f), 3), "p": round(float(p), 3), "r": round(float(r), 3),
                 "ref": len(tr), "est": len(te)},
        "muted": {"agree_on_shared_hits": round(agree / len(both), 3) if both else None, "shared_hits": len(both),
                  # agreement is mostly "both ringing" when little is muted; these say how the muted ones fare
                  "muted_ref_on_shared": len(rm & set(both)), "muted_est_on_shared": len(em & set(both)),
                  "muted_both": len(rm & em & set(both)),
                  "share_ref": round(len(rm) / max(1, len(ref["hits"])), 3),
                  "share_est": round(len(em) / max(1, len(est["hits"])), 3)},
    })
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("song", nargs="+")
    for s in ap.parse_args().song:
        print(json.dumps(run(json.load(open(s))), indent=1))
        sys.stdout.flush()
