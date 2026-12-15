"""Where the audio came from and what shape it was in, so a record says how far to trust it.

- What the container says: codec, bitrate, sample rate (ffprobe).
- What the spectrum says: how high the content goes, and whether it stops at a brick
  wall. Lossy encoders (MP3, AAC, Vorbis, Opus) cut the top off at a fixed frequency,
  lower for lower bitrates; a recording that was never encoded rolls off gradually. A
  lossless file with a brick wall at 16 kHz was lossy before it was lossless.
- What that does to the record: above the cutoff there's nothing to measure, so the
  air band and brightness read low.
"""
from __future__ import annotations

import json
import subprocess
from typing import Dict, Optional

import numpy as np

from .audio import SR_HI

LOSSLESS = {"flac", "alac", "wavpack", "ape", "tta", "mlp", "truehd", "shorten"}
N_FFT = 4096


def probe(path) -> Dict:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                              "stream=codec_name,bit_rate,sample_rate,bits_per_raw_sample,channels:format=bit_rate,format_name",
                              "-of", "json", str(path)], capture_output=True, text=True, timeout=30).stdout
        j = json.loads(out)
    except (subprocess.SubprocessError, ValueError, OSError):
        return {}
    st = (j.get("streams") or [{}])[0]
    fmt = j.get("format") or {}
    codec = st.get("codec_name")
    br = st.get("bit_rate") or fmt.get("bit_rate")
    return {"codec": codec, "container": fmt.get("format_name"),
            "bit_rate_kbps": int(int(br) / 1000) if br and str(br).isdigit() else None,
            "sample_rate": int(st["sample_rate"]) if st.get("sample_rate") else None,
            "channels": st.get("channels"),
            "lossless_codec": bool(codec) and (codec in LOSSLESS or codec.startswith("pcm_"))}


class Spectrum:
    """A running long-term power spectrum: numbers only, fed block by block (live) or at once."""

    def __init__(self):
        self.sum = np.zeros(N_FFT // 2 + 1)
        self.n = 0

    def feed(self, stereo_hi: np.ndarray) -> None:
        y = stereo_hi.mean(axis=0) if stereo_hi.ndim > 1 else stereo_hi
        w = np.hanning(N_FFT)
        for i in range(0, len(y) - N_FFT + 1, N_FFT):
            seg = y[i:i + N_FFT]
            if np.max(np.abs(seg)) < 1e-4:     # silence says nothing about bandwidth
                continue
            self.sum += np.abs(np.fft.rfft(seg * w)) ** 2
            self.n += 1

    def read(self) -> Dict:
        if self.n < 8:
            return {"bandwidth_hz": None, "brickwall": None, "note": "too little sound to judge the bandwidth"}
        f = np.fft.rfftfreq(N_FFT, 1 / SR_HI)
        db = 10 * np.log10(self.sum / self.n + 1e-20)
        k = np.ones(9) / 9
        sm = np.convolve(db, k, mode="same")
        ref = float(np.median(sm[(f >= 1000) & (f < 4000)]))
        # a brick wall: above 10 kHz, a fall of 30 dB or more within 600 Hz that doesn't come back
        step = int(round(600 / (SR_HI / N_FFT)))
        # the last kilohertz below Nyquist is left out: resamplers and encoders leave spurs there
        top = int(np.searchsorted(f, min(21000.0, SR_HI / 2 - 1000)))
        cut = None
        for i in np.where(f >= 10000)[0]:
            if i + step >= top:
                break
            if (sm[i] > ref - 70 and sm[i] - sm[i + step] >= 30
                    and np.percentile(sm[i + step:top], 90) < sm[i] - 25):
                cut = i
                break
        if cut is not None:
            # the wall itself: the last bin within 6 dB of the level before the fall
            j = cut
            while j + 1 < len(sm) and sm[j + 1] > sm[cut] - 6:
                j += 1
            bw = float(f[j])
            return {"bandwidth_hz": int(round(bw, -2)), "brickwall": True,
                    "note": f"content stops at a wall at {bw / 1000:.1f} kHz: it was lossy-encoded"
                            + (" at a low bitrate" if bw < 15000 else "")}
        above = np.where(sm[:top] > ref - 70)[0]
        bw = float(f[above[-1]]) if len(above) else 0.0
        return {"bandwidth_hz": int(round(bw, -2)), "brickwall": False,
                "note": (f"content to {bw / 1000:.1f} kHz" if len(above) and above[-1] < top - 1 else
                         f"content all the way up (past {bw / 1000:.0f} kHz)")
                        + " with no brick wall: no sign of lossy encoding"}


def assess(spec: Dict, container: Optional[Dict] = None, how: Optional[str] = None) -> Dict:
    """Put the two together: what this audio was, and which measurements it weakens."""
    out = {**(container or {}), **spec}
    if how:
        out["heard"] = how
    lowered = []
    bw = spec.get("bandwidth_hz")
    if bw and bw < 17000:
        lowered.append("air band (6-20 kHz) and brightness read low: nothing above the cutoff")
    if bw and bw < 12000:
        lowered.append("hats and cymbals are dulled: their reads are less sure")
    if how and "microphone" in how:
        lowered += ["stereo field and width: one place in a room, not the mix",
                    "low end and loudness: the room and the microphone colour them"]
    out["lowered_confidence"] = lowered
    if container and container.get("lossless_codec") and spec.get("brickwall"):
        out["transcoded"] = True
        out["note"] = (spec["note"] + f"; it's in a lossless file ({container['codec']}), so it was lossy "
                       "before it was lossless (a transcode)")
    return out


def summary(q: Dict) -> str:
    """One line for record.md."""
    bits = []
    if q.get("heard"):
        bits.append(q["heard"])
    c = q.get("codec")
    if c:
        s = c.upper() if len(c) <= 5 else c
        if q.get("bit_rate_kbps") and not q.get("lossless_codec"):
            s += f" {q['bit_rate_kbps']} kbps"
        if q.get("sample_rate"):
            s += f", {q['sample_rate'] / 1000:g} kHz"
        bits.append(s)
    if q.get("note"):
        bits.append(q["note"])
    line = "; ".join(bits)
    if q.get("lowered_confidence"):
        line += ". Less sure here: " + "; ".join(q["lowered_confidence"])
    return line
