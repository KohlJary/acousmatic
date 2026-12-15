# Reading an 808 kick's settings

`acousmatic/drum808.py`, calibrated on Michael Fischer's TR-808 set (1994): 25 bass drums
sampled from a real TR-808 at Tone and Decay positions 0, 2.5, 5, 7.5 and 10 (the set
isn't in this repository).

Stock samples, leave-one-out (each read with a calibration that never saw it):
- Decay: mean error 0.08 knob units; Tone: 0.38; 2 of 25 off by more than one step.

525 processed variants (each stock kick re-pitched -7 to +7 semitones the way a sampler
does it, and saturated at three drives):
- Decay (correcting for sampler re-pitching): within one knob step 96%, mean error 0.25.
- Re-tuning, on kicks long enough to ring: mean error 0.31 semitones, within 0.5 st 78%.
- Tone: within one step only 35% (39% without saturation). The click measure doesn't yet
  survive re-pitching; next on the list. Under heavy saturation Tone is withheld, not guessed.

## Analysis by synthesis (0.1.5)

`drum808.fit` now reads a kick by making one: a model 808 bass drum (a damped sine near
51 Hz, the trigger's pitch bend and click; how long each Decay position rings and how much
click each Tone position lets through are taken from the real unit's samples above), then
a sampler's re-pitching, tanh saturation and the sample's own length. A coordinate search
over the panel and the processing finds the rendering closest to the kick (envelope, the
attack's spectrum, the body's spectrum), about 150 renders and a second per kick.

`bench/drum808_synth.py`, 60 kicks rendered at random settings anywhere on the knobs, then
re-pitched -7 to +7 semitones by polyphase resampling, a third saturated with arctan, about
a third trimmed with a fade, a little noise (2026-12-14):

```
60 kicks, 1.0 s each
Decay: mean error 0.14 knob units; within one knob unit 100%
Tone: mean error 0.39; within one unit 92% (unsaturated 92%, mean 0.35)
Re-tuning: mean error 0.05 semitones; within 0.5 st 100%
Saturated or not, said right: 97%
Accent (0-1): mean error 0.16; within 0.25 83%
Fit called close: 100%
```

Tone went from 35% within one step (the direct read, under re-pitching) to 92%: the search
re-pitches its candidates, so the click is compared where the re-pitching moved it. These
kicks come from the model, so this checks the search, not the model; the same run on the
real unit's 25 kicks and their re-pitched variants is next, then Kohl's 50.
