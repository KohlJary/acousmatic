# Results

Measured by `bench/multitrack.py` on Nine Inch Nails, *The Slip* (multitracks released under CC BY-NC-SA 3.0; audio not in this repository). The mix is the sum of the stems. Tempo, beats, bars and sections are judged against each song's tempo/marker file; stems against the isolated tracks; drum hits and notes against the same detectors run on the isolated tracks (so they measure what the mix and separation cost). F is F-measure (0-1). Beats are judged at the octave chosen (double time counts).

| | NIN - Discipline | NIN - Letting You |
|---|---|---|
| tempo (true) | 122.1 (122.0) | 182.1 (91.0) |
| beats F | 0.988 | 0.975 |
| downbeats F | 0.984 | 0.667 |
| section boundaries F (±3 s) | 0.462 | 0.611 |
| drums kick F (±50 ms) | 0.716 | 0.688 |
| drums snare F (±50 ms) | 0.572 | 0.403 |
| drums hat F (±50 ms) | 0.861 | 0.671 |
| lead notes F (onset ±100 ms, ±50 cents) | 0.264 | 0.082 |
| bass notes F | 0.173 | 0.255 |
| stem SNR dB lead / bass / drums | 0.27 / -2.07 / 0.93 | -0.31 / -3.38 / 1.65 |

Letting You is tracked at double time (182.1 against 91), so its bars are half bars and downbeat F is capped near 0.67.

Chords have no ground truth here (the multitracks carry no chord charts). Each chord in a record carries how well it fits its template, and the record says what share of the song's harmony read clearly; on dense, distorted rock that share can be low.

Where it stands: time (tempo, beats, bars) and drums are usable; form is fair; bass lines are rough; the lead (vocal) line and the stems themselves are the weak part, as expected for DSP separation on a dense mix. 0 dB SNR means a stem carries as much of the rest of the mix as of its own part.

## Live ears against the full listen

Measured by `bench/live.py`: the live ears hear the file once, in order (run as fast as it decodes; the same code as real time), and are compared with the full listen of the same file. The full listen isn't ground truth for chords, so this measures what hearing the song once, in order, gives up. Chord agreement is per second.

| | NIN - Discipline | NIN - Letting You |
|---|---|---|
| key, full / live | Eb minor / Eb minor | Bb minor / C# major (relative major) |
| tempo, full / live | 122.2 / 122.3 | 182.3 / 182.7 (both double time; true 91) |
| chord root agrees | 0.691 | 0.632 |
| exact chord agrees | 0.355 | 0.417 |
| seconds compared | 259 | 228 |

The live tempo used to come from an 8-second beat tracker that leaned on librosa's 120 BPM prior, and said 123 for both songs; it's now judged the full listen's way, on the onset envelope heard so far. The live ears run at about 2.5x real time on one desktop CPU (Ryzen 7 5800X): `acousmatic live --file <mix> --fast` on the summed *Discipline* stems heard 309 s in 120 s (2.57x), 2026-11-22.

## What each instrument is (synthetic)

`bench/instruments_synth.py`, 2026-12-14: ten synthetic songs through the full listen (separation, then the instrument reads on the stems), five programmed (808 kick, clap, closed hats on a strict grid, a sung lead) and five played (kit kick, snare, open hats, 12 ms timing spread, 2.5 dB level spread, a spoken lead), at 78 to 144 BPM.

```
kick: 10/10
snare: 10/10
hats: 9/10
drums_feel: 10/10
lead: 10/10
```

The one miss: open hats on 8ths at 144 BPM are cut off by the next hit before they've rung long enough to call open. Synthetic parts are cleaner than records, so this checks the measurements and thresholds, not real mixes. Still to check: labelled kits and the multitrack stems; piano against synth (string inharmonicity) isn't measured yet.

## The rhythm part's attack pattern

`bench/attack.py`, 2026-12-15, on two songs from *The Slip*: where the guitars strike (`acousmatic/attack.py`), heard on the mix's `other` stem, against the same detector on the isolated guitar tracks (Letting You: Gtrs and Gtr2; Discipline: Riff and Vostok Riff), on one grid. Window 50 ms.

| Song | Strikes F | P | R | Strikes (guitars / other stem) |
|---|---|---|---|---|
| Letting You | 0.70 | 0.64 | 0.77 | 1663 / 2007 |
| Discipline | 0.73 | 0.68 | 0.79 | 1487 / 1725 |

About a third of what it hears on the other stem isn't the guitars: synths and keys strike there too, and the drums leak in. Raising the onset threshold doesn't fix that (at 0.45, precision only reaches 0.72-0.74 and recall falls to 0.25), so records use 0.12, the best F. On a dense, distorted mix (*Papercut*) it marks nearly every 16th in the verses; read it as where the rhythm part is busy, not as a transcription.

Muted against ringing isn't benchmarked, and records don't make the call. These two songs hardly palm-mute (about 1% of the isolated guitars' strikes fall faster than 12 dB per 120 ms), and of those, the call on the mix matched none: 0 of 24 strikes the mix and the guitars shared. Records keep each strike's measured fall instead. On synthetic distorted chords (`tests/test_attack.py`) the call is right on every strike it finds; what it misses there is a chug struck while the chord before it still rings at the same level, which barely changes the band's energy. A benchmark needs palm-muted material with the guitars on their own track.

### Which strike a chord changes on: not heard, kept out of records

`bench/attack.py`, 2026-12-20, same two songs. The changes are the mix's own per-beat chord changes (bass + other, as records use). For each, `attack.changes_on` looks at the strikes from a beat before to a 16th after and takes the first whose sound, up to the next strike, matches the new chord's template better than the old one's. "Truth" is that on the isolated guitars and their strikes; the estimate is the mix's other stem and its strikes.

| Song | Changes | Carried by a guitar strike | Mix picks the same strike | Within a 16th | Guitars "pushed" | Mix "pushed" |
|---|---|---|---|---|---|---|
| Letting You | 7 | 6 | 0.67 | 0.83 | 6 of 6 | 7 of 7 |
| Discipline | 88 | 64 | 0.31 | 0.64 | 57 of 64 | 87 of 87 |

Neither column is a measurement of the music. On Letting You, a lookback of 4, 2 or 1 16ths gives pushes of about 4, 2 or 1, on the guitars and the mix alike: the rule takes the earliest strike in the window. Taking the strike with the biggest jump toward the new chord (after the strike against before it) mostly follows the window too, and there the guitars and the mix disagree on 5 of 6 changes. Between strikes a 16th apart at 182 bpm there are about four chroma frames, too few to tell two chords that share most of their notes (Letting You's chords come out as maj7s and m7s around D, Bb and Ab). The "truth" here is the same method on cleaner audio, not labeled change times, so even agreement wouldn't have shown it was right. A real benchmark needs change times someone marked by ear, or the guitar parts as MIDI.

