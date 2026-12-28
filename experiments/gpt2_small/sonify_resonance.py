"""Hear the five prompt traces from 04_readout_confidence.py.

From the repository root, with Python 3.10+ and no model weights:

    python -m pip install 'music>=2.5,<3'
    python experiments/gpt2_small/sonify_resonance.py listening

Use a new directory. Compare the last two seconds of Semantic.wav and
Syntactic.wav. In the first the beating stops, in the second it continues
at about three beats per second even though the readout has settled.

One second separates *saved snapshots*. For example, iterations 2 to 3
and 250 to 500 occupy the same time. The transitions interpolate between
observations and the last observation is held for two seconds.
"""

import argparse
import json
from pathlib import Path

import music
import numpy as np
from music.core.synths.frequency_path import bandlimited_frequency_path

DATA = Path(__file__).parent / "output_confidence" / "confidence_results.json"
RATE = 24000
FUNDAMENTAL = 220


def sonify(trace, uniform_entropy):
    """Map last-position motion to beating and readout entropy to brightness."""
    t = np.arange((len(trace) + 1) * RATE) / RATE
    snapshots = np.arange(len(trace))

    # Each stored cosine compares consecutive iterations, even when the
    # previous iteration was not itself saved. Iteration 0 starts at unison.
    cosine = np.interp(t, snapshots, [s["cos_sim_last"] for s in trace])
    gap_hz = 10 * (1 - np.clip(cosine, -1, 1))
    entropy = np.interp(t, snapshots, [s["entropy_nats"] for s in trace])
    brightness = np.clip(entropy / uniform_entropy, 0, 1)

    carrier = music.bandlimited_note(FUNDAMENTAL, number_of_samples=t.size,
                                     sample_rate=RATE)
    partner = bandlimited_frequency_path(FUNDAMENTAL + gap_hz, waveform="sine",
                                         sample_rate=RATE)
    third = music.bandlimited_note(3 * FUNDAMENTAL, number_of_samples=t.size,
                                   sample_rate=RATE)
    # Unequal gains prevent cancellation if the voices settle in antiphase.
    return 0.2 * (carrier + 0.55 * partner + brightness * third)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path, help="new directory for the WAVs")
    args = parser.parse_args()
    data = json.loads(DATA.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True)
    for name in ("Lucier", "Semantic", "Syntactic", "Nonsense", "Imperative"):
        trace = data["prompts"][name]["trace"]
        audio = sonify(trace, data["meta"]["uniform_entropy_nats"])
        path = args.output / f"{name}.wav"
        music.write_wav_mono(audio, str(path), sample_rate=RATE,
                             fades_ms=(20, 50), normalize=False)
        print(path, "iterations at successive seconds",
              [s["iteration"] for s in trace])


if __name__ == "__main__":
    main()
