#!/usr/bin/env python3
"""Original synth-pad score for Astra's Sigil, synthesized from scratch.

A dreamy four-chord pad (Am9 - Fmaj7 - Cmaj7 - G6) with detuned sine voices,
a soft pentatonic arpeggio and a high shimmer — all generated with numpy and
written as 16-bit stereo WAV with the standard library only. No samples,
no loops, no borrowed music.
"""
import math
import os
import wave

import numpy as np

SR = 44100
DURATION = 30.0
HERE = os.path.dirname(os.path.abspath(__file__))

# Frequencies (Hz) for the four chords, each lasting 7.5 s.
CHORDS = [
    [110.00, 130.81, 164.81, 246.94, 329.63],   # Am9
    [87.31, 110.00, 130.81, 164.81, 220.00],   # Fmaj7
    [130.81, 164.81, 196.00, 246.94, 329.63],  # Cmaj7
    [98.00, 123.47, 146.83, 164.81, 246.94],   # G6
]
# Gentle pentatonic arpeggio notes, one every 0.375 s.
ARP = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00, 783.99, 659.25,
       523.25, 587.33, 659.25, 783.99, 659.25, 587.33, 523.25, 440.00]


def build():
    n = int(SR * DURATION)
    t = np.arange(n, dtype=np.float64) / SR
    mix = np.zeros(n, dtype=np.float64)

    # Pad: sum the voices of the chord active at each moment.
    for ci, chord in enumerate(CHORDS):
        start = int(ci * 7.5 * SR)
        end = min(n, int((ci + 1) * 7.5 * SR) + int(1.5 * SR))
        seg = np.arange(start, end, dtype=np.float64) / SR
        chord_t = seg - ci * 7.5
        env = np.minimum(1.0, chord_t / 1.2) * np.minimum(
            1.0, np.maximum(0.0, (7.5 - chord_t) / 1.5))
        env = env * env
        voice = np.zeros(end - start, dtype=np.float64)
        for freq in chord:
            # Two detuned sines plus a soft octave above each note.
            voice += env * 0.16 * (
                np.sin(2 * math.pi * freq * 1.0015 * seg)
                + np.sin(2 * math.pi * freq * 0.9985 * seg)
                + 0.35 * np.sin(2 * math.pi * freq * 2.0 * seg))
        # A warm low root under each chord.
        root = chord[0] / 2
        voice += env * 0.20 * np.sin(2 * math.pi * root * seg)
        mix[start:end] += voice

    # Arpeggio plucks, panned gently left and right in turns.
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    step = 0.375
    for k, freq in enumerate(ARP * 5):
        onset = 1.0 + k * step
        if onset >= DURATION - 1.0:
            break
        s = int(onset * SR)
        e = min(n, s + int(1.4 * SR))
        dt = np.arange(e - s, dtype=np.float64) / SR
        env = np.exp(-dt * 3.2)
        note = env * (np.sin(2 * math.pi * freq * dt)
                      + 0.3 * np.sin(2 * math.pi * freq * 2 * dt)) * 0.22
        if k % 2 == 0:
            left[s:e] += note
        else:
            right[s:e] += note

    # High shimmer: a slow-tremolo sine an octave above the pad's top note.
    shimmer = 0.05 * np.sin(2 * math.pi * 1318.5 * t) \
        * (0.6 + 0.4 * np.sin(2 * math.pi * 0.25 * t))

    # Overall fade in / out so the clip starts and ends cleanly.
    fade = np.minimum(1.0, t / 1.5) * np.minimum(1.0, (DURATION - t) / 2.0)
    mono = (mix + shimmer) * fade
    stereo = np.stack([mono + left * fade, mono + right * fade], axis=1)

    peak = np.max(np.abs(stereo))
    stereo = (stereo / peak * 0.85 * 32767).astype(np.int16)
    path = os.path.join(HERE, "audio.wav")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(stereo.tobytes())
    print("wrote", path, f"({DURATION}s, peak normalized)")


if __name__ == "__main__":
    build()
