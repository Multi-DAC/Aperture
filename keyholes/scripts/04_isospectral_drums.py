"""Experiment 04: Isospectral Drums (Two 6-Vertex Graphs That Sing the Same Chord).

Compares the smallest pair of connected, non-isomorphic graphs with identical
combinatorial Laplacian spectra L = D - A (found by exhaustive search at n = 6):
  - Drum A: degrees (2, 2, 2, 2, 2, 4) — no leaves, one degree-4 hub.
  - Drum B: degrees (1, 2, 2, 3, 3, 3) — one dangling leaf (deg 1), max deg 3.

Both share the exact Laplacian eigenvalues {0, 3 - sqrt(5), 2, 3, 3, 3 + sqrt(5)}.

Demonstrates two keyholes:
  - Part A (Global Spectrum Keyhole): exciting all normal modes equally produces
    mathematically identical chords (max waveform diff < 1e-14). You cannot
    hear the shape of the graph from its eigenvalues alone.
  - Part B (Local Vertex-Strike Keyhole): striking each vertex v in turn
    (sorted by degree, panned L -> R) excites the same 5 frequencies weighted by
    local mode intensity |e_k(v)|^2. Drum A finishes on a bright deg-4 hub
    (68.5% high mode), while Drum B opens on a deep deg-1 leaf (68.5% low mode).
"""
from __future__ import annotations

import math
import os
import wave
import numpy as np


SAMPLE_RATE = 44100
BASE_FREQ_HZ = 240.0  # f_k = BASE_FREQ_HZ * sqrt(lambda_k)


def laplacian_spectrum(n: int, edges: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    A = np.zeros((n, n), dtype=np.float64)
    for u, v in edges:
        A[u, v] = A[v, u] = 1.0
    deg = A.sum(axis=1).astype(int)
    L = np.diag(deg.astype(np.float64)) - A
    evals, evecs = np.linalg.eigh(L)
    return deg, evals, evecs


def render_pluck(
    freqs: np.ndarray,
    weights: np.ndarray,
    duration_s: float,
    decay_s: float,
) -> np.ndarray:
    t = np.arange(int(duration_s * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    # Smooth 4 ms hammer attack + exponential modal decay
    attack = np.minimum(1.0, t / 0.004)
    fade_out_n = int(0.03 * SAMPLE_RATE)
    env_tail = np.ones_like(t)
    env_tail[-fade_out_n:] = np.linspace(1.0, 0.0, fade_out_n)

    sig = np.zeros_like(t)
    for f, w in zip(freqs, weights):
        if f <= 0.0 or w <= 1e-12:
            continue
        # Slightly faster damping on higher partials for a natural struck-bar decay
        tau = decay_s / (1.0 + 0.15 * (f / BASE_FREQ_HZ))
        sig += w * np.sin(2.0 * math.pi * f * t) * np.exp(-t / tau)
    return sig * attack * env_tail


def main() -> None:
    out_dir = os.path.dirname(__file__)
    wav_path = os.path.join(out_dir, "04_isospectral_drums.wav")

    drum_a_edges = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 4), (1, 5), (2, 3)]
    drum_b_edges = [(0, 2), (0, 4), (0, 5), (1, 2), (1, 4), (1, 5), (2, 3)]

    deg_a, ev_a, V_a = laplacian_spectrum(6, drum_a_edges)
    deg_b, ev_b, V_b = laplacian_spectrum(6, drum_b_edges)
    spec_diff = float(np.max(np.abs(ev_a - ev_b)))

    # Nonzero modes (index 1..5)
    freqs_a = BASE_FREQ_HZ * np.sqrt(np.maximum(ev_a[1:], 0.0))
    freqs_b = BASE_FREQ_HZ * np.sqrt(np.maximum(ev_b[1:], 0.0))

    print("=== Experiment 04: Isospectral 6-Vertex Drums ===")
    print(f"Spectrum max |lambda_A - lambda_B| = {spec_diff:.2e}")
    print(f"Shared eigenvalues : {np.round(ev_a, 6)}")
    print(f"Mode frequencies Hz: {np.round(freqs_a, 2)}")
    print(f"Drum A degrees     : {tuple(sorted(int(d) for d in deg_a))}")
    print(f"Drum B degrees     : {tuple(sorted(int(d) for d in deg_b))}")

    short_gap = np.zeros(int(0.35 * SAMPLE_RATE))
    section_gap = np.zeros(int(0.85 * SAMPLE_RATE))
    left_all: list[np.ndarray] = []
    right_all: list[np.ndarray] = []

    # Part A: Global Spectrum Keyhole (equal excitation of all 5 nonzero modes)
    w_global = np.ones(5, dtype=np.float64) / 5.0
    chord_a = render_pluck(freqs_a, w_global, duration_s=3.2, decay_s=1.35)
    chord_b = render_pluck(freqs_b, w_global, duration_s=3.2, decay_s=1.35)
    print(f"\nPart A (Global chord) max waveform diff = {np.max(np.abs(chord_a - chord_b)):.2e}")

    for idx, ch in enumerate((chord_a, chord_b)):
        left_all.append(ch)
        right_all.append(ch)
        if idx == 0:
            left_all.append(short_gap)
            right_all.append(short_gap)

    left_all.append(section_gap)
    right_all.append(section_gap)

    # Part B: Local Vertex-Strike Keyhole (vertices sorted by degree, panned L -> R)
    print("\nPart B (Local vertex strikes, sorted by degree):")
    pans = np.linspace(0.85, 0.15, 6)  # L weight; R weight is 1 - pan
    for label, deg, V, freqs in [
        ("Drum A", deg_a, V_a, freqs_a),
        ("Drum B", deg_b, V_b, freqs_b),
    ]:
        order = np.argsort(deg, kind="stable")
        print(f"  {label}:")
        for step, v in enumerate(order):
            # Local amplitude weights on nonzero modes: |e_k(v)|^2 (sum = 5/6)
            w_loc = V[v, 1:] ** 2
            # Scale up by 1.2 so loudness matches global chord cleanly
            pluck = render_pluck(freqs, 1.2 * w_loc, duration_s=0.95, decay_s=0.45)
            pan_l = float(pans[step])
            pan_r = 1.0 - pan_l
            left_all.append(pan_l * pluck)
            right_all.append(pan_r * pluck)
            print(
                f"    v={v} (deg={deg[v]}): low_w={w_loc[0]:.4f}, "
                f"mid2_w={w_loc[1]:.4f}, mid3_w={w_loc[2]+w_loc[3]:.4f}, high_w={w_loc[4]:.4f}"
            )
        if label == "Drum A":
            left_all.append(short_gap)
            right_all.append(short_gap)

    stereo = np.stack([np.concatenate(left_all), np.concatenate(right_all)], axis=1)
    peak = float(np.max(np.abs(stereo)))
    stereo = (stereo / max(peak, 1e-9) * 0.85 * 32767.0).astype(np.int16)

    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(stereo.tobytes())

    print(f"\nWrote {wav_path} ({len(stereo) / SAMPLE_RATE:.2f}s stereo, 44.1 kHz)")


if __name__ == "__main__":
    main()
