"""Experiment 02: Chiral 3-Ring (Pairwise-Blind Handedness).

Three coupled oscillators (theta_1, theta_2, theta_3) around a ring with
coupling frustration alpha:
  1. Left-to-Right splay (+2*pi/3): sweeps 1 -> 2 -> 3 (L -> C -> R).
  2. Right-to-Left splay (-2*pi/3): sweeps 3 -> 2 -> 1 (R -> C -> L).
  3. Zero-frustration lock (alpha = 0): collapses to in-phase unison.

Demonstrates a 3-point null space:
  - Single-oscillator statistics and pairwise unsigned phase distances
    |wrap(theta_i - theta_j)| cannot distinguish Movement 1 from Movement 2.
  - Only the oriented 3-cycle circulation chi_3 (or stereo panning across
    L -> C -> R) separates the two handednesses.
"""
from __future__ import annotations

import math
import os
import wave
import numpy as np


SAMPLE_RATE = 44100


def wrap_pi(angle: np.ndarray) -> np.ndarray:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def simulate_ring(
    duration_s: float,
    alpha: float,
    init_phases: tuple[float, float, float],
    seed: int,
    f_cycle: float = 2.6,
    k_couple: float = 4.0,
    noise_sigma: float = 0.35,
    dt_ctrl: float = 0.002,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate a 3-oscillator Kuramoto-Sakaguchi ring and render stereo audio."""
    rng = np.random.default_rng(seed)
    w0 = 2.0 * math.pi * f_cycle
    n_steps = int(duration_s / dt_ctrl)
    th = np.zeros((n_steps, 3), dtype=np.float64)
    th[0] = np.array(init_phases, dtype=np.float64)
    sqrt_dt = math.sqrt(dt_ctrl)

    for i in range(1, n_steps):
        cur = th[i - 1]
        # Asymmetric directed ring coupling with frustration alpha
        nxt = np.roll(cur, -1)
        prv = np.roll(cur, 1)
        torque = 0.5 * k_couple * (np.sin(nxt - cur - alpha) + np.sin(prv - cur + alpha))
        dW = rng.normal(0.0, noise_sigma * sqrt_dt, size=3)
        th[i] = cur + (w0 + torque) * dt_ctrl + dW

    # Audio interpolation
    t_ctrl = np.arange(n_steps) * dt_ctrl
    n_audio = int(duration_s * SAMPLE_RATE)
    t_audio = np.arange(n_audio) / SAMPLE_RATE
    th_a = np.column_stack([np.interp(t_audio, t_ctrl, th[:, j]) for j in range(3)])

    # Three harmonic voices in an open fifth stack: D4 (293.66), A4 (440.0), E5 (659.25)
    # Using identical carrier timbre and steady rhythm so panning carries the rotation
    freqs = (293.665, 440.0, 659.255)
    voices = []
    for j, f0 in enumerate(freqs):
        inst_w = np.gradient(th_a[:, j], 1.0 / SAMPLE_RATE)
        c_freq = f0 * (1.0 + 0.015 * (inst_w - w0) / max(w0, 1e-6))
        c_phase = 2.0 * math.pi * np.cumsum(c_freq) / SAMPLE_RATE
        env = 0.12 + 0.88 * (0.5 * (1.0 + np.cos(th_a[:, j]))) ** 2.6
        sig = env * (0.76 * np.sin(c_phase) + 0.18 * np.sin(2.0 * c_phase) + 0.06 * np.sin(3.0 * c_phase))
        voices.append(sig)

    # Spatial pan: voice 0 -> Left (0.85L/0.15R), voice 1 -> Center (0.50L/0.50R), voice 2 -> Right (0.15L/0.85R)
    left = 0.85 * voices[0] + 0.50 * voices[1] + 0.15 * voices[2]
    right = 0.15 * voices[0] + 0.50 * voices[1] + 0.85 * voices[2]

    fade_n = int(0.15 * SAMPLE_RATE)
    fade = np.linspace(0.0, 1.0, fade_n)
    left[:fade_n] *= fade
    right[:fade_n] *= fade
    left[-fade_n:] *= fade[::-1]
    right[-fade_n:] *= fade[::-1]

    return left, right, th


def summarize(th: np.ndarray, dt_ctrl: float = 0.002) -> dict[str, float]:
    # Marginal speed of voice 0
    w_mean_0 = float(np.mean(np.diff(th[:, 0]) / dt_ctrl) / (2.0 * math.pi))
    # Unsigned pairwise phase gaps
    d12 = np.abs(wrap_pi(th[:, 1] - th[:, 0]))
    d23 = np.abs(wrap_pi(th[:, 2] - th[:, 1]))
    d31 = np.abs(wrap_pi(th[:, 0] - th[:, 2]))
    pair_gap_mean = float(np.mean(np.concatenate([d12, d23, d31])))
    pair_gap_std = float(np.std(np.concatenate([d12, d23, d31])))
    # Oriented 3-cycle circulation normalized to [-1, +1] (1 at +-2*pi/3 splay)
    norm = 3.0 * math.sqrt(3.0) / 2.0
    chi3 = (
        np.sin(th[:, 1] - th[:, 0])
        + np.sin(th[:, 2] - th[:, 1])
        + np.sin(th[:, 0] - th[:, 2])
    ) / norm
    return {
        "f0_hz": w_mean_0,
        "pair_gap_mean": pair_gap_mean,
        "pair_gap_std": pair_gap_std,
        "chi3_mean": float(np.mean(chi3)),
        "chi3_std": float(np.std(chi3)),
    }


def main() -> None:
    out_dir = os.path.dirname(__file__)
    wav_path = os.path.join(out_dir, "02_chiral_ring.wav")

    # Splay angle 2*pi/3 gives exact handed traveling waves when alpha = +- 2*pi/3
    splay = 2.0 * math.pi / 3.0
    regimes = [
        ("1. L->C->R wave (alpha = +2pi/3)", 8.0, +splay, (0.0, +splay, -splay), 11),
        ("2. R->C->L wave (alpha = -2pi/3)", 8.0, -splay, (0.0, -splay, +splay), 12),
        ("3. Unfrustrated lock (alpha = 0)", 7.0, 0.0, (0.0, 0.9, -1.1), 13),
    ]

    gap = np.zeros(int(0.6 * SAMPLE_RATE))
    left_all, right_all = [], []

    print("=== Experiment 02: Chiral 3-Ring (2.6 Hz cycle, D4-A4-E5) ===")
    for idx, (label, dur, alpha, init_p, seed) in enumerate(regimes):
        l, r, th = simulate_ring(dur, alpha, init_p, seed=seed)
        st = summarize(th)
        print(
            f"{label:34s} | f0={st['f0_hz']:5.3f} Hz | "
            f"|dtheta|_pair={st['pair_gap_mean']:5.3f}+-{st['pair_gap_std']:4.3f} | "
            f"chi3={st['chi3_mean']:+6.3f}+-{st['chi3_std']:4.3f}"
        )
        left_all.append(l)
        right_all.append(r)
        if idx < len(regimes) - 1:
            left_all.append(gap)
            right_all.append(gap)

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
