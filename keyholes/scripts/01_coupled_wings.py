"""Experiment 01: Coupled Wingbeats (Adler / Kuramoto Pair).

Compares three coupling regimes of two detuned phase oscillators:
  1. Uncoupled (K = 0.0): steady phase drift and continuous beating.
  2. Just below lock (K = 0.96 * dw): intermittent phase slips — long
     nearly-locked plateaus punctuated by rapid 2*pi slips.
  3. Locked (K = 1.35 * dw): mutual entrainment at the compromise frequency.

Generates:
  - 01_coupled_wings.wav (stereo: L = theta_1, R = theta_2)
  - Marginal vs. relational summary printed to stdout so we can see what
    single-voice statistics miss that stereo/phase timing reveals.
"""
from __future__ import annotations

import math
import os
import wave
import numpy as np


SAMPLE_RATE = 44100


def simulate_pair(
    duration_s: float,
    f1: float,
    f2: float,
    k_ratio: float,
    phi0: float = 0.35,
    dt_ctrl: float = 0.002,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate slow phase difference psi = phi_1 - phi_2 (Adler equation).

    Carrier frequencies are f_mean +/- (df/2), modulated smoothly by the
    coupling torque K * sin(psi) on a slow envelope/rhythm scale so the
    ear hears both harmonic beating and rhythmic pulse entrainment.
    """
    # Slow rhythm oscillators (wingbeat/pulse rate ~ 3.5 Hz and 4.1 Hz)
    w1 = 2.0 * math.pi * 3.5
    w2 = 2.0 * math.pi * 4.1
    dw = abs(w2 - w1)
    k = k_ratio * dw

    n_steps = int(duration_s / dt_ctrl)
    t_ctrl = np.arange(n_steps) * dt_ctrl
    th1 = np.zeros(n_steps)
    th2 = np.zeros(n_steps)
    th1[0] = 0.0
    th2[0] = phi0

    for i in range(1, n_steps):
        dth1 = w1 + 0.5 * k * math.sin(th2[i - 1] - th1[i - 1])
        dth2 = w2 + 0.5 * k * math.sin(th1[i - 1] - th2[i - 1])
        th1[i] = th1[i - 1] + dth1 * dt_ctrl
        th2[i] = th2[i - 1] + dth2 * dt_ctrl

    # Interpolate to audio sample rate
    n_audio = int(duration_s * SAMPLE_RATE)
    t_audio = np.arange(n_audio) / SAMPLE_RATE
    th1_a = np.interp(t_audio, t_ctrl, th1)
    th2_a = np.interp(t_audio, t_ctrl, th2)

    # Voice 1 (left): warm plucked/bell harmonic voice gated by 0.5*(1 + cos(th1))
    # Voice 2 (right): fifth-related voice gated by 0.5*(1 + cos(th2))
    # Plus subtle pitch bend proportional to instantaneous speed d(th)/dt
    inst_w1 = np.gradient(th1_a, 1.0 / SAMPLE_RATE)
    inst_w2 = np.gradient(th2_a, 1.0 / SAMPLE_RATE)

    # Integrate instantaneous carrier phases for clean FM/pitch continuity
    c1_freq = f1 * (1.0 + 0.03 * (inst_w1 - w1) / max(dw, 1e-6))
    c2_freq = f2 * (1.0 + 0.03 * (inst_w2 - w2) / max(dw, 1e-6))
    c1_phase = 2.0 * math.pi * np.cumsum(c1_freq) / SAMPLE_RATE
    c2_phase = 2.0 * math.pi * np.cumsum(c2_freq) / SAMPLE_RATE

    # Nonlinear pulse shape: sharp wingstroke crest, soft trough
    env1 = 0.18 + 0.82 * (0.5 * (1.0 + np.cos(th1_a))) ** 2.2
    env2 = 0.18 + 0.82 * (0.5 * (1.0 + np.cos(th2_a))) ** 2.2

    sig1 = env1 * (0.72 * np.sin(c1_phase) + 0.20 * np.sin(2 * c1_phase) + 0.08 * np.sin(3 * c1_phase))
    sig2 = env2 * (0.72 * np.sin(c2_phase) + 0.20 * np.sin(2 * c2_phase) + 0.08 * np.sin(3 * c2_phase))

    # Gentle stereo bleed (78% / 22%) so headphones/speakers blend naturally
    left = 0.78 * sig1 + 0.22 * sig2
    right = 0.22 * sig1 + 0.78 * sig2

    # Fade in/out 0.15s per movement
    fade_n = int(0.15 * SAMPLE_RATE)
    fade = np.linspace(0.0, 1.0, fade_n)
    left[:fade_n] *= fade
    right[:fade_n] *= fade
    left[-fade_n:] *= fade[::-1]
    right[-fade_n:] *= fade[::-1]

    return left, right, (th2 - th1)


def summarize_regime(name: str, psi: np.ndarray, dt_ctrl: float = 0.002) -> dict[str, float]:
    # Wrap phase difference to [-pi, pi]
    wrapped = (psi + math.pi) % (2.0 * math.pi) - math.pi
    slips = float(abs(psi[-1] - psi[0]) / (2.0 * math.pi))
    dpsi = np.diff(psi) / dt_ctrl
    # Fraction of time nearly phase-locked (|dpsi| < 0.6 rad/s)
    hold_frac = float(np.mean(np.abs(dpsi) < 0.6))
    return {
        "slips": slips,
        "wrapped_mean": float(np.mean(wrapped)),
        "wrapped_std": float(np.std(wrapped)),
        "dpsi_mean": float(np.mean(dpsi)),
        "dpsi_std": float(np.std(dpsi)),
        "hold_frac": hold_frac,
    }


def main() -> None:
    out_dir = os.path.dirname(__file__)
    wav_path = os.path.join(out_dir, "01_coupled_wings.wav")

    # Root A3 (220 Hz) and E4 (330 Hz) — pure 3:2 fifth
    regimes = [
        ("1. Uncoupled (K = 0.00 * dw)", 8.0, 220.0, 330.0, 0.00),
        ("2. Near-critical (K = 0.96 * dw)", 10.0, 220.0, 330.0, 0.96),
        ("3. Phase-locked (K = 1.35 * dw)", 8.0, 220.0, 330.0, 1.35),
    ]

    gap = np.zeros(int(0.6 * SAMPLE_RATE))
    left_all = []
    right_all = []

    print("=== Experiment 01: Coupled Wingbeats (3.5 Hz vs 4.1 Hz) ===")
    for idx, (label, dur, f1, f2, k_ratio) in enumerate(regimes):
        l, r, psi = simulate_pair(dur, f1, f2, k_ratio)
        stats = summarize_regime(label, psi)
        print(
            f"{label:34s} | slips={stats['slips']:5.2f} | "
            f"dpsi_mean={stats['dpsi_mean']:5.2f} rad/s | "
            f"dpsi_std={stats['dpsi_std']:5.2f} | "
            f"hold_frac={stats['hold_frac']*100:5.1f}%"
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

    total_s = len(stereo) / SAMPLE_RATE
    print(f"\nWrote {wav_path} ({total_s:.2f}s stereo, 44.1 kHz)")


if __name__ == "__main__":
    main()
