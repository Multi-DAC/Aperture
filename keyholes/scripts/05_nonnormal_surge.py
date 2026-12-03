"""Experiment 05: Non-Normal Surge (Same Eigenvalues, Different Future).

Compares two 3-node linear dynamical systems dx/dt = A x with identical,
strictly stable real eigenvalues {-1.8, -1.4, -1.0} (spectral abscissa -1.0):
  - Normal (c = 0.0): orthogonal modes, purely monotone exponential decay.
  - Non-Normal (c = 6.0): feedforward cascade 1 -> 2 -> 3 with identical
    eigenvalues, numerical abscissa omega(A) > 0, and a tiny distance to
    instability (epsilon < 0.07 vs spectral margin 1.0).

Each node drives a stacked-fifth carrier (L=220 Hz, C=330 Hz, R=495 Hz) across
four 5.0s movements:
  1. Normal (c=0), knock on Node 1 (L): monotone decay from 1.0.
  2. Non-Normal (c=6), knock on Node 3 (R): downstream knock sees zero cascade;
     identical monotone decay from 1.0 despite strong non-normality.
  3. Non-Normal (c=6), knock on Node 1 (L): same initial 1.0 tap blooms across
     L -> C -> R to 5.185x norm (>26x energy) at t = 1.44 s before decaying.
  4. Non-Normal (c=6) + tiny feedback E_{13} = +0.08 (12.5x smaller than the
     spectral margin 1.0): flips leading eigenvalue positive (+0.0602), turning
     transient surge into sustained growth (contrasted with c=0 + same E_{13}).
"""
from __future__ import annotations

import math
import os
import wave
import numpy as np
from scipy.linalg import expm


SAMPLE_RATE = 44100
FREQS_HZ = np.array([220.0, 330.0, 495.0], dtype=np.float64)  # A3, E4, B4
PANS_L = np.array([0.85, 0.50, 0.15], dtype=np.float64)       # L, C, R


def make_cascade(gammas: np.ndarray, coupling: float, feedback: float = 0.0) -> np.ndarray:
    """Build 3x3 cascade generator with optional corner feedback E_{13}."""
    A = np.diag(-gammas.astype(np.float64))
    A[1, 0] = coupling
    A[2, 1] = coupling
    A[0, 2] = feedback
    return A


def diagnostics(A: np.ndarray) -> dict[str, float | np.ndarray]:
    """Compute spectral and non-normal diagnostics for a 3x3 real matrix."""
    evals, V = np.linalg.eig(A)
    order = np.argsort(evals.real)
    evals = evals[order]
    spectral_abscissa = float(np.max(evals.real))
    numerical_abscissa = float(np.max(np.linalg.eigvalsh(0.5 * (A + A.T))))
    commutator_norm = float(np.linalg.norm(A.T @ A - A @ A.T, ord="fro"))
    cond_v = float(np.linalg.cond(V))

    ws = np.linspace(-6.0, 6.0, 2401)
    eye3 = np.eye(3, dtype=np.complex128)
    dist_unstab = min(
        float(np.linalg.svd(A - 1j * w * eye3, compute_uv=False)[-1])
        for w in ws
    )
    return {
        "evals": evals,
        "alpha": spectral_abscissa,
        "omega": numerical_abscissa,
        "commutator": commutator_norm,
        "cond_V": cond_v,
        "dist_unstab": dist_unstab,
    }


def simulate_trajectory(
    A: np.ndarray, x0: np.ndarray, duration_s: float, coarse_dt: float = 0.002
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact trajectory via expm on a 2 ms grid, then interpolate to audio rate."""
    n_coarse = int(round(duration_s / coarse_dt)) + 1
    t_coarse = np.linspace(0.0, duration_s, n_coarse)
    step_mat = expm(A * coarse_dt)

    traj = np.empty((n_coarse, 3), dtype=np.float64)
    state = x0.astype(np.float64).copy()
    for i in range(n_coarse):
        traj[i] = state
        state = step_mat @ state

    t_audio = np.arange(int(round(duration_s * SAMPLE_RATE)), dtype=np.float64) / SAMPLE_RATE
    x_audio = np.column_stack([np.interp(t_audio, t_coarse, traj[:, j]) for j in range(3)])
    return t_audio, x_audio


def render_movement(
    A: np.ndarray, x0: np.ndarray, duration_s: float
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Render 3-voice stereo audio for dx/dt = A x from x(0) = x0."""
    t, x_audio = simulate_trajectory(A, x0, duration_s)
    norms = np.linalg.norm(x_audio, axis=1)
    peak_norm = float(np.max(norms))
    t_peak = float(t[int(np.argmax(norms))])

    # Smooth 4 ms attack and 60 ms tail fade so clicks do not color the envelope
    attack = np.minimum(1.0, t / 0.004)
    fade_n = int(0.06 * SAMPLE_RATE)
    tail = np.ones_like(t)
    tail[-fade_n:] = np.linspace(1.0, 0.0, fade_n)
    window = attack * tail

    left = np.zeros_like(t)
    right = np.zeros_like(t)
    for j in range(3):
        voice = x_audio[:, j] * np.sin(2.0 * math.pi * FREQS_HZ[j] * t) * window
        left += PANS_L[j] * voice
        right += (1.0 - PANS_L[j]) * voice

    return left, right, peak_norm, t_peak


def main() -> None:
    out_dir = os.path.dirname(__file__)
    wav_path = os.path.join(out_dir, "05_nonnormal_surge.wav")

    gammas = np.array([1.8, 1.4, 1.0], dtype=np.float64)
    A_normal = make_cascade(gammas, coupling=0.0)
    A_nonnorm = make_cascade(gammas, coupling=6.0)
    A_norm_pert = make_cascade(gammas, coupling=0.0, feedback=0.08)
    A_nonnorm_pert = make_cascade(gammas, coupling=6.0, feedback=0.08)

    d_norm = diagnostics(A_normal)
    d_nonnorm = diagnostics(A_nonnorm)
    d_norm_pert = diagnostics(A_norm_pert)
    d_nonnorm_pert = diagnostics(A_nonnorm_pert)

    spec_diff = float(np.max(np.abs(d_norm["evals"] - d_nonnorm["evals"])))

    print("=== Experiment 05: Non-Normal Surge ===")
    print(f"Spectrum max |lambda_normal - lambda_nonnormal| = {spec_diff:.2e}")
    print(f"Shared eigenvalues : {np.round(d_norm['evals'].real, 6)}")
    print(
        f"Normal (c=0)       : alpha={d_norm['alpha']:+.4f}, omega={d_norm['omega']:+.4f}, "
        f"||[A^T,A]||_F={d_norm['commutator']:.3f}, cond(V)={d_norm['cond_V']:.2f}, "
        f"dist_unstab={d_norm['dist_unstab']:.4f}"
    )
    print(
        f"Non-Normal (c=6)   : alpha={d_nonnorm['alpha']:+.4f}, omega={d_nonnorm['omega']:+.4f}, "
        f"||[A^T,A]||_F={d_nonnorm['commutator']:.3f}, cond(V)={d_nonnorm['cond_V']:.2f}, "
        f"dist_unstab={d_nonnorm['dist_unstab']:.4f}"
    )
    print(
        f"Control E13=0.08 on Normal     : alpha={d_norm_pert['alpha']:+.4f} "
        f"(still {-d_norm_pert['alpha']:.4f} margin)"
    )
    print(
        f"Same    E13=0.08 on Non-Normal : alpha={d_nonnorm_pert['alpha']:+.4f} "
        f"(max Re > 0: destabilized!)"
    )

    movements = [
        ("1. Normal (c=0), knock Node 1 (L)", A_normal, np.array([1.0, 0.0, 0.0])),
        ("2. Non-Normal (c=6), knock Node 3 (R)", A_nonnorm, np.array([0.0, 0.0, 1.0])),
        ("3. Non-Normal (c=6), knock Node 1 (L)", A_nonnorm, np.array([1.0, 0.0, 0.0])),
        ("4. Non-Normal (c=6) + E13=0.08, knock Node 1 (L)", A_nonnorm_pert, np.array([1.0, 0.0, 0.0])),
    ]

    gap = np.zeros(int(0.65 * SAMPLE_RATE), dtype=np.float64)
    left_all: list[np.ndarray] = []
    right_all: list[np.ndarray] = []

    print("\nMovements (duration = 5.00 s each, ||x(0)||_2 = 1.000):")
    for idx, (label, A, x0) in enumerate(movements):
        left, right, peak_norm, t_peak = render_movement(A, x0, duration_s=5.0)
        rms = float(np.sqrt(np.mean(0.5 * (left**2 + right**2))))
        print(f"  {label}: peak ||x(t)||={peak_norm:.3f} at t={t_peak:.2f}s, rms={rms:.4f}")
        left_all.append(left)
        right_all.append(right)
        if idx < len(movements) - 1:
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
