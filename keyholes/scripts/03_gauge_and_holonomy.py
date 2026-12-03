"""Experiment 03: Gauge vs. Holonomy on a 4-Node Diamond (Three Keyholes).

Compares four U(1)-gauged tight-binding configurations on a 4-node diamond
(0 = input, 1 = upper arm, 2 = lower arm, 3 = opposite corner):
  1. Flat (A = 0, Phi = 0): zero link phases, zero holonomy.
  2. Pure Gauge (A = d alpha, rms = 2.12 rad, Phi = 0): wild local link phases,
     zero holonomy. Physically identical to Flat.
  3. Quarter-Flux (Phi = pi/2, rms = 2.12 rad): true curvature splits all four
     eigenmodes and modulates interference.
  4. Pi-Flux Caging (Phi = pi, rms = 2.12 rad): Aharonov-Bohm destructive
     interference traps all energy on {0, 1, 2}; z_3(t) == 0 identically.

Demonstrates complementary keyhole blind spots:
  - Local Edge Keyhole (rms |A_ij|): cannot tell Pure Gauge from Pi/2 or Pi.
  - Bare-Node Keyhole (sum_j z_j(t)): mistakes Pure Gauge's coordinate twist
    for physical beating/disorder (Part A in audio).
  - Closed-Loop Interferometer (L = z_0, R = z_3): unmasks Flat == Pure Gauge
    and separates Quarter-Flux and Pi-Flux caging (Part B in audio).
"""
from __future__ import annotations

import math
import os
import wave
import numpy as np


SAMPLE_RATE = 44100
F_CARRIER = 293.665  # D4
J_HOP = 2.0 * math.pi * 1.4  # 1.4 Hz coupling -> 2.8 Hz L<->R transfer at Phi=0


def wrap_pi(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def build_diamond_links(phi: float, alpha: np.ndarray) -> np.ndarray:
    """Return 4x4 antisymmetric link-phase matrix A_uv for cycle 0->1->3->2->0."""
    edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
    A = np.zeros((4, 4), dtype=np.float64)
    for u, v in edges:
        val = float(wrap_pi((phi / 4.0) + (alpha[v] - alpha[u])))
        A[u, v] = val
        A[v, u] = -val
    return A


def find_rms_matched_gauge(phi: float, target_rms: float, seed: int) -> np.ndarray:
    """Pick vertex gauge alpha (alpha[0]=0) matching marginal edge-phase RMS."""
    rng = np.random.default_rng(seed)
    edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
    best_err = float("inf")
    best_alpha = np.zeros(4, dtype=np.float64)
    for _ in range(8000):
        alpha = np.concatenate([[0.0], rng.uniform(-math.pi, math.pi, size=3)])
        vals = np.array([wrap_pi((phi / 4.0) + (alpha[v] - alpha[u])) for u, v in edges])
        rms = float(np.sqrt(np.mean(vals ** 2)))
        err = abs(rms - target_rms)
        if err < best_err:
            best_err = err
            best_alpha = alpha
    return best_alpha


def simulate_diamond(
    duration_s: float,
    phi: float,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact spectral evolution of i dz/dt = H(A) z from z(0) = (1, 0, 0, 0)."""
    A = build_diamond_links(phi, alpha)
    edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
    H_env = np.zeros((4, 4), dtype=np.complex128)
    for u, v in edges:
        H_env[u, v] = -J_HOP * np.exp(-1j * A[u, v])
        H_env[v, u] = -J_HOP * np.exp(-1j * A[v, u])

    evals, evecs = np.linalg.eigh(H_env)
    t = np.arange(int(duration_s * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    z_init = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    coeffs = evecs.conj().T @ z_init
    # Slow complex envelopes a_j(t) (carrier wc factored out)
    a = (evecs * coeffs[None, :]) @ np.exp(-1j * evals[:, None] * t[None, :])
    return A, evals, a, t


def harmonic_tone(u: np.ndarray, weights: tuple[float, ...]) -> np.ndarray:
    """Render smooth warm/bright tone from complex carrier-modulated wave u(t)."""
    r = np.abs(u)
    safe = r > 1e-12
    e = np.zeros_like(u)
    e[safe] = u[safe] / r[safe]
    out = np.zeros_like(r)
    power = np.ones_like(e)
    for w in weights:
        power = power * e
        out += w * power.real
    return r * out


def apply_fade(left: np.ndarray, right: np.ndarray, fade_s: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
    fade_n = int(fade_s * SAMPLE_RATE)
    fade = np.linspace(0.0, 1.0, fade_n)
    left = left.copy()
    right = right.copy()
    left[:fade_n] *= fade
    right[:fade_n] *= fade
    left[-fade_n:] *= fade[::-1]
    right[-fade_n:] *= fade[::-1]
    return left, right


def summarize_regime(A: np.ndarray, evals: np.ndarray, a: np.ndarray) -> dict[str, float | np.ndarray]:
    edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
    edge_phases = np.array([A[u, v] for u, v in edges])
    edge_rms = float(np.sqrt(np.mean(edge_phases ** 2)))
    holonomy = float(wrap_pi(np.sum(edge_phases)))
    bare_sum_env = np.abs(np.sum(a, axis=0))
    bare_std = float(np.std(bare_sum_env))
    max_z3 = float(np.max(np.abs(a[3])))
    mean_p3 = float(np.mean(np.abs(a[3]) ** 2))
    return {
        "edge_rms": edge_rms,
        "holonomy": holonomy,
        "bare_std": bare_std,
        "max_z3": max_z3,
        "mean_p3": mean_p3,
        "evals_over_J": evals / J_HOP,
    }


def main() -> None:
    out_dir = os.path.dirname(__file__)
    wav_path = os.path.join(out_dir, "03_gauge_and_holonomy.wav")

    alpha_flat = np.zeros(4, dtype=np.float64)
    alpha_pure = np.array([0.0, 2.15, -1.73, 1.42], dtype=np.float64)
    A_pure = build_diamond_links(0.0, alpha_pure)
    target_rms = float(np.sqrt(np.mean([A_pure[u, v] ** 2 for u, v in [(0, 1), (1, 3), (3, 2), (2, 0)]])))

    alpha_pi2 = find_rms_matched_gauge(math.pi / 2.0, target_rms, seed=101)
    alpha_pi = find_rms_matched_gauge(math.pi, target_rms, seed=202)

    regimes = [
        ("1. Flat (A = 0, Phi = 0)", 0.0, alpha_flat),
        ("2. Pure Gauge (A = d alpha, Phi = 0)", 0.0, alpha_pure),
        ("3. Quarter-Flux (Phi = +pi/2)", math.pi / 2.0, alpha_pi2),
        ("4. Pi-Flux Caging (Phi = pi)", math.pi, alpha_pi),
    ]

    wc = 2.0 * math.pi * F_CARRIER
    short_gap = np.zeros(int(0.45 * SAMPLE_RATE))
    section_gap = np.zeros(int(0.95 * SAMPLE_RATE))
    left_all: list[np.ndarray] = []
    right_all: list[np.ndarray] = []

    print("=== Experiment 03: Gauge vs. Holonomy on a 4-Node Diamond ===")
    print(f"Target edge-phase RMS for regimes 2-4: {target_rms:.4f} rad\n")

    # Part A: Bare-Sum Keyhole (3.5s each for Flat vs Pure Gauge, centered mono)
    print("--- Part A: Bare-Node Sum Keyhole (sum_j z_j, gauge-dependent) ---")
    for idx, (label, phi, alpha) in enumerate(regimes[:2]):
        A, evals, a, t = simulate_diamond(3.5, phi, alpha)
        st = summarize_regime(A, evals, a)
        carrier = np.exp(-1j * wc * t)
        bare = harmonic_tone(0.48 * np.sum(a, axis=0) * carrier, (0.76, 0.18, 0.06))
        l_seg, r_seg = apply_fade(bare, bare)
        print(
            f"  {label:38s} | edge_rms={st['edge_rms']:.3f} | "
            f"bare_env_std={st['bare_std']:.3f}"
        )
        left_all.append(l_seg)
        right_all.append(r_seg)
        if idx == 0:
            left_all.append(short_gap)
            right_all.append(short_gap)

    left_all.append(section_gap)
    right_all.append(section_gap)

    # Part B: Gauge-Invariant Interferometer (5.5s each across all 4 regimes; L = z_0, R = z_3)
    print("\n--- Part B: Closed-Loop Interferometer Keyhole (L = z_0, R = z_3) ---")
    z0_mag_flat = None
    z3_mag_flat = None
    for idx, (label, phi, alpha) in enumerate(regimes):
        A, evals, a, t = simulate_diamond(5.5, phi, alpha)
        st = summarize_regime(A, evals, a)
        if idx == 0:
            z0_mag_flat = np.abs(a[0])
            z3_mag_flat = np.abs(a[3])
        elif idx == 1:
            inv_err = max(
                float(np.max(np.abs(np.abs(a[0]) - z0_mag_flat))),
                float(np.max(np.abs(np.abs(a[3]) - z3_mag_flat))),
            )
            print(f"  [Gauge-invariance check |Flat - PureGauge| max envelope diff = {inv_err:.2e}]")

        carrier = np.exp(-1j * wc * t)
        sig_0 = harmonic_tone(a[0] * carrier, (0.78, 0.22))
        sig_3 = harmonic_tone(a[3] * carrier, (0.60, 0.28, 0.12))
        l_seg, r_seg = apply_fade(sig_0, sig_3)

        ev_str = ", ".join(f"{v:+.3f}" for v in st["evals_over_J"])
        print(
            f"  {label:38s} | edge_rms={st['edge_rms']:.3f} | "
            f"Phi={st['holonomy']:+6.3f} | max|z3|={st['max_z3']:.6f} | "
            f"mean|z3|^2={st['mean_p3']:.3f} | E/J=[{ev_str}]"
        )
        left_all.append(l_seg)
        right_all.append(r_seg)
        if idx < len(regimes) - 1:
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
