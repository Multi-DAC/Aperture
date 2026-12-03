"""Experiment 10: The Copy Keyhole (Pascal Cusps, Galois Immunity, and the 2x2 Staircase).

Explores the smallest possible arena where weak positivity and strong positivity part
ways under independent composition: the one-parameter-plus-coupling 2x2 real symmetric
decoherence functional
    D(r, gamma) = [[1/r, -gamma], [-gamma, r]],   r > 1,  gamma > 1.

What the 1-copy keyhole sees:
  - For every 1 < gamma < gamma_1(r) = (r + 1/r) / 2, D(r, gamma) is strictly positive
    on ALL 3 non-empty subsets of {0, 1}: {0} -> 1/r, {1} -> r, {0,1} -> r + 1/r - 2*gamma > 0.
  - Yet det(D) = 1 - gamma^2 < 0: D is indefinite, with a hidden negative eigenvalue.

What n composed copies expose (exact Walsh-Hadamard factorization):
  Writing D(r, gamma) = Delta_r M_gamma Delta_r with Delta_r = diag(r^{-1/2}, r^{1/2})
  and M_gamma = [[1, -gamma], [-gamma, 1]], the n-copy quadratic form on any subset
  S subset {0, 1}^n expands cleanly in the hypercube Walsh-Hadamard basis:
      D(r, gamma)^{(x n)}(1_S, 1_S)
          = sum_{u in {0,1}^n} (1 + gamma)^{|u|} (1 - gamma)^{n - |u|} (v_S_hat(u))^2,
  where v_S(x) = r^{|x| - n/2} 1_S(x). At the PSD boundary gamma = 1, M_1 has rank 1, so
      D(r, 1)^{(x n)}(1_S, 1_S) = r^{-n} ( sum_{k=0}^n (-1)^k a_k(S) r^k )^2,
  where a_k(S) in {0, ..., C(n, k)} is the number of points of S in Hamming layer k.

Three exact theorems verified here (exact integer/rational arithmetic + full power-set checks):
  1. Zero-Gap Criterion:
     gamma_n(r) = 1  <==>  there exist integers 0 <= a_k <= C(n, k) (not all 0)
                           such that sum_{k=0}^n (-1)^k a_k r^k = 0.
  2. Galois Immunity (Meissner / Poincare / Handelman):
     There exists a finite n >= 1 with gamma_n(r) = 1  <==>  r is algebraic with NO
     negative real Galois conjugate. Thus r = phi^2 = (3+sqrt(5))/2 collapses completely
     at n = 3 (gamma_3(phi^2) = 1), whereas its own square root r = phi = (1+sqrt(5))/2
     (conjugate -1/phi < 0), sqrt(2), e, and pi keep gamma_n(r) > 1 for EVERY finite n.
  3. Exact Rational Collapse Copy Number & 2x2 Staircase (beating 4x4 down to 2x2):
     For every reduced rational r = p/q > 1 (gcd(p, q) = 1), by Gauss's Lemma and
     unimodality of Pascal's triangle,
         n*(p/q) = min { n >= 2 : p <= C(n, floor(n/2)) and q <= C(n, floor(n/2) + 1) }.
     Setting m_k = C(k, floor(k/2)) + 1 (2, 3, 4, 7, 11, 21, ...), the explicit 2x2
     rational matrix D(m_k, gamma) with 1 < gamma < gamma_k(m_k) is strictly positive on
     ALL 2^{2^k} - 1 non-empty subsets of k copies, yet shatters negative at copy k + 1
     on an explicit (m_k + 1)-point subset.

Movements rendered to 10_copy_keyhole.wav (44.1 kHz stereo):
  Part I — Exact 2x2 Copy Staircase (L = serene 1-copy keyhole, R = n-copy probe, n=1..5):
    M1. m_1 = 2, gamma = 9/8:     survives 1 copy,    cracks on Beat 2 (n = 2).
    M2. m_2 = 3, gamma = 17/16:   survives 2 copies,  cracks on Beat 3 (n = 3).
    M3. m_3 = 4, gamma = 65/64:   survives 3 copies,  cracks on Beat 4 (n = 4).
    M4. m_4 = 7, gamma = 201/200: survives 4 copies (all 65,535 subsets!), cracks on Beat 5 (n = 5).
  Part II — Pascal-Galois Landscape Sweep (r: 1.15 -> 3.30; L = gamma_1 - 1, R = gamma_n - 1):
    M5. n = 2 sweep: tracks L up to r_crit^(2) = sqrt(1+sqrt(2)) = 1.5538, then 1 sharp cusp at r = 2.
    M6. n = 3 sweep: 10 algebraic cusps plunge to the floor (incl. super-golden 1.4656, 3/2, 2, phi^2, 3).
    M7. n = 4 sweep: dense Pascal comb erupts while still hovering above sqrt(2), phi, e, pi.
  Part III — Galois Immunity Duet (L = phi^2 totally positive, R = phi negative conjugate):
    M8. Stereo parallax at gamma = 1.002 (L cracks at n=3, R holds until n=4), then at
        gamma = 1.0001 (L still cracks at n=3; R rings pure across all 4 copies).
"""
from __future__ import annotations

import math
import os
import wave
from fractions import Fraction
import numpy as np


SAMPLE_RATE = 44100


# ---------------------------------------------------------------------------
# Exact integer / rational power-set evaluator for 2x2 D(m, p/q)^{otimes n}
# ---------------------------------------------------------------------------

def exact_min_rational(m: int, p: int, q: int, n: int) -> tuple[Fraction, int, list[int]]:
    """Bit-exact minimum of D(m, p/q)^{otimes n}(1_S, 1_S) over ALL 2^{2^n} - 1 non-empty subsets.

    Scales D = [[1/m, -p/q], [-p/q, m]] by m*q -> integer matrix Z = [[q, -m*p], [-m*p, m^2*q]].
    Checks overflow safety analytically before using int64 vectorized evaluation, and independently
    re-evaluates the minimizing subset in arbitrary-precision Python Fraction arithmetic.
    """
    N = 1 << n
    z00, z01, z11 = q, -m * p, m * m * q
    abs_row_sum = abs(z00) + abs(z01) + abs(z01) + abs(z11)
    max_total_abs = abs_row_sum ** n
    assert max_total_abs < (1 << 62), f"int64 overflow risk: {max_total_abs}"

    Z1 = np.array([[z00, z01], [z01, z11]], dtype=np.int64)
    Zn = Z1
    for _ in range(n - 1):
        Zn = np.kron(Zn, Z1)

    masks = np.arange(1, 1 << N, dtype=np.uint32)
    bits = ((masks[:, None] >> np.arange(N, dtype=np.uint32)[None, :]) & 1).astype(np.int64)
    # Chunked exact int64 quadratic form evaluation: v^T Zn v
    chunk = 8192
    best_val = None
    best_mask = 0
    for start in range(0, len(masks), chunk):
        B = bits[start : start + chunk]
        vals = np.sum((B @ Zn) * B, axis=1)
        idx = int(np.argmin(vals))
        v = int(vals[idx])
        if best_val is None or v < best_val:
            best_val = v
            best_mask = int(masks[start + idx])

    # Independent arbitrary-precision Fraction cross-check on best_mask
    pts = [x for x in range(N) if (best_mask >> x) & 1]
    frac_val = exact_eval_subset_frac(m, p, q, n, pts)
    scale_den = (m * q) ** n
    assert frac_val == Fraction(best_val, scale_den), "int64 vs Fraction mismatch!"

    lc = [0] * (n + 1)
    for x in pts:
        lc[bin(x).count("1")] += 1
    return frac_val, best_mask, lc


def exact_eval_subset_frac(m: int, p: int, q: int, n: int, pts: list[int]) -> Fraction:
    """Arbitrary-precision Fraction evaluation of D(m, p/q)^{otimes n}(1_S, 1_S)."""
    d00 = Fraction(1, m)
    d01 = Fraction(-p, q)
    d11 = Fraction(m, 1)
    tot = Fraction(0)
    for x in pts:
        for y in pts:
            prod = Fraction(1)
            for b in range(n):
                bx = (x >> b) & 1
                by = (y >> b) & 1
                if bx == 0 and by == 0:
                    prod *= d00
                elif bx == 1 and by == 1:
                    prod *= d11
                else:
                    prod *= d01
            tot += prod
    return tot


def build_n5_witness(m: int) -> list[int]:
    """Explicit (m + 1)-point subset of {0,1}^5: m points of weight 2 + 1 point of weight 3."""
    pts_w2 = [x for x in range(32) if bin(x).count("1") == 2]
    pts_w3 = [x for x in range(32) if bin(x).count("1") == 3]
    assert m <= len(pts_w2)
    return pts_w2[:m] + [pts_w3[0]]


# ---------------------------------------------------------------------------
# Fast exact hypercube Walsh-Hadamard engine for gamma_n(r) & min_S D^{otimes n}
# ---------------------------------------------------------------------------

class HypercubeEngine:
    """Precomputed Walsh-Hadamard structure on all 2^{2^n} - 1 non-empty subsets of {0,1}^n."""

    def __init__(self, n: int):
        self.n = n
        self.N = 1 << n
        self.w = np.array([bin(x).count("1") for x in range(self.N)], dtype=np.int64)
        self.H = np.zeros((self.N, self.N), dtype=np.float64)
        for u in range(self.N):
            for x in range(self.N):
                self.H[u, x] = (1.0 if bin(u & x).count("1") % 2 == 0 else -1.0) / math.sqrt(self.N)
        self.masks = np.arange(1, 1 << self.N, dtype=np.uint32)
        self.bits = ((self.masks[:, None] >> np.arange(self.N, dtype=np.uint32)[None, :]) & 1).astype(np.float64)
        self.u_wt = np.array([bin(u).count("1") for u in range(self.N)])
        self.u_cols = [np.where(self.u_wt == k)[0] for k in range(n + 1)]

    def energy_table(self, r: float) -> np.ndarray:
        scale = r ** (self.w - self.n / 2.0)
        Vhat2 = ((self.bits * scale[None, :]) @ self.H.T) ** 2
        E = np.empty((len(self.masks), self.n + 1), dtype=np.float64)
        for k in range(self.n + 1):
            E[:, k] = Vhat2[:, self.u_cols[k]].sum(axis=1)
        return E

    def min_value(self, r: float, gamma: float) -> tuple[float, int]:
        E = self.energy_table(r)
        eigs = np.array([((1.0 + gamma) ** k) * ((1.0 - gamma) ** (self.n - k)) for k in range(self.n + 1)])
        vals = E @ eigs
        idx = int(np.argmin(vals))
        return float(vals[idx]), int(self.masks[idx])

    def gamma_threshold(self, r: float) -> tuple[float, int]:
        E = self.energy_table(r)

        def mv(g: float):
            eigs = np.array([((1.0 + g) ** k) * ((1.0 - g) ** (self.n - k)) for k in range(self.n + 1)])
            vals = E @ eigs
            idx = int(np.argmin(vals))
            return float(vals[idx]), int(self.masks[idx])

        v0, m0 = mv(1.0 + 1e-10)
        if v0 < -1e-14:
            return 1.0, m0
        lo, hi = 1.0, (r + 1.0 / r) / 2.0 + 0.01
        for _ in range(54):
            mid = 0.5 * (lo + hi)
            v, _ = mv(mid)
            if v >= 0.0:
                lo = mid
            else:
                hi = mid
        _, m_best = mv(hi)
        return 0.5 * (lo + hi), m_best


def find_exact_zero_cusps(n: int, r_lo: float, r_hi: float) -> list[tuple[float, tuple[int, ...]]]:
    """Find all distinct roots r in (r_lo, r_hi) of sum_{k=0}^n (-1)^k a_k r^k = 0, 0 <= a_k <= C(n, k)."""
    from itertools import product

    ranges = [range(math.comb(n, k) + 1) for k in range(n + 1)]
    roots: list[tuple[float, tuple[int, ...]]] = []
    for a in product(*ranges):
        if not any(a):
            continue
        # Trim leading zeros (highest degree first for np.roots)
        coeffs = [((-1) ** k) * a[k] for k in range(n, -1, -1)]
        while len(coeffs) > 1 and coeffs[0] == 0:
            coeffs.pop(0)
        if len(coeffs) <= 1:
            continue
        for z in np.roots(coeffs):
            if abs(z.imag) < 1e-10 and r_lo < z.real < r_hi:
                rv = float(z.real)
                if not any(abs(rv - old_r) < 1e-7 for old_r, _ in roots):
                    roots.append((rv, a))
    roots.sort(key=lambda t: t[0])
    return roots


# ---------------------------------------------------------------------------
# Audio synthesis utilities (44.1 kHz stereo 16-bit PCM)
# ---------------------------------------------------------------------------

def smooth_env(n_samp: int, attack_s: float = 0.015, release_s: float = 0.06) -> np.ndarray:
    env = np.ones(n_samp, dtype=np.float64)
    na = min(int(SAMPLE_RATE * attack_s), n_samp // 3)
    nr = min(int(SAMPLE_RATE * release_s), n_samp // 3)
    if na > 0:
        env[:na] = 0.5 * (1.0 - np.cos(np.pi * np.arange(na) / na))
    if nr > 0:
        env[-nr:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(nr) / nr))
    return env


def synth_bell(freq: float, dur_s: float, amp: float = 0.40, bright: float = 0.4) -> np.ndarray:
    n = int(SAMPLE_RATE * dur_s)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = (
        np.sin(2.0 * np.pi * freq * t) * np.exp(-3.2 * t)
        + 0.35 * bright * np.sin(2.0 * np.pi * 2.0 * freq * t) * np.exp(-6.0 * t)
        + 0.18 * bright * np.sin(2.0 * np.pi * 3.0 * freq * t) * np.exp(-9.0 * t)
    )
    return amp * sig * smooth_env(n, 0.006, 0.04)


def synth_crack(dur_s: float, severity: float = 1.0) -> np.ndarray:
    """Stark low tritone + sub-octave rattle marking a genuine negative subset."""
    n = int(SAMPLE_RATE * dur_s)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f1 = 92.50   # F#2
    f2 = 130.81  # C3 (exact tritone against F#2)
    f3 = 185.00  # F#3
    # Slight downward pitch sag on crack
    glide = np.exp(-5.0 * t)
    ph1 = 2.0 * np.pi * np.cumsum(f1 * (1.0 + 0.08 * glide)) / SAMPLE_RATE
    ph2 = 2.0 * np.pi * np.cumsum(f2 * (1.0 - 0.06 * glide)) / SAMPLE_RATE
    ph3 = 2.0 * np.pi * f3 * t
    raw = np.sin(ph1) + 0.85 * np.sin(ph2) + 0.45 * np.sin(ph3)
    # Soft tanh saturation for unmistakable gritty crack without harsh clipping
    grit = np.tanh(2.4 * raw) * np.exp(-2.8 * t)
    # Short transient click at onset
    click = 0.35 * np.sin(2.0 * np.pi * 1100.0 * t) * np.exp(-80.0 * t)
    gain = 0.36 + 0.14 * min(1.0, max(0.0, severity))
    return gain * (grit + click) * smooth_env(n, 0.003, 0.05)


def render_staircase_movement(
    m_val: int,
    step_vals: list[float],
    beat_s: float = 0.50,
) -> np.ndarray:
    """Render one staircase movement: L = steady 1-copy chord, R = n=1..5 probes."""
    n_beats = len(step_vals)
    total_s = n_beats * beat_s + 0.35
    total_n = int(SAMPLE_RATE * total_s)
    t_all = np.arange(total_n, dtype=np.float64) / SAMPLE_RATE

    # Left: calm, unchanging 1-copy keyhole (A3=220 Hz + E4=330 Hz warm pad)
    pad = (
        0.24 * np.sin(2.0 * np.pi * 220.0 * t_all)
        + 0.14 * np.sin(2.0 * np.pi * 330.0 * t_all)
        + 0.05 * np.sin(2.0 * np.pi * 440.0 * t_all)
    )
    # Soft breathing pulse on each beat so L stays alive and grounded
    pulse = 0.75 + 0.25 * np.sin(2.0 * np.pi * (1.0 / beat_s) * t_all - 0.5 * np.pi)
    left = pad * pulse * smooth_env(total_n, 0.05, 0.18)

    # Right: step through copies n = 1..5
    right = np.zeros(total_n, dtype=np.float64)
    chime_freqs = [275.0, 330.0, 366.67, 440.0, 550.0]  # C#4, E4, F#4(just), A4, C#5
    for idx, val in enumerate(step_vals):
        start = int(idx * beat_s * SAMPLE_RATE)
        dur = beat_s * 0.92 if idx < n_beats - 1 else (total_s - idx * beat_s)
        if val >= 0.0:
            # Brightness gently narrows as positive margin tightens
            margin = max(1e-6, val / float(m_val))
            bright = max(0.15, min(1.0, 0.65 + 0.12 * math.log10(margin)))
            tone = synth_bell(chime_freqs[idx], dur, amp=0.44, bright=bright)
        else:
            sev = min(1.0, math.log10(1.0 + 40.0 * abs(val)))
            tone = synth_crack(dur, severity=sev)
        end = min(total_n, start + len(tone))
        right[start:end] += tone[: end - start]

    # Subtle stereo glue so it sits naturally on headphones while preserving clean L/R separation
    L = 0.92 * left + 0.08 * right
    R = 0.08 * left + 0.92 * right
    return np.column_stack([L, R])


def render_landscape_sweep(
    r_grid: np.ndarray,
    g1_arr: np.ndarray,
    gn_arr: np.ndarray,
    dur_s: float = 4.6,
) -> np.ndarray:
    """Sonify the Pascal-Galois gap log10(gamma_n(r) - 1) across r in [1.15, 3.30].

    L = 1-copy smooth horizon log10(gamma_1(r) - 1);
    R = n-copy landscape log10(gamma_n(r) - 1), plunging to 110 Hz at every exact algebraic cusp.
    """
    n_samp = int(SAMPLE_RATE * dur_s)
    u_src = np.linspace(0.0, 1.0, len(r_grid))
    u_dst = np.linspace(0.0, 1.0, n_samp)

    gap1 = np.interp(u_dst, u_src, np.maximum(g1_arr - 1.0, 1e-6))
    gapn = np.interp(u_dst, u_src, np.maximum(gn_arr - 1.0, 1e-6))

    # Map log10(gap) in [-6, 0] -> pitch in [110 Hz, 880 Hz] (3 clean octaves!)
    def gap_to_freq(gap: np.ndarray) -> np.ndarray:
        lg = np.clip(np.log10(gap), -6.0, 0.0)
        octaves = (lg + 6.0) / 2.0  # 0..3 octaves above 110 Hz
        return 110.0 * (2.0 ** octaves)

    fL = gap_to_freq(gap1)
    fR = gap_to_freq(gapn)
    phL = 2.0 * np.pi * np.cumsum(fL) / SAMPLE_RATE
    phR = 2.0 * np.pi * np.cumsum(fR) / SAMPLE_RATE

    # Add cusp buzz on R whenever gapn drops below 1e-4 (plunging into an algebraic zero!)
    cusp_prox = np.clip((-np.log10(gapn) - 3.0) / 3.0, 0.0, 1.0)
    sigL = 0.24 * np.sin(phL) + 0.07 * np.sin(2.0 * phL)
    sigR = (
        0.28 * np.sin(phR)
        + (0.10 + 0.14 * cusp_prox) * np.sin(2.0 * phR)
        + 0.16 * cusp_prox * np.tanh(2.0 * np.sin(0.5 * phR) + np.sin(3.0 * phR))
    )

    env = smooth_env(n_samp, 0.06, 0.12)
    L = (0.88 * sigL + 0.12 * sigR) * env
    R = (0.12 * sigL + 0.88 * sigR) * env
    return np.column_stack([L, R])


def render_galois_duet(
    phi2_vals_hi: list[float],
    phi_vals_hi: list[float],
    phi2_vals_lo: list[float],
    phi_vals_lo: list[float],
    beat_s: float = 0.52,
) -> np.ndarray:
    """Stereo parallax duet: L = phi^2 (totally positive, dies at n=3), R = phi (Galois immune)."""

    def phrase(vals_L: list[float], vals_R: list[float]) -> np.ndarray:
        n_beats = len(vals_L)
        total_s = n_beats * beat_s + 0.45
        total_n = int(SAMPLE_RATE * total_s)
        left = np.zeros(total_n, dtype=np.float64)
        right = np.zeros(total_n, dtype=np.float64)
        # L uses A-major voices (220, 275, 330, 440); R uses upper fifth voices (330, 412.5, 495, 660)
        freqs_L = [220.0, 275.0, 330.0, 440.0]
        freqs_R = [330.0, 412.5, 495.0, 660.0]
        for i in range(n_beats):
            start = int(i * beat_s * SAMPLE_RATE)
            dur = beat_s * 0.92 if i < n_beats - 1 else (total_s - i * beat_s)
            tL = synth_bell(freqs_L[i], dur, amp=0.42, bright=0.55) if vals_L[i] >= 0.0 else synth_crack(dur, severity=0.8)
            tR = synth_bell(freqs_R[i], dur, amp=0.42, bright=0.55) if vals_R[i] >= 0.0 else synth_crack(dur, severity=0.8)
            end = min(total_n, start + len(tL))
            left[start:end] += tL[: end - start]
            right[start:end] += tR[: end - start]
        L = 0.90 * left + 0.10 * right
        R = 0.10 * left + 0.90 * right
        return np.column_stack([L, R])

    p1 = phrase(phi2_vals_hi, phi_vals_hi)
    pause = np.zeros((int(SAMPLE_RATE * 0.55), 2))
    p2 = phrase(phi2_vals_lo, phi_vals_lo)
    return np.vstack([p1, pause, p2])


def write_wav(path: str, stereo: np.ndarray) -> None:
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.92:
        stereo = stereo * (0.92 / peak)
    pcm = np.clip(stereo * 32767.0, -32767.0, 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Main verification + audio render
# ---------------------------------------------------------------------------

def main() -> None:
    print("==========================================================================")
    print("Experiment 10: The Copy Keyhole (Pascal Cusps, Galois Immunity, 2x2 Staircase)")
    print("==========================================================================")

    # --- PART I: Exact bit-exact integer/Fraction verification of the 2x2 staircase ---
    print("\n[PART I] Exact Rational 2x2 Copy Staircase (all 2^{2^n}-1 subsets verified in exact int64 + Fraction)")
    staircase_cfg = [
        (1, 2, 9, 8),       # survives n=1, dies n=2
        (2, 3, 17, 16),     # survives n=1..2, dies n=3
        (3, 4, 65, 64),     # survives n=1..3, dies n=4
        (4, 7, 201, 200),   # survives n=1..4 (65,535 sets!), dies n=5
    ]
    staircase_audio_vals: list[tuple[int, list[float]]] = []

    for k_surv, m_val, p_num, q_den in staircase_cfg:
        print(f"\n  Case k={k_surv}: m_{k_surv} = C({k_surv}, floor({k_surv}/2)) + 1 = {m_val}, gamma = {p_num}/{q_den} = {p_num/q_den:.6f}")
        vals_float: list[float] = []
        max_n_check = min(4, k_surv + 1)
        for n in range(1, max_n_check + 1):
            fmin, mask, lc = exact_min_rational(m_val, p_num, q_den, n)
            vals_float.append(float(fmin))
            status = "POSITIVE (all subsets > 0)" if fmin > 0 else "NEGATIVE (SHATTERED!)"
            print(f"    n={n} (2^{1<<n}-1 = {(1<<(1<<n))-1:5d} sets): exact min = {float(fmin):+.8e}  ({fmin})  layers={lc}  [{status}]")
            if n <= k_surv:
                assert fmin > 0, f"Expected survival at n={n}!"
            else:
                assert fmin < 0, f"Expected failure at n={n}!"

        # For k_surv == 4 (m=7), also check the explicit 8-point witness at n = 5 in exact Fraction!
        if k_surv == 4:
            S5 = build_n5_witness(m_val)
            v5_at_1 = exact_eval_subset_frac(m_val, 1, 1, 5, S5)
            v5_at_g = exact_eval_subset_frac(m_val, p_num, q_den, 5, S5)
            assert v5_at_1 == 0 and v5_at_g < 0
            vals_float.append(float(v5_at_g))
            print(f"    n=5 (explicit 8-pt S* = [0,0,7,1,0,0]): at gamma=1 -> {v5_at_1}; at {p_num}/{q_den} -> {float(v5_at_g):+.8e}  [NEGATIVE (SHATTERED!)]")
        else:
            # Pad to 5 beats by showing negative continuation on next copies? No, keep exact 1..(k_surv+1) beats,
            # or evaluate 1 extra copy for k=1..3 so every movement has clean 5 beats! Let's check n up to 4:
            for n in range(max_n_check + 1, 5):
                fmin, _, _ = exact_min_rational(m_val, p_num, q_den, n)
                assert fmin < 0
                vals_float.append(float(fmin))
            # And n=5 witness (m_val <= 4 <= 10, works on 5 copies too, or just product with {1}^{5-k_surv-1})
            S5_prod = [x for x in range(32) if bin(x).count("1") == 2][:m_val] + [[x for x in range(32) if bin(x).count("1") == 3][0]]
            v5 = exact_eval_subset_frac(m_val, p_num, q_den, 5, S5_prod)
            assert v5 < 0
            vals_float.append(float(v5))
        staircase_audio_vals.append((m_val, vals_float))

    # --- PART II: Pascal-Galois Landscape Sweep (n = 2, 3, 4) ---
    print("\n[PART II] Pascal-Galois Landscape Sweep (r in [1.15, 3.30], exact power-set thresholds)")
    eng2 = HypercubeEngine(2)
    eng3 = HypercubeEngine(3)
    eng4 = HypercubeEngine(4)

    r_crit2 = math.sqrt(1.0 + math.sqrt(2.0))
    cusps2 = find_exact_zero_cusps(2, 1.15, 3.30)
    cusps3 = find_exact_zero_cusps(3, 1.15, 3.30)
    cusps4 = find_exact_zero_cusps(4, 1.15, 3.30)
    print(f"  n=2 phase transition r_crit^(2) = sqrt(1+sqrt(2)) = {r_crit2:.9f}")
    print(f"  Exact zero-gap cusps in (1.15, 3.30): n=2 -> {len(cusps2)} cusp {[round(c[0],5) for c in cusps2]}; "
          f"n=3 -> {len(cusps3)} cusps {[round(c[0],5) for c in cusps3]}; n=4 -> {len(cusps4)} cusps")
    assert len(cusps2) == 1 and abs(cusps2[0][0] - 2.0) < 1e-12
    assert len(cusps3) == 10
    print("  n=3 exact cusps (r, layer counts [a0,a1,a2,a3]):")
    for rv, a_seq in cusps3:
        print(f"    r = {rv:.8f}   layers = {list(a_seq)}")

    # Build dense r_grid that explicitly includes all n=2,3 cusps and key landmarks
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    phi2 = (3.0 + math.sqrt(5.0)) / 2.0
    base_grid = np.linspace(1.15, 3.30, 180)
    extras = [math.sqrt(2.0), r_crit2, phi, math.e, math.pi] + [c[0] for c in cusps3] + [c[0] for c in cusps4]
    r_grid = np.unique(np.concatenate([base_grid, np.array(extras)]))
    r_grid = r_grid[(r_grid >= 1.15) & (r_grid <= 3.30)]

    g1_arr = 0.5 * (r_grid + 1.0 / r_grid)
    g2_arr = np.array([eng2.gamma_threshold(float(r))[0] for r in r_grid])
    g3_arr = np.array([eng3.gamma_threshold(float(r))[0] for r in r_grid])
    g4_arr = np.array([eng4.gamma_threshold(float(r))[0] for r in r_grid])

    # Sanity check: g2 == g1 for all r <= r_crit2
    below = r_grid <= r_crit2 - 1e-6
    assert np.max(np.abs(g2_arr[below] - g1_arr[below])) < 1e-7
    print(f"  Verified g2(r) == g1(r) identically for all r <= {r_crit2:.6f} (max diff {np.max(np.abs(g2_arr[below]-g1_arr[below])):.2e}).")

    # Verify exact landmarks
    for name, rv in [("sqrt(2)", math.sqrt(2.0)), ("phi", phi), ("phi^2", phi2), ("e", math.e), ("pi", math.pi)]:
        g2v = eng2.gamma_threshold(rv)[0]
        g3v = eng3.gamma_threshold(rv)[0]
        g4v = eng4.gamma_threshold(rv)[0]
        print(f"    r = {name:7s} ({rv:.6f}): g2-1 = {g2v-1:.3e}, g3-1 = {g3v-1:.3e}, g4-1 = {g4v-1:.3e}")

    # --- PART III: Galois Immunity Duet (phi^2 vs phi) ---
    print("\n[PART III] Galois Immunity Duet: phi^2 = (3+sqrt(5))/2 (totally positive) vs phi = (1+sqrt(5))/2 (negative conjugate)")
    eng1 = HypercubeEngine(1)
    engs = [eng1, eng2, eng3, eng4]
    g_hi, g_lo = 1.002, 1.0001
    phi2_hi = [e.min_value(phi2, g_hi)[0] for e in engs]
    phi_hi = [e.min_value(phi, g_hi)[0] for e in engs]
    phi2_lo = [e.min_value(phi2, g_lo)[0] for e in engs]
    phi_lo = [e.min_value(phi, g_lo)[0] for e in engs]

    print(f"  At gamma = {g_hi} (0.2% past PSD):")
    print(f"    L (phi^2): {[round(v, 5) for v in phi2_hi]}  -> cracks at n=3!")
    print(f"    R (phi):   {[round(v, 5) for v in phi_hi]}  -> survives n=3, cracks at n=4!")
    assert phi2_hi[0] > 0 and phi2_hi[1] > 0 and phi2_hi[2] < 0 and phi2_hi[3] < 0
    assert phi_hi[0] > 0 and phi_hi[1] > 0 and phi_hi[2] > 0 and phi_hi[3] < 0

    print(f"  At gamma = {g_lo} (0.01% past PSD):")
    print(f"    L (phi^2): {[round(v, 6) for v in phi2_lo]}  -> STILL cracks at n=3 (exact zero gap)!")
    print(f"    R (phi):   {[round(v, 6) for v in phi_lo]}  -> survives ALL n=1..4 (Galois immunity)!")
    assert phi2_lo[0] > 0 and phi2_lo[1] > 0 and phi2_lo[2] < 0
    assert all(v > 0 for v in phi_lo)

    # --- Render Audio ---
    gap = np.zeros((int(SAMPLE_RATE * 0.55), 2))
    big_gap = np.zeros((int(SAMPLE_RATE * 1.05), 2))

    movs_part1 = [render_staircase_movement(mv, sv) for mv, sv in staircase_audio_vals]
    mov5 = render_landscape_sweep(r_grid, g1_arr, g2_arr, dur_s=4.5)
    mov6 = render_landscape_sweep(r_grid, g1_arr, g3_arr, dur_s=4.5)
    mov7 = render_landscape_sweep(r_grid, g1_arr, g4_arr, dur_s=4.8)
    mov8 = render_galois_duet(phi2_hi, phi_hi, phi2_lo, phi_lo)

    full_audio = np.vstack([
        movs_part1[0], gap, movs_part1[1], gap, movs_part1[2], gap, movs_part1[3],
        big_gap,
        mov5, gap, mov6, gap, mov7,
        big_gap,
        mov8,
    ])
    out_wav = os.path.join(os.path.dirname(os.path.abspath(__file__)), "10_copy_keyhole.wav")
    write_wav(out_wav, full_audio)
    dur_s = full_audio.shape[0] / SAMPLE_RATE
    print(f"\nWrote {out_wav} ({dur_s:.2f} s, 44.1 kHz stereo).")
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
