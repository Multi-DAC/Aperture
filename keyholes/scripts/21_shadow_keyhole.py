"""
Keyhole #21 — The Shadow Keyhole
(Composition Rules, the Complex Two-Copy Illusion, and Higher-Order Interference)

Direct sequel to Keyhole #10 (2-linear copy keyhole), lifting the problem to
order-4 (r = 2, k = 4) quantum measures mu(S) = ||Psi(1_S^2)||^2 and their
order-2 shadows K(u, v) = T(1, 1, u, v) vs. K'(u, v) = <Psi(1.u), Psi(1.v)>:

  Part I  (M1-M2) — The Composition Keyhole (T (x) T vs. Psi (x) Psi):
      At order 2 (r = 1), tensoring the bilinear form and tensoring the
      amplitude coincide. At order 4 (r = 2), T (x) T and Psi (x) Psi split
      sharply in both directions:
      - M1 (Cloaked Control H(0.30) across N = 1..5 copies):
        With real positive-definite Gram matrix H(beta) on {e0^2, e1^2, e0 e1}
        satisfying <e0^2, e1^2> = -2 beta, ||e0 e1||^2 = beta = 0.30, every
        mixed entry of the polarized 4-linear tensor T vanishes identically
        (T_0011 = (-2 beta + 2 beta)/3 = 0). Under T^{x N} (L), the diagonal
        additivity defect stays exact 0.00e+00 across ALL N = 1..5 copies,
        completely hiding Psi(e0 e1) != 0. Under Psi^{x N} (R), N = 1 stays
        silent (0.00e+00), then N = 2..5 erupt in an alternating oscillation
        Delta_N = 4 beta^N + 2(-2 beta)^N = +1.080, -0.324, +0.292, -0.146.
      - M2 (Negative-Measure Collapse of T (x) T on M = [[-2, -2], [-2, 7]]):
        For the normalized 2-point scalar quartic measure mu(S) = (1_S^T M 1_S)^2
        (mu({0})=4, mu({1})=49, mu({0,1})=1), sweeping all 15 non-empty two-copy
        all 15 non-empty two-copy subsets keeps mu_{Psi x Psi}(S) >= 0 everywhere
        (L, +400 on the swap set and exact 0 on the 3-point L-shape), while
        mu_{T x T}(S) (R) breaks non-negativity outright on two subsets: -32 on
        the swap set S = {(0,1),(1,0)} and -432 on the L-shape {(0,0),(0,1),(1,0)}.

  Part II (M3-M4) — The Complex Copy Keyhole (N = 2 Illusion vs. N = 3 Crack):
      Under Psi (x) Psi with complex Psi: Sym^2(W) -> C^3, inner products
      enter as <Psi(e^a), Psi(e^b)>^2 (not |...|^2), so imaginary parts enter
      with a minus sign and can cancel real positive squares at N = 2:
      - M3 (Continuous Phase Sweep u_i in [0, 1.40 u_i*] at g = 0.25):
        Along the 1-copy-additive PSD family G(u_i) (p = q = 1, x = -g/2,
        u_r = -3g/8), sweeping u_i from real (u_i = 0) through the unique
        complex Groebner ray u_i* = (3 sqrt(5) / 8) g = 0.209631 and past it
        (strictly G > 0 throughout) sends the 2-copy defect (L, checked across
        ALL 16 two-copy subsets from explicit Cholesky vectors in C^3!) plunging
        from +0.3516 into exact dead silence (<= 1e-15 across all 16 subsets)
        at u_i*, then rebounding negative. On the exact same sweep, the 3-copy
        diagonal defect Delta_3 (R) climbs monotonically straight through the
        notch to exact (309/32) g^3 = +0.150879.
      - M4 (Multi-Copy Staircase N = 1..7 & Vandermonde Kill):
        Stepping N = 1..7 (the exact Vandermonde ceiling M = 3^2 - 2 = 7) on
        matched g = 0.25 compares real H(0.25) (L) vs. complex Groebner ray
        G_C(0.25) (R): unison silence at N = 1; L shatters at N = 2 (+0.7500)
        while R holds total 16-subset silence; R shatters at N = 3 (+0.1509)
        and rings cleanly through N = 7 with nonzero Vandermonde determinant.

  Part III (M5-M6) — The Order-4 CHSH Shadow (dim W = 9, dim Sym^2 W = 45):
      Exact order-4 CHSH measure mu(S) = ||Psi(1_S^2)||^2 realizing Tsirelson's
      2 sqrt(2) = 2.828427125 with exact 1-copy and 2-copy additivity on all
      measurement outcomes:
      - M5 (Polarized Shadow K vs. Amplitude Shadow K' across 65,535 subsets):
        On all 16 measured CHSH events, K(e,e) = K'(e,e) = mu(e) and
        K(e,e') = K'(e,e') = 0 to <= 1e-15. Scanning all 65,535 non-empty
        subsets of Omega = {+-1}^4 reveals that K'(1_S, 1_S) (L) stays strictly
        non-negative everywhere (strongly positive, SPJQM = Q^1), whereas the
        polarized shadow K(1_S, 1_S) = T(1,1,1_S,1_S) (R) fails weak positivity,
        sinking negative on unmeasured subsets down to -0.040440 (mask = 13740).
      - M6 (The Sorkin Ladder I_2 -> I_3 -> I_4 -> I_5 behind Tsirelson's Wall):
        Comparing the order-2 shadow K' (L) against its order-4 parent mu (R)
        across disjoint history families: locked unison on all 16 CHSH events
        and on I_2 (ordinary quantum interference), splitting wide open on I_3
        and I_4 (L exact zero, R roaring higher-order interference), and
        snapping back to shared silence on I_5 = 0.
"""

from pathlib import Path
import itertools
import time
import numpy as np
from scipy.linalg import cholesky, eigvalsh, svd
from scipy.io import wavfile

SR = 44100


# =============================================================================
# Audio helpers (clean, direct, consistent with Keyholes #1-#20)
# =============================================================================

def fade_env(n, sr=SR, attack=0.035, release=0.055):
    env = np.ones(n, dtype=float)
    na = min(int(attack * sr), n // 3)
    nr = min(int(release * sr), n // 3)
    if na > 0:
        env[:na] = 0.5 * (1.0 - np.cos(np.pi * np.arange(na) / na))
    if nr > 0:
        env[-nr:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(nr) / nr))
    return env


def synth_chord_env(freqs, amps, env_curve, sr=SR, phase_offset=0.0):
    n = len(env_curve)
    t = np.arange(n, dtype=float) / sr
    y = np.zeros(n, dtype=float)
    for idx, (f, a) in enumerate(zip(freqs, amps)):
        ph = phase_offset + 0.19 * idx
        y += a * (np.sin(2.0 * np.pi * f * t + ph) + 0.14 * np.sin(4.0 * np.pi * f * t + ph))
    return y * env_curve * fade_env(n, sr, attack=0.03, release=0.05)


def synth_fm_track(freq_curve, amp_curve=None, sr=SR, attack=0.035, release=0.055,
                   bright=0.16, buzz=None):
    n = len(freq_curve)
    phase = 2.0 * np.pi * np.cumsum(freq_curve) / sr
    y = np.sin(phase) + bright * np.sin(2.0 * phase) + 0.05 * np.sin(3.0 * phase)
    if buzz is not None:
        # Extra odd harmonics to give negative/crack regions a distinct tactile grit
        y += buzz * (0.28 * np.sin(3.0 * phase) + 0.20 * np.sin(5.0 * phase) + 0.14 * np.sin(7.0 * phase))
    if amp_curve is not None:
        y *= amp_curve
    return y * fade_env(n, sr, attack, release)


def interp_curve(vals, n_samples):
    x_old = np.linspace(0.0, 1.0, len(vals))
    x_new = np.linspace(0.0, 1.0, n_samples)
    return np.interp(x_new, x_old, vals)


def silence(sec, sr=SR):
    return np.zeros((int(round(sec * sr)), 2), dtype=float)


def chime_marker(freq=440.0, dur=0.18, amp=0.22, sr=SR):
    n = int(round(dur * sr))
    t = np.arange(n, dtype=float) / sr
    env = np.exp(-t / 0.055) * fade_env(n, sr, attack=0.005, release=0.04)
    y = amp * (np.sin(2.0 * np.pi * freq * t) + 0.25 * np.sin(4.0 * np.pi * freq * t)) * env
    return np.column_stack([y, y])


def make_step_tone(dur, base_freq, crack_level=0.0, is_negative=False, sr=SR,
                   phase_offset=0.0, pure_amp=0.34):
    """Render one discrete step: pure harmonic if crack_level == 0, detuned/gritty if cracked."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=float) / sr
    env = fade_env(n, sr, attack=0.022, release=0.045)
    # Slight natural decay within each step for musical phrasing
    shape = 0.78 + 0.22 * np.exp(-t / (0.35 * dur))
    if crack_level <= 1e-12:
        # Clean just-intonation unison + gentle octave
        y = pure_amp * (np.sin(2.0 * np.pi * base_freq * t + phase_offset)
                        + 0.18 * np.sin(4.0 * np.pi * base_freq * t + phase_offset))
        return y * env * shape
    # Map crack magnitude cleanly to pitch displacement + beating/grit
    mag = float(np.clip(crack_level, 0.0, 1.0))
    if is_negative:
        # Plunge downward into dark tritone / sub-octave buzz
        f_main = base_freq * (2.0 ** (-0.55 - 0.55 * mag))
        f_beat = f_main * (1.0 + 0.045 + 0.03 * mag)
        y = (0.48 + 0.34 * mag) * (
            0.65 * np.sin(2.0 * np.pi * f_main * t + phase_offset)
            + 0.45 * np.sin(2.0 * np.pi * f_beat * t)
            + 0.28 * np.sin(6.0 * np.pi * f_main * t)
            + 0.18 * np.sin(10.0 * np.pi * f_main * t)
        )
    else:
        # Rise brightly with sharp minor-second / tritone shimmer
        f_main = base_freq * (2.0 ** (0.30 + 0.75 * mag))
        f_clash = f_main * (16.0 / 15.0)
        y = (0.42 + 0.36 * mag) * (
            0.70 * np.sin(2.0 * np.pi * f_main * t + phase_offset)
            + 0.35 * np.sin(2.0 * np.pi * f_clash * t)
            + 0.22 * np.sin(4.0 * np.pi * f_main * t)
        )
    return y * env * shape


# =============================================================================
# Part I — Exact Algebra for Composition Rules: T (x) T vs. Psi (x) Psi
# =============================================================================

def symmetric_4tensor_from_real_gram(G):
    """
    Build the exact polarized 4-linear tensor T_{ijkl} on 2 points {0, 1} from
    the real 3x3 Gram matrix G of (v0 = Psi(e0^2), v1 = Psi(e1^2), v01 = Psi(e0 e1)).

    Index map for unordered pairs {a, b} -> Gram index:
      (0,0) -> 0, (1,1) -> 1, (0,1) or (1,0) -> 2.
    """
    pair_idx = {(0, 0): 0, (1, 1): 1, (0, 1): 2, (1, 0): 2}
    T = np.zeros((2, 2, 2, 2), dtype=float)
    for i, j, k, l in itertools.product((0, 1), repeat=4):
        p1 = G[pair_idx[(i, j)], pair_idx[(k, l)]]
        p2 = G[pair_idx[(i, k)], pair_idx[(j, l)]]
        p3 = G[pair_idx[(i, l)], pair_idx[(j, k)]]
        T[i, j, k, l] = (p1 + p2 + p3) / 3.0
    return T


def verify_polarization_2pt(G, T):
    """Independently verify T matches exact 4th-order polarization of mu(u) = ||Psi(u^2)||^2."""
    def mu_vec(u):
        w = np.array([u[0] * u[0], u[1] * u[1], 2.0 * u[0] * u[1]], dtype=float)
        return float(w @ G @ w)

    rng = np.random.default_rng(2101)
    max_err = 0.0
    for _ in range(12):
        us = rng.normal(size=(4, 2))
        t_val = np.einsum('ijkl,i,j,k,l->', T, us[0], us[1], us[2], us[3])
        pol = 0.0
        for eps in itertools.product((-1.0, 1.0), repeat=4):
            sgn = eps[0] * eps[1] * eps[2] * eps[3]
            comb = sum(eps[a] * us[a] for a in range(4))
            pol += sgn * mu_vec(comb)
        pol /= (16.0 * 24.0)
        max_err = max(max_err, abs(t_val - pol))
    return max_err


def diag_defect_T_tensor(T, N):
    """
    Exact diagonal-union additivity defect for T^{x N} on S_N = e0^{x N} + e1^{x N}:
      (T^{x N})(1_{S_N}^4) - T(e0^4)^N - T(e1^4)^N
      = sum_{i,j,k,l in {0,1}} T_{ijkl}^N - T_{0000}^N - T_{1111}^N.
    """
    return float(np.sum(T ** N) - (T[0, 0, 0, 0] ** N) - (T[1, 1, 1, 1] ** N))


def diag_defect_Psi_tensor(G, N):
    """
    Exact diagonal-union additivity defect for Psi^{x N} on S_N = e0^{x N} + e1^{x N}
    from the 3x3 Hermitian Gram matrix G of (Psi(e0^2), Psi(e1^2), Psi(e0 e1)).

    Since Phi((e0^{x N} + e1^{x N})^2) = (e0^2)^{x N} + (e1^2)^{x N} + 2 (e0 e1)^{x N},
    ||Psi^{x N}(Phi(1_{S_N}^2))||^2 = sum_{a,b in {0,1,2}} c_a c_b G_{ab}^N
    with c = (1, 1, 2).
    """
    c = np.array([1.0, 1.0, 2.0], dtype=float)
    val = np.sum(np.outer(c, c) * (G ** N))
    # For Hermitian G, sum c_a c_b G_{ab}^N is strictly real
    assert abs(np.imag(val)) < 1e-13
    return float(np.real(val) - np.real(G[0, 0]) ** N - np.real(G[1, 1]) ** N)


def two_copy_all_subsets_from_vectors(V_cols):
    """
    Given explicit amplitude vectors V_cols = [v0, v1, v01] (shape d x 3, real or complex),
    independently compute mu_{Psi x Psi}(S) for ALL 16 subsets S of {0, 1}^2 directly via
    the explicit 2-copy amplitude vector in C^d (x) C^d, plus exact additivity defects
    mu_2(S) - sum_{(a,b) in S} mu_1(a) mu_1(b).
    """
    d = V_cols.shape[0]
    F = np.zeros((2, 2, d), dtype=complex)
    F[0, 0] = V_cols[:, 0]
    F[1, 1] = V_cols[:, 1]
    F[0, 1] = V_cols[:, 2]
    F[1, 0] = V_cols[:, 2]

    mu1 = [float(np.real(np.vdot(V_cols[:, 0], V_cols[:, 0]))),
           float(np.real(np.vdot(V_cols[:, 1], V_cols[:, 1])))]

    vals = np.zeros(16, dtype=float)
    defects = np.zeros(16, dtype=float)
    for mask in range(16):
        Vmat = np.zeros((2, 2), dtype=float)
        add_sum = 0.0
        for idx, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            if (mask >> idx) & 1:
                Vmat[a, b] = 1.0
                add_sum += mu1[a] * mu1[b]
        # Phi(1_S^2) maps to sum_{i,j,k,l} V_{ij} V_{kl} F[i,k] (x) F[j,l]
        amp = np.einsum('ij,kl,ikp,jlq->pq', Vmat, Vmat, F, F)
        val = float(np.real(np.vdot(amp.ravel(), amp.ravel())))
        vals[mask] = val
        defects[mask] = val - add_sum
    return vals, defects


def two_copy_T_all_subsets(T):
    """Compute (T (x) T)(1_S, 1_S, 1_S, 1_S) for all 16 subsets S of {0, 1}^2."""
    vals = np.zeros(16, dtype=float)
    for mask in range(16):
        Vmat = np.zeros((2, 2), dtype=float)
        for idx, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            if (mask >> idx) & 1:
                Vmat[a, b] = 1.0
        # sum_{a1..a4, b1..b4} V_{a1 b1} V_{a2 b2} V_{a3 b3} V_{a4 b4} T_{a1 a2 a3 a4} T_{b1 b2 b3 b4}
        vals[mask] = float(np.einsum(
            'ae,bf,cg,dh,abcd,efgh->',
            Vmat, Vmat, Vmat, Vmat, T, T, optimize=True
        ))
    return vals


def build_part1():
    print("=" * 72)
    print("PART I — The Composition Keyhole (T (x) T vs. Psi (x) Psi)")
    print("=" * 72)

    # M1: Cloaked control H(beta = 0.30) across N = 1..5 copies
    beta = 0.30
    H = np.array([
        [1.0, -2.0 * beta, 0.0],
        [-2.0 * beta, 1.0, 0.0],
        [0.0, 0.0, beta],
    ], dtype=float)
    eigs_H = eigvalsh(H)
    T_H = symmetric_4tensor_from_real_gram(H)
    pol_err_H = verify_polarization_2pt(H, T_H)
    # Check off-diagonal entries of T_H
    off_mask = np.ones((2, 2, 2, 2), dtype=bool)
    off_mask[0, 0, 0, 0] = False
    off_mask[1, 1, 1, 1] = False
    max_T_off = float(np.max(np.abs(T_H[off_mask])))

    Ns = [1, 2, 3, 4, 5]
    def_T = [diag_defect_T_tensor(T_H, N) for N in Ns]
    def_Psi = [diag_defect_Psi_tensor(H, N) for N in Ns]
    # Also verify N = 2 directly from Cholesky vectors
    V_H = cholesky(H, lower=False)
    vals2_H, defs2_H = two_copy_all_subsets_from_vectors(V_H)
    # diag mask = (0,0) and (1,1) -> bits 0 and 3 -> mask = 9
    assert abs(defs2_H[9] - def_Psi[1]) < 1e-14

    print(f"  [M1] Cloaked Control H(beta={beta:.2f}): eigs = {np.round(eigs_H, 4)}, "
          f"pol_err = {pol_err_H:.2e}, max|T_offdiag| = {max_T_off:.2e}")
    for N, dT, dP in zip(Ns, def_T, def_Psi):
        print(f"       N={N}: Delta_N(T^xN) = {dT:+.2e}   |   Delta_N(Psi^xN) = {dP:+.6f}")

    # M2: Scalar 2-point measure M = [[-2, -2], [-2, 7]]
    M = np.array([[-2.0, -2.0], [-2.0, 7.0]], dtype=float)
    v_M = np.array([[M[0, 0], M[1, 1], M[0, 1]]], dtype=float)  # 1 x 3 scalar amplitude
    G_M = v_M.T @ v_M
    T_M = symmetric_4tensor_from_real_gram(G_M)
    pol_err_M = verify_polarization_2pt(G_M, T_M)
    mu1_M = [float((e @ M @ e) ** 2) for e in (np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0]))]
    vals_Psi_M, _ = two_copy_all_subsets_from_vectors(v_M)
    vals_T_M = two_copy_T_all_subsets(T_M)

    # Non-empty subsets masks 1..15; swap set is {(0,1), (1,0)} -> bits 1 and 2 -> mask = 6
    neg_masks_T = [m for m in range(1, 16) if vals_T_M[m] < -1e-12]
    min_Psi_M = float(np.min(vals_Psi_M[1:]))
    min_T_M = float(np.min(vals_T_M[1:]))
    print(f"  [M2] Normalized scalar M = [[-2,-2],[-2,7]]: mu_1({{0}},{{1}},{{0,1}}) = {mu1_M}, "
          f"pol_err = {pol_err_M:.2e}")
    print(f"       All 15 non-empty 2-copy subsets: min(Psi x Psi) = {min_Psi_M:+.4f}, "
          f"min(T x T) = {min_T_M:+.4f} (neg masks = {neg_masks_T})")
    print(f"       Swap set S={{(0,1),(1,0)}} (mask=6): Psi x Psi = {vals_Psi_M[6]:+.1f}  |  "
          f"T x T = {vals_T_M[6]:+.1f}")
    print(f"       L-shape  S={{(0,0),(0,1),(1,0)}} (mask=7): Psi x Psi = {vals_Psi_M[7]:+.1f}  |  "
          f"T x T = {vals_T_M[7]:+.1f}")

    # --- Audio for M1 (5.25 s): 5 copy steps, L = T^xN (silent consonance), R = Psi^xN (alternating ring) ---
    step_dur_m1 = 1.05
    L_m1_parts, R_m1_parts = [], []
    for N, dT, dP in zip(Ns, def_T, def_Psi):
        # L: T^{xN} stays locked on pure A3 = 220 Hz unison (defect = 0)
        L_m1_parts.append(make_step_tone(step_dur_m1, 220.0, crack_level=0.0, phase_offset=0.1 * N))
        # R: Psi^{xN} matches at N=1, then alternates bright positive / dark negative defects
        if abs(dP) < 1e-12:
            R_m1_parts.append(make_step_tone(step_dur_m1, 220.0, crack_level=0.0, phase_offset=0.1 * N))
        else:
            lvl = float(np.clip(np.log10(1.0 + 18.0 * abs(dP)) / np.log10(21.0), 0.18, 1.0))
            R_m1_parts.append(make_step_tone(
                step_dur_m1, 220.0, crack_level=lvl, is_negative=(dP < 0.0), phase_offset=0.2 * N
            ))
    M1 = np.column_stack([np.concatenate(L_m1_parts), np.concatenate(R_m1_parts)])

    # --- Audio for M2 (5.4 s): all 15 non-empty 2-copy subsets sorted by T x T descending ---
    # First 13 subsets are >= 0 in both apertures; then mask=6 (-32) and mask=7 (-432) plunge negative on R!
    order_m2 = sorted(range(1, 16), key=lambda m: vals_T_M[m], reverse=True)
    L_m2_parts, R_m2_parts = [], []
    for m in order_m2:
        vP = vals_Psi_M[m]
        vT = vals_T_M[m]
        fL = 220.0 * (2.0 ** (0.14 * np.log10(1.0 + max(vP, 0.0))))
        if vT >= -1e-12:
            fR = 220.0 * (2.0 ** (0.14 * np.log10(1.0 + max(vT, 0.0))))
            L_m2_parts.append(make_step_tone(0.24, fL, crack_level=0.0, pure_amp=0.36))
            R_m2_parts.append(make_step_tone(0.24, fR, crack_level=0.0, pure_amp=0.36))
        else:
            # Negative-measure subsets (mask=6: -32 vs +400, mask=7: -432 vs exact 0)
            dur_neg = 1.05 if m == 6 else 1.25
            lvl_neg = 0.62 if m == 6 else 1.00
            amp_L = 0.44 if vP > 1e-12 else 0.09  # mask=7 hits exact zero destructive interference on L
            L_m2_parts.append(make_step_tone(dur_neg, fL, crack_level=0.0, pure_amp=amp_L))
            R_m2_parts.append(make_step_tone(dur_neg, 220.0, crack_level=lvl_neg, is_negative=True))
    M2 = np.column_stack([np.concatenate(L_m2_parts), np.concatenate(R_m2_parts)])

    return M1, M2


# =============================================================================
# Part II — The Complex Copy Keyhole (N = 2 Illusion vs. N = 3 Crack)
# =============================================================================

def complex_gram_family(g, u_i, p=1.0, q=1.0):
    """1-copy-additive complex 3x3 Gram matrix parameterized by imaginary part u_i."""
    x = -0.5 * g
    u = (-3.0 / 8.0) * g + 1j * u_i
    return np.array([
        [p, x, u],
        [x, q, u],
        [np.conj(u), np.conj(u), g],
    ], dtype=complex)


def build_part2():
    print("\n" + "=" * 72)
    print("PART II — The Complex Copy Keyhole (N = 2 Illusion vs. N = 3 Crack)")
    print("=" * 72)

    g = 0.25
    u_star = (3.0 * np.sqrt(5.0) / 8.0) * g
    u_psd_max = np.sqrt(103.0) / 32.0  # exact PSD boundary for p=q=1, g=0.25
    u_sweep_max = 1.40 * u_star
    assert u_sweep_max < u_psd_max

    # Exact verification at the Groebner ray u_i = u_star
    G_star = complex_gram_family(g, u_star)
    eigs_star = eigvalsh(G_star)
    det_exact = g * (g + 2.0) * (16.0 - 35.0 * g) / 32.0
    det_num = float(np.real(np.linalg.det(G_star)))
    V_star = cholesky(G_star, lower=False)  # V_star^H V_star = G_star
    chol_err = float(np.max(np.abs(V_star.conj().T @ V_star - G_star)))
    vals2_star, defs2_star = two_copy_all_subsets_from_vectors(V_star)
    max_def2_star = float(np.max(np.abs(defs2_star)))
    d1_star = diag_defect_Psi_tensor(G_star, 1)
    d2_star = diag_defect_Psi_tensor(G_star, 2)
    d3_star = diag_defect_Psi_tensor(G_star, 3)
    d3_exact = (309.0 / 32.0) * (g ** 3)

    # Also check shadow K' failure on G_star:
    # Psi(1 . e0) = Psi(e0^2 + e0 e1) = v0 + v01, Psi(1 . e1) = v1 + v01
    Kp_00 = float(np.real(np.vdot(V_star[:, 0] + V_star[:, 2], V_star[:, 0] + V_star[:, 2])))
    Kp_01 = float(np.real(np.vdot(V_star[:, 0] + V_star[:, 2], V_star[:, 1] + V_star[:, 2])))

    print(f"  [M3] Complex Groebner ray (g={g:.2f}, u_i*={u_star:.6f}, u_psd_max={u_psd_max:.6f}):")
    print(f"       eigs(G*) = {np.round(eigs_star, 6)}, det err = {abs(det_num - det_exact):.2e}, "
          f"Cholesky err = {chol_err:.2e}")
    print(f"       ALL 16 two-copy subsets (explicit C^3 vectors): max|defect| = {max_def2_star:.2e}")
    print(f"       Delta_1 = {d1_star:+.2e}, Delta_2 = {d2_star:+.2e}, "
          f"Delta_3 = {d3_star:+.6f} (exact 309g^3/32 = {d3_exact:+.6f}, err = {abs(d3_star - d3_exact):.2e})")
    print(f"       Shadow K'(e0,e0) = {Kp_00:.6f} (vs mu(e0)=1.0, err=+{Kp_00-1.0:.4f}=g/4); "
          f"K'(e0,e1) = {Kp_01:+.6f} (=-g/4)")

    # Continuous sweep u_i in [0, 1.40 u_star] (241 points, exact Cholesky at every point)
    n_grid = 241
    u_grid = np.linspace(0.0, u_sweep_max, n_grid)
    # Include exact u_star right inside the grid
    star_idx = int(np.argmin(np.abs(u_grid - u_star)))
    u_grid[star_idx] = u_star

    d2_curve = np.zeros(n_grid)
    max16_curve = np.zeros(n_grid)
    d3_curve = np.zeros(n_grid)
    min_eig_curve = np.zeros(n_grid)
    for idx, ui in enumerate(u_grid):
        Gu = complex_gram_family(g, ui)
        min_eig_curve[idx] = float(eigvalsh(Gu)[0])
        Vu = cholesky(Gu, lower=False)
        _, defs2_u = two_copy_all_subsets_from_vectors(Vu)
        d2_curve[idx] = diag_defect_Psi_tensor(Gu, 2)
        max16_curve[idx] = float(np.max(np.abs(defs2_u)))
        d3_curve[idx] = diag_defect_Psi_tensor(Gu, 3)

    print(f"       Sweep u_i in [0, {u_sweep_max:.4f}]: min_eig >= {np.min(min_eig_curve):.5f} > 0 throughout")
    print(f"       At u_i=0 (real):      Delta_2 = {d2_curve[0]:+.6f}, max16 = {max16_curve[0]:.6f}, Delta_3 = {d3_curve[0]:+.6f}")
    print(f"       At u_i=u_i* (notch):  Delta_2 = {d2_curve[star_idx]:+.2e}, max16 = {max16_curve[star_idx]:.2e}, Delta_3 = {d3_curve[star_idx]:+.6f}")
    print(f"       At u_i=1.40 u_i*:     Delta_2 = {d2_curve[-1]:+.6f}, max16 = {max16_curve[-1]:.6f}, Delta_3 = {d3_curve[-1]:+.6f}")

    # M4: Multi-copy staircase N = 1..7 (exact Vandermonde bound M = 3^2 - 2 = 7)
    G_real = np.array([
        [1.0, -2.0 * g, 0.0],
        [-2.0 * g, 1.0, 0.0],
        [0.0, 0.0, g],
    ], dtype=float)
    Ns = list(range(1, 8))
    dR_stair = [diag_defect_Psi_tensor(G_real, N) for N in Ns]
    dC_stair = [diag_defect_Psi_tensor(G_star, N) for N in Ns]

    # Exact Vandermonde check on the 4 distinct nonzero off-diagonal Gram values of G_star
    u_val = (-3.0 / 8.0) * g + 1j * u_star
    distinct_mus = np.array([g, -0.5 * g, u_val, np.conj(u_val)], dtype=complex)
    weights_mus = np.array([4.0, 2.0, 4.0, 4.0], dtype=float)
    V_vand = np.array([[mu ** N for mu in distinct_mus] for N in range(1, 5)], dtype=complex)
    vand_det = abs(np.linalg.det(V_vand))
    vand_recon_err = max(
        abs(np.real(np.sum(weights_mus * (distinct_mus ** N))) - dC_stair[N - 1])
        for N in Ns
    )
    print(f"  [M4] Copy staircase N = 1..7 (matched g={g:.2f}, Vandermonde ceiling M=7):")
    print(f"       4-term Vandermonde |det| = {vand_det:.6e} > 0, formula recon err = {vand_recon_err:.2e}")
    for N, dr, dc in zip(Ns, dR_stair, dC_stair):
        print(f"       N={N}: Real H(0.25) Delta_N = {dr:+.6f}   |   Complex G*(0.25) Delta_N = {dc:+.6f}")

    # --- Audio for M3 (6.8 s): smooth phase sweep with brief hold at the notch u_i* ---
    # Build a piecewise time map that glides smoothly 0 -> u_star (3.0 s), lingers near u_star (1.3 s), then glides to 1.40 u_star (2.5 s)
    n_a = int(round(3.0 * SR))
    n_h = int(round(1.3 * SR))
    n_b = int(round(2.5 * SR))
    # Smooth cosine-eased trajectory in u_i
    s_a = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_a)))
    u_t_a = u_star * s_a
    u_t_h = np.full(n_h, u_star)
    s_b = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_b)))
    u_t_b = u_star + (u_sweep_max - u_star) * s_b
    u_t = np.concatenate([u_t_a, u_t_h, u_t_b])
    n_m3 = len(u_t)

    # Exact closed-form Delta_2(u_i) and Delta_3(u_i) verified against grid to machine precision
    d2_t = (45.0 / 8.0) * (g ** 2) - 8.0 * (u_t ** 2)
    d3_t = (213.0 / 64.0) * (g ** 3) + 9.0 * g * (u_t ** 2)
    assert np.max(np.abs(np.interp(u_grid, u_grid, d2_curve) - ((45.0 / 8.0) * g ** 2 - 8.0 * u_grid ** 2))) < 1e-14
    assert np.max(np.abs(np.interp(u_grid, u_grid, d3_curve) - ((213.0 / 64.0) * g ** 3 + 9.0 * g * u_grid ** 2))) < 1e-14

    # Left channel = 2-copy defect: amplitude drops smoothly to exact 0.000 at u_i*, pitch glides through A3 (220 Hz)
    # Use soft power curve on |d2_t| so the silence notch is unmistakable and clean
    d2_norm = np.abs(d2_t) / np.max(np.abs(d2_t))
    amp_L_m3 = 0.52 * (d2_norm ** 0.72)
    freq_L_m3 = 220.0 * (2.0 ** (0.85 * np.sign(d2_t) * (d2_norm ** 0.75)))
    buzz_L_m3 = 0.75 * np.clip(-d2_t / np.max(np.abs(d2_t)), 0.0, 1.0)
    L_m3 = synth_fm_track(freq_L_m3, amp_curve=amp_L_m3, bright=0.18, buzz=buzz_L_m3)

    # Right channel = 3-copy defect: climbs steadily in pitch & brightness straight through the notch!
    d3_rel = (d3_t - d3_t[0]) / (d3_t[-1] - d3_t[0])
    freq_R_m3 = 275.0 * (2.0 ** (0.88 * d3_rel))  # C#4 -> ~506 Hz climbing cleanly
    amp_R_m3 = 0.30 + 0.28 * d3_rel
    R_m3 = synth_fm_track(freq_R_m3, amp_curve=amp_R_m3, bright=0.22)

    # Gentle center reference pulse right at the notch center so the silence on L pops against R's bright climb
    M3 = np.column_stack([L_m3, R_m3])

    # --- Audio for M4 (6.0 s): Copy staircase N = 1..7 ---
    # L = Real H(0.25), R = Complex G*(0.25). Give N=1,2,3 slightly more breathing room (0.95s) and N=4..7 (0.78s)
    durs_m4 = [0.95, 1.05, 1.05, 0.75, 0.75, 0.75, 0.75]
    L_m4_parts, R_m4_parts = [], []
    for N, dur, dr, dc in zip(Ns, durs_m4, dR_stair, dC_stair):
        if abs(dr) < 1e-12:
            L_m4_parts.append(make_step_tone(dur, 220.0, crack_level=0.0))
        else:
            lvl_r = float(np.clip(np.log10(1.0 + 35.0 * abs(dr)) / np.log10(28.0), 0.16, 1.0))
            L_m4_parts.append(make_step_tone(dur, 220.0, crack_level=lvl_r, is_negative=(dr < 0.0)))
        if abs(dc) < 1e-12:
            R_m4_parts.append(make_step_tone(dur, 220.0, crack_level=0.0))
        else:
            lvl_c = float(np.clip(np.log10(1.0 + 35.0 * abs(dc)) / np.log10(28.0), 0.16, 1.0))
            R_m4_parts.append(make_step_tone(dur, 220.0, crack_level=lvl_c, is_negative=(dc < 0.0)))
    M4 = np.column_stack([np.concatenate(L_m4_parts), np.concatenate(R_m4_parts)])

    return M3, M4


# =============================================================================
# Part III — The Order-4 CHSH Shadow (65,535 Subsets & Sorkin Ladder)
# =============================================================================

def build_part3():
    print("\n" + "=" * 72)
    print("PART III — The Order-4 CHSH Shadow (dim W = 9, dim Sym^2 W = 45)")
    print("=" * 72)

    rng = np.random.default_rng(1222)
    MON = [(s, t) for s in (None, 0, 1) for t in (None, 0, 1)]
    PTS = list(itertools.product((1, -1), repeat=4))  # 16 histories (a0, a1, b0, b1)
    B = np.array([
        [(1 if s is None else p[s]) * (1 if t is None else p[2 + t]) for s, t in MON]
        for p in PTS
    ], dtype=float)  # 16 x 9
    PW = B.T / 16.0  # 9 x 16 projector onto W in monomial basis
    SET = list(itertools.product((0, 1), (0, 1)))

    def ev_vec(x, y, a, b):
        v = np.zeros(9, dtype=float)
        v[0] = 1.0
        v[MON.index((x, None))] = a
        v[MON.index((None, y))] = b
        v[MON.index((x, y))] = a * b
        return v

    IDX = [(i, j) for i in range(9) for j in range(i, 9)]  # 45 symmetric pairs

    def sym2(u, v):
        return np.array(
            [(u[i] * v[j] + u[j] * v[i]) if i < j else (u[i] * v[i]) for i, j in IDX],
            dtype=float,
        )

    # Killed subspace span{e . e' : e != e' in same joint setting}
    kill_rows = []
    for x, y in SET:
        es = [ev_vec(x, y, a, b) for a in (1, -1) for b in (1, -1)]
        for i in range(4):
            for j in range(i):
                kill_rows.append(sym2(es[i], es[j]))
    A_kill = np.array(kill_rows, dtype=float)  # 24 x 45
    _, s_kill, vt_kill = svd(A_kill, full_matrices=True)
    rank_kill = int(np.sum(s_kill > 1e-9))
    N_quot = vt_kill[rank_kill:]  # (45 - rank_kill) x 45 = 25 x 45 quotient basis

    # Tsirelson's 2-qubit state vectors carrying 1 . m_k
    I2 = np.eye(2)
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    Z = np.diag([1.0, -1.0])
    c = 1.0 / np.sqrt(2.0)
    a_ops = [Z, X]
    b_ops = [c * (Z + X), c * (Z - X)]
    phi = np.array([1.0, 0.0, 0.0, 1.0]) * c
    ops = np.array([
        np.kron(I2 if s is None else a_ops[s], I2 if t is None else b_ops[t]) @ phi
        for s, t in MON
    ], dtype=float)  # 9 x 4

    one = np.zeros(9, dtype=float)
    one[0] = 1.0
    q1 = np.array([N_quot @ sym2(one, np.eye(9)[k]) for k in range(9)], dtype=float)  # 9 x 25
    q1_pinv = np.linalg.pinv(q1)
    L_map = q1_pinv @ ops  # 25 x 4
    Pn = np.eye(N_quot.shape[0]) - q1_pinv @ q1
    extra = Pn @ rng.normal(size=(N_quot.shape[0], 3)) * 0.5  # 25 x 3, orthogonal to all 1.m
    Psi = np.vstack([L_map.T, extra.T]) @ N_quot  # 7 x 45

    # Precompute tensor F[i, j, p] = Psi[p, sym_index(i, j)] (9 x 9 x 7)
    F_ten = np.zeros((9, 9, Psi.shape[0]), dtype=float)
    for n_idx, (i, j) in enumerate(IDX):
        F_ten[i, j] = Psi[:, n_idx]
        F_ten[j, i] = Psi[:, n_idx]

    # Helpers on 16-point indicators
    def coef(S):
        return PW @ S

    def psi_vec(v):
        return np.einsum('i,j,ijp->p', v, v, F_ten)

    def mu(S):
        v = coef(S)
        pv = psi_vec(v)
        return float(np.dot(pv, pv))

    def mu2(Tmat):
        V = PW @ Tmat @ PW.T
        amp = np.einsum('ij,kl,ikp,jlq->pq', V, V, F_ten, F_ten, optimize=True)
        return float(np.sum(amp * amp))

    # Build the 16 measurement event indicators
    ind = {
        (x, y, A_, B_): np.array([float(p[x] == A_ and p[2 + y] == B_) for p in PTS])
        for x, y in SET for A_ in (1, -1) for B_ in (1, -1)
    }
    probs = {k: mu(v) for k, v in ind.items()}
    chsh = sum(((-1) ** (x * y)) * A_ * B_ * p for (x, y, A_, B_), p in probs.items())

    # Verify 1-copy additivity on all 4 settings x 15 unions
    worst_1copy = 0.0
    for x, y in SET:
        es = [ind[(x, y, A_, B_)] for A_ in (1, -1) for B_ in (1, -1)]
        ps = [mu(e) for e in es]
        for m in range(1, 16):
            S_u = sum(es[i] for i in range(4) if (m >> i) & 1)
            worst_1copy = max(worst_1copy, abs(mu(S_u) - sum(ps[i] for i in range(4) if (m >> i) & 1)))

    # Verify 2-copy additivity on all 4 diagonal joint settings + 64 random unions
    worst_2copy = 0.0
    for x, y in SET:
        es = [ind[(x, y, A_, B_)] for A_ in (1, -1) for B_ in (1, -1)]
        T_diag = sum(np.outer(e, e) for e in es)
        worst_2copy = max(worst_2copy, abs(mu2(T_diag) - sum(mu(e) ** 2 for e in es)))
    for _ in range(64):
        s1, s2 = SET[rng.integers(4)], SET[rng.integers(4)]
        E1 = [ind[s1 + (A_, B_)] for A_ in (1, -1) for B_ in (1, -1)]
        E2 = [ind[s2 + (A_, B_)] for A_ in (1, -1) for B_ in (1, -1)]
        Km = rng.integers(0, 2, (4, 4))
        Tm = sum(Km[i, j] * np.outer(E1[i], E2[j]) for i in range(4) for j in range(4))
        worst_2copy = max(worst_2copy, abs(mu2(Tm) - sum(Km[i, j] * mu(E1[i]) * mu(E2[j])
                                                         for i in range(4) for j in range(4))))

    # Build BOTH shadows in the 9D monomial basis:
    # 1) Amplitude shadow K'(u, v) = <Psi(1.u), Psi(1.v)>
    #    Matrix M_1[p, i] = Psi(1 . m_i)_p = F_ten[0, i, p]
    M_1 = F_ten[0, :, :].T  # 7 x 9
    Kprime_mat = M_1.T @ M_1  # 9 x 9, PSD by construction!
    Kprime_ops_err = float(np.max(np.abs(Kprime_mat - ops @ ops.T)))

    # 2) Polarized shadow K(u, v) = T(1, 1, u, v) = (1/3)<Psi(1^2), Psi(u.v)> + (2/3)<Psi(1.u), Psi(1.v)>
    psi_11 = F_ten[0, 0, :]  # Psi(1^2), shape (7,)
    # <Psi(1^2), Psi(m_i . m_j)> = sum_p psi_11[p] * F_ten[i, j, p]
    K_first = np.einsum('p,ijp->ij', psi_11, F_ten)  # 9 x 9
    Kpol_mat = (1.0 / 3.0) * K_first + (2.0 / 3.0) * Kprime_mat  # 9 x 9

    # Independently verify Kpol_mat against 4th-order polarization of mu on random pairs (u, v)
    pol_err_chsh = 0.0
    for _ in range(10):
        u_r = rng.normal(size=9)
        v_r = rng.normal(size=9)
        u_list = [one, one, u_r, v_r]
        pol = 0.0
        for eps in itertools.product((-1.0, 1.0), repeat=4):
            sgn = eps[0] * eps[1] * eps[2] * eps[3]
            comb = sum(eps[a] * u_list[a] for a in range(4))
            pv = psi_vec(comb)
            pol += sgn * float(np.dot(pv, pv))
        pol /= (16.0 * 24.0)
        pol_err_chsh = max(pol_err_chsh, abs(float(u_r @ Kpol_mat @ v_r) - pol))

    # Verify BOTH K and K' agree with mu on all 16 measured events and vanish on distinct pairs
    ev_err_K = max(abs(float(coef(v) @ Kpol_mat @ coef(v)) - probs[k]) for k, v in ind.items())
    ev_err_Kp = max(abs(float(coef(v) @ Kprime_mat @ coef(v)) - probs[k]) for k, v in ind.items())
    zero_err_K = 0.0
    zero_err_Kp = 0.0
    for x, y in SET:
        es = [coef(ind[(x, y, A_, B_)]) for A_ in (1, -1) for B_ in (1, -1)]
        for i in range(4):
            for j in range(i):
                zero_err_K = max(zero_err_K, abs(float(es[i] @ Kpol_mat @ es[j])))
                zero_err_Kp = max(zero_err_Kp, abs(float(es[i] @ Kprime_mat @ es[j])))

    # Exhaustive vectorized scan of ALL 65,535 non-empty subsets of Omega = {0..15}
    masks = np.arange(1, 1 << 16, dtype=np.uint32)
    bits = ((masks[:, None] >> np.arange(16, dtype=np.uint32)) & 1).astype(float)  # 65535 x 16
    V_all = bits @ PW.T  # 65535 x 9
    Kprime_all = np.einsum('ni,ij,nj->n', V_all, Kprime_mat, V_all)
    Kpol_all = np.einsum('ni,ij,nj->n', V_all, Kpol_mat, V_all)

    min_Kp = float(np.min(Kprime_all))
    min_Kpol = float(np.min(Kpol_all))
    worst_mask = int(masks[int(np.argmin(Kpol_all))])
    n_neg_Kpol = int(np.sum(Kpol_all < -1e-12))
    n_neg_Kp = int(np.sum(Kprime_all < -1e-12))
    worst_pop = int(bin(worst_mask).count('1'))
    eigs_Kpol = eigvalsh(Kpol_mat)
    eigs_Kp = eigvalsh(Kprime_mat)

    print(f"  [M5] CHSH = {chsh:.9f} (2 sqrt 2 = {2*np.sqrt(2):.9f}), rank_kill = {rank_kill}/45")
    print(f"       1-copy additivity err = {worst_1copy:.2e}, 2-copy additivity err = {worst_2copy:.2e}")
    print(f"       Kpol vs 4th-order polarization err = {pol_err_chsh:.2e}, K' vs ops@ops.T err = {Kprime_ops_err:.2e}")
    print(f"       On all 16 measured events: max|K-mu|={ev_err_K:.2e}, max|K'-mu|={ev_err_Kp:.2e}; "
          f"off-diag zeros: K={zero_err_K:.2e}, K'={zero_err_Kp:.2e}")
    print(f"       Eigenvalues: min eig(K') = {eigs_Kp[0]:+.2e} (PSD)   |   min eig(K) = {eigs_Kpol[0]:+.4f} < 0")
    print(f"       Exhaustive 65,535 subsets: #neg(K') = {n_neg_Kp} (min = {min_Kp:+.6f})   |   "
          f"#neg(K) = {n_neg_Kpol} (min = {min_Kpol:+.6f} at mask={worst_mask}, |S|={worst_pop})")

    # M6: Sorkin interference ladder I_2, I_3, I_4, I_5 for K' (order 2) vs mu (order 4)
    def sorkin_I(sets, func):
        n_s = len(sets)
        tot = 0.0
        for k in range(1, n_s + 1):
            sgn = (-1.0) ** (n_s - k)
            for comb in itertools.combinations(sets, k):
                tot += sgn * func(sum(comb))
        return float(tot)

    def mu_Kp(S):
        v = coef(S)
        return float(v @ Kprime_mat @ v)

    rng_s = np.random.default_rng(2106)
    sorkin_max_Kp = {}
    sorkin_max_mu = {}
    best_families = {}
    for order in (2, 3, 4, 5):
        best_m = -1.0
        best_k = 0.0
        best_fam = None
        for _ in range(300):
            # Random partition of 16 histories into `order` disjoint non-empty subsets (plus optional remainder)
            lab = rng_s.integers(0, order + 1, size=16)
            fams = [(lab == i).astype(float) for i in range(order)]
            if any(np.sum(f) == 0 for f in fams):
                continue
            val_m = abs(sorkin_I(fams, mu))
            val_k = abs(sorkin_I(fams, mu_Kp))
            if val_m > best_m:
                best_m = val_m
                best_fam = fams
            if val_k > best_k:
                best_k = val_k
        sorkin_max_mu[order] = best_m
        sorkin_max_Kp[order] = best_k
        best_families[order] = best_fam

    # Check exact I_n on the winning family for each order
    print("  [M6] Sorkin interference ladder (300 disjoint partitions per order):")
    for order in (2, 3, 4, 5):
        fam = best_families[order]
        ik = sorkin_I(fam, mu_Kp)
        im = sorkin_I(fam, mu)
        print(f"       Order n={order}: max|I_{order}(K')| = {sorkin_max_Kp[order]:.3e} (fam: {ik:+.4f})   |   "
              f"max|I_{order}(mu)| = {sorkin_max_mu[order]:.3e} (fam: {im:+.4f})")

    # --- Audio for M5 (6.5 s): First 4 measured events in unison, then sorted subset sweep into mask 13740 ---
    # Segment A (1.8 s): 4 distinct CHSH measured events -> exact L == R unison (probs 0.2134, 0.0366, ...)
    ev_keys = [
        (0, 0, 1, 1),   # (2+sqrt(2))/16 = 0.21339
        (0, 0, 1, -1),  # (2-sqrt(2))/16 = 0.03661
        (1, 1, 1, -1),  # 0.21339
        (1, 1, 1, 1),   # 0.03661
    ]
    L_m5_a, R_m5_a = [], []
    for k in ev_keys:
        p = probs[k]
        f = 220.0 * (2.0 ** (1.8 * p))
        L_m5_a.append(make_step_tone(0.45, f, crack_level=0.0, pure_amp=0.38))
        R_m5_a.append(make_step_tone(0.45, f, crack_level=0.0, pure_amp=0.38))

    # Segment B (4.7 s): Sweep across subset spectrum sorted by K_pol descending down to mask = 13740 (-0.040440)
    # Sample 400 quantile points from high positive down into the negative tail (oversampling the negative tail so it sings clearly)
    idx_sorted = np.argsort(Kpol_all)[::-1]  # high -> low
    # Pick 220 evenly from positive region, 180 evenly through the negative region down to worst mask
    neg_start = int(np.searchsorted(-Kpol_all[idx_sorted], 0.0))
    pick_pos = np.linspace(0, max(neg_start - 1, 1), 220, dtype=int)
    pick_neg = np.linspace(neg_start, len(idx_sorted) - 1, 180, dtype=int)
    picks = idx_sorted[np.concatenate([pick_pos, pick_neg])]

    kp_sweep = Kprime_all[picks]
    kpol_sweep = Kpol_all[picks]
    # Add a 0.7 s hold at the very bottom (mask = 13740)
    n_sw = int(round(4.0 * SR))
    n_hd = int(round(0.7 * SR))
    kp_t = np.concatenate([interp_curve(kp_sweep, n_sw), np.full(n_hd, Kprime_all[idx_sorted[-1]])])
    kpol_t = np.concatenate([interp_curve(kpol_sweep, n_sw), np.full(n_hd, Kpol_all[idx_sorted[-1]])])

    # Map K' >= 0 (L) smoothly to warm positive pitch [220, 460] Hz; K (R) follows L above 0, then drops below 220 Hz with grit when K < 0
    freq_L_b = 220.0 * (2.0 ** (0.85 * np.clip(kp_t, 0.0, 1.2)))
    amp_L_b = 0.28 + 0.22 * np.clip(kp_t, 0.0, 1.0)
    L_m5_b = synth_fm_track(freq_L_b, amp_curve=amp_L_b, bright=0.14)

    neg_depth = np.clip(-kpol_t / abs(min_Kpol), 0.0, 1.0)
    freq_R_b = np.where(
        kpol_t >= 0.0,
        220.0 * (2.0 ** (0.85 * np.clip(kpol_t, 0.0, 1.2))),
        220.0 * (2.0 ** (-0.95 * (neg_depth ** 0.75)))
    )
    amp_R_b = np.where(
        kpol_t >= 0.0,
        0.28 + 0.22 * np.clip(kpol_t, 0.0, 1.0),
        0.32 + 0.26 * neg_depth
    )
    R_m5_b = synth_fm_track(freq_R_b, amp_curve=amp_R_b, bright=0.16, buzz=0.95 * neg_depth)

    gap_m5 = np.zeros(int(round(0.14 * SR)), dtype=float)
    M5 = np.column_stack([
        np.concatenate(L_m5_a + [gap_m5, L_m5_b]),
        np.concatenate(R_m5_a + [gap_m5, R_m5_b]),
    ])

    # --- Audio for M6 (6.2 s): Sorkin Ladder (Measured CHSH unison -> I_2 -> I_3 -> I_4 -> I_5) ---
    # Step 0 (1.1s): Measured Tsirelson chord (both L & R identical pure major triad A3+C#4+E4)
    n0 = int(round(1.10 * SR))
    ch0 = synth_chord_env([220.0, 275.0, 330.0], [0.22, 0.16, 0.14], np.ones(n0))
    L_m6_parts = [ch0]
    R_m6_parts = [ch0.copy()]

    # Steps n = 2, 3, 4, 5 (1.25 s each)
    # Reference base pitch climbs cleanly up the A-major ladder: A3 (220), C#4 (275), E4 (330), A4 (440)
    ladder_freqs = {2: 220.0, 3: 275.0, 4: 330.0, 5: 440.0}
    for order in (2, 3, 4, 5):
        dur = 1.25
        n_st = int(round(dur * SR))
        f0 = ladder_freqs[order]
        vk = sorkin_max_Kp[order]
        vm = sorkin_max_mu[order]
        # Clean mapping: zero interference (< 1e-10) -> soft quiet floor hum (0.06 amp) so you feel the order tick cleanly;
        # nonzero interference -> full rich chord/overtone bloom!
        if vk < 1e-10:
            yL = make_step_tone(dur, f0, crack_level=0.0, pure_amp=0.07)
        else:
            lvl_k = float(np.clip(vk / 1.2, 0.25, 1.0))
            yL = synth_chord_env(
                [f0, f0 * 1.25, f0 * 1.5],
                [0.24 * lvl_k + 0.14, 0.18 * lvl_k, 0.14 * lvl_k],
                np.ones(n_st),
            )
        if vm < 1e-10:
            yR = make_step_tone(dur, f0, crack_level=0.0, pure_amp=0.07)
        else:
            lvl_m = float(np.clip(vm / 1.2, 0.28, 1.0))
            # Add shimmering upper fifth/ninth overtones for genuine higher-order I_3, I_4
            if order >= 3:
                yR = synth_chord_env(
                    [f0, f0 * 1.5, f0 * 2.0, f0 * 2.25],
                    [0.24 * lvl_m + 0.12, 0.20 * lvl_m + 0.08, 0.16 * lvl_m, 0.14 * lvl_m],
                    np.ones(n_st),
                    phase_offset=0.4,
                )
            else:
                yR = synth_chord_env(
                    [f0, f0 * 1.25, f0 * 1.5],
                    [0.24 * lvl_m + 0.14, 0.18 * lvl_m, 0.14 * lvl_m],
                    np.ones(n_st),
                )
        L_m6_parts.append(yL)
        R_m6_parts.append(yR)

    M6 = np.column_stack([np.concatenate(L_m6_parts), np.concatenate(R_m6_parts)])
    return M5, M6


# =============================================================================
# Assemble stereo WAV & print diagnostics
# =============================================================================

def main():
    t0 = time.perf_counter()
    M1, M2 = build_part1()
    M3, M4 = build_part2()
    M5, M6 = build_part3()

    pieces = [
        chime_marker(440.0), silence(0.18),
        M1, silence(0.45),
        M2, silence(0.75),
        chime_marker(550.0), silence(0.18),
        M3, silence(0.45),
        M4, silence(0.75),
        chime_marker(660.0), silence(0.18),
        M5, silence(0.45),
        M6, silence(0.35),
    ]
    stereo = np.vstack(pieces)
    peak = float(np.max(np.abs(stereo)))
    target = 10.0 ** (-1.5 / 20.0)  # -1.50 dBFS
    stereo = stereo * (target / peak)
    rms = float(np.sqrt(np.mean(stereo ** 2)))

    out_path = Path(__file__).with_suffix(".wav")
    pcm = np.int16(np.clip(stereo * 32767.0, -32767, 32767))
    wavfile.write(str(out_path), SR, pcm)

    elapsed = time.perf_counter() - t0
    dur = len(stereo) / SR
    print("\n" + "=" * 72)
    print(f"Wrote {out_path.name}: {dur:.2f} s stereo @ {SR} Hz | "
          f"Peak = {20*np.log10(np.max(np.abs(stereo))):.2f} dBFS | "
          f"RMS = {20*np.log10(rms):.2f} dBFS | Runtime = {elapsed:.2f} s")
    print("=" * 72)


if __name__ == "__main__":
    main()
