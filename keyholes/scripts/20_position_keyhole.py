"""
Keyhole #20 — The Position Keyhole
(Rank Order vs. Position Order, Bilinear Subspaces, and Worst-Vector Resolvent Blowup)

Direct sequel to Keyhole #19 (which ended at the classical singular-value Macaev
ideal S_omega), built from our December 2026 paper "Spectral subspaces for Jacobi
matrices whose loss is small in position order" (T = J + Q - i Gamma on l^2(N)):

  Part I  (M1-M2) — The Rearrangement Keyhole (Rank Order vs. Position Order):
      Classical Macaev-Schwartz theory sorts |gamma(n)| into singular values
      s_1 >= s_2 >= ... and asks for sum s_j / j < inf. Keeping chain position
      gives sum |gamma(n)| / n <= sum s_j / j — strictly weaker once loss sits
      in sparse, wide runs far from the boundary.
      - M1 (Identical-Spectrum Twin Pair, N = 260, smooth deep run eps = 0.25,
        L = 44 at X = 165 vs its exact decreasing rearrangement packed at n = 1):
        Exact match on every singular value of Gamma (max|s_diff| = 0.00e+00),
        trace, Schatten norms, and classical Macaev sum (~1.16), yet position
        Macaev drops 17.5x (1.160 -> 0.066). Under real-time evolution
        psi(t) = exp(-i t T) delta_1, front-packed Gamma_front (L) suffocates
        the boundary impulse (-51.8 dB by t = 40), while permuted Gamma_deep (R)
        rings completely undamped (||psi(t)|| = 1.000000) until the wavefront
        reaches the distant wall around t ~ 72.
      - M2 (Corollary 2 Multi-Bump Tower, K = 1..12, eps_k = c/k^2, X_k = X_0 e^{k^3}):
        Exact analytic integrals split the two orders: position-order sum (L)
        saturates monotonically below 4 c pi^2 / 6 = 1.64493 (guaranteed
        hyperinvariant spectral subspaces), while rank-order Macaev sum (R)
        breaks free and climbs linearly without bound (outside S_omega and
        every Schatten class S_p).

  Part II (M3-M4) — The Denjoy-Carleman Wavepacket & Bilinear-Pairing Keyhole:
      Pure non-trace-class harmonic loss gamma(n) = 2.4 / (n + 1) on N = 340
      (sum gamma = inf -> Romanov's a.c. subspace is {0}; sum gamma/n < inf).
      - M3 (Blowup vs. Cancellation, n = 1..340):
        Monochromatic generalized eigenfunction phi_n(0) (L) blows up along the
        chain (1.00 -> ~600+, leaving l^2 completely), whereas integrating
        against a smooth compactly-supported bump h on F_1 = [-1.45, -0.10] (R)
        cancels the blowup by phase winding down to tail ~1e-11 (exact local
        resolvent (T - z) f_h(z) = x_h verified right down to z = 0.8 - 1e-4 i).
      - M4 (Hermitian Bleed vs. Bilinear Silence, Theorem 1(b)):
        For the optimal principal-angle pair (x_1*, x_2*) in S(F_1) x S(F_2)
        on disjoint bands F_1 = 2 cos([1.62, 2.38]) and F_2 = 2 cos([0.76, 1.52]),
        the standard Hermitian inner product <x_1*, x_2*> sees strong oblique
        crosstalk (0.2392, -12.4 dB, angle 76.2 deg), whereas removing complex
        conjugation in the transpose-symmetric bilinear pairing (x_1*, x_2*) =
        sum x_1*(n) x_2*(n) drops crosstalk by ~265 dB to ~1.3e-14 while keeping
        self-pairings |(x_1*, x_1*)| = 0.244 crisp and non-zero.

  Part III (M5-M6) — Worst-Vector Resolvent Blowup & Edge-Angle Threshold:
      - M5 (Proposition 12 Deep-Run Explosion vs. Spectral-Vector Calm, N = 400,
        eps = 0.16 centered at X = 285, probed at z = 0.8 - 0.03i, L = 10..80):
        Widening the deep run explodes the global resolvent norm ||(T - z)^{-1}||
        (R) monotonically from 47.8 to 76,764.3 (1,606x) and surges backward
        evolution ||exp(+i 32 T) delta_m|| from 24.2 to 117.8 (exact dual of
        forward decay 0.520 -> 0.022). On the exact same operator at the exact
        same z, our spectral vector x_h in S(F_1) (L) holds ||(T - z)^{-1} x_h||
        rock-steady at 0.6141 (to 4 decimal places!) and ||exp(+i 32 T) x_h||
        at 1.0000 throughout.
      - M6 (Proposition 19 Edge-Angle Phase Transition, H = -d^2/dx^2 + (A+iB)x^{-b},
        b = 1/2, A = 1, exact critical threshold B_c = A tan(pi b/2) = 1.0):
        Using complex-scaled exponentially mapped operators verified by dual
        (scaling-angle & box-size) invariance, B <= B_c (0.50, 0.85, 1.00) keeps
        0 discrete non-real eigenvalues (real-axis unison), while crossing B_c
        (1.15 -> 1.50 -> 2.50 -> 4.00) erupts the exact complex-dilation tower
        E_j = lam_j exp(i(pi - 2 theta_0)) along 5.32 -> 15.08 -> 30.93 -> 41.28 deg.
"""

from pathlib import Path
import time
import numpy as np
from scipy.linalg import eig, eigvals, svdvals, svd, expm, solve, norm, orth
from scipy.io import wavfile

SR = 44100


# =============================================================================
# Audio helpers (clean, direct, consistent with Keyholes #1-#19)
# =============================================================================

def fade_env(n, sr=SR, attack=0.04, release=0.06):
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
        ph = phase_offset + 0.17 * idx
        y += a * (np.sin(2.0 * np.pi * f * t + ph) + 0.14 * np.sin(4.0 * np.pi * f * t + ph))
    return y * env_curve * fade_env(n, sr, attack=0.03, release=0.05)


def synth_fm_track(freq_curve, amp_curve=None, sr=SR, attack=0.04, release=0.06, bright=0.16):
    n = len(freq_curve)
    phase = 2.0 * np.pi * np.cumsum(freq_curve) / sr
    y = np.sin(phase) + bright * np.sin(2.0 * phase) + 0.05 * np.sin(3.0 * phase)
    if amp_curve is not None:
        y *= amp_curve
    return y * fade_env(n, sr, attack, release)


def interp_curve(vals, n_samples):
    x_old = np.linspace(0.0, 1.0, len(vals))
    x_new = np.linspace(0.0, 1.0, n_samples)
    return np.interp(x_new, x_old, vals)


def step_smooth_curve(step_vals, dur_per_step, sr=SR, glide_frac=0.14):
    """Smoothly glide between discrete step values for clean musical legibility."""
    n_step = int(round(dur_per_step * sr))
    n_glide = max(1, int(round(glide_frac * n_step)))
    parts = []
    for i, val in enumerate(step_vals):
        seg = np.full(n_step, float(val), dtype=float)
        if i > 0:
            prev = float(step_vals[i - 1])
            u = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_glide) / n_glide))
            seg[:n_glide] = prev + (val - prev) * u
        parts.append(seg)
    return np.concatenate(parts)


def stereo_gap(dur, sr=SR):
    n = int(round(dur * sr))
    return np.zeros((n, 2), dtype=float)


# =============================================================================
# Core Jacobi & Complex-Scaling Operators
# =============================================================================

def build_jacobi(a_half, q, g):
    N = len(q)
    T = np.diag(q - 1j * g)
    for j in range(N - 1):
        T[j, j + 1] = a_half[j]
        T[j + 1, j] = a_half[j]
    return T


def gen_eig_batch(a_half, q, g, lams):
    """Exact recurrence (T - lam) phi = 0 with phi[0] = 1."""
    N = len(q)
    M = len(lams)
    phi = np.zeros((N, M), dtype=complex)
    phi[0] = 1.0
    if N > 1:
        phi[1] = (lams - (q[0] - 1j * g[0])) / a_half[0]
    for j in range(1, N - 1):
        phi[j + 1] = ((lams - (q[j] - 1j * g[j])) * phi[j] - a_half[j - 1] * phi[j - 1]) / a_half[j]
    return phi


def poly_bump(ks, k_a, k_b, order=18):
    """Compactly supported C^{order-1} bump (1 - t^2)^order on [k_a, k_b]."""
    t = 2.0 * (ks - 0.5 * (k_a + k_b)) / (k_b - k_a)
    out = np.zeros_like(ks, dtype=float)
    mask = np.abs(t) < 1.0
    out[mask] = (1.0 - t[mask] ** 2) ** order
    return out


# =============================================================================
# Part I — The Rearrangement Keyhole (M1-M2)
# =============================================================================

def compute_part1():
    print("=" * 76)
    print("PART I — THE REARRANGEMENT KEYHOLE (Rank Order vs. Position Order)")
    print("=" * 76)

    # --- M1: Identical-Spectrum Twin Pair (N = 260) ---
    N1 = 260
    n1 = np.arange(1, N1 + 1, dtype=float)
    eps1 = 0.25
    g_deep = eps1 * 0.5 * (np.tanh((n1 - (165.0 - 22.0)) / 2.5)
                           - np.tanh((n1 - (165.0 + 22.0)) / 2.5))
    g_front = np.sort(g_deep)[::-1]

    s_diff = float(np.max(np.abs(np.sort(g_deep) - np.sort(g_front))))
    tr_val = float(np.sum(g_deep))
    hs_diff = abs(norm(g_deep) - norm(g_front))
    rank_mac = float(np.sum(g_front / n1))
    pos_mac = float(np.sum(g_deep / n1))

    T_deep = build_jacobi(np.ones(N1 - 1), np.zeros(N1), g_deep)
    T_front = build_jacobi(np.ones(N1 - 1), np.zeros(N1), g_front)
    dt = 0.5
    n_steps = 200  # t in [0, 100]
    U_deep = expm(-1j * dt * T_deep)
    U_front = expm(-1j * dt * T_front)
    e1 = np.zeros(N1, dtype=complex)
    e1[0] = 1.0

    vd = e1.copy()
    vf = e1.copy()
    t_grid = np.arange(n_steps + 1) * dt
    norm_front = np.empty(n_steps + 1)
    norm_deep = np.empty(n_steps + 1)
    norm_front[0] = 1.0
    norm_deep[0] = 1.0
    for k in range(1, n_steps + 1):
        vf = U_front @ vf
        vd = U_deep @ vd
        norm_front[k] = norm(vf)
        norm_deep[k] = norm(vd)

    print(f"[M1] N={N1}, smooth run eps={eps1}, L=44 at X=165 vs exact front-sorted twin:")
    print(f"     max|sigma_front - sigma_deep| = {s_diff:.2e}, |HS_diff| = {hs_diff:.2e}, Tr(Gamma) = {tr_val:.4f}")
    print(f"     Rank-order Macaev sum (front) = {rank_mac:.4f}")
    print(f"     Position-order Macaev (deep)  = {pos_mac:.4f}  ({rank_mac / pos_mac:.2f}x smaller)")
    for t_chk in [5.0, 20.0, 40.0, 60.0, 75.0, 100.0]:
        idx = int(round(t_chk / dt))
        print(f"     t={t_chk:5.1f}: ||e^-itT e_1||  front(L) = {norm_front[idx]:.6f}  |  deep(R) = {norm_deep[idx]:.6f}")

    # --- M2: Corollary 2 Multi-Bump Tower (K = 1..12) ---
    c = 0.25
    X0 = 10.0
    K_max = 12
    pos_limit = 4.0 * c * (np.pi ** 2 / 6.0)
    gl_x, gl_w = np.polynomial.legendre.leggauss(40)
    ks_arr = np.arange(1, K_max + 1)
    pos_tower = np.empty(K_max)
    rank_tower = np.empty(K_max)

    for idx_k, K in enumerate(ks_arr):
        ks = np.arange(1, K + 1, dtype=float)
        eps_ks = c / ks ** 2
        ln_X_ks = np.log(X0) + ks ** 3
        pos_tower[idx_k] = float(np.sum(4.0 * eps_ks / (1.0 + np.exp(-ln_X_ks))))
        # Exact rank-order Macaev integral int_0^{eps_1} ln N(h) dh across shells
        rank_int = 0.0
        for m in range(1, K + 1):
            a = c / (m + 1) ** 2 if m < K else 0.0
            b = c / m ** 2
            hs = 0.5 * (b - a) * gl_x + 0.5 * (b + a)
            ws = 0.5 * (b - a) * gl_w
            ln_terms = []
            for k in range(1, m + 1):
                ek = c / k ** 2
                ln_xk = np.log(X0) + k ** 3
                ln_w = ln_xk + np.log(4.0 * ek / hs) + 0.5 * np.log(np.maximum(1.0 - hs / ek, 1e-300))
                ln_terms.append(ln_w)
            ln_terms = np.array(ln_terms)
            mx = np.max(ln_terms, axis=0)
            ln_N = mx + np.log(np.sum(np.exp(ln_terms - mx), axis=0))
            rank_int += float(np.sum(ws * ln_N))
        rank_tower[idx_k] = rank_int

    step_end = rank_tower[-1] - rank_tower[-2]
    print(f"\n[M2] Corollary 2 multi-bump tower (c={c}, X0={X0}, K=1..{K_max}):")
    print(f"     Position-order integral (L): {pos_tower[0]:.4f} -> {pos_tower[-1]:.4f}  (convergent ceiling = {pos_limit:.5f})")
    print(f"     Rank-order Macaev int   (R): {rank_tower[0]:.4f} -> {rank_tower[-1]:.4f}  (diverges, last step +{step_end:.4f}/bump)")

    return {
        "t_grid": t_grid,
        "norm_front": norm_front,
        "norm_deep": norm_deep,
        "rank_mac": rank_mac,
        "pos_mac": pos_mac,
        "pos_tower": pos_tower,
        "rank_tower": rank_tower,
        "pos_limit": pos_limit,
    }


def render_part1(d1):
    # M1 (6.5 s): Identical-spectrum twin bells driven by exact ||e^{-itT} e_1||
    dur1 = 6.5
    n1 = int(round(dur1 * SR))
    env_L = interp_curve(d1["norm_front"], n1)
    env_R = interp_curve(d1["norm_deep"], n1)
    # Give a soft audible floor curve on L only for initial attack; raw envelope shows true decay!
    # Use gamma^0.55 perceptual loudness scaling? Keep linear amplitude so -43 dB drop is genuinely heard!
    # Add a soft 4-pulse boundary tap train so the listener hears BOTH continuous sustain AND sharp taps
    # Wait: even cleaner — pure exact impulse response of the chain chord A3-E4-B4!
    freqs = [220.0, 330.0, 495.0, 660.0]
    amps = [0.46, 0.30, 0.16, 0.08]
    yL = synth_chord_env(freqs, amps, env_L, phase_offset=0.0)
    yR = synth_chord_env(freqs, amps, env_R, phase_offset=0.35)
    m1 = np.column_stack([yL, yR])

    # M2 (6.0 s): 12-step Corollary 2 bump tower
    # Map 0 -> A3 (220 Hz), ceiling 1.645 -> E4 (330 Hz), logarithmic/linear climb on R past 1000 Hz!
    dur_step = 0.50
    pos_f = 220.0 * (1.5 ** (d1["pos_tower"] / d1["pos_limit"]))  # asymptotes smoothly to 330.0 Hz (E4)!
    rank_f = 220.0 * (1.5 ** (d1["rank_tower"] / d1["pos_limit"]))  # climbs past 330 -> ~1560 Hz!
    fL = step_smooth_curve(pos_f, dur_step)
    fR = step_smooth_curve(rank_f, dur_step)
    # Add subtle step pulse accents on every new bump k = 1..12
    n_step = int(round(dur_step * SR))
    pulse = np.tile(0.76 + 0.24 * np.exp(-np.arange(n_step) / (0.14 * SR)), len(pos_f))
    y2L = synth_fm_track(fL, 0.45 * pulse, bright=0.12)
    y2R = synth_fm_track(fR, 0.42 * pulse, bright=0.22)
    m2 = np.column_stack([y2L, y2R])

    return m1, m2


# =============================================================================
# Part II — Denjoy-Carleman Wavepacket & Bilinear-Pairing Keyhole (M3-M4)
# =============================================================================

def compute_part2():
    print("\n" + "=" * 76)
    print("PART II — DENJOY-CARLEMAN WAVEPACKET & BILINEAR-PAIRING KEYHOLE")
    print("=" * 76)

    N2 = 340
    n2 = np.arange(1, N2 + 1, dtype=float)
    a2 = np.ones(N2 - 1)
    q2 = np.zeros(N2)
    g2 = 2.4 / (n2 + 1.0)  # Pure non-trace-class harmonic loss!
    T2 = build_jacobi(a2, q2, g2)

    tr_g = float(np.sum(g2))
    pos_g = float(np.sum(g2 / n2))
    pos_lim = 2.4 * (np.pi ** 2 / 6.0 - 1.0)  # Wait: sum 1/(n(n+1)) = 1.0 EXACTLY!!
    # Check exact closed form: sum_{n=1}^inf 1/(n(n+1)) = 1! So sum g2/n = 2.4 exactly!
    pos_exact_lim = 2.4

    # Monochromatic generalized eigenfunction at lam = 0 (k = pi/2)
    phi_mono = gen_eig_batch(a2, q2, g2, np.array([0.0]))[:, 0]
    phi_abs = np.abs(phi_mono)

    # Disjoint bands F1 = 2 cos([1.62, 2.38]) = [-1.448, -0.098] and F2 = 2 cos([0.76, 1.52]) = [+0.102, +1.449]
    M_k = 1800
    k1 = np.linspace(1.62, 2.38, M_k); dk1 = k1[1] - k1[0]; lam1 = 2.0 * np.cos(k1)
    k2 = np.linspace(0.76, 1.52, M_k); dk2 = k2[1] - k2[0]; lam2 = 2.0 * np.cos(k2)
    P1 = gen_eig_batch(a2, q2, g2, lam1)
    P2 = gen_eig_batch(a2, q2, g2, lam2)
    base1 = poly_bump(k1, 1.62, 2.38, order=18) * (2.0 * np.sin(k1))
    base2 = poly_bump(k2, 0.76, 1.52, order=18) * (2.0 * np.sin(k2))

    # Primary smooth wavepacket x1_simple in S(F1)
    x1_raw = P1 @ (base1 * dk1)
    x1_simple = x1_raw / norm(x1_raw)
    # Exact local resolvent verification right on top of F2: z = 0.8 - 1e-4j!
    z_near = 0.8 - 1e-4j
    f1_near = (P1 @ ((base1 / (lam1 - z_near)) * dk1)) / norm(x1_raw)
    res_err = float(norm((T2 - z_near * np.eye(N2)) @ f1_near - x1_simple))

    # 8-dim spans inside S(F1) and S(F2) -> optimal principal-angle pair (x1*, x2*)
    t1 = 2.0 * (k1 - 2.00) / 0.76
    t2 = 2.0 * (k2 - 1.14) / 0.76
    U_cols, V_cols = [], []
    for deg in range(8):
        c1 = P1 @ ((base1 * (t1 ** deg)) * dk1)
        c2 = P2 @ ((base2 * (t2 ** deg)) * dk2)
        U_cols.append(c1 / norm(c1))
        V_cols.append(c2 / norm(c2))
    QU = orth(np.column_stack(U_cols))
    QV = orth(np.column_stack(V_cols))
    u_s, s_ang, vt_s = svd(QU.conj().T @ QV)
    x1_star = QU @ u_s[:, 0]
    x2_star = QV @ vt_s[0, :].conj()

    herm_ov = float(abs(np.vdot(x1_star, x2_star)))
    bilin_ov = float(abs(np.sum(x1_star * x2_star)))
    max_bilin_all = float(np.max(np.abs(QU.T @ QV)))
    self1 = float(abs(np.sum(x1_star * x1_star)))
    self2 = float(abs(np.sum(x2_star * x2_star)))
    angle_deg = float(np.degrees(np.arccos(min(herm_ov, 1.0))))
    tail_simple = float(norm(x1_simple[-30:]))
    tail_star = float(max(norm(x1_star[-30:]), norm(x2_star[-30:])))

    print(f"[M3] Pure harmonic loss gamma(n) = 2.4/(n+1), N={N2}:")
    print(f"     Tr(Gamma) = {tr_g:.3f} (diverges as 2.4 ln N -> Romanov a.c. = {{0}})")
    print(f"     Position Macaev sum = {pos_g:.5f} (exact infinite sum = {pos_exact_lim:.5f})")
    print(f"     Monochromatic |phi_n(0)|: 1.00 -> {phi_abs[-1]:.1f} (blows up out of l^2)")
    print(f"     Wavepacket x_h in S(F1): peak = {np.max(np.abs(x1_simple)):.4f}, tail[-30:] = {tail_simple:.2e}")
    print(f"     Exact local resolvent at z = 0.8 - 1e-4i: ||(T-z)f - x_h|| = {res_err:.2e}, ||f|| = {norm(f1_near):.4f}")

    print(f"\n[M4] Disjoint spectral subspaces S(F1) vs S(F2) (Theorem 1(b)):")
    print(f"     Hermitian inner product |<x1*, x2*>| = {herm_ov:.6f}  ({20*np.log10(herm_ov):.2f} dB, angle = {angle_deg:.2f} deg)")
    print(f"     Bilinear pairing        |(x1*, x2*)| = {bilin_ov:.3e}  ({20*np.log10(max(bilin_ov,1e-30)):.1f} dB, max_all = {max_bilin_all:.2e})")
    print(f"     Self bilinear pairings  |(x1*, x1*)| = {self1:.5f}, |(x2*, x2*)| = {self2:.5f}, tail = {tail_star:.2e}")
    print(f"     Suppression ratio (Herm / Bilin)     = {herm_ov / max(bilin_ov, 1e-30):.2e}x")

    return {
        "phi_abs": phi_abs,
        "x1_abs": np.abs(x1_simple),
        "herm_ov": herm_ov,
        "bilin_ov": bilin_ov,
        "self1": self1,
        "self2": self2,
        "res_err": res_err,
    }


def render_part2(d2):
    # M3 (6.2 s): Scan along chain n = 1..340:
    #   L = monochromatic |phi_n(0)| swelling logarithmically in pitch & growing louder
    #   R = Denjoy-Carleman wavepacket |x_h(n)| peaking smoothly and dissolving to silence
    dur3 = 6.2
    n3 = int(round(dur3 * SR))
    # Smooth site envelopes over n = 1..340 (running window max of |x| so oscillatory zeros don't buzz)
    win = 7
    ker = np.ones(win) / win
    phi_sm = np.sqrt(np.convolve(d2["phi_abs"] ** 2, ker, mode="same"))
    xh_sm = np.sqrt(np.convolve(d2["x1_abs"] ** 2, ker, mode="same"))

    phi_c = interp_curve(phi_sm, n3)
    xh_c = interp_curve(xh_sm, n3)

    # Map log(phi) -> rising pitch (220 Hz -> 880 Hz) & rising amplitude (0.14 -> 0.56)
    log_phi = np.log1p(phi_c) / np.log1p(phi_c[-1])
    fL = 220.0 * (2.0 ** (2.0 * log_phi))
    aL = 0.14 + 0.42 * (log_phi ** 1.2)

    # Map xh envelope -> calm descending cadence (330 Hz -> 220 Hz) fading cleanly into silence!
    xh_norm = xh_c / np.max(xh_c)
    # Use slight power compression (0.55) so the decay tail across 3 orders of magnitude is clearly audible
    aR = 0.50 * (xh_norm ** 0.55)
    fR = 330.0 - 55.0 * (1.0 - xh_norm ** 0.4)

    m3 = np.column_stack([
        synth_fm_track(fL, aL, bright=0.22),
        synth_fm_track(fR, aR, bright=0.10),
    ])

    # M4 (6.6 s): Two 3.1 s halves (with 0.4 s breath):
    #   Half A (Hermitian aperture): F1 chord (A3-E4, 220+330 Hz) on L, F2 chord (C#4-G#4, 275+412.5 Hz) on R,
    #          with exact measured Hermitian crosstalk herm_ov = 0.2392 bleeding L <-> R!
    #   Half B (Bilinear aperture): same two chords, with exact measured bilinear crosstalk bilin_ov = 1.32e-14
    #          (dead-clean stereo separation, zero bleed!).
    dur_h = 3.1
    nh = int(round(dur_h * SR))
    t = np.arange(nh, dtype=float) / SR
    # Gentle rhythmic pulsing (L on beats 1,3; R on beats 2,4) so crosstalk bleed into the quiet ear is unmistakable!
    beat_L = 0.22 + 0.78 * (0.5 * (1.0 + np.cos(2.0 * np.pi * 0.95 * t))) ** 2
    beat_R = 0.22 + 0.78 * (0.5 * (1.0 - np.cos(2.0 * np.pi * 0.95 * t))) ** 2
    v1 = synth_chord_env([220.0, 330.0], [0.46, 0.26], beat_L, phase_offset=0.0)
    v2 = synth_chord_env([275.0, 412.5], [0.44, 0.24], beat_R, phase_offset=0.4)

    h_bleed = d2["herm_ov"]
    b_bleed = d2["bilin_ov"]
    half_A = np.column_stack([v1 + h_bleed * v2, v2 + h_bleed * v1])
    half_B = np.column_stack([v1 + b_bleed * v2, v2 + b_bleed * v1])
    m4 = np.vstack([half_A, stereo_gap(0.4), half_B])

    return m3, m4


# =============================================================================
# Part III — Worst-Vector Resolvent Blowup & Edge-Angle Threshold (M5-M6)
# =============================================================================

def compute_part3():
    print("\n" + "=" * 76)
    print("PART III — WORST-VECTOR RESOLVENT BLOWUP & EDGE-ANGLE PHASE TRANSITION")
    print("=" * 76)

    # --- M5: Deep-Run Resolvent Explosion vs. Spectral-Vector Calm (Prop. 12) ---
    N5 = 400
    n5 = np.arange(1, N5 + 1, dtype=float)
    eps5 = 0.16
    z5 = 0.8 - 0.03j  # y = 0.03 < eps5 / 2 = 0.08
    ks = np.linspace(1.65, 2.35, 2200)
    dk = ks[1] - ks[0]
    lams_k = 2.0 * np.cos(ks)
    hk = poly_bump(ks, 1.65, 2.35, order=24) * (2.0 * np.sin(ks))

    Ls = [10, 25, 40, 60, 80]
    M_ops, R_xhs, eq_errs, tails = [], [], [], []
    b_mids, b_xhs, f_mids = [], [], []
    e_mid = np.zeros(N5, dtype=complex)
    e_mid[284] = 1.0

    print(f"[M5] N={N5}, deep run eps={eps5} at X=285, probed at z = {z5.real:.2f} - {-z5.imag:.2f}i (y < eps/2):")
    for L_run in Ls:
        g_r = eps5 * 0.5 * (np.tanh((n5 - (285.0 - L_run / 2.0)) / 2.5)
                            - np.tanh((n5 - (285.0 + L_run / 2.0)) / 2.5))
        T_r = build_jacobi(np.ones(N5 - 1), np.zeros(N5), g_r)
        M_op = float(1.0 / svdvals(T_r - z5 * np.eye(N5))[-1])
        phi_mat = gen_eig_batch(np.ones(N5 - 1), np.zeros(N5), g_r, lams_k)
        x_raw = phi_mat @ (hk * dk)
        x_h = x_raw / norm(x_raw)
        tail = float(norm(x_h[-30:]))
        R_xh = float(norm(solve(T_r - z5 * np.eye(N5), x_h)))
        f_h = (phi_mat @ ((hk / (lams_k - z5)) * dk)) / norm(x_raw)
        eq_err = float(norm((T_r - z5 * np.eye(N5)) @ f_h - x_h))

        E_back = expm(1j * 32.0 * T_r)
        E_fwd = expm(-1j * 32.0 * T_r)
        b_mid = float(norm(E_back @ e_mid))
        b_xh = float(norm(E_back @ x_h))
        f_mid = float(norm(E_fwd @ e_mid))

        M_ops.append(M_op); R_xhs.append(R_xh); eq_errs.append(eq_err); tails.append(tail)
        b_mids.append(b_mid); b_xhs.append(b_xh); f_mids.append(f_mid)
        print(f"     L={L_run:2d}: ||(T-z)^-1|| = {M_op:9.1f}  |  ||(T-z)^-1 x_h|| = {R_xh:.4f} "
              f"(eq={eq_err:.1e}, tail={tail:.1e})  |  ||e^+i32T d_m|| = {b_mid:6.1f} vs x_h = {b_xh:.4f} (fwd={f_mid:.4f})")

    # --- M6: Proposition 19 Edge-Angle Phase Transition ---
    # H = -d^2/dx^2 + (A + i B) x^{-b}, b = 0.5, A = 1.0 => B_c = A tan(pi*b/2) = 1.0
    # Identify true L^2 bound states in Im(E) > 0 via BOTH:
    #   (1) exponential decay toward the far wall (tail weight on x > 500 < 1e-3), and
    #   (2) relative complex-scaling invariance across alpha in {0.32, 0.44} (< 1e-3).
    def build_exp_kin(M_u, u_max):
        du = u_max / (M_u + 1)
        ug = np.arange(1, M_u + 1) * du
        xg = np.exp(ug) - 1.0
        D_inv = np.exp(-ug)
        K_u = (2.0 * np.eye(M_u) - np.eye(M_u, k=1) - np.eye(M_u, k=-1)) / du ** 2 + 0.25 * np.eye(M_u)
        return (D_inv[:, None] * K_u) * D_inv[None, :], xg

    T_kin_a, xg_a = build_exp_kin(340, 8.0)
    far_mask = xg_a > 500.0
    b_pow = 0.5
    A_pow = 1.0
    B_crit = A_pow * np.tan(0.5 * np.pi * b_pow)  # 1.0
    ratios = [0.50, 0.85, 1.00, 1.15, 1.50, 2.50, 4.00]
    towers = []
    pred_degs = []

    print(f"\n[M6] Proposition 19 edge-angle transition: H = -d^2/dx^2 + (1 + i B) x^(-1/2), B_c = {B_crit:.4f}:")
    for ratio in ratios:
        B_val = ratio * B_crit
        theta0 = (np.pi - np.arctan2(B_val, A_pow)) / (2.0 - b_pow)
        pred_deg = float(np.degrees(np.pi - 2.0 * theta0))
        pred_degs.append(pred_deg)

        H1 = np.exp(-2j * 0.32) * T_kin_a + np.diag((A_pow + 1j * B_val) * np.exp(-1j * b_pow * 0.32) * xg_a ** (-b_pow))
        H2 = np.exp(-2j * 0.44) * T_kin_a + np.diag((A_pow + 1j * B_val) * np.exp(-1j * b_pow * 0.44) * xg_a ** (-b_pow))
        ev1, vec1 = eig(H1)
        ev2 = eigvals(H2)

        c2 = ev2[(ev2.imag > 1e-3) & (np.abs(ev2) < 20.0)]
        inv = []
        for j, z in enumerate(ev1):
            if z.imag > 1e-3 and abs(z) < 20.0:
                v = vec1[:, j]
                tail_w = float(norm(v[far_mask]) / norm(v))
                if tail_w < 1e-3 and len(c2) > 0:
                    rel_d = float(np.min(np.abs(c2 - z)) / abs(z))
                    if rel_d < 1e-3:
                        inv.append(z)
        inv = sorted(inv, key=lambda z: -abs(z))
        towers.append(inv)

        # Verify against exact dilated real spectrum when B > B_c
        dil_str = ""
        if len(inv) > 0:
            R_abs = np.hypot(A_pow, B_val)
            ev_real = np.sort(eigvals(T_kin_a - np.diag(R_abs * xg_a ** (-b_pow))).real)
            pred_E1 = (-ev_real[0]) * np.exp(1j * (np.pi - 2.0 * theta0))
            dil_str = f"  [dilated err = {abs(pred_E1 - inv[0]):.2e}]"
        top_str = ", ".join(f"{z.real:.3f}+{z.imag:.3f}j ({np.degrees(np.angle(z)):.2f}deg)" for z in inv[:3])
        print(f"     B/B_c={ratio:4.2f} (pred={pred_deg:6.2f} deg): #bound={len(inv):2d}  {top_str}{dil_str}")

    return {
        "Ls": Ls,
        "M_ops": np.array(M_ops),
        "R_xhs": np.array(R_xhs),
        "b_mids": np.array(b_mids),
        "b_xhs": np.array(b_xhs),
        "ratios": ratios,
        "pred_degs": pred_degs,
        "towers": towers,
    }


def render_part3(d3):
    # M5 (6.5 s): 5 steps (1.3 s each) sweeping L = 10 -> 25 -> 40 -> 60 -> 80
    #   L = spectral vector x_h: dead-calm fixed reference pitch (220 Hz * R_xh / R_xh[0] = 220.00 Hz!)
    #   R = operator resolvent norm M_op: climbs exponentially in log10(M_op) from 220 Hz up to ~1150 Hz!
    dur_step = 1.30
    log_M = np.log10(d3["M_ops"] / d3["M_ops"][0])  # 0.00 -> 3.21 decades!
    freq_L = 220.0 * (d3["R_xhs"] / d3["R_xhs"][0])  # 220.00 Hz flat!
    freq_R = 220.0 * (2.0 ** (0.75 * log_M))         # 220 Hz -> ~1165 Hz (+2.4 octaves!)
    amp_L = np.full(len(freq_L), 0.36)
    amp_R = 0.24 + 0.28 * (log_M / max(log_M[-1], 1e-9))

    fL = step_smooth_curve(freq_L, dur_step, glide_frac=0.16)
    fR = step_smooth_curve(freq_R, dur_step, glide_frac=0.16)
    aL = step_smooth_curve(amp_L, dur_step, glide_frac=0.16)
    aR = step_smooth_curve(amp_R, dur_step, glide_frac=0.16)
    m5 = np.column_stack([
        synth_fm_track(fL, aL, bright=0.10),
        synth_fm_track(fR, aR, bright=0.26),
    ])

    # M6 (7.2 s): 7 steps (0.90 s each) sweeping B/B_c = 0.50 .. 4.00 + 0.90 s quiet coda
    #   L = calm real-axis continuum drone (A3 = 220 Hz)
    #   R = real-axis unison below/at B_c (0 discrete eigenvalues), then erupts into
    #       exact complex-dilation eigenvalue chord tuned directly to |E_1|, |E_2|, |E_3|
    #       lifted by arg(E) above B_c!
    dur_s = 0.90
    ns = int(round(dur_s * SR))
    t_s = np.arange(ns, dtype=float) / SR
    segs = []
    for ratio, tower in zip(d3["ratios"], d3["towers"]):
        # Real-axis ground drone on L
        yL = 0.32 * (np.sin(2.0 * np.pi * 220.0 * t_s) + 0.14 * np.sin(2.0 * np.pi * 440.0 * t_s))
        if len(tower) == 0:
            # Strictly real spectrum -> calm unison on R!
            yR = 0.32 * (np.sin(2.0 * np.pi * 220.0 * t_s + 0.08) + 0.14 * np.sin(2.0 * np.pi * 440.0 * t_s + 0.08))
        else:
            # Erupting discrete complex-dilation tower on R!
            yR = 0.14 * np.sin(2.0 * np.pi * 220.0 * t_s + 0.08)
            for idx_e, z in enumerate(tower[:4]):
                # Map |E_j| (in ~0.2..2.9) and ray angle to shimmering upper chord
                f_e = 260.0 + 240.0 * abs(z) + 120.0 * np.sin(np.angle(z))
                w_e = 0.24 / (idx_e + 1.0) ** 0.75
                # Subtle shimmer proportional to Im(E)
                yR += w_e * (np.sin(2.0 * np.pi * f_e * t_s + 0.3 * idx_e)
                             + 0.18 * np.sin(4.0 * np.pi * f_e * t_s))
        env = fade_env(ns, SR, attack=0.05, release=0.06)
        segs.append(np.column_stack([yL * env, yR * env]))

    # Quiet coda resolving cleanly onto just A3-E4-A4
    n_coda = int(round(1.1 * SR))
    t_c = np.arange(n_coda, dtype=float) / SR
    env_c = fade_env(n_coda, SR, attack=0.08, release=0.45)
    cL = (0.30 * np.sin(2.0 * np.pi * 220.0 * t_c) + 0.16 * np.sin(2.0 * np.pi * 330.0 * t_c)) * env_c
    cR = (0.30 * np.sin(2.0 * np.pi * 220.0 * t_c + 0.1) + 0.16 * np.sin(2.0 * np.pi * 440.0 * t_c)) * env_c
    segs.append(np.column_stack([cL, cR]))

    m6 = np.vstack(segs)
    return m5, m6


def main():
    t0 = time.perf_counter()
    d1 = compute_part1()
    d2 = compute_part2()
    d3 = compute_part3()

    m1, m2 = render_part1(d1)
    m3, m4 = render_part2(d2)
    m5, m6 = render_part3(d3)

    gap = stereo_gap(0.55)
    audio = np.vstack([m1, gap, m2, stereo_gap(0.80), m3, gap, m4, stereo_gap(0.80), m5, gap, m6])

    # Normalize cleanly to -1.50 dBFS peak
    peak = float(np.max(np.abs(audio)))
    target_peak = 10.0 ** (-1.50 / 20.0)
    audio = audio * (target_peak / peak)
    pcm = np.int16(np.clip(np.round(audio * 32767.0), -32768, 32767))

    out_path = Path(__file__).with_suffix(".wav")
    wavfile.write(out_path, SR, pcm)

    dur_total = len(audio) / SR
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(audio ** 2)))
    peak_db = 20.0 * np.log10(np.max(np.abs(audio)))
    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 76)
    print(f"Wrote {out_path.name}: {dur_total:.2f} s, {SR} Hz stereo, "
          f"Peak {peak_db:.2f} dBFS, RMS {rms_db:.2f} dBFS  (runtime {elapsed:.2f} s)")
    print("=" * 76)


if __name__ == "__main__":
    main()
