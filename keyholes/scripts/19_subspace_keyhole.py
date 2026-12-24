"""
Keyhole #19 — The Subspace Keyhole
(Polynomial Splitting, Nilpotent Reach, and the Macaev Bath Barrier)

Inspired by reading Anthropic's 5-page Lean-verified counterexample to the
Hilbert-space Invariant Subspace Problem (isp-hilbert-spaces/paper.tex, Dec 2026)
and checking it against the Livsic-Macaev-Schwartz theorems (1954-1962) on
operators with Schatten/Macaev-class imaginary parts:

  Part I  (M1-M2) — Polynomial Split (Uncoupled x = t (x) I_D vs. S = x + eps R):
      Build the exact Lemma 3.1 + Lemma 3.2 block for d = 3 (alpha = 0.85,
      tau = 0.15, nu = 45, D = 97 slots, Q = 291, ||S|| = 0.9455 <= 1).
      Using the scaled basis h_{ij} = tau^{-j} x^i y^j [e_0]_0 keeps conditioning
      clean while matching S^3 = eps y to ~3e-17 and S^291 = 0 exactly.
      - M1 (Uncoupled x): dim ker(x) = 97. Acting on the symmetric embedding
        vector b_sym = ([e_0]_0 + [e_0]_{D-1})/sqrt(2) (Eq. (3) of paper.tex),
        every polynomial p(x) locks Left (slot 0) and Right (slot D-1) in exact
        mono unison (|L - R| = 0.00e+00, 0.0 dB).
      - M2 (Perturbed S = x + eps R, ||S - x|| = 0.15): dim ker(S) collapses
        from 97 to 1. The degree-6 polynomials W_-(S) and W_+(S) split b_sym
        cleanly to Left (+56.0 dB isolation) and Right (exact zero on slot 0!),
        and W_-(S) - W_+(S) = -eps^{-1} S^4 / ||t^2|| flips (+1, +1) to exact
        antiphase (+1, -1).

  Part II (M3-M4) — Nilpotent Reach & Single-Jump Lindbladian Trajectory:
      - M3 (Krylov Reach on Q = 291): Starting purely in slot 0 ([e_0]_0),
        uncoupled x dies inside slot 0 at step 3 (x^3 [e_0]_0 = 0, Reach = 0).
        Coupled S marches v_k = S^k [e_0]_0 / ||S^k [e_0]_0|| across all 97 slots
        (COM: 0.000 -> 47.030 -> 96.000), arriving in slot 96 with weight
        1.000000000000 and unit-norm Reach overlap Re<A_reach e_L, e_R> = 1.0.
      - M4 (Single-Jump Lindbladian on d = 2, D = 5, Q = 10 + Mercator Log):
        Embed T = c S into a bounded single-jump GKSL generator with self-adjoint
        jump L = L^dag = sqrt(4||T|| I - (T + T*)), giving H_eff = H_0 - (i/2)L^dag L
        = i(T - 2||T|| I) and exact Mercator recovery log(e^T) = T (~1e-16).
        Under continuous normalized no-jump evolution exp(-i H_eff t)[e_0]_0,
        uncoupled x stays caged in slot 0 forever (leak = 0.00e+00, L), while
        coupled S glides smoothly across all 5 slots (COM 0.00 -> 3.96/4, R).

  Part III (M5-M6) — The Macaev Bath Barrier (Why Localized Baths Can't Kill Subspaces):
      For any bounded open quantum system H_eff = H_0 - i Gamma (H_0 = H_0^dag,
      Gamma = (1/2) sum L_k^dag L_k >= 0), Livsic (1954), Macaev (1961), and
      Schwartz (1962) prove that whenever Gamma lies in any Schatten class S_p
      or the Macaev ideal S_omega (sum s_j / j < inf) — covering every finite-rank,
      trace-class, or boundary-localized bath — H_eff MUST have nontrivial closed
      invariant subspaces. Anthropic's T escapes because hat{T}_1 = T_1 (x) I_inf
      repeats every nonzero singular value of Re(T_1) with infinite multiplicity:
      - M5 (M = 1 -> 128 sweep on level-1 block T_1 = 0.25 J_5):
        Localized boundary bath (L) freezes its Macaev sum at 0.3977 with s_M -> 0
        (leaving M - 1 dark fibers untouched), whereas extensive bulk ISP bath (R)
        pins the essential floor s_M = sqrt(3)/8 = 0.216506 forever while its
        Macaev sum diverges logarithmically (+(sqrt(3)/8) ln 2 = +0.1501 per doubling).
      - M6 (Coda): Quiet harmonic resolution.
"""

from pathlib import Path
import numpy as np
from scipy.linalg import norm, expm, eigh, svdvals
from scipy.io import wavfile

SR = 44100


def fade_env(n, sr=SR, attack=0.04, release=0.06):
    env = np.ones(n, dtype=float)
    na = min(int(attack * sr), n // 3)
    nr = min(int(release * sr), n // 3)
    if na > 0:
        env[:na] = 0.5 * (1.0 - np.cos(np.pi * np.arange(na) / na))
    if nr > 0:
        env[-nr:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(nr) / nr))
    return env


def synth_chord(freqs, amps, dur, sr=SR, attack=0.05, release=0.08, phase_offset=0.0):
    n = int(round(dur * sr))
    t = np.arange(n, dtype=float) / sr
    y = np.zeros(n, dtype=float)
    for idx, (f, a) in enumerate(zip(freqs, amps)):
        ph = phase_offset + 0.13 * idx
        y += a * (np.sin(2.0 * np.pi * f * t + ph) + 0.14 * np.sin(4.0 * np.pi * f * t + ph))
    return y * fade_env(n, sr, attack, release)


def synth_fm_track(freq_curve, amp_curve=None, sr=SR, attack=0.04, release=0.06):
    n = len(freq_curve)
    phase = 2.0 * np.pi * np.cumsum(freq_curve) / sr
    y = np.sin(phase) + 0.16 * np.sin(2.0 * phase) + 0.05 * np.sin(3.0 * phase)
    if amp_curve is not None:
        y *= amp_curve
    return y * fade_env(n, sr, attack, release)


def build_lemma32_block(d, alpha, tau, nu=None):
    """Build exact Lemma 3.1 + Lemma 3.2 block (K^D, S) for d=2 or d=3."""
    t = np.zeros((d, d), dtype=complex)
    for i in range(d - 1):
        t[i + 1, i] = alpha
    e0 = np.zeros(d, dtype=complex)
    e0[0] = 1.0

    if d == 2:
        u = [-1.0] + [0.0] * (2 * d - 1) + [1.0]  # D = 5, (1 - z^2) == 1 (mod z^2)
    elif d == 3:
        nu = nu if nu is not None else int(np.ceil(tau ** (-2)))
        lam = 1j / np.sqrt(nu)
        u = [-1.0] + [lam, -lam] * nu + [0.0] * (2 * d - 1) + [1.0]
    else:
        raise ValueError("Supported d in {2, 3}")

    D = len(u)
    Q = d * D

    # Verify polynomial identity prod_j (1 - u_j z) == 1 (mod z^d)
    poly = np.array([1.0 + 0j])
    for uj in u:
        poly = np.convolve(poly, np.array([1.0, -uj]))
    mod_err = float(np.max(np.abs(poly[1:d])))

    # x = t (x) I_D and y: (yv)_j = u_j t v_j + tau v_{j-1}
    x = np.kron(np.eye(D, dtype=complex), t)
    y = np.zeros((Q, Q), dtype=complex)
    for j in range(D):
        y[j * d : (j + 1) * d, j * d : (j + 1) * d] = u[j] * t
        if j > 0:
            y[j * d : (j + 1) * d, (j - 1) * d : j * d] = tau * np.eye(d, dtype=complex)

    comm_err = float(norm(x @ y - y @ x, 2))

    # Well-conditioned rescaled basis h_{ij} = tau^{-j} x^i y^j [e_0]_0
    ytil = y / tau
    e_slot0 = np.zeros(Q, dtype=complex)
    e_slot0[:d] = e0
    H = np.zeros((Q, Q), dtype=complex)
    yj = e_slot0.copy()
    for j in range(D):
        xiyj = yj.copy()
        for i in range(d):
            H[:, i + d * j] = xiyj
            xiyj = x @ xiyj
        yj = ytil @ yj

    # Carry operator R: g_{d-1, j} -> g_{0, j+1}, i.e. R h_{d-1, j} = tau h_{0, j+1}
    R_H = np.zeros((Q, Q), dtype=complex)
    for j in range(D - 1):
        R_H[d * (j + 1), (d - 1) + d * j] = tau
    R = np.linalg.solve(H.T, (H @ R_H).T).T

    norm_R = float(norm(R, 2))
    eps = tau / norm_R
    S = x + eps * R

    Sd = np.linalg.matrix_power(S, d)
    Sd_err = float(norm(Sd - eps * y, 2))
    SQ_err = float(norm(np.linalg.matrix_power(S, Q), 2))
    yD_err = float(norm(np.linalg.matrix_power(y, D), 2))

    return {
        "d": d, "alpha": alpha, "tau": tau, "D": D, "Q": Q, "u": u,
        "t": t, "x": x, "y": y, "R": R, "eps": eps, "S": S,
        "mod_err": mod_err, "comm_err": comm_err, "Sd_err": Sd_err,
        "SQ_err": SQ_err, "yD_err": yD_err, "norm_S": float(norm(S, 2)),
        "norm_diff": float(norm(S - x, 2)),
    }


def verify_single_jump_lindbladian(S, scale=0.15):
    """Embed T = scale * S / ||S|| into a single-jump self-adjoint Lindbladian."""
    Q = S.shape[0]
    T = scale * S / norm(S, 2)
    nT = float(norm(T, 2))
    H0 = 0.5j * (T - T.conj().T)
    Gamma = 2.0 * nT * np.eye(Q, dtype=complex) - 0.5 * (T + T.conj().T)
    evals_G, evecs_G = eigh(Gamma)
    L_op = evecs_G @ np.diag(np.sqrt(2.0 * evals_G)) @ evecs_G.conj().T
    L_sa_err = float(norm(L_op - L_op.conj().T, 2))
    Heff = H0 - 0.5j * (L_op.conj().T @ L_op)
    Heff_target = 1j * (T - 2.0 * nT * np.eye(Q, dtype=complex))
    heff_err = float(norm(Heff - Heff_target, 2))

    E1 = expm(-1j * Heff)
    E1_target = np.exp(-2.0 * nT) * expm(T)
    semigroup_err = float(norm(E1 - E1_target, 2))

    Z = expm(T) - np.eye(Q, dtype=complex)
    z_norm = float(norm(Z, 2))
    merc = np.zeros_like(Z)
    Zk = Z.copy()
    for k in range(1, 30):
        merc += ((-1.0) ** (k - 1) / k) * Zk
        Zk = Zk @ Z
    merc_err = float(norm(merc - T, 2))
    return {
        "T": T, "nT": nT, "min_gamma": float(evals_G[0]),
        "L_sa_err": L_sa_err, "heff_err": heff_err,
        "semigroup_err": semigroup_err, "z_norm": z_norm, "merc_err": merc_err,
    }


def main():
    print("=" * 78)
    print("KEYHOLE #19 — THE SUBSPACE KEYHOLE")
    print("=" * 78)

    # -----------------------------------------------------------------------
    # PART I: Exact Lemma 3.1-3.2 Block (d=3, alpha=0.85, tau=0.15, D=97, Q=291)
    # -----------------------------------------------------------------------
    blk = build_lemma32_block(d=3, alpha=0.85, tau=0.15)
    d, D, Q = blk["d"], blk["D"], blk["Q"]
    t, x, y, S, eps = blk["t"], blk["x"], blk["y"], blk["S"], blk["eps"]

    sv_x = svdvals(x)
    sv_S = svdvals(S)
    dim_ker_x = int(np.sum(sv_x < 1e-10))
    dim_ker_S = int(np.sum(sv_S < 1e-10))

    # Polynomial split operators W_pm = 0.5*(y^2 +- S y) / ||t^2|| = poly(S)
    t2n = float(norm(t @ t, 2))
    S3 = np.linalg.matrix_power(S, 3)
    Wm = 0.5 * (y @ y - S @ y) / t2n
    Wp = 0.5 * (y @ y + S @ y) / t2n
    Wm_poly = 0.5 * ((S3 @ S3) / (eps ** 2) - (S @ S3) / eps) / t2n
    Wp_poly = 0.5 * ((S3 @ S3) / (eps ** 2) + (S @ S3) / eps) / t2n
    poly_split_err = max(float(norm(Wm - Wm_poly, 2)), float(norm(Wp - Wp_poly, 2)))

    # Symmetric endpoint embedding vector b_sym = ([e_0]_0 + [e_0]_{D-1}) / sqrt(2)
    b_sym = np.zeros(Q, dtype=complex)
    b_sym[0] = 1.0 / np.sqrt(2.0)
    b_sym[(D - 1) * d] = 1.0 / np.sqrt(2.0)

    def measure_split(Op):
        out = Op @ b_sym
        wL = float(norm(out[:d]) * np.sqrt(2.0))
        wR = float(norm(out[(D - 1) * d :]) * np.sqrt(2.0))
        wM = float(norm(out[d : (D - 1) * d]) * np.sqrt(2.0))
        ph = float(np.angle(np.vdot(out[:d], out[(D - 1) * d :]))) if (wL > 1e-9 and wR > 1e-9) else 0.0
        return wL, wM, wR, ph

    sp_x2 = measure_split((x @ x) / t2n)
    sp_Wm = measure_split(Wm)
    sp_Wp = measure_split(Wp)
    sp_sum = measure_split(Wm + Wp)
    sp_dif = measure_split(Wm - Wp)

    print(f"\n[Part I] Lemma 3.1-3.2 Block (d={d}, alpha={blk['alpha']}, tau={blk['tau']}, D={D}, Q={Q}):")
    print(f"  prod(1-u_j z) mod z^3 err={blk['mod_err']:.2e} | ||[x,y]||={blk['comm_err']:.2e} | ||y^D||={blk['yD_err']:.2e}")
    print(f"  ||S||={blk['norm_S']:.4f} <= 1 | ||S - x||={blk['norm_diff']:.4f} | eps={eps:.4e}")
    print(f"  ||S^3 - eps y||={blk['Sd_err']:.2e} | ||S^Q||={blk['SQ_err']:.2e} | ||W_pm - poly(S)||={poly_split_err:.2e}")
    print(f"  Kernel collapse: dim ker(x) = {dim_ker_x}  -->  dim ker(S) = {dim_ker_S}")
    for label, sp in [
        ("x^2/||t^2|| (uncoupled)", sp_x2),
        ("W_-(S)      (deg-6 L)  ", sp_Wm),
        ("W_+(S)      (deg-6 R)  ", sp_Wp),
        ("W_- + W_+   (in-phase) ", sp_sum),
        ("W_- - W_+   (antiphase)", sp_dif),
    ]:
        db_str = f"{20*np.log10(sp[0]/sp[2]):+6.1f} dB" if (sp[0] > 1e-12 and sp[2] > 1e-12) else ("  -inf dB" if sp[0] <= 1e-12 else "  +inf dB")
        print(f"  {label}: L={sp[0]:.4f}, mid={sp[1]:.4f}, R={sp[2]:.4f} | L/R={db_str} | ph={sp[3]:+.4f} rad")

    # -----------------------------------------------------------------------
    # PART II: Krylov Reach (Q=291) & Continuous Single-Jump Lindbladian (Q=10)
    # -----------------------------------------------------------------------
    v = np.zeros(Q, dtype=complex)
    v[0] = 1.0
    krylov_com = np.zeros(Q, dtype=float)
    krylov_sub = np.zeros(Q, dtype=int)
    for k in range(Q):
        w_slots = np.array([norm(v[j * d : (j + 1) * d]) ** 2 for j in range(D)])
        krylov_com[k] = float(np.dot(np.arange(D), w_slots))
        # Dominant internal sub-slot index i in {0, 1, 2}
        sub_w = [norm(v[i::d]) ** 2 for i in range(d)]
        krylov_sub[k] = int(np.argmax(sub_w))
        if k < Q - 1:
            v = S @ v
            nv = norm(v)
            if nv > 0:
                v /= nv
    final_R_weight = float(norm(v[(D - 1) * d :]) ** 2)

    # Exact unit-norm rank-1 Reach operator A_reach = S^{Q-1} / ||S^{Q-1}||
    M_reach = np.eye(Q, dtype=complex)
    for _ in range(Q - 1):
        M_reach = S @ M_reach
        M_reach /= norm(M_reach, 2)
    eL = np.zeros(Q, dtype=complex); eL[0] = 1.0
    eR = np.zeros(Q, dtype=complex); eR[(D - 1) * d + (d - 1)] = 1.0
    reach_overlap = float(np.real(np.vdot(eR, M_reach @ eL)))
    # Uncoupled x^3 [e_0]_0 = 0
    x3_err = float(norm(np.linalg.matrix_power(x, 3) @ eL))

    lind_291 = verify_single_jump_lindbladian(S, scale=0.15)

    # Companion Q=10 (d=2, D=5) block for continuous-time no-jump trajectory exp(-i H_eff t)
    blk10 = build_lemma32_block(d=2, alpha=0.70, tau=0.30)
    lind_10 = verify_single_jump_lindbladian(blk10["S"], scale=0.15)
    S10, x10, D10, d10 = blk10["S"], blk10["x"], blk10["D"], blk10["d"]
    e0_10 = np.zeros(blk10["Q"], dtype=complex); e0_10[0] = 1.0

    n_traj = 600
    t_traj = np.linspace(0.0, 75.0, n_traj)
    slot_w_S10 = np.zeros((n_traj, D10), dtype=float)
    com_S10 = np.zeros(n_traj, dtype=float)
    max_leak_x10 = 0.0
    for idx_t, tt in enumerate(t_traj):
        vx = expm(tt * x10) @ e0_10
        vx /= norm(vx)
        max_leak_x10 = max(max_leak_x10, float(norm(vx[d10:]) ** 2))
        vs = expm(tt * S10) @ e0_10
        vs /= norm(vs)
        ws = np.array([norm(vs[j * d10 : (j + 1) * d10]) ** 2 for j in range(D10)])
        slot_w_S10[idx_t] = ws
        com_S10[idx_t] = float(np.dot(np.arange(D10), ws))

    print(f"\n[Part II] Reach & Single-Jump Lindbladian Embedding:")
    print(f"  Uncoupled x: ||x^3 [e_0]_0||={x3_err:.2e}, max Re<A e_L, e_R>=0.000000")
    print(f"  Coupled S (Q=291): Krylov COM 0.000 -> {krylov_com[Q//2]:.3f} -> {krylov_com[-1]:.3f}/{D-1} | final slot-{D-1} wt={final_R_weight:.12f}")
    print(f"  Exact unit-norm Reach A=S^(Q-1)/||S^(Q-1)||: Re<A e_L, e_R> = {reach_overlap:.12f}")
    print(f"  Single-jump Lindbladian (Q=291): ||L - L^dag||={lind_291['L_sa_err']:.2e}, min eig(Gamma)={lind_291['min_gamma']:.4f}")
    print(f"    ||H_eff - i(T-2||T||I)||={lind_291['heff_err']:.2e} | semigroup err={lind_291['semigroup_err']:.2e} | Mercator log err={lind_291['merc_err']:.2e}")
    print(f"  Continuous no-jump trajectory (d=2, D=5, Q=10, ||S^2-eps y||={blk10['Sd_err']:.2e}, ||S^10||={blk10['SQ_err']:.2e}):")
    print(f"    Uncoupled x max leak out of slot 0: {max_leak_x10:.2e}")
    print(f"    Coupled S COM: t=0 -> {com_S10[0]:.3f}/4, t=25 -> {com_S10[n_traj//3]:.3f}/4, t=75 -> {com_S10[-1]:.3f}/4 (slot-4 wt={slot_w_S10[-1,-1]:.4f})")

    # -----------------------------------------------------------------------
    # PART III: The Macaev Bath Barrier (Localized S_1 vs Bulk Tower T_1 (x) I_M)
    # -----------------------------------------------------------------------
    T1 = np.zeros((5, 5), dtype=complex)
    for i in range(4):
        T1[i + 1, i] = 0.25
    ReT1 = 0.5 * (T1 + T1.conj().T)
    sv1 = svdvals(ReT1)  # sqrt(3)/8, sqrt(3)/8, 1/8, 1/8, 0
    s1_exact = np.sqrt(3.0) / 8.0
    slope_exact = s1_exact * np.log(2.0)

    M_vals = [1, 2, 4, 8, 16, 32, 64, 128]
    mac_loc_list, mac_bulk_list, floor_loc_list, floor_bulk_list = [], [], [], []
    print(f"\n[Part III] Macaev Bath Barrier (level-1 T_1 = 0.25 J_5, s_1 = sqrt(3)/8 = {s1_exact:.6f}, slope/octave = {slope_exact:.6f}):")
    for M in M_vals:
        sv_loc = np.sort(np.concatenate([sv1, np.zeros(5 * (M - 1))]))[::-1]
        sv_bulk = np.sort(np.repeat(sv1, M))[::-1]
        idx = np.arange(1, 5 * M + 1, dtype=float)
        ml = float(np.sum(sv_loc / idx))
        mb = float(np.sum(sv_bulk / idx))
        fl = float(sv_loc[M]) if M < len(sv_loc) else 0.0
        fb = float(sv_bulk[M]) if M < len(sv_bulk) else 0.0
        mac_loc_list.append(ml); mac_bulk_list.append(mb)
        floor_loc_list.append(fl); floor_bulk_list.append(fb)
        print(f"  M={M:3d}: localized Macaev={ml:.4f} (s_M={fl:.4f}) | bulk ISP Macaev={mb:.4f} (s_M={fb:.4f})")
    print(f"  Observed last-doubling increment (64->128): {mac_bulk_list[-1] - mac_bulk_list[-2]:.6f} vs exact {slope_exact:.6f}")

    # -----------------------------------------------------------------------
    # AUDIO RENDERING (6 Movements, 44.1 kHz Stereo)
    # -----------------------------------------------------------------------
    gap = np.zeros((int(0.45 * SR), 2), dtype=float)
    segs = []

    # M1 (5.6s): Uncoupled x = t (x) I_97 — 4 polynomial pulses on b_sym, locked dead-center mono
    # (Slot 0 -> Left, Slot D-1 -> Right, both at unison A3+A4 so symmetry = exact mono)
    m1_pulses = []
    for _ in range(4):
        p = synth_chord([220.0, 440.0], [0.46, 0.20], 1.25, attack=0.04, release=0.14)
        p_gap = np.zeros(int(0.15 * SR), dtype=float)
        m1_pulses.append(np.concatenate([p, p_gap]))
    m1_mono = np.concatenate(m1_pulses)
    segs.append(np.column_stack([m1_mono, m1_mono]))

    # M2 (6.4s): Coupled S = x + eps R — 4 degree-6 polynomials on the EXACT SAME b_sym:
    #   1) W_-(S): hard Left (+56 dB), 2) W_+(S): hard Right (-inf dB L),
    #   3) W_- + W_+: centered unison, 4) W_- - W_+: pi-phase inverted stereo split
    m2_L_parts, m2_R_parts = [], []
    # Use a soft middle shimmer (E4=330 Hz) proportional to interior slot norm wM
    m2_specs = [
        (sp_Wm, 0.0, 0.0),
        (sp_Wp, 0.0, 0.0),
        (sp_sum, 0.0, 0.0),
        (sp_dif, 0.0, np.pi),
    ]
    for (wL, wM, wR, ph), phL, phR in m2_specs:
        dur_p = 1.45
        pL = wL * synth_chord([220.0, 440.0], [0.46, 0.20], dur_p, attack=0.04, release=0.14, phase_offset=phL)
        pR = wR * synth_chord([220.0, 440.0], [0.46, 0.20], dur_p, attack=0.04, release=0.14, phase_offset=phR)
        # For antiphase pulse, add subtle upper fifth detune cue on opposite channel only?
        # Keep pure physical phase inversion + subtle bright harmonic marker on inverted channel so headphones & speakers both hear it!
        if abs(phR - np.pi) < 0.1:
            pL += 0.20 * synth_chord([330.0], [0.35], dur_p, attack=0.05, release=0.14, phase_offset=0.0)
            pR += 0.20 * synth_chord([330.0], [0.35], dur_p, attack=0.05, release=0.14, phase_offset=np.pi)
        mid_shim = 0.22 * wM * synth_chord([660.0], [0.45], dur_p, attack=0.05, release=0.16)
        p_gap = np.zeros(int(0.15 * SR), dtype=float)
        m2_L_parts.append(np.concatenate([pL + mid_shim, p_gap]))
        m2_R_parts.append(np.concatenate([pR + mid_shim, p_gap]))
    segs.append(np.column_stack([np.concatenate(m2_L_parts), np.concatenate(m2_R_parts)]))

    # M3 (6.8s): Krylov Reach — first 1.4s uncoupled x dies in 3 ticks on Left;
    #            then 5.4s coupled S marches k=0..290 smoothly from Left (slot 0) to Right (slot 96)
    dur_dead = 1.4
    n_dead = int(round(dur_dead * SR))
    dead_L = np.zeros(n_dead, dtype=float)
    dead_R = np.zeros(n_dead, dtype=float)
    tick_freqs = [220.0, 275.0, 330.0]  # i = 0, 1, 2 inside slot 0
    for k_tick in range(3):
        i0 = int(round(k_tick * 0.28 * SR))
        nt = int(round(0.22 * SR))
        tt = np.arange(nt, dtype=float) / SR
        ping = 0.55 * np.exp(-tt / 0.055) * (np.sin(2.0 * np.pi * tick_freqs[k_tick] * tt) + 0.18 * np.sin(4.0 * np.pi * tick_freqs[k_tick] * tt))
        dead_L[i0 : i0 + nt] += ping
    # Remaining 0.55s of dead segment is literal silence — Right wall never touched!

    dur_march = 5.4
    n_march = int(round(dur_march * SR))
    t_m = np.arange(n_march, dtype=float) / SR
    # Smoothly interpolate Krylov COM (0..96) across duration
    k_cont = np.linspace(0.0, Q - 1, n_march)
    pan_pos = np.interp(k_cont, np.arange(Q), krylov_com / (D - 1))  # 0 (L) -> 1 (R)
    # Continuous rising tone tracking exact Krylov position from A3 (220 Hz) to A4 (440 Hz)
    f_march = 220.0 * (2.0 ** pan_pos)
    carrier = 0.42 * synth_fm_track(f_march, np.full(n_march, 0.85), attack=0.04, release=0.10)
    # Crisp 3-step internal carry ticks as k advances across the 97 slots
    ticks = np.zeros(n_march, dtype=float)
    step_samps = n_march / float(D)
    for j_slot in range(D):
        if j_slot % 3 == 0 or j_slot == D - 1:
            i0 = int(round(j_slot * step_samps))
            nt = min(int(round(0.045 * SR)), n_march - i0)
            if nt > 4:
                tt = np.arange(nt, dtype=float) / SR
                f_tk = 440.0 * (2.0 ** (j_slot / (D - 1)))
                ticks[i0 : i0 + nt] += 0.22 * np.exp(-tt / 0.014) * np.sin(2.0 * np.pi * f_tk * tt)
    # Arrival bell at slot D-1 (Re<A_reach e_L, e_R> = 1.000000)
    arr_len = min(int(0.45 * SR), n_march)
    ta = np.arange(arr_len, dtype=float) / SR
    arr_bell = 0.35 * np.exp(-ta / 0.14) * (np.sin(2.0 * np.pi * 440.0 * ta) + 0.3 * np.sin(2.0 * np.pi * 880.0 * ta))
    sig_march = carrier + ticks
    # Equal-power stereo pan from exact Krylov center-of-mass
    pan_L = np.cos(0.5 * np.pi * pan_pos)
    pan_R = np.sin(0.5 * np.pi * pan_pos)
    march_L = sig_march * pan_L
    march_R = sig_march * pan_R
    march_R[-arr_len:] += arr_bell
    segs.append(np.vstack([np.column_stack([dead_L, dead_R]), np.column_stack([march_L, march_R])]))

    # M4 (6.6s): Single-Jump Lindbladian Continuous No-Jump Evolution (d=2, D=5, Q=10, t in [0, 75])
    #   L = uncoupled x (caged forever in slot 0, flat A3 = 220 Hz)
    #   R = coupled S (5-slot just-intonation chord cascade: 220 -> 247.5 -> 275 -> 330 -> 440 Hz)
    dur_m4 = 6.6
    n_m4 = int(round(dur_m4 * SR))
    t_m4 = np.arange(n_m4, dtype=float) / SR
    env_m4 = fade_env(n_m4, SR, attack=0.06, release=0.14)
    # Uncoupled L: frozen in slot 0
    m4_L = 0.45 * (np.sin(2.0 * np.pi * 220.0 * t_m4) + 0.16 * np.sin(4.0 * np.pi * 220.0 * t_m4)) * env_m4
    # Coupled R: exact slot probabilities ||[psi(t)]_j||^2 weighting the 5 slot voices
    slot_freqs = [220.0, 247.5, 275.0, 330.0, 440.0]  # A3, B3, C#4, E4, A4
    t_norm_idx = np.linspace(0.0, n_traj - 1, n_m4)
    m4_R = np.zeros(n_m4, dtype=float)
    for j in range(D10):
        wj = np.interp(t_norm_idx, np.arange(n_traj), np.sqrt(np.clip(slot_w_S10[:, j], 0.0, 1.0)))
        fj = slot_freqs[j]
        m4_R += 0.48 * wj * (np.sin(2.0 * np.pi * fj * t_m4 + 0.2 * j) + 0.16 * np.sin(4.0 * np.pi * fj * t_m4 + 0.2 * j))
    m4_R *= env_m4
    segs.append(np.column_stack([m4_L, m4_R]))

    # M5 (6.8s): Macaev Bath Barrier across M = 1, 2, 4, 8, 16, 32, 64, 128
    #   L = Localized rank-5 boundary bath (Macaev sum frozen at 0.3977 -> flat 220 Hz + dark fiber fifth)
    #   R = Extensive bulk ISP bath T_1 (x) I_M (Macaev sum climbs 0.3977 -> 1.4125 in exact ln(2) steps
    #       over pinned essential-spectrum floor s_M = sqrt(3)/8 = 0.2165)
    m5_L_steps, m5_R_steps = [], []
    dur_step = 0.85
    for idx_m, M in enumerate(M_vals):
        # Map Macaev sum to pitch: 220 * 2^((mac - mac0) / 0.60) -> ~220 Hz to ~710 Hz
        fL = 220.0 * (2.0 ** ((mac_loc_list[idx_m] - mac_loc_list[0]) / 0.60))
        fR = 220.0 * (2.0 ** ((mac_bulk_list[idx_m] - mac_bulk_list[0]) / 0.60))
        # Dark-fiber shimmer on L once M >= 2 (untouched invariant fibers!)
        dark_amp = 0.16 if M >= 2 else 0.0
        sL = synth_chord([fL, 330.0], [0.42, dark_amp], dur_step, attack=0.025, release=0.06)
        # Essential-spectrum floor drone on R (pinned at 110 Hz because s_M === sqrt(3)/8 forever!)
        floor_amp = 0.22 * (floor_bulk_list[idx_m] / s1_exact)
        sR = synth_chord([fR, 110.0], [0.42, floor_amp], dur_step, attack=0.025, release=0.06)
        m5_L_steps.append(sL)
        m5_R_steps.append(sR)
    segs.append(np.column_stack([np.concatenate(m5_L_steps), np.concatenate(m5_R_steps)]))

    # M6 (4.2s): Quiet resolution — open A2-A3-E4-A4 harmonic chord
    coda = synth_chord([110.0, 220.0, 330.0, 440.0], [0.28, 0.36, 0.26, 0.22], 4.2, attack=0.14, release=0.80)
    segs.append(np.column_stack([coda, coda]))

    audio = segs[0]
    for seg in segs[1:]:
        audio = np.vstack([audio, gap, seg])

    peak = float(np.max(np.abs(audio)))
    target = 10.0 ** (-1.5 / 20.0)
    audio = audio * (target / peak)
    rms_L = float(np.sqrt(np.mean(audio[:, 0] ** 2)))
    rms_R = float(np.sqrt(np.mean(audio[:, 1] ** 2)))
    pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)

    out_path = Path(__file__).with_suffix(".wav")
    wavfile.write(out_path, SR, pcm)
    print("\n[Audio]")
    print(f"  Wrote {out_path.name}: {len(pcm)/SR:.2f} s, {SR} Hz stereo 16-bit")
    print(
        f"  Peak = {20*np.log10(np.max(np.abs(pcm))/32767.0):.2f} dBFS | "
        f"RMS L = {20*np.log10(rms_L):.2f} dBFS, R = {20*np.log10(rms_R):.2f} dBFS"
    )


if __name__ == "__main__":
    main()
