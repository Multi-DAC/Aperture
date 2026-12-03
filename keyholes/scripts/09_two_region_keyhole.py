"""Experiment 09: The Two-Region & Effect-Norm Keyholes (Sorkin's Ghost & The Non-Commutative Umbrella).

Explores two operational blind spots ("keyholes") from Relativized Causality in QFT
(Paper 6):

PART I — THE TWO-REGION KEYHOLE (Bipartite Microcausality vs. Three-Region Sorkin Signaling):
  Two bosonic modes: Mode 1 (Alice, Left, A3 = 220 Hz) and Mode 3 (Charlie, Right, E4 = 330 Hz),
  in exact truncated Fock space (N = 18 levels/mode, dim = 324, vacuum |0,0>), dressed by a wide
  8-point translation-covariant quantum reference frame spread around a full 2*pi phase turn
  (p_psi = 0.80, rho_k = 0.10 each).

  What the two-region keyhole sees:
    - Alice -> Charlie directly (no Bob): exact ZERO (|signal| < 1e-15).
    - Alice -> Relativized PSNI / local-causal Bob -> Charlie: exact ZERO (|signal| < 1e-15).
  What the three-region protocol exposes:
    - Put Bob's relativized Luders channel of A_{1,2} = 1/2 (I +/- lam cos(alpha (X_1 + X_3)))
      between Alice and Charlie. Even under a frame smeared around a full 2*pi phase circle,
      Alice's 4-beat kick cadence on Left bleeds straight through Bob into Charlie's Right
      channel at O(1) — both for the effect-first Luders channel (square roots AFTER averaging)
      and even more strongly for the channel-first mixture Luders channel (square roots BEFORE
      averaging), satisfying the Cauchy-Schwarz hierarchy 0 < |S_eff| < |S_mix| at leading order.

PART II — THE EFFECT-NORM KEYHOLE (Operator-Norm Closeness of Effects vs. Non-Commutative Decoherence):
  A qubit (Charlie's Z_2 coherence, E4+B4 fifth on Right) coupled to an N-spoke "umbrella"
  H_1 = span{e_0, e_1..e_N} with spokes w_i = c*e_0 + s*e_i and fixed tiny total effect deficit
  delta = ||sum_i (E_i - B_i)||_op = 0.05 (rendered as a constant soft 5% pulse on Left),
  where every B_i = Btilde_i (x) I_2 commutes identically with I (x) Z_2 (|[B_i, Z_2]| = 0).

  What the effect-norm keyhole sees:
    - Total deficit is fixed at delta = 0.05 everywhere, and every approximant B_i fixes Z_2.
  What the non-commutative square root exposes:
    - Commuting control (c = 0, full N = 120 matrix, dim = 242): column error <= 0.05,
      Charlie's Z_2 coherence stays bright (> 0.97) across repeated channel hits.
    - Non-commuting umbrella (c > 0, SAME fixed deficit delta = 0.05): the operator square
      root twists every spoke's |+> branch toward the hub |e_0>, adding coherently across N
      spokes while remaining orthogonal on the spokes. As N grows (verified by full N = 120
      matrices + exact closed-form 2x2 continuation up to N = 1e8), column error shoots toward
      2.0 (~40x the effect deficit!) and Charlie's Z_2 coherence collapses to silence, even as
      the Powers-Stormer trace inequality sum tr(T_i^2) <= sum tr(E_i - B_i) holds throughout.

Movements rendered to 09_two_region_keyhole.wav:
  1. Bipartite Keyhole (No Bob): Alice 4-beat cadence on L -> Charlie dead silent on R.
  2. Relativized PSNI Bob (local product channel): Bob hums Center -> Charlie still dead silent.
  3. Effect-First Relativized Luders Bob (wide 8-pt frame): Alice's cadence ghosts into Charlie!
  4. Channel-First Mixture Luders Bob (same wide frame): stronger ghost (Cauchy-Schwarz ratio).
  5. Commuting Umbrella Control (delta = 0.05, c = 0): Charlie's E4+B4 coherence rings intact.
  6. Non-Commuting Umbrella Sweep (SAME delta = 0.05, N rising): Charlie's coherence snuffs out.
"""
from __future__ import annotations

import math
import os
import wave
import numpy as np


SAMPLE_RATE = 44100
F_ALICE = 220.0   # A3 (Left)
F_BOB = 275.0     # C#4 (Center, just 5/4)
F_CHARLIE = 330.0 # E4 (Right, just 3/2)
F_FIFTH = 495.0   # B4 (Right overtone, just 9/4)


# ---------------------------------------------------------------------------
# Part I: Exact two-mode bosonic Fock space (N = 18 per mode, dim = 324)
# ---------------------------------------------------------------------------

def herm_fun(H: np.ndarray, fun) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (H + H.conj().T))
    return (v * fun(w)) @ v.conj().T


def build_part1_models(n_fock: int = 18):
    a = np.zeros((n_fock, n_fock), dtype=np.float64)
    for k in range(1, n_fock):
        a[k - 1, k] = math.sqrt(k)
    X1 = (a + a.T) / math.sqrt(2.0)
    P1 = (a - a.T) / (1j * math.sqrt(2.0))
    I1 = np.eye(n_fock, dtype=np.complex128)
    dim = n_fock * n_fock
    Id = np.eye(dim, dtype=np.complex128)
    vac = np.zeros(dim, dtype=np.complex128)
    vac[0] = 1.0

    # Diagonalize P1 once for exact fast unitary kicks U1(tau) = exp(i * tau * P1) (x) I
    wP1, vP1 = np.linalg.eigh(0.5 * (P1 + P1.conj().T))
    # Vacuum vector on mode 1 in P1 eigenbasis: vP1[0, :]^*
    v0_p1 = vP1[0, :].conj()

    def kick_state(tau: float) -> np.ndarray:
        """Exact |kicked(tau)> = (exp(i tau P1) |0>) (x) |0> in dim = n_fock^2."""
        psi1 = vP1 @ (np.exp(1j * tau * wP1) * v0_p1)
        out = np.zeros(dim, dtype=np.complex128)
        out[0::n_fock] = psi1  # mode 3 in |0>
        return out

    # Wide 8-point translation-covariant frame spread over full 2*pi phase turn
    thetas = [2.0 * math.pi * k / 8.0 for k in range(8)]
    p_psi = 0.80
    ps = [p_psi / 8.0] * 8

    # Measurement contrast (held fixed while contrasting PSNI vs Luders)
    lam = 0.45   # POVM contrast (corresponds to eps = lam/2 = 0.225 in claim1_check)
    alpha = 0.65 # field coupling in cos(alpha (X1 + X3))
    eta0 = 0.90  # Charlie's observable cos(eta0 * P3)

    Xs = []
    K_joint = []
    K_m1 = []
    K_m3 = []
    for th in thetas:
        Xq = X1 * math.cos(th) + P1 * math.sin(th)
        Pq = -X1 * math.sin(th) + P1 * math.cos(th)
        Xs.append(herm_fun(np.kron(I1, eta0 * Pq), np.cos))
        K_joint.append(herm_fun(alpha * (np.kron(Xq, I1) + np.kron(I1, Xq)), np.cos))
        K_m1.append(herm_fun(alpha * np.kron(Xq, I1), np.cos))
        K_m3.append(herm_fun(alpha * np.kron(I1, Xq), np.cos))

    X_rel = sum(pk * Xk for pk, Xk in zip(ps, Xs))

    # 1. No Bob (bipartite keyhole)
    Op_none = X_rel

    # 2. Relativized PSNI / local-causal Bob:
    #    channel-first mixture of local product Luders channels (Mode 1 then Mode 3, no 1<->3 bridge)
    Op_psni = (1.0 - p_psi) * X_rel
    for pk, km1, km3 in zip(ps, K_m1, K_m3):
        a1p = herm_fun(0.5 * Id + 0.5 * lam * km3, lambda w: np.sqrt(np.clip(w, 0.0, None)))
        a1m = herm_fun(0.5 * Id - 0.5 * lam * km3, lambda w: np.sqrt(np.clip(w, 0.0, None)))
        mid = a1p @ X_rel @ a1p + a1m @ X_rel @ a1m
        b1p = herm_fun(0.5 * Id + 0.5 * lam * km1, lambda w: np.sqrt(np.clip(w, 0.0, None)))
        b1m = herm_fun(0.5 * Id - 0.5 * lam * km1, lambda w: np.sqrt(np.clip(w, 0.0, None)))
        Op_psni = Op_psni + pk * (b1p @ mid @ b1p + b1m @ mid @ b1m)

    # 3. Effect-first relativized Luders Bob (Theorem 3.1(a) / 2611.21768 Cor. 4.7)
    K_avg = sum(pk * kj for pk, kj in zip(ps, K_joint))
    E1 = 0.5 * p_psi * Id + 0.5 * lam * K_avg
    E2 = 0.5 * p_psi * Id - 0.5 * lam * K_avg
    S1 = herm_fun(E1, lambda w: np.sqrt(np.clip(w, 0.0, None)))
    S2 = herm_fun(E2, lambda w: np.sqrt(np.clip(w, 0.0, None)))
    Op_eff = (1.0 - p_psi) * X_rel + S1 @ X_rel @ S1 + S2 @ X_rel @ S2

    # 4. Channel-first mixture Luders Bob (Theorem 3.1(b))
    Op_mix = (1.0 - p_psi) * X_rel
    for pk, kj in zip(ps, K_joint):
        s1 = herm_fun(0.5 * Id + 0.5 * lam * kj, lambda w: np.sqrt(np.clip(w, 0.0, None)))
        s2 = herm_fun(0.5 * Id - 0.5 * lam * kj, lambda w: np.sqrt(np.clip(w, 0.0, None)))
        Op_mix = Op_mix + pk * (s1 @ X_rel @ s1 + s2 @ X_rel @ s2)

    def signal_of(Op: np.ndarray, tau: float) -> float:
        psi = kick_state(tau)
        return float((psi.conj() @ Op @ psi - vac.conj() @ Op @ vac).real)

    # Leading perturbative sanity check at small (lam_s, alpha_s)
    lam_s, alpha_s = 0.10, 0.15
    K_j_s = [
        herm_fun(alpha_s * (np.kron(X1 * math.cos(th) + P1 * math.sin(th), I1)
                            + np.kron(I1, X1 * math.cos(th) + P1 * math.sin(th))), np.cos)
        for th in thetas
    ]
    K_avg_s = sum(pk * kj for pk, kj in zip(ps, K_j_s))
    s1s = herm_fun(0.5 * p_psi * Id + 0.5 * lam_s * K_avg_s, lambda w: np.sqrt(np.clip(w, 0.0, None)))
    s2s = herm_fun(0.5 * p_psi * Id - 0.5 * lam_s * K_avg_s, lambda w: np.sqrt(np.clip(w, 0.0, None)))
    Op_eff_s = (1.0 - p_psi) * X_rel + s1s @ X_rel @ s1s + s2s @ X_rel @ s2s
    Op_mix_s = (1.0 - p_psi) * X_rel
    for pk, kj in zip(ps, K_j_s):
        a1 = herm_fun(0.5 * Id + 0.5 * lam_s * kj, lambda w: np.sqrt(np.clip(w, 0.0, None)))
        a2 = herm_fun(0.5 * Id - 0.5 * lam_s * kj, lambda w: np.sqrt(np.clip(w, 0.0, None)))
        Op_mix_s = Op_mix_s + pk * (a1 @ X_rel @ a1 + a2 @ X_rel @ a2)

    tau_test = 1.0
    sig_eff_s = signal_of(Op_eff_s, tau_test)
    sig_mix_s = signal_of(Op_mix_s, tau_test)
    cosh_ = math.exp(-(eta0 ** 2) / 4.0)
    Mz = [sum(px * (-eta0 * math.cos(tx - tz)) * (-tau_test * math.cos(tx)) for tx, px in zip(thetas, ps)) for tz in thetas]
    pred_eff_s = -(lam_s ** 2 * alpha_s ** 4 / (8.0 * p_psi)) * cosh_ * sum(pz * (m ** 2) for pz, m in zip(ps, Mz))
    pred_mix_s = -(lam_s ** 2 * alpha_s ** 4 / 8.0) * cosh_ * sum(
        px * pz * ((eta0 * math.cos(tx - tz) * tau_test * math.cos(tx)) ** 2)
        for tx, px in zip(thetas, ps) for tz, pz in zip(thetas, ps)
    )

    return dict(
        dim=dim, p_psi=p_psi, lam=lam, alpha=alpha, eta0=eta0,
        Op_none=Op_none, Op_psni=Op_psni, Op_eff=Op_eff, Op_mix=Op_mix,
        signal_of=signal_of,
        small_check=dict(
            sig_eff=sig_eff_s, pred_eff=pred_eff_s, ratio_eff=sig_eff_s / pred_eff_s,
            sig_mix=sig_mix_s, pred_mix=pred_mix_s, ratio_mix=sig_mix_s / pred_mix_s,
        ),
    )


# ---------------------------------------------------------------------------
# Part II: Exact Non-Commutative Umbrella (Full Matrix N=120 + Closed Form)
# ---------------------------------------------------------------------------

Z2 = np.array([[1.0, 0.0], [0.0, -1.0]])
PLUS = np.array([1.0, 1.0]) / math.sqrt(2.0)
MINUS = np.array([1.0, -1.0]) / math.sqrt(2.0)


def psd_sqrt_sym(M: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (M + M.T))
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T


def umbrella_beta_max(N: int, delta: float, c: float, slack: float = 1e-6) -> float:
    """Largest beta keeping beta * sum |w_i><w_i| + delta * P_N <= (1 - slack) I."""
    s = math.sqrt(1.0 - c * c)

    def top(beta: float) -> float:
        M = np.array([[beta * N * c * c, beta * math.sqrt(N) * c * s],
                      [beta * math.sqrt(N) * c * s, delta + beta * s * s]])
        return float(np.linalg.eigvalsh(M)[-1])

    lo, hi = 0.0, 1.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if top(mid) < 1.0 - slack:
            lo = mid
        else:
            hi = mid
    return lo


def umbrella_reduced(N: int, delta: float, c: float) -> dict:
    """Exact closed-form evaluation of column error and Z_2 coherence at |e_0, 0>."""
    beta = umbrella_beta_max(N, delta, c)
    s = math.sqrt(1.0 - c * c)
    if c == 0.0:
        # Commuting case: B_i = beta |e_i><e_i| (x) I, E_i = B_i + delta |e_i><e_i| (x) |+><+|
        # On |e_0>, E_i e_0 = 0 for i >= 1, and E_0 e_0 = e_0 on both |+> and |->!
        # Wait: on |e_1, 0> (a spoke vector where deficit actually lives!), E_1^+ = beta+delta, E_1^- = beta,
        # E_0^+ = 1 - beta - delta, E_0^- = 1 - beta:
        col_spoke = (math.sqrt(beta + delta) - math.sqrt(beta)) ** 2 + (math.sqrt(1.0 - beta) - math.sqrt(1.0 - beta - delta)) ** 2
        coh_spoke = math.sqrt((beta + delta) * beta) + math.sqrt((1.0 - beta - delta) * (1.0 - beta))
        return dict(beta=beta, col_lb=col_spoke, dist_lb=1.0 - coh_spoke, coh=coh_spoke)

    # Exact 2x2 closed-form formula (Proposition A.1 Eq. (eq:2x2-exact))
    eps = beta / (delta * c * c)
    per_spoke = 2.0 * beta * c * c * (
        1.0 - c * (1.0 + math.sqrt(eps)) / math.sqrt(1.0 + eps * c * c + 2.0 * math.sqrt(eps) * c * c)
    )
    sum_dsq = N * per_spoke
    # Outcome 0 contribution in 2x2 invariant block span{e_0, v}:
    S_E = np.array([[N * beta * c * c, math.sqrt(N) * beta * c * s],
                    [math.sqrt(N) * beta * c * s, delta + beta * s * s]])
    S_B = np.array([[N * beta * c * c, math.sqrt(N) * beta * c * s],
                    [math.sqrt(N) * beta * c * s, beta * s * s]])
    r_plus = psd_sqrt_sym(np.eye(2) - S_E)
    r_minus = psd_sqrt_sym(np.eye(2) - S_B)
    rem_dsq = float(((r_plus - r_minus) @ (r_plus - r_minus))[0, 0])
    dist = 0.5 * (sum_dsq + rem_dsq)
    return dict(beta=beta, col_lb=sum_dsq, dist_lb=dist, coh=1.0 - dist)


def umbrella_full_matrix(N: int, delta: float, c: float) -> dict:
    """Full (2N+2) x (2N+2) matrix check of every POVM hypothesis + Powers-Stormer trace."""
    beta = umbrella_beta_max(N, delta, c)
    s = math.sqrt(1.0 - c * c)
    n1 = N + 1
    dim = 2 * n1
    Id = np.eye(dim)
    Zb = np.kron(np.eye(n1), Z2)
    sumE = np.zeros((dim, dim))
    sumD = np.zeros((dim, dim))
    col = np.zeros((dim, dim))
    lam_Z = np.zeros((dim, dim))
    Bt_tot = np.zeros((n1, n1))
    tr_T2 = 0.0
    tr_D = 0.0
    max_comm = 0.0

    # Notice: each E_i (i>=1) acts nontrivially ONLY on span{e_0, e_i} (x) C^2 (4x4 block),
    # so we embed exact 4x4 square roots into the full (2N+2)x(2N+2) matrix (fast & exact)!
    P_plus = np.outer(PLUS, PLUS)
    I2 = np.eye(2)
    for i in range(1, n1):
        idx = [0, 1, 2 * i, 2 * i + 1]
        w_loc = np.array([c, s])
        Bt_loc = beta * np.outer(w_loc, w_loc)
        B_loc = np.kron(Bt_loc, I2)
        E_loc = B_loc + delta * np.kron(np.diag([0.0, 1.0]), P_plus)
        S_loc = psd_sqrt_sym(E_loc)
        R_loc = math.sqrt(beta) * np.kron(np.outer(w_loc, w_loc), I2)
        T_loc = S_loc - R_loc
        Z_loc = np.kron(np.eye(2), Z2)

        ix = np.ix_(idx, idx)
        sumE[ix] += E_loc
        sumD[ix] += E_loc - B_loc
        col[ix] += T_loc @ T_loc
        lam_Z[ix] += S_loc @ Z_loc @ S_loc
        Bt_tot[np.ix_([0, i], [0, i])] += Bt_loc
        tr_T2 += float(np.trace(T_loc @ T_loc))
        tr_D += float(np.trace(E_loc - B_loc))
        if i <= 3:
            max_comm = max(max_comm, float(np.max(np.abs(B_loc @ Z_loc - Z_loc @ B_loc))))

    PN = np.diag([0.0] + [1.0] * N)
    Bt0 = np.eye(n1) - Bt_tot - delta * PN
    B0 = np.kron(Bt0, I2)
    E0 = Id - sumE
    S0 = psd_sqrt_sym(E0)
    R0 = psd_sqrt_sym(B0)
    T0 = S0 - R0
    sumD += E0 - B0
    col += T0 @ T0
    lam_Z += S0 @ Zb @ S0
    tr_T2 += float(np.trace(T0 @ T0))
    tr_D += float(np.trace(E0 - B0))
    max_comm = max(max_comm, float(np.max(np.abs(B0 @ Zb - Zb @ B0))))

    e0_0 = np.zeros(dim)
    e0_0[0] = 1.0  # |e_0, 0>
    coh_hub = float(e0_0 @ lam_Z @ e0_0)
    e1_0 = np.zeros(dim)
    e1_0[2] = 1.0  # |e_1, 0> (spoke test for c=0)
    coh_spoke = float(e1_0 @ lam_Z @ e1_0)

    return dict(
        dim=dim,
        min_eig_E0=float(np.linalg.eigvalsh(E0)[0]),
        min_eig_Bt0=float(np.linalg.eigvalsh(Bt0)[0]),
        max_comm=max_comm,
        deficit=float(np.linalg.eigvalsh(sumD)[-1]),
        col_norm=float(np.linalg.eigvalsh(col)[-1]),
        dist_norm=float(np.max(np.abs(np.linalg.eigvalsh(lam_Z - Zb)))),
        coh_hub=coh_hub,
        coh_spoke=coh_spoke,
        tr_T2=tr_T2,
        tr_D=tr_D,
    )


# ---------------------------------------------------------------------------
# Audio Synthesis Helpers (clean just-intonation stereo, no clipping)
# ---------------------------------------------------------------------------

def raised_cosine_pulse(t: np.ndarray, t0: float, dur: float) -> np.ndarray:
    u = (t - t0) / dur
    mask = (u >= 0.0) & (u <= 1.0)
    out = np.zeros_like(t)
    out[mask] = 0.5 * (1.0 - np.cos(2.0 * math.pi * u[mask]))
    return out


def fade_edges(sig: np.ndarray, fade_ms: float = 25.0) -> np.ndarray:
    n_fade = min(int(SAMPLE_RATE * fade_ms / 1000.0), sig.shape[0] // 4)
    if n_fade <= 0:
        return sig
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_fade)))
    out = sig.copy()
    out[:n_fade] *= ramp[:, None]
    out[-n_fade:] *= ramp[::-1, None]
    return out


def warm_tone(t: np.ndarray, freq: float) -> np.ndarray:
    return 0.72 * np.sin(2.0 * math.pi * freq * t) + 0.20 * np.sin(4.0 * math.pi * freq * t) + 0.08 * np.sin(6.0 * math.pi * freq * t)


def render_part1_movement(model: dict, op_key: str, bob_active: bool, gain_norm: float, dur: float = 4.6) -> tuple[np.ndarray, float]:
    """Render a 4-beat Alice cadence on L (A3 = 220 Hz) and exact Charlie response on R (E4 = 330 Hz)."""
    n = int(SAMPLE_RATE * dur)
    t = np.arange(n) / SAMPLE_RATE

    # 4-beat Morse-like cadence: short-gap-short-long (unmistakable rhythmic signature!)
    pulses = [(0.35, 0.55), (1.30, 0.55), (2.25, 0.55), (3.10, 1.05)]
    env_A = np.zeros(n)
    for t0, pd in pulses:
        env_A += raised_cosine_pulse(t, t0, pd)
    tau_max = 1.25
    tau_t = tau_max * env_A

    # Evaluate exact signal_of(Op, tau) on a 65-point grid in [0, tau_max] and interpolate smoothly
    Op = model[op_key]
    tau_grid = np.linspace(0.0, tau_max, 65)
    sig_grid = np.array([model["signal_of"](Op, float(tv)) for tv in tau_grid])
    sig_t = np.interp(tau_t, tau_grid, sig_grid)
    peak_sig = float(np.max(np.abs(sig_grid)))

    # Audio mapping:
    # - Left: Alice's kick amplitude (A3 = 220 Hz)
    # - Center: Bob's soft measurement shimmer (C#4 = 275 Hz) if Bob is present
    # - Right: Charlie's exact vacuum expectation shift |sig(t)| / gain_norm (E4 = 330 Hz + B4 shimmer)
    left_voice = 0.42 * env_A * warm_tone(t, F_ALICE)
    center_voice = (0.09 * (0.6 + 0.4 * np.sin(2.0 * math.pi * 1.5 * t)) * np.sin(2.0 * math.pi * F_BOB * t)) if bob_active else np.zeros(n)
    charlie_amp = np.clip(np.abs(sig_t) / gain_norm, 0.0, 1.0)
    right_voice = 0.52 * charlie_amp * (0.75 * warm_tone(t, F_CHARLIE) + 0.25 * np.sin(2.0 * math.pi * F_FIFTH * t))

    stereo = np.column_stack([left_voice + 0.707 * center_voice, right_voice + 0.707 * center_voice])
    return fade_edges(stereo), peak_sig


def render_part2_commuting(delta: float, coh_step: float, dur: float = 4.6) -> np.ndarray:
    """Movement 5: Commuting control (c = 0, delta = 0.05) across 6 repeated channel hits."""
    n = int(SAMPLE_RATE * dur)
    t = np.arange(n) / SAMPLE_RATE
    # 6 discrete channel hits spaced every 0.65 s
    hit_times = [0.45 + 0.65 * k for k in range(6)]
    coh_env = np.ones(n)
    pulse_L = np.zeros(n)
    for k, tk in enumerate(hit_times):
        # Smooth transition at each channel hit
        step = 0.5 * (1.0 + np.tanh((t - tk) / 0.025))
        coh_env = coh_env * ((1.0 - step) + step * coh_step)
        pulse_L += raised_cosine_pulse(t, tk - 0.12, 0.24)

    # Left: fixed 5% deficit whisper (A3) marking each channel hit
    left = (0.08 + 0.16 * pulse_L) * warm_tone(t, F_ALICE)
    # Right: Charlie's surviving Z_2 coherence (bright E4 + B4 fifth)
    right = 0.48 * coh_env * (0.68 * warm_tone(t, F_CHARLIE) + 0.32 * np.sin(2.0 * math.pi * F_FIFTH * t))
    return fade_edges(np.column_stack([left, right]))


def render_part2_umbrella_sweep(delta: float, sweep_pts: list[tuple[int, float, float, float]], dur: float = 6.2) -> np.ndarray:
    """Movement 6: Non-commuting umbrella sweep at FIXED delta = 0.05 (coherence collapses to silence)."""
    n = int(SAMPLE_RATE * dur)
    t = np.arange(n) / SAMPLE_RATE
    # Interpolate exact coherence curve across log-N sweep stages
    u = np.linspace(0.0, 1.0, len(sweep_pts))
    cohs = np.array([pt[3] for pt in sweep_pts])
    cols = np.array([pt[2] for pt in sweep_pts])
    tau = t / dur
    coh_t = np.interp(tau, u, cohs)
    col_t = np.interp(tau, u, cols)

    # Gentle rhythmic markers at fixed 5% level on Left (effect-norm keyhole sees NO change!)
    beat_env = 0.5 * (1.0 + np.sin(2.0 * math.pi * 1.5 * t - math.pi / 2.0)) ** 4
    left = (0.08 + 0.16 * beat_env) * warm_tone(t, F_ALICE)
    # Center: subtle low shimmer rising with column error (the hidden square-root twist)
    twist_amp = np.clip((col_t - delta) / 2.0, 0.0, 1.0)
    center = 0.11 * twist_amp * np.sin(2.0 * math.pi * F_BOB * t)
    # Right: Charlie's surviving Z_2 coherence draining from bright E4+B4 down into silence
    right = 0.48 * np.clip(coh_t, 0.0, 1.0) * (0.68 * warm_tone(t, F_CHARLIE) + 0.32 * np.sin(2.0 * math.pi * F_FIFTH * t))
    return fade_edges(np.column_stack([left + 0.707 * center, right + 0.707 * center]))


def write_wav(path: str, stereo: np.ndarray) -> None:
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.92:
        stereo = stereo * (0.92 / peak)
    pcm = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    print("==========================================================================")
    print("Experiment 09: Two-Region & Effect-Norm Keyholes (Paper 6 Acoustic Lab)")
    print("==========================================================================")

    # --- PART I ---
    print("\n[PART I] Two-Region Keyhole (2-mode Fock space, N=18/mode, dim=324, 8-pt full-turn frame)")
    m1 = build_part1_models(n_fock=18)
    sc = m1["small_check"]
    print(f"  Small-coupling leading check (lam=0.10, alpha=0.15, p_psi={m1['p_psi']:.2f}):")
    print(f"    Effect-first Luders: exact={sc['sig_eff']:+.6e}, analytic={sc['pred_eff']:+.6e} (ratio={sc['ratio_eff']:.4f})")
    print(f"    Mixture Luders:      exact={sc['sig_mix']:+.6e}, analytic={sc['pred_mix']:+.6e} (ratio={sc['ratio_mix']:.4f})")
    print(f"    Cauchy-Schwarz ratio |S_eff|/|S_mix| = {abs(sc['sig_eff'])/abs(sc['sig_mix']):.4f} < 1.0")
    assert abs(sc["ratio_eff"] - 1.0) < 0.04 and abs(sc["ratio_mix"] - 1.0) < 0.05
    assert abs(sc["sig_eff"]) < abs(sc["sig_mix"])

    # Compute peak signal on Movement 4 (mixture) to normalize Movements 1-4 identically
    tau_grid = np.linspace(0.0, 1.25, 65)
    peak_mix = max(abs(m1["signal_of"](m1["Op_mix"], float(tv))) for tv in tau_grid)
    peak_eff = max(abs(m1["signal_of"](m1["Op_eff"], float(tv))) for tv in tau_grid)
    peak_psni = max(abs(m1["signal_of"](m1["Op_psni"], float(tv))) for tv in tau_grid)
    peak_none = max(abs(m1["signal_of"](m1["Op_none"], float(tv))) for tv in tau_grid)

    print(f"\n  Audio-regime peaks (lam={m1['lam']}, alpha={m1['alpha']}, tau in [0, 1.25]):")
    print(f"    M1 No Bob (bipartite keyhole):          max |signal| = {peak_none:.3e}")
    print(f"    M2 Relativized PSNI Bob (local causal): max |signal| = {peak_psni:.3e}")
    print(f"    M3 Effect-first relativized Luders:     max |signal| = {peak_eff:.6e}  ({peak_eff/peak_mix:.4f} of M4)")
    print(f"    M4 Channel-first mixture Luders:        max |signal| = {peak_mix:.6e}  (1.0000 ref)")
    assert peak_none < 1e-14 and peak_psni < 1e-14
    assert peak_eff > 1e-4 and peak_mix > peak_eff

    # --- PART II ---
    delta = 0.05
    print(f"\n[PART II] Effect-Norm Keyhole (Non-Commutative Umbrella, FIXED deficit delta = {delta:.2f})")
    full_comm = umbrella_full_matrix(N=400, delta=delta, c=0.0)
    full_nonc = umbrella_full_matrix(N=400, delta=delta, c=0.30)
    red_nonc = umbrella_reduced(N=400, delta=delta, c=0.30)

    print(f"  Full-matrix commuting control (N=400, dim={full_comm['dim']}, c=0.00):")
    print(f"    deficit={full_comm['deficit']:.6f}, max |[B_i,Z]|={full_comm['max_comm']:.1e}, "
          f"col_err={full_comm['col_norm']:.6f} <= {delta:.2f}, Z_2 coh(spoke)={full_comm['coh_spoke']:.6f}")
    print(f"    Powers-Stormer trace: sum tr(T_i^2)={full_comm['tr_T2']:.4f} <= sum tr(E_i-B_i)={full_comm['tr_D']:.4f}")
    assert full_comm["col_norm"] <= delta + 1e-12
    assert full_comm["max_comm"] < 1e-14 and full_comm["tr_T2"] <= full_comm["tr_D"] + 1e-10

    print(f"  Full-matrix non-commuting umbrella (N=400, dim={full_nonc['dim']}, c=0.30):")
    print(f"    min eig(E_0)={full_nonc['min_eig_E0']:.2e}, min eig(Bt_0)={full_nonc['min_eig_Bt0']:.2e}, max |[B_i,Z]|={full_nonc['max_comm']:.1e}")
    print(f"    deficit={full_nonc['deficit']:.6f}, col_err={full_nonc['col_norm']:.6f} ({full_nonc['col_norm']/delta:.1f}x delta; reduced lb {red_nonc['col_lb']:.6f}), "
          f"Z_2 coh(hub)={full_nonc['coh_hub']:.6f} (reduced {red_nonc['coh']:.6f})")
    print(f"    Powers-Stormer trace: sum tr(T_i^2)={full_nonc['tr_T2']:.4f} <= sum tr(E_i-B_i)={full_nonc['tr_D']:.4f}")
    assert abs(full_nonc["coh_hub"] - red_nonc["coh"]) < 1e-10
    assert full_nonc["min_eig_E0"] > 0.0 and full_nonc["min_eig_Bt0"] > 0.0
    assert full_nonc["col_norm"] > 10.0 * delta and full_nonc["tr_T2"] <= full_nonc["tr_D"] + 1e-10

    # Sweep sequence at FIXED delta = 0.05 (c shrinking gently as N grows)
    sweep_cfg = [
        (1, 0.35), (5, 0.35), (25, 0.30), (100, 0.30), (400, 0.30),
        (1500, 0.22), (8000, 0.14), (60000, 0.08), (10000000, 0.025), (10000000000, 0.005),
    ]
    sweep_pts = []
    print("\n  Umbrella sweep at FIXED deficit delta = 0.05 (col_err -> 2, Z_2 coherence -> 0):")
    for N_s, c_s in sweep_cfg:
        r = umbrella_reduced(N_s, delta, c_s)
        sweep_pts.append((N_s, c_s, r["col_lb"], r["coh"]))
        print(f"    N={N_s:11d}, c={c_s:.3f}: col_err >= {r['col_lb']:.6f} ({r['col_lb']/delta:5.1f}x delta), "
              f"Z_2 coherence = {r['coh']:.6f} (disturbance = {r['dist_lb']:.6f})")
    assert sweep_pts[-1][2] > 1.90 and sweep_pts[-1][3] < 0.05

    # --- Render Audio ---
    gap = np.zeros((int(SAMPLE_RATE * 0.65), 2))
    big_gap = np.zeros((int(SAMPLE_RATE * 1.15), 2))

    mov1, _ = render_part1_movement(m1, "Op_none", bob_active=False, gain_norm=peak_mix)
    mov2, _ = render_part1_movement(m1, "Op_psni", bob_active=True, gain_norm=peak_mix)
    mov3, _ = render_part1_movement(m1, "Op_eff", bob_active=True, gain_norm=peak_mix)
    mov4, _ = render_part1_movement(m1, "Op_mix", bob_active=True, gain_norm=peak_mix)
    mov5 = render_part2_commuting(delta, full_comm["coh_spoke"])
    mov6 = render_part2_umbrella_sweep(delta, sweep_pts)

    full_audio = np.vstack([mov1, gap, mov2, gap, mov3, gap, mov4, big_gap, mov5, gap, mov6])
    out_wav = os.path.join(os.path.dirname(os.path.abspath(__file__)), "09_two_region_keyhole.wav")
    write_wav(out_wav, full_audio)
    dur_s = full_audio.shape[0] / SAMPLE_RATE
    print(f"\nWrote {out_wav} ({dur_s:.2f} s, 44.1 kHz stereo).")
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
