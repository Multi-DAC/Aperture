"""
Experiment 12: The Boundary Keyhole — Non-Hermitian Skin Collapse, Winding
Transitions, and Parity-Cloaked Walls
===========================================================================

Open a single bond on a 1D ring, and naive bulk intuition says a boundary
condition 30 sites away cannot change bulk physics. That intuition holds
for Hermitian, normal operators — and shatters completely once hopping is
non-reciprocal or chiral.

Looking through only ONE boundary keyhole (periodic spectrum, open-box
spectrum, or finite-box singular values) hides a completely different world
in the other two:

  Part I — The Snipped Bond (Hatano-Nelson Skin Effect, N = 32, tR = 1.6, tL = 0.4):
    - PBC (eta = 1): spectrum traces the complex ellipse E(k) = 2 cos k - 1.2 i sin k
      (winding W = -1 around 0); all 32 eigenstates are flat plane waves (IPR = 1/32).
    - OBC (eta = 0): snipping ONE bond collapses the entire 2D ellipse onto the real
      interval [-1.6, +1.6] (max |Im E| = 0, exact similarity transform S = diag(2^n),
      cond(S) = 2^31 = 2.15e9), piling ALL 32 eigenstates onto the right wall (xi = 1/ln 2).
    - Microscopic bridge (eta = 1e-6): because eta * 2^32 = 4295 >> 1, even a
      1-in-a-million thread blows the collapsed real spectrum right back out into a
      giant complex ring (Toeplitz pseudospectral instability).
    - Real-time dynamics (i d_t psi = H psi, packet launched at n0 = 6): before wall
      impact, OBC matches PBC to < 1e-9 and surges exponentially by > 10^3x — defying
      its 100%-real OBC spectrum — until wall impact snaps it into bounded real ringing
      while PBC spirals endlessly around the ring.

  Part II — The Chiral Wilson Chain & a5 = 1/m Winding Transition (L5 = 1, m = 0.7):
    - At k1 = 0, the 1D r = 1 Wilson fermion splits into two maximal-asymmetry
      bidiagonal chains M0 I - S and M0 I - S^dag with M0(a5) = 1/a5 + 1 - m.
    - Below a5 = 1/m = 10/7 (M0 > 1, winding W = 0): open-BC propagator matches G_inf
      to machine precision (0 reflection).
    - Above a5 = 1/m (M0 < 1, winding W = +-1): the periodic ring re-opens a clean
      bulk gap (1 - M0), YET the open box spawns a topological boundary zero mode
      (sigma_min ~ (1 - M0^2) M0^(2L-1) -> 0 exponentially) and G_open diverges O(1)
      from G_inf forever.

  Part III — The Parity-Cloaked Wall (5D Domain-Wall Fermion, m = 0.7, a5 = 1, L5 = 4):
    - At k1 = 0, D_DW has a nearly massless chiral mode (m_res = 7.37e-3, lam = 0.9927).
    - Three keyholes disagree by 13 orders of magnitude at 2L = 64:
        1. Periodic ring: huge wraparound error ~ e^{-m_res * 2L} (~ 0.29 even at 2L = 96!).
        2. Open-box sigma_min: falls like sqrt(m_res^2 + (pi/2L)^2) ~ 1/L (looks gapless
           until 2L >> 1/m_res ~ 135, where it saturates at m_res).
        3. Actual open-BC plane propagator G_open(c, c+1): agrees with G_inf to 8.6e-14
           at 2L = 64 — converging at the HEAVY bulk rate (lam_light * lam_bulk)^L!
    - Reason: exact s-parity P_s = diag(R_5, -R_5) commutes with the time transfer matrix T
      and open BCs, but anticommutes with time reversal Q_t, forcing the light mode and its
      time-reversed partner into opposite P_s sectors so |R_wall[light, light]| == 0!
      Turning on k1 > 0 breaks P_s and turns on light->light reflection while simultaneously
      gapping the light mode.

Run:
    python 12_boundary_keyhole.py
Produces:
    12_boundary_keyhole.wav  (44.1 kHz, 16-bit stereo)
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
from scipy.linalg import eig, eigvals, expm

SR = 44100
OUT_WAV = Path(__file__).with_suffix(".wav")

G0 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
G1 = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
G5 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)
PP = 0.5 * (I2 + G5)
PM = 0.5 * (I2 - G5)
U0 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)


# =============================================================================
# 1. Part I — Hatano-Nelson Non-Hermitian Skin Model
# =============================================================================

def hatano_nelson(n: int, t_r: float = 1.6, t_l: float = 0.4, eta: float = 0.0) -> np.ndarray:
    """1D Hatano-Nelson chain: H |j> = t_r |j+1> + t_l |j-1> with boundary stitch eta in [0, 1]."""
    H = np.zeros((n, n), dtype=np.complex128)
    for j in range(n - 1):
        H[j + 1, j] = t_r  # rightward hop j -> j+1
        H[j, j + 1] = t_l  # leftward hop j+1 -> j
    if eta != 0.0:
        H[0, n - 1] = eta * t_r
        H[n - 1, 0] = eta * t_l
    return H


def hn_exact_obc_spectrum(n: int, t_r: float = 1.6, t_l: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """Exact OBC eigenvalues and normalized right eigenstates via similarity S = diag(r^j)."""
    r = math.sqrt(t_r / t_l)
    m = np.arange(1, n + 1)
    evals = 2.0 * math.sqrt(t_r * t_l) * np.cos(np.pi * m / (n + 1))
    j = np.arange(n)[:, None]
    # Exact right eigenvectors: r^j * sin(pi * m * (j+1) / (n+1))
    vecs = (r ** j) * np.sin(np.pi * (j + 1) * m[None, :] / (n + 1))
    vecs /= np.linalg.norm(vecs, axis=0, keepdims=True)
    return evals, vecs


def hn_stitch_spectrum(n: int, t_r: float, t_l: float, eta: float) -> np.ndarray:
    """Accurate eigenvalues of H(eta) using balanced similarity transform S_bal = diag(r_b^j)."""
    if eta == 0.0:
        return hn_exact_obc_spectrum(n, t_r, t_l)[0].astype(np.complex128)
    r = math.sqrt(t_r / t_l)
    # Choose balance factor rho in [1, r] so top-right and sub-diagonal stay well scaled:
    # For eta * r^n <= 1, rho = r keeps |eta * t_r * rho^(n-1)| <= t_r;
    # For eta * r^n > 1, choose rho = eta^(-1/n) so bulk and bridge match!
    rho = min(r, eta ** (-1.0 / n))
    d = rho ** np.arange(n)
    H_bal = np.zeros((n, n), dtype=np.complex128)
    for j in range(n - 1):
        H_bal[j + 1, j] = t_r / rho
        H_bal[j, j + 1] = t_l * rho
    H_bal[0, n - 1] = eta * t_r * (rho ** (n - 1))
    H_bal[n - 1, 0] = eta * t_l / (rho ** (n - 1))
    return eigvals(H_bal)


def hn_dynamics(n: int, t_r: float, t_l: float, times: np.ndarray, n0: int = 6, sigma: float = 1.6):
    """Exact time evolution psi(t) = exp(-i H t) psi(0) for PBC and OBC (using similarity for OBC!)."""
    j = np.arange(n, dtype=np.float64)
    # Right-moving wavepacket centered at k0 = -pi/2 (group velocity Re dE/dk = -2 sin(k) = +2,
    # Im E(-pi/2) = +1.2 => -i E has real growth rate +1.2!)
    psi0 = np.exp(-0.5 * ((j - n0) / sigma) ** 2 - 1j * (0.5 * np.pi) * (j - n0))
    psi0 /= np.linalg.norm(psi0)

    # PBC: exact FFT diagonalization
    ks = 2.0 * np.pi * np.arange(n) / n
    E_pbc = t_r * np.exp(-1j * ks) + t_l * np.exp(1j * ks)
    c_pbc = np.fft.fft(psi0) / math.sqrt(n)  # note fft uses e^{-i k j}; check sign!
    # Verify exact matrix expm against FFT on a test time:
    H_pbc = hatano_nelson(n, t_r, t_l, eta=1.0)
    H_obc = hatano_nelson(n, t_r, t_l, eta=0.0)

    # For N=32, direct expm(-i H dt) step or eigendecomposition is exact and fast.
    # For OBC, use exact similarity S * exp(-i H_herm t) * S^{-1} (100% immune to non-normal error!):
    r = math.sqrt(t_r / t_l)
    m = np.arange(1, n + 1)
    # Orthogonal sine basis U_sin: (U_sin)_{j, m} = sqrt(2/(n+1)) sin(pi*(j+1)*m/(n+1))
    U_sin = math.sqrt(2.0 / (n + 1)) * np.sin(np.pi * (j[:, None] + 1.0) * m[None, :] / (n + 1))
    E_obc = 2.0 * math.sqrt(t_r * t_l) * np.cos(np.pi * m / (n + 1))
    # Work in log-scaled / exact powers (r^31 = 2.15e9, completely safe in float64!)
    s_pow = r ** j
    s_inv = r ** (-j)
    v0_obc = U_sin.T @ (s_inv * psi0)

    # Exact PBC via expm stepping (dt uniform):
    dt = float(times[1] - times[0])
    step_pbc = expm(-1j * H_pbc * dt)

    psi_pbc = np.zeros((len(times), n), dtype=np.complex128)
    psi_obc = np.zeros((len(times), n), dtype=np.complex128)
    cur_pbc = psi0.copy()
    for idx, t in enumerate(times):
        psi_pbc[idx] = cur_pbc
        psi_obc[idx] = s_pow * (U_sin @ (np.exp(-1j * E_obc * t) * v0_obc))
        if idx + 1 < len(times):
            cur_pbc = step_pbc @ cur_pbc

    # Cross-check OBC similarity formula against direct expm(-i H_obc * t) at t = times[len//2]
    t_chk = float(times[len(times) // 2])
    chk_err = float(np.linalg.norm(psi_obc[len(times) // 2] - expm(-1j * H_obc * t_chk) @ psi0)
                    / np.linalg.norm(psi_obc[len(times) // 2]))
    return psi_pbc, psi_obc, chk_err


# =============================================================================
# 2. Parts II & III — Chiral Wilson Chain & 5D Domain-Wall Open-BC Operators
# =============================================================================

def dw_operator(nt: int, l5: int, k1: float, m: float, a5: float, mf: float = 0.0, open_t: bool = True) -> np.ndarray:
    """2D+1D domain-wall (mf=0) or PV (mf=1) operator at fixed spatial momentum k1."""
    n = 2 * l5 * nt
    D = np.zeros((n, n), dtype=np.complex128)

    def blk(t: int, s: int, t2: int, s2: int, mat: np.ndarray) -> None:
        i, j = (t * l5 + s) * 2, (t2 * l5 + s2) * 2
        D[i:i + 2, j:j + 2] += mat

    onsite = (2.0 - m - math.cos(k1) + 1.0 / a5) * I2 + 1j * math.sin(k1) * G1
    for t in range(nt):
        for s in range(l5):
            blk(t, s, t, s, onsite)
            if s + 1 < l5:
                blk(t, s, t, s + 1, -(1.0 / a5) * PM)
                blk(t, s + 1, t, s, -(1.0 / a5) * PP)
            tn = t + 1
            if tn < nt or not open_t:
                tn %= nt
                blk(t, s, tn, s, -0.5 * (I2 - G0))
                blk(tn, s, t, s, -0.5 * (I2 + G0))
        if mf != 0.0:
            blk(t, l5 - 1, t, 0, (mf / a5) * PM)
            blk(t, 0, t, l5 - 1, (mf / a5) * PP)
    return D


def dw_ginf_mid(l5: int, k1: float, m: float, a5: float, mf: float = 0.0, n_quad: int = 1 << 14) -> np.ndarray:
    """Exact L = infinity propagator block G(c, c+1) via periodic p0 quadrature."""
    b = 2 * l5
    D3 = dw_operator(3, l5, k1, m, a5, mf=mf, open_t=False)
    A0, A1, Am1 = D3[:b, :b], D3[:b, b:2 * b], D3[b:2 * b, :b]
    p = 2.0 * np.pi * (np.arange(n_quad) + 0.5) / n_quad
    Dp = A0[None] + A1[None] * np.exp(1j * p)[:, None, None] + Am1[None] * np.exp(-1j * p)[:, None, None]
    return (np.linalg.inv(Dp) * np.exp(-1j * p)[:, None, None]).mean(axis=0)


def dw_mid_block(D: np.ndarray, nt: int, l5: int) -> np.ndarray:
    """Extract center plane propagator block G(c, c+1), c = nt//2 - 1."""
    G = np.linalg.inv(D)
    b = 2 * l5
    c = nt // 2 - 1
    return G[c * b:(c + 1) * b, (c + 1) * b:(c + 2) * b]


def dw_transfer_reflection(l5: int, k1: float, m: float, a5: float, mf: float = 0.0):
    """Exact Hermitian SPD time-transfer matrix T and wall reflection matrix R_R."""
    S = np.diag(np.ones(l5 - 1), 1)
    if mf != 0.0:
        S[l5 - 1, 0] = -mf
    c = 2.0 - m - math.cos(k1)
    M0 = (1.0 + a5 * c) * np.eye(l5) - 0.5 * (S + S.T)
    K = 0.5 * (S - S.T) - a5 * math.sin(k1) * np.eye(l5)
    M0inv = np.linalg.inv(M0)
    T = np.block([[a5 * M0inv, -M0inv @ K], [-K.T @ M0inv, (M0 + K.T @ M0inv @ K) / a5]])
    evals, evecs = np.linalg.eigh(T)
    lam = evals[:l5]
    Vm = evecs[:, :l5]
    Vp = evecs[:, l5:][:, ::-1]
    R5 = np.fliplr(np.eye(l5))
    Ps = np.block([[R5, np.zeros((l5, l5))], [np.zeros((l5, l5)), -R5]])
    comm_ps = float(np.max(np.abs(Ps @ T - T @ Ps)))
    smin_vmp = float(np.linalg.svd(Vm[:l5, :], compute_uv=False)[-1])
    if smin_vmp > 1e-12:
        RR = -np.linalg.inv(Vp[l5:, :]) @ Vm[l5:, :]
        r_light_light = float(abs(RR[-1, -1]))
        r_light_bulk = float(np.max(np.abs(RR[:-1, -1]))) if l5 > 1 else 0.0
    else:
        r_light_light = float("inf")
        r_light_bulk = float("inf")
    return lam, smin_vmp, comm_ps, r_light_light, r_light_bulk


# =============================================================================
# 3. Audio Synthesis Helpers (44.1 kHz Stereo)
# =============================================================================

def silence(dur_s: float) -> np.ndarray:
    return np.zeros((int(round(dur_s * SR)), 2), dtype=np.float64)


def env_smooth(n: int, attack_s: float = 0.04, release_s: float = 0.06) -> np.ndarray:
    env = np.ones(n, dtype=np.float64)
    na = min(int(round(attack_s * SR)), n // 3)
    nr = min(int(round(release_s * SR)), n // 3)
    if na > 0:
        env[:na] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, na)))
    if nr > 0:
        env[-nr:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, nr)))
    return env


def pan_stereo(mono: np.ndarray, pan: np.ndarray | float) -> np.ndarray:
    """Constant-power stereo pan: pan in [-1 (Left), +1 (Right)]."""
    ang = 0.25 * np.pi * (np.clip(pan, -1.0, 1.0) + 1.0)
    return np.column_stack([mono * np.cos(ang), mono * np.sin(ang)])


def synth_spectrum_cloud(evals: np.ndarray, pan: float, dur_s: float,
                         base_hz: float = 220.0, span_oct: float = 1.2) -> np.ndarray:
    """Sonify a complex spectrum: Re(E) -> pitch, |Im(E)| -> shimmering FM/detune width."""
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    re = np.real(evals)
    im = np.abs(np.imag(evals))
    # Pick 12 evenly spaced modes by Re(E) for rich, clear harmonic timbre
    order = np.argsort(re)
    picks = order[np.linspace(0, len(order) - 1, min(12, len(order))).astype(int)]
    for idx in picks:
        f = base_hz * (2.0 ** (span_oct * (re[idx] / 2.2)))
        im_v = im[idx]
        # Pure sine when real; beating doublet + warm FM shimmer proportional to |Im(E)|
        if im_v > 1e-4:
            df = 4.5 * im_v
            fm = 0.25 * im_v * np.sin(2.0 * np.pi * (1.5 + 3.0 * im_v) * t)
            sig += 0.5 * (np.sin(2.0 * np.pi * (f + df) * t + fm)
                          + np.sin(2.0 * np.pi * (f - df) * t - fm))
        else:
            sig += np.sin(2.0 * np.pi * f * t)
    sig /= max(len(picks), 1)
    sig *= env_smooth(n, 0.08, 0.12)
    return pan_stereo(sig, pan)


def synth_m2_stitch_inflation(n_chain: int, t_r: float, t_l: float, dur_s: float = 5.4) -> np.ndarray:
    """Sweep stitch eta continuously from 0 -> 1e-9 -> 1e-6 -> 1e-3 -> 1, inflating the spectrum."""
    log_etas = np.array([-13.0, -9.0, -7.5, -6.0, -4.5, -3.0, -1.5, 0.0])
    beats = []
    for k, le in enumerate(log_etas):
        eta = 0.0 if k == 0 else 10.0 ** le
        evs = hn_stitch_spectrum(n_chain, t_r, t_l, eta)
        max_im = float(np.max(np.abs(np.imag(evs))))
        # Pan glides from hard Right (collapsed skin wall) back to Center (delocalized ring)
        pan = 0.85 * (1.0 - min(1.0, max_im / 1.2))
        beats.append(synth_spectrum_cloud(evs, pan=pan, dur_s=dur_s / len(log_etas), base_hz=260.0))
    return np.vstack(beats)


def synth_m3_dynamics(times: np.ndarray, psi_pbc: np.ndarray, psi_obc: np.ndarray, dur_s: float = 5.6) -> np.ndarray:
    """Stereo parallax: L = PBC eternal ring surge, R = OBC identical bulk surge -> sudden wall snap."""
    n_samp = int(round(dur_s * SR))
    t_audio = np.linspace(0.0, float(times[-1]), n_samp)
    t_real = np.arange(n_samp, dtype=np.float64) / SR
    n_chain = psi_pbc.shape[1]
    sites = np.arange(n_chain, dtype=np.float64)

    def track(psi_frames: np.ndarray):
        norms = np.linalg.norm(psi_frames, axis=1)
        probs = np.abs(psi_frames) ** 2
        probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-30)
        x_mean = probs @ sites
        # Log-compressed amplitude so both the 10^4x surge and post-wall stabilization stay audible
        log_amp = np.log10(np.maximum(norms, 1e-6))
        amp = np.interp(t_audio, times, log_amp)
        pos = np.interp(t_audio, times, x_mean / (n_chain - 1))
        return amp, pos

    amp_p, pos_p = track(psi_pbc)
    amp_o, pos_o = track(psi_obc)
    max_log = max(float(np.max(amp_p)), 1.0)
    # Pitch tracks log-norm swell (220 Hz base rising with surge); brightness tracks wall arrival
    f_p = 220.0 * (2.0 ** (1.35 * np.clip(amp_p / max_log, 0.0, 1.2)))
    f_o = 220.0 * (2.0 ** (1.35 * np.clip(amp_o / max_log, 0.0, 1.2)))
    ph_p = 2.0 * np.pi * np.cumsum(f_p) / SR
    ph_o = 2.0 * np.pi * np.cumsum(f_o) / SR

    g_p = 0.20 + 0.72 * np.clip(amp_p / max_log, 0.0, 1.0)
    g_o = 0.20 + 0.72 * np.clip(amp_o / max_log, 0.0, 1.0)
    # Add harmonic fifth when pinned at right skin wall (pos > 0.85)
    wall_o = np.clip((pos_o - 0.80) / 0.18, 0.0, 1.0)
    left = g_p * (0.75 * np.sin(ph_p) + 0.25 * np.sin(2.0 * ph_p))
    right = g_o * (0.75 * np.sin(ph_o) + 0.25 * np.sin(2.0 * ph_o)
                   + 0.28 * wall_o * np.sin(1.5 * ph_o))
    e = env_smooth(n_samp, 0.06, 0.12)
    return np.column_stack([left * e, right * e])


def synth_m4_winding_sweep(a5_vals: np.ndarray, bulk_gaps: np.ndarray,
                           open_gaps: np.ndarray, prop_errs: np.ndarray, dur_s: float = 5.2) -> np.ndarray:
    """L = periodic bulk gap (smoothly re-opens past a5 = 1/m); R = open-BC gap (collapses to 0 + alarm)."""
    n_samp = int(round(dur_s * SR))
    grid = np.linspace(0.0, 1.0, len(a5_vals))
    u = np.linspace(0.0, 1.0, n_samp)
    bg = np.interp(u, grid, bulk_gaps)
    og = np.interp(u, grid, open_gaps)
    pe = np.interp(u, grid, np.clip(np.log10(np.maximum(prop_errs, 1e-16)) + 16.0, 0.0, 17.0) / 17.0)

    # Pitch tracks gap height: clean A3 + gap*440 Hz; zero gap plunges to dark sub-octave rumble
    f_l = 165.0 + 440.0 * bg
    f_r = 165.0 + 440.0 * og
    ph_l = 2.0 * np.pi * np.cumsum(f_l) / SR
    ph_r = 2.0 * np.pi * np.cumsum(f_r) / SR
    # Red tritone/buzz enters Right channel as soon as open-BC propagator error erupts past a5 = 1/m
    buzz_ph = 2.0 * np.pi * np.cumsum(110.0 * np.ones(n_samp)) / SR
    alarm = (pe ** 2.2) * (0.45 * np.sin(buzz_ph) + 0.30 * np.sin(3.0 * buzz_ph) + 0.20 * np.sin(5.0 * buzz_ph))

    left = 0.55 * (0.8 * np.sin(ph_l) + 0.2 * np.sin(2.0 * ph_l))
    right = 0.55 * (0.8 * np.sin(ph_r) + 0.2 * np.sin(2.0 * ph_r)) + 0.45 * alarm
    e = env_smooth(n_samp, 0.08, 0.12)
    return np.column_stack([left * e, right * e])


def synth_m5_cloaked_wall(nts: list[int], ring_errs: list[float],
                          open_smins: list[float], open_errs: list[float], dur_s: float = 5.6) -> np.ndarray:
    """Step through 2L = 8..96: L = periodic ring error (stuck ~0.29), C = 1/L smin illusion, R = cloaked open error (1e-14)."""
    beat_s = dur_s / len(nts)
    beats = []
    for nt, re, sm, oe in zip(nts, ring_errs, open_smins, open_errs):
        n = int(round(beat_s * SR))
        t = np.arange(n, dtype=np.float64) / SR
        e = env_smooth(n, 0.03, 0.06)
        # Left: ring wraparound error (maps log10 err from -15..0 -> loudness, low 220 Hz drone)
        lvl_l = np.clip((math.log10(max(re, 1e-15)) + 15.0) / 15.0, 0.0, 1.0)
        sig_l = lvl_l * (0.75 * np.sin(2.0 * np.pi * 220.0 * t) + 0.25 * np.sin(2.0 * np.pi * 440.0 * t))
        # Center: open sigma_min (falling pitch 440 -> 260 Hz, faint ping)
        f_c = 240.0 + 1800.0 * sm
        sig_c = 0.22 * np.sin(2.0 * np.pi * f_c * t)
        # Right: actual open-BC plane error (bright 660 Hz chime that vanishes rapidly to silence!)
        lvl_r = np.clip((math.log10(max(oe, 1e-15)) + 15.0) / 15.0, 0.0, 1.0)
        sig_r = (lvl_r ** 1.2) * (0.8 * np.sin(2.0 * np.pi * 660.0 * t) + 0.2 * np.sin(2.0 * np.pi * 990.0 * t))
        st = np.column_stack([(0.65 * sig_l + 0.5 * sig_c) * e, (0.65 * sig_r + 0.5 * sig_c) * e])
        beats.append(st)
    return np.vstack(beats)


def synth_m6_parity_uncloak(k1_vals: np.ndarray, r_ll: np.ndarray, lam_light: np.ndarray, dur_s: float = 4.2) -> np.ndarray:
    """Turn on k1 from 0 -> pi/3: L = |R[light, light]| awakens from 0, R = gap -ln(lam_light) opens simultaneously."""
    n_samp = int(round(dur_s * SR))
    grid = np.linspace(0.0, 1.0, len(k1_vals))
    u = np.linspace(0.0, 1.0, n_samp)
    r_v = np.interp(u, grid, r_ll)
    gap_v = np.interp(u, grid, -np.log(np.clip(lam_light, 1e-6, 0.999999)))

    # Left: light->light reflection starts dead silent at k1=0 (exact P_s cloak), awakens as k1 grows
    f_l = 330.0 * (1.0 + 0.25 * r_v)
    ph_l = 2.0 * np.pi * np.cumsum(f_l) / SR
    left = np.clip(r_v / max(float(np.max(r_v)), 1e-6), 0.0, 1.0) * 0.65 * np.sin(ph_l)

    # Right: light mode energy E_light = -ln(lam_light) climbs cleanly from ~0.007 up into the gapped bulk
    f_r = 220.0 * (2.0 ** np.clip(gap_v * 1.4, 0.0, 1.8))
    ph_r = 2.0 * np.pi * np.cumsum(f_r) / SR
    right = 0.55 * (0.75 * np.sin(ph_r) + 0.25 * np.sin(1.5 * ph_r))

    e = env_smooth(n_samp, 0.06, 0.12)
    return np.column_stack([left * e, right * e])


def write_wav_stereo(path: Path, stereo: np.ndarray) -> float:
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.92:
        stereo = stereo * (0.92 / peak)
    pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return len(stereo) / SR


# =============================================================================
# 4. Main: Exact Verification + Stereo Audio Assembly
# =============================================================================

def main() -> None:
    print("=" * 78)
    print("EXPERIMENT 12: THE BOUNDARY KEYHOLE")
    print("=" * 78)

    # -------------------------------------------------------------------------
    # Part I: Hatano-Nelson Non-Hermitian Skin Effect (N = 32, tR = 1.6, tL = 0.4)
    # -------------------------------------------------------------------------
    N = 32
    t_r, t_l = 1.6, 0.4
    r_skin = math.sqrt(t_r / t_l)
    ks = 2.0 * np.pi * np.arange(N) / N
    E_pbc = t_r * np.exp(-1j * ks) + t_l * np.exp(1j * ks)
    E_obc, V_obc = hn_exact_obc_spectrum(N, t_r, t_l)

    ipr_pbc = 1.0 / N
    ipr_obc = float(np.mean(np.sum(np.abs(V_obc) ** 4, axis=0)))
    x_obc_mean = float(np.mean((np.abs(V_obc) ** 2).T @ np.arange(N)))

    print(f"\n--- PART I: THE SNIPPED BOND (Hatano-Nelson N={N}, tR={t_r}, tL={t_l}, r={r_skin:.1f}) ---")
    print(f"PBC (eta=1): max|Im E|={np.max(np.abs(np.imag(E_pbc))):.6f}, mean IPR={ipr_pbc:.6f}, mean <n>={(N-1)/2:.2f}")
    print(f"OBC (eta=0): max|Im E|={np.max(np.abs(np.imag(E_obc))):.6e}, mean IPR={ipr_obc:.6f}, mean <n>={x_obc_mean:.2f} / {N-1}")
    print(f"Similarity cond(S) = r^(N-1) = {r_skin**(N-1):.3e}, decay length xi = 1/ln(r) = {1/math.log(r_skin):.4f}")
    print("Microscopic stitch eta -> spectral inflation (eta * r^N controls transition):")
    for eta in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0):
        evs = hn_stitch_spectrum(N, t_r, t_l, eta)
        print(f"  eta={eta:7.1e} (eta*r^N={eta*(r_skin**N):9.2e}): max|Im E|={np.max(np.abs(np.imag(evs))):.6f}, "
              f"max|Re E|={np.max(np.abs(np.real(evs))):.6f}")

    times_hn = np.linspace(0.0, 26.0, 521)
    psi_pbc, psi_obc, obc_chk = hn_dynamics(N, t_r, t_l, times_hn, n0=6, sigma=1.6)
    norms_pbc = np.linalg.norm(psi_pbc, axis=1)
    norms_obc = np.linalg.norm(psi_obc, axis=1)
    rel_diff = np.linalg.norm(psi_obc - psi_pbc, axis=1) / norms_pbc
    i_pre = int(np.argmin(np.abs(times_hn - 6.0)))
    i_peak = int(np.argmax(norms_obc))
    print(f"Dynamics (packet at n0=6, k0=-pi/2; similarity vs expm err={obc_chk:.2e}):")
    print(f"  t={times_hn[i_pre]:5.2f} (pre-wall):  ||PBC||={norms_pbc[i_pre]:9.2f}, ||OBC||={norms_obc[i_pre]:9.2f}, rel_diff={rel_diff[i_pre]:.3e}")
    print(f"  t={times_hn[i_peak]:5.2f} (OBC peak):  ||PBC||={norms_pbc[i_peak]:9.2e}, ||OBC||={norms_obc[i_peak]:9.2e}, rel_diff={rel_diff[i_peak]:.3e}")
    print(f"  t={times_hn[-1]:5.2f} (post-wall): ||PBC||={norms_pbc[-1]:9.2e}, ||OBC||={norms_obc[-1]:9.2e} (OBC collapses to bounded!)")

    # -------------------------------------------------------------------------
    # Part II: Chiral Wilson Chain & a5 = 1/m Winding Transition (L5 = 1, m = 0.7)
    # -------------------------------------------------------------------------
    m_w = 0.7
    a5_crit = 1.0 / m_w
    a5_sweep = np.linspace(0.7, 2.2, 46)
    bulk_gaps = []
    open_gaps = []
    prop_errs = []
    nt_w = 32
    for a5 in a5_sweep:
        M0_val = 1.0 / a5 + 1.0 - m_w
        bg = abs(M0_val - 1.0)
        D_o = dw_operator(nt_w, 1, 0.0, m_w, float(a5), mf=0.0, open_t=True)
        og = float(np.linalg.svd(D_o, compute_uv=False)[-1])
        if bg > 1e-3:
            Gi = dw_ginf_mid(1, 0.0, m_w, float(a5), mf=0.0, n_quad=1 << 12)
            Go = dw_mid_block(D_o, nt_w, 1)
            pe = float(np.max(np.abs(Go - Gi)))
        else:
            pe = 1.0
        bulk_gaps.append(bg)
        open_gaps.append(og)
        prop_errs.append(pe)

    print(f"\n--- PART II: CHIRAL WILSON CHAIN & a5 = 1/m WINDING TRANSITION (L5=1, m={m_w}, a5_c={a5_crit:.4f}, 2L={nt_w}) ---")
    for a5_probe in (1.0, 1.3, 1.5, 2.0):
        M0_val = 1.0 / a5_probe + 1.0 - m_w
        D_o = dw_operator(nt_w, 1, 0.0, m_w, a5_probe, mf=0.0, open_t=True)
        og = float(np.linalg.svd(D_o, compute_uv=False)[-1])
        Gi = dw_ginf_mid(1, 0.0, m_w, a5_probe, mf=0.0, n_quad=1 << 13)
        Go = dw_mid_block(D_o, nt_w, 1)
        pe = float(np.max(np.abs(Go - Gi)))
        _, smin_vmp, _, _, _ = dw_transfer_reflection(1, 0.0, m_w, a5_probe, mf=0.0)
        w_num = 0 if M0_val > 1.0 else 1
        print(f"  a5={a5_probe:.2f} (M0={M0_val:.4f}, |W|={w_num}): bulk_gap={abs(M0_val-1):.4f}, "
              f"open_smin={og:.3e}, smin(Vm_top)={smin_vmp:.3f}, |G_open-G_inf|={pe:.3e}")

    # -------------------------------------------------------------------------
    # Part III: Parity-Cloaked Wall (5D Domain-Wall Fermion, m=0.7, a5=1, L5=4)
    # -------------------------------------------------------------------------
    m_dw, a5_dw, l5_dw = 0.7, 1.0, 4
    Gi_dw = dw_ginf_mid(l5_dw, 0.0, m_dw, a5_dw, mf=0.0, n_quad=1 << 15)
    D3_dw = dw_operator(3, l5_dw, 0.0, m_dw, a5_dw, mf=0.0, open_t=False)
    b_dw = 2 * l5_dw
    s_bulk_dw = float(np.linalg.svd(D3_dw[:b_dw, :b_dw] + D3_dw[:b_dw, b_dw:2 * b_dw] + D3_dw[b_dw:2 * b_dw, :b_dw],
                                    compute_uv=False)[-1])
    lam_dw, smin_vmp_dw, comm_ps_dw, r_ll_0, r_lb_0 = dw_transfer_reflection(l5_dw, 0.0, m_dw, a5_dw, mf=0.0)

    nts_dw = [8, 12, 16, 24, 32, 48, 64, 96]
    ring_errs = []
    open_smins = []
    open_errs = []
    print(f"\n--- PART III: PARITY-CLOAKED WALL (DW m={m_dw}, a5={a5_dw}, L5={l5_dw}, k1=0) ---")
    print(f"Bulk gap m_res = {s_bulk_dw:.6e}, lam_light = {lam_dw[-1]:.6f}, lam_bulk_max = {lam_dw[-2]:.6f}")
    print(f"s-parity ||[P_s, T]|| = {comm_ps_dw:.2e}, |R_R[light, light]| = {r_ll_0:.2e}, max|R_R[bulk, light]| = {r_lb_0:.4f}")
    for nt in nts_dw:
        D_o = dw_operator(nt, l5_dw, 0.0, m_dw, a5_dw, mf=0.0, open_t=True)
        D_p = dw_operator(nt, l5_dw, 0.0, m_dw, a5_dw, mf=0.0, open_t=False)
        sm = float(np.linalg.svd(D_o, compute_uv=False)[-1])
        oe = float(np.max(np.abs(dw_mid_block(D_o, nt, l5_dw) - Gi_dw)))
        re = float(np.max(np.abs(dw_mid_block(D_p, nt, l5_dw) - Gi_dw)))
        open_smins.append(sm)
        open_errs.append(oe)
        ring_errs.append(re)
        print(f"  2L={nt:3d}: ring_err={re:.3e}  open_smin={sm:.4e} ({sm/s_bulk_dw:5.2f}x m_res)  open_err={oe:.3e}  (ring/open={re/max(oe,1e-16):.2e}x)")

    # Uncloaking sweep: turn on k1 from 0 to pi/3
    k1_vals = np.linspace(0.0, math.pi / 3.0, 33)
    r_ll_k1 = []
    lam_l_k1 = []
    for k1 in k1_vals:
        lam_k, _, _, rll_k, _ = dw_transfer_reflection(l5_dw, float(k1), m_dw, a5_dw, mf=0.0)
        r_ll_k1.append(rll_k)
        lam_l_k1.append(float(lam_k[-1]))
    print("Uncloaking sweep k1 in [0, pi/3] (breaking P_s turns on R[light,light] while gapping lam_light):")
    for idx in (0, 4, 8, 16, 32):
        print(f"  k1={k1_vals[idx]:.4f}: |R_R[light,light]|={r_ll_k1[idx]:.4e}, lam_light={lam_l_k1[idx]:.6f}, E_light={-math.log(lam_l_k1[idx]):.4f}")

    # -------------------------------------------------------------------------
    # Audio Assembly (6 Movements, 44.1 kHz Stereo)
    # -------------------------------------------------------------------------
    # M1: PBC Complex Ellipse (L) -> OBC Collapsed Real Skin Wall (R) -> Stereo Parallax
    m1_pbc = synth_spectrum_cloud(E_pbc, pan=-0.65, dur_s=2.0, base_hz=220.0)
    m1_obc = synth_spectrum_cloud(E_obc, pan=+0.85, dur_s=2.0, base_hz=220.0)
    m1_both = 0.55 * (synth_spectrum_cloud(E_pbc, pan=-0.75, dur_s=2.2, base_hz=220.0)
                      + synth_spectrum_cloud(E_obc, pan=+0.85, dur_s=2.2, base_hz=220.0))
    m1 = np.vstack([m1_pbc, silence(0.25), m1_obc, silence(0.25), m1_both])

    # M2: Microscopic Bridge Inflation (eta = 0 -> 1e-9 -> 1e-6 -> 1)
    m2 = synth_m2_stitch_inflation(N, t_r, t_l, dur_s=5.6)

    # M3: Real-Time Bulk Surge & Wall Collapse (L = PBC eternal surge, R = OBC identical surge -> wall collapse)
    m3 = synth_m3_dynamics(times_hn, psi_pbc, psi_obc, dur_s=5.8)

    # M4: Chiral Wilson Winding Transition across a5 = 1/m (L = periodic gap, R = open gap + alarm)
    m4 = synth_m4_winding_sweep(a5_sweep, np.array(bulk_gaps), np.array(open_gaps), np.array(prop_errs), dur_s=5.2)

    # M5: Parity-Cloaked Domain-Wall Box (2L = 8..96: L = periodic ring trap, C = 1/L smin, R = 1e-14 open error)
    m5 = synth_m5_cloaked_wall(nts_dw, ring_errs, open_smins, open_errs, dur_s=5.6)

    # M6: Breaking the Parity Cloak (k1: 0 -> pi/3)
    m6 = synth_m6_parity_uncloak(k1_vals, np.array(r_ll_k1), np.array(lam_l_k1), dur_s=4.2)

    audio = np.vstack([
        silence(0.20),
        m1, silence(0.45),
        m2, silence(0.45),
        m3, silence(0.55),
        m4, silence(0.55),
        m5, silence(0.50),
        m6, silence(0.30),
    ])

    dur_total = write_wav_stereo(OUT_WAV, audio)
    print(f"\nWrote {OUT_WAV} ({dur_total:.2f} s, 44.1 kHz stereo, {OUT_WAV.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
