"""
Experiment 11: The Brillouin Keyhole — Fermion Doubling, Bulk-Boundary Split,
and the Ginsparg-Wilson Circle
=============================================================================

A 1D continuum right-moving chiral fermion H = -i d_x has group velocity v = +1
everywhere: it CANNOT backscatter off any local potential V(x), no matter how
tall or sharp (|T|^2 = 1, |R|^2 = 0, pure forward phase shift).

Look through the infrared (IR) keyhole on a naive 1D lattice H = (T - T^{-1})/(2i),
and you seem to have built the same one-way wave: near k = 0, E(k) = sin(k) ~ k
has v = +1, and a smooth barrier of area V0 = 2 transmits 99.9998%. Yet the
Brillouin zone is a circle S^1, forcing a mirror doubler at k = pi with v = -1
(1D Nielsen-Ninomiya). Compressing that exact same barrier area onto a single
lattice site turns on exact mode-conversion backscatter

    |T(k)|^2 = cos^2(k) / (cos^2(k) + V0^2),
    |R(k)|^2 = V0^2     / (cos^2(k) + V0^2),

reflecting 80.5% of the smooth wavepacket backwards as a staggered (-1)^x wave.

How do the three classical routes around Nielsen-Ninomiya behave against the
same sharp wall — and what price does each one pay?

  Part I — Real-Time Scattering Keyhole (M1-M5):
    M1: Naive 1D + smooth barrier (area 2.0, width 3.5) -> 100.00% forward (IR illusion).
    M2: Naive 1D + 1-site wall (area 2.0)               -> 80.5% bounces as k=pi doubler.
    M3: SLAC nonlocal 1D + 1-site wall (area 2.0)       -> 100.00% forward, zero bounce,
        BUT breaks Lieb-Robinson locality (at t=0.5 an impulse teleports 0.66% past
        |dx|>=25 — 10^71x naive — while hiding at integer stroboscopic ticks t in Z;
        even a smooth packet flashes 1.4e-4 across |x-x_wall|>=30 at wall impact).
    M4: 2D Chern insulator slab (QWZ, M=1.5, C=+1, Ly=12) + 2-row brick wall V0=10
        -> strictly local (zero precursor) AND 99.87% forward; the mirror twin sleeps
        exponentially far away on the opposite wall (hybridization gap ~ 1.5 * 2^-Ly).
    M5: 2D Chern insulator slab pinched thin (Ly=3, same M=1.5, same V0=10 wall)
        -> the hidden twin wakes up across the thin bulk; 72.8% bounces backwards,
        predominantly along the far wall.

  Part II — The Ginsparg-Wilson Circle & Exact Lattice Index (M6-M7):
    Using the exact same Wilson-Dirac kernel H_W = gamma_5 (D_W - m0) on a 12x12
    Euclidean torus with uniform U(1) magnetic flux Q in {0, +1, +2, -1}:
      - Naive Dirac keeps {D, gamma_5} = 0, but its 4 doublers cancel the chiral
        anomaly identically: index = 0 for every Q.
      - Wilson Dirac removes the 3 doublers, but breaks chirality and shifts the
        topological mode off zero (Re(lam) = 0.0217 at Q=1).
      - Neuberger overlap D_ov = I + gamma_5 sgn(H_W) is exponentially local
        (||D_ov(0,10)|| = 3.8e-5 vs SLAC 0.10), satisfies the Ginsparg-Wilson
        relation D_ov gamma_5 + gamma_5 D_ov = D_ov gamma_5 D_ov to ~1e-14,
        places every eigenvalue on the circle |1 - lam| = 1, and achieves the
        exact Atiyah-Singer lattice index ind(D_ov) = -Q by banking the opposite
        chiral charge +Q in the heavy doubler modes at lam = 2 so Tr(gamma_5) = 0.

Run:
    python 11_brillouin_keyhole.py
Produces:
    11_brillouin_keyhole.wav  (44.1 kHz, 16-bit stereo)
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, expm
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import expm_multiply

SR = 44100
OUT_WAV = Path(__file__).with_suffix(".wav")

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)


# =============================================================================
# 1. 1D Lattice Models (Naive & SLAC)
# =============================================================================

def make_naive_1d(n: int) -> np.ndarray:
    H = np.zeros((n, n), dtype=np.complex128)
    for x in range(n):
        H[x, (x + 1) % n] = 1.0 / (2j)
        H[x, (x - 1) % n] = -1.0 / (2j)
    return H


def make_slac_1d(n: int) -> np.ndarray:
    assert n % 2 == 1, "Use odd N so SLAC momentum grid (-pi, pi) is symmetric and non-degenerate."
    m = np.arange(-(n // 2), n // 2 + 1)
    ks = 2.0 * np.pi * m / n
    x = np.arange(n)[:, None]
    U = np.exp(1j * x * ks[None, :]) / math.sqrt(n)
    return U @ np.diag(ks) @ U.conj().T


def gaussian_packet_1d(n: int, x0: float, sigma: float, k0: float = 0.0) -> np.ndarray:
    x = np.arange(n, dtype=float)
    dx = ((x - x0 + n // 2) % n) - (n // 2)
    psi = np.exp(-0.5 * (dx / sigma) ** 2 + 1j * k0 * dx)
    return psi / np.linalg.norm(psi)


def evolve_hermitian_frames(H: np.ndarray, psi0: np.ndarray, times: np.ndarray) -> np.ndarray:
    evals, evecs = eigh(H)
    coeffs = evecs.conj().T @ psi0
    phases = np.exp(-1j * np.outer(evals, times))
    return (evecs @ (coeffs[:, None] * phases)).T  # shape (len(times), N)


def decompose_1d_frames(frames: np.ndarray, x_wall: int) -> dict[str, np.ndarray]:
    """Split each 1D frame into IR smooth (|k| < pi/2) and UV doubler (|k| > pi/2)."""
    n_t, n = frames.shape
    ks = 2.0 * np.pi * np.fft.fftfreq(n)
    ir_mask = np.abs(ks) < (0.5 * np.pi)
    uv_mask = ~ir_mask
    xs = np.arange(n, dtype=float)
    x_norm = xs / (n - 1)  # 0 (Left) .. 1 (Right)
    far_wall = np.abs(((xs - x_wall + n // 2) % n) - (n // 2)) >= 30

    w_ir = np.zeros(n_t)
    w_uv = np.zeros(n_t)
    pan_ir = np.zeros(n_t)
    pan_uv = np.zeros(n_t)
    p_far = np.zeros(n_t)

    for i in range(n_t):
        psi = frames[i]
        fk = np.fft.fft(psi)
        psi_ir = np.fft.ifft(fk * ir_mask)
        psi_uv = np.fft.ifft(fk * uv_mask)
        pir = np.abs(psi_ir) ** 2
        puv = np.abs(psi_uv) ** 2
        wir = float(pir.sum())
        wuv = float(puv.sum())
        w_ir[i] = wir
        w_uv[i] = wuv
        pan_ir[i] = float(np.sum(pir * x_norm) / wir) if wir > 1e-12 else 0.5
        pan_uv[i] = float(np.sum(puv * x_norm) / wuv) if wuv > 1e-12 else 0.5
        p_far[i] = float(np.sum(np.abs(psi[far_wall]) ** 2))

    return {
        "w_ir": w_ir,
        "w_uv": w_uv,
        "pan_ir": pan_ir,
        "pan_uv": pan_uv,
        "p_far": p_far,
    }


def measure_1d_tr(psi: np.ndarray, x_wall: int) -> tuple[float, float, float]:
    n = len(psi)
    xs = np.arange(n)
    p = np.abs(psi) ** 2
    t_prob = float(p[xs > x_wall].sum())
    r_prob = float(p[xs < x_wall].sum())
    psi_l = psi[xs < x_wall]
    if np.sum(np.abs(psi_l) ** 2) > 1e-12:
        corr = float(np.real(np.vdot(psi_l[:-1], psi_l[1:])) / np.sum(np.abs(psi_l) ** 2))
    else:
        corr = 0.0
    return t_prob, r_prob, corr


# =============================================================================
# 2. 2D QWZ Chern Insulator Slab (Kaplan Spatial Keyhole)
# =============================================================================

def make_qwz_slab(lx: int, ly: int, mass: float = 1.5, v_wall: float = 0.0,
                  x_wall: int = 32, wall_rows: tuple[int, ...] = (0, 1)) -> csc_matrix:
    dim = 2 * lx * ly
    H = np.zeros((dim, dim), dtype=np.complex128)

    def idx(x: int, y: int) -> int:
        return 2 * (y * lx + (x % lx))

    Tx = (1.0 / (2j)) * SX - 0.5 * SZ
    Ty = (1.0 / (2j)) * SY - 0.5 * SZ
    H0 = mass * SZ

    for y in range(ly):
        for x in range(lx):
            i = idx(x, y)
            H[i:i + 2, i:i + 2] += H0
            ixp = idx(x + 1, y)
            H[i:i + 2, ixp:ixp + 2] += Tx
            H[ixp:ixp + 2, i:i + 2] += Tx.conj().T
            if y + 1 < ly:
                iyp = idx(x, y + 1)
                H[i:i + 2, iyp:iyp + 2] += Ty
                H[iyp:iyp + 2, i:i + 2] += Ty.conj().T

    if v_wall != 0.0:
        for yw in wall_rows:
            if yw < ly:
                iw = idx(x_wall, yw)
                H[iw:iw + 2, iw:iw + 2] += v_wall * I2

    return csc_matrix(H)


def edge_packet_2d(lx: int, ly: int, x0: int, sigma: float, mass: float = 1.5) -> np.ndarray:
    plus_x = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    x = np.arange(lx, dtype=float)
    dx = ((x - x0 + lx // 2) % lx) - (lx // 2)
    env_k = np.fft.fft(np.exp(-0.5 * (dx / sigma) ** 2))
    ks = 2.0 * np.pi * np.fft.fftfreq(lx)
    ys = np.arange(ly, dtype=float)

    psi = np.zeros((ly, lx, 2), dtype=np.complex128)
    for j, kx in enumerate(ks):
        if abs(env_k[j]) < 1e-13:
            continue
        lk = mass - math.cos(float(kx))
        if abs(lk) < 0.999:
            prof_y = lk ** ys
            prof_y /= np.linalg.norm(prof_y)
            wave_x = (env_k[j] / lx) * np.exp(1j * kx * x)
            psi += prof_y[:, None, None] * wave_x[None, :, None] * plus_x[None, None, :]

    vec = psi.reshape(-1)
    return vec / np.linalg.norm(vec)


def qwz_kx0_gap(ly: int, mass: float = 1.5) -> float:
    Ty = (1.0 / (2j)) * SY - 0.5 * SZ
    H = np.zeros((2 * ly, 2 * ly), dtype=np.complex128)
    for y in range(ly):
        H[2 * y:2 * y + 2, 2 * y:2 * y + 2] = (mass - 1.0) * SZ
        if y + 1 < ly:
            H[2 * y:2 * y + 2, 2 * (y + 1):2 * (y + 1) + 2] = Ty
            H[2 * (y + 1):2 * (y + 1) + 2, 2 * y:2 * y + 2] = Ty.conj().T
    ev = np.sort(np.abs(np.linalg.eigvalsh(H)))
    return float(2.0 * ev[0])


def decompose_2d_frames(frames: np.ndarray, lx: int, ly: int) -> dict[str, np.ndarray]:
    """Decompose 2D spinor frames into right-moving |+>_x and mirror |->_x chirality."""
    n_t = frames.shape[0]
    x_norm = np.arange(lx, dtype=float) / (lx - 1)
    ys = np.arange(ly, dtype=float)

    w_plus = np.zeros(n_t)
    w_minus = np.zeros(n_t)
    pan_plus = np.zeros(n_t)
    pan_minus = np.zeros(n_t)
    y_mean = np.zeros(n_t)

    for i in range(n_t):
        arr = frames[i].reshape(ly, lx, 2)
        c_plus = (arr[:, :, 0] + arr[:, :, 1]) / math.sqrt(2.0)
        c_minus = (arr[:, :, 0] - arr[:, :, 1]) / math.sqrt(2.0)
        pp = np.abs(c_plus) ** 2
        pm = np.abs(c_minus) ** 2
        wp = float(pp.sum())
        wm = float(pm.sum())
        w_plus[i] = wp
        w_minus[i] = wm
        pan_plus[i] = float(np.sum(pp.sum(axis=0) * x_norm) / wp) if wp > 1e-12 else 0.5
        pan_minus[i] = float(np.sum(pm.sum(axis=0) * x_norm) / wm) if wm > 1e-12 else 0.5
        ptot = pp + pm
        y_mean[i] = float(np.sum(ptot.sum(axis=1) * ys))

    return {
        "w_plus": w_plus,
        "w_minus": w_minus,
        "pan_plus": pan_plus,
        "pan_minus": pan_minus,
        "y_mean": y_mean,
    }


# =============================================================================
# 3. 2D Euclidean Neuberger Overlap Operator & Exact Lattice Index
# =============================================================================

def analyze_overlap_2d(L: int, Q: int, m0: float = 1.0) -> dict[str, object]:
    phi = 2.0 * np.pi * Q / (L * L)
    dim = 2 * L * L
    Dw = np.zeros((dim, dim), dtype=np.complex128)
    Dn = np.zeros((dim, dim), dtype=np.complex128)

    def idx(x: int, y: int) -> int:
        return 2 * ((y % L) * L + (x % L))

    g1, g2, g5 = SX, SY, SZ
    for y in range(L):
        for x in range(L):
            i = idx(x, y)
            Dw[i:i + 2, i:i + 2] += 2.0 * I2
            ux = np.exp(-1j * 2.0 * np.pi * Q * y / L) if x == L - 1 else 1.0
            ixp = idx(x + 1, y)
            Dw[i:i + 2, ixp:ixp + 2] += -0.5 * ux * (I2 - g1)
            Dw[ixp:ixp + 2, i:i + 2] += -0.5 * np.conj(ux) * (I2 + g1)
            Dn[i:i + 2, ixp:ixp + 2] += 0.5 * ux * g1
            Dn[ixp:ixp + 2, i:i + 2] += -0.5 * np.conj(ux) * g1

            uy = np.exp(1j * phi * x)
            iyp = idx(x, y + 1)
            Dw[i:i + 2, iyp:iyp + 2] += -0.5 * uy * (I2 - g2)
            Dw[iyp:iyp + 2, i:i + 2] += -0.5 * np.conj(uy) * (I2 + g2)
            Dn[i:i + 2, iyp:iyp + 2] += 0.5 * uy * g2
            Dn[iyp:iyp + 2, i:i + 2] += -0.5 * np.conj(uy) * g2

    Gamma5 = np.kron(np.eye(L * L, dtype=np.complex128), g5)
    Hw = Gamma5 @ (Dw - m0 * np.eye(dim))
    herm_err = float(np.max(np.abs(Hw - Hw.conj().T)))

    evals_hw, evecs_hw = eigh(Hw)
    sgn_hw = (evecs_hw * np.sign(evals_hw)) @ evecs_hw.conj().T
    Dov = np.eye(dim) + Gamma5 @ sgn_hw

    gw_err = float(np.max(np.abs(Dov @ Gamma5 + Gamma5 @ Dov - Dov @ Gamma5 @ Dov)))

    # Because Dov is normal (D_ov = 1 + V with V = Gamma5 sgn(Hw) unitary!),
    # Schur/eig gives exact orthonormal eigenbasis (or diagonalize V directly via H_ov).
    V = Gamma5 @ sgn_hw
    unit_err = float(np.max(np.abs(V @ V.conj().T - np.eye(dim))))
    ov_eigs, ov_vecs = np.linalg.eig(Dov)
    circ_err = float(np.max(np.abs(np.abs(1.0 - ov_eigs) - 1.0)))

    z_mask = np.abs(ov_eigs) < 1e-9
    d_mask = np.abs(ov_eigs - 2.0) < 1e-9
    c_mask = ~(z_mask | d_mask)

    # Diagonalize Gamma5 within the exact zero-mode and doubler subspaces cleanly
    def subspace_chirs(mask: np.ndarray) -> list[float]:
        ids = np.where(mask)[0]
        if len(ids) == 0:
            return []
        B, _ = np.linalg.qr(ov_vecs[:, ids])
        ch = np.linalg.eigvalsh(B.conj().T @ Gamma5 @ B)
        return [float(x) for x in np.sort(ch)]

    z_chirs = subspace_chirs(z_mask)
    d_chirs = subspace_chirs(d_mask)

    # Max chirality among complex (non-real) circle eigenmodes
    max_complex_chir = 0.0
    for j in np.where(c_mask)[0]:
        v = ov_vecs[:, j]
        v = v / np.linalg.norm(v)
        max_complex_chir = max(max_complex_chir, abs(float(np.real(np.vdot(v, Gamma5 @ v)))))

    index_tr = float(np.real(-0.5 * np.trace(Gamma5 @ Dov)))
    n_z_plus = sum(1 for c in z_chirs if c > 0.5)
    n_z_minus = sum(1 for c in z_chirs if c < -0.5)
    n_d_plus = sum(1 for c in d_chirs if c > 0.5)
    n_d_minus = sum(1 for c in d_chirs if c < -0.5)

    # Naive Dirac zero modes & chirality
    Hn = -1j * Dn
    n_evals, n_evecs = eigh(Hn)
    nz_n = np.where(np.abs(n_evals) < 1e-9)[0]
    if len(nz_n) > 0:
        P0 = n_evecs[:, nz_n] @ n_evecs[:, nz_n].conj().T
        naive_idx = float(np.real(np.trace(Gamma5 @ P0)))
    else:
        naive_idx = 0.0

    # Wilson smallest real mode
    dw_eigs = np.linalg.eigvals(Dw)
    dw_real = dw_eigs[np.abs(dw_eigs.imag) < 1e-8].real
    dw_min_real = float(np.min(np.abs(dw_real))) if len(dw_real) else float("nan")

    # Sorted non-zero circle angles (upper semicircle Im(lam) > 0)
    upper = ov_eigs[c_mask & (ov_eigs.imag > 1e-8)]
    angles = np.sort(np.angle(1.0 - upper))  # wait: 1 - lam = e^{i theta} -> angle from 0 at lam=0!
    # At lam = 0: 1 - lam = +1 (angle 0). For Im(lam) > 0: Im(1 - lam) < 0 -> angle in (-pi, 0).
    circle_thetas = np.sort(np.abs(np.angle(1.0 - upper)))

    return {
        "Q": Q,
        "herm_err": herm_err,
        "unit_err": unit_err,
        "gw_err": gw_err,
        "circ_err": circ_err,
        "z_chirs": z_chirs,
        "d_chirs": d_chirs,
        "z_net": n_z_plus - n_z_minus,
        "d_net": n_d_plus - n_d_minus,
        "index_tr": index_tr,
        "max_complex_chir": max_complex_chir,
        "naive_zeros": int(len(nz_n)),
        "naive_idx": naive_idx,
        "wilson_min_real": dw_min_real,
        "circle_thetas": circle_thetas,
    }


def overlap_locality_profile(L: int = 24, m0: float = 1.0) -> list[tuple[int, float, float]]:
    ks = 2.0 * np.pi * np.fft.fftfreq(L)
    kx, ky = np.meshgrid(ks, ks, indexing="ij")
    d3 = (2.0 - m0) - np.cos(kx) - np.cos(ky)
    norm_H = np.sqrt(np.sin(kx) ** 2 + np.sin(ky) ** 2 + d3 ** 2)
    c0_r = np.fft.ifft2(1.0 + d3 / norm_H)
    c1_r = np.fft.ifft2(1j * np.sin(kx) / norm_H)
    c2_r = np.fft.ifft2(1j * np.sin(ky) / norm_H)
    out = []
    for r in range(1, L // 2):
        blk = c0_r[r, 0] * I2 + c1_r[r, 0] * SX + c2_r[r, 0] * SY
        out.append((r, float(np.linalg.norm(blk, 2)), 1.0 / r))
    return out


# =============================================================================
# 4. Audio Synthesis Helpers (44.1 kHz, 16-bit Stereo, Just Intonation on A3=220)
# =============================================================================

def smooth_env(n: int, fade_s: float = 0.04) -> np.ndarray:
    e = np.ones(n, dtype=np.float64)
    k = min(int(fade_s * SR), n // 2)
    if k > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(k) / k))
        e[:k] *= ramp
        e[-k:] *= ramp[::-1]
    return e


def equal_power_pan(pan01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.clip(pan01, 0.0, 1.0)
    angle = 0.5 * np.pi * p
    return np.cos(angle), np.sin(angle)


def synth_scattering_movement(
    dur_s: float,
    w_fwd: np.ndarray,
    pan_fwd: np.ndarray,
    w_twin: np.ndarray,
    pan_twin: np.ndarray,
    t_wall_frac: float,
    halo_prob: np.ndarray | None = None,
    y_detour: np.ndarray | None = None,
    intro_impulse_halo: float = 0.0,
) -> np.ndarray:
    """Render a wavepacket scattering movement driven directly by simulation frames."""
    n_main = int(round(dur_s * SR))
    t = np.arange(n_main, dtype=np.float64) / SR
    u = np.linspace(0.0, 1.0, len(w_fwd))
    u_s = np.linspace(0.0, 1.0, n_main)

    wf = np.interp(u_s, u, w_fwd)
    pf = np.interp(u_s, u, pan_fwd)
    wt = np.interp(u_s, u, w_twin)
    pt = np.interp(u_s, u, pan_twin)

    # Warm right-mover voice: A3 (220 Hz) + soft E4 (330 Hz) + subtle A4 (440 Hz)
    detour_bend = 1.0
    if y_detour is not None:
        yd = np.interp(u_s, u, y_detour)
        # Slight warm pitch lift when stepping into the 2D bulk around the brick wall
        detour_bend = 1.0 + 0.015 * np.clip(yd - yd[0], 0.0, 2.0)
    phase_f = 2.0 * np.pi * 220.0 * np.cumsum(detour_bend) / SR
    voice_fwd = (
        0.68 * np.sin(phase_f)
        + 0.24 * np.sin(1.5 * phase_f)
        + 0.08 * np.sin(2.0 * phase_f)
    )
    amp_fwd = np.sqrt(np.clip(wf, 0.0, 1.0))

    # Bright staggered doubler / far-wall mirror twin: A4 (440 Hz) + E5 (660 Hz) + B5 (990 Hz)
    # with subtle 16 Hz staggered flutter marking the (-1)^x lattice oscillation
    flutter = 1.0 + 0.14 * np.sin(2.0 * np.pi * 16.0 * t)
    voice_twin = flutter * (
        0.52 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.32 * np.sin(2.0 * np.pi * 660.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 990.0 * t)
    )
    amp_twin = np.sqrt(np.clip(wt, 0.0, 1.0))

    lf, rf = equal_power_pan(pf)
    lt, rt = equal_power_pan(pt)

    env = smooth_env(n_main, fade_s=0.06)
    L = env * (amp_fwd * lf * voice_fwd + amp_twin * lt * voice_twin)
    R = env * (amp_fwd * rf * voice_fwd + amp_twin * rt * voice_twin)

    # Subtle dry wooden click right when the packet reaches the barrier center
    i_wall = int(round(t_wall_frac * n_main))
    n_clk = int(0.035 * SR)
    if 0 <= i_wall < n_main - n_clk:
        tc = np.arange(n_clk) / SR
        clk = 0.26 * np.exp(-tc / 0.005) * (
            np.sin(2.0 * np.pi * 1320.0 * tc) + 0.5 * np.sin(2.0 * np.pi * 1980.0 * tc)
        )
        L[i_wall:i_wall + n_clk] += clk * 0.707
        R[i_wall:i_wall + n_clk] += clk * 0.707

    # Nonlocal Lieb-Robinson spillover halo (wide stereo C#5 + G#5 shimmer, strictly silent if < 1e-8)
    if halo_prob is not None:
        hp = np.interp(u_s, u, halo_prob)
        # Map log10(prob) above 1e-8 cleanly into audible shimmer (0.0 for local ~1e-16)
        halo_amp = np.where(hp > 1e-8, np.clip((np.log10(np.maximum(hp, 1e-16)) + 8.0) / 5.5, 0.0, 1.0), 0.0)
        halo_l = 0.28 * halo_amp * (np.sin(2.0 * np.pi * 550.0 * t) + 0.5 * np.sin(2.0 * np.pi * 825.0 * t))
        halo_r = 0.28 * halo_amp * (np.sin(2.0 * np.pi * 554.0 * t) + 0.5 * np.sin(2.0 * np.pi * 831.0 * t))
        L += env * halo_l
        R += env * halo_r

    main_st = np.column_stack([L, R])

    # Optional short impulse pre-test (for M3 SLAC half-tick nonlocal flash)
    if intro_impulse_halo > 0.0:
        n_pre = int(round(0.85 * SR))
        tp = np.arange(n_pre) / SR
        # Sharp tap at Left + immediate wide-stereo nonlocal shimmer across the whole ring!
        tap = 0.45 * np.exp(-tp / 0.015) * np.sin(2.0 * np.pi * 220.0 * tp)
        flash = 0.36 * intro_impulse_halo * np.exp(-tp / 0.22) * (
            np.sin(2.0 * np.pi * 550.0 * tp) + 0.6 * np.sin(2.0 * np.pi * 825.0 * tp)
        )
        flash_r = 0.36 * intro_impulse_halo * np.exp(-tp / 0.22) * (
            np.sin(2.0 * np.pi * 554.0 * tp) + 0.6 * np.sin(2.0 * np.pi * 831.0 * tp)
        )
        ep = smooth_env(n_pre, fade_s=0.015)
        pre = np.column_stack([ep * (0.9 * tap + flash), ep * (0.2 * tap + flash_r)])
        gap = np.zeros((int(0.18 * SR), 2))
        return np.vstack([pre, gap, main_st])

    return main_st


def synth_index_beat(
    dur_s: float,
    z_chirs: list[float],
    d_chirs: list[float],
    circle_thetas: np.ndarray,
    wilson_shift: float | None = None,
    naive_mode: bool = False,
) -> np.ndarray:
    """Sonify a Euclidean Dirac spectrum:
       - Non-zero paired modes (chirality 0) -> soft Center crystalline halo
       - Exact zero modes: chirality -1 -> Left A3/E4; chirality +1 -> Right A3/E4
       - Heavy lam=2 doubler bank: opposite ear two octaves up (A5/E6) showing Tr(gamma_5)=0
    """
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    env = smooth_env(n, fade_s=0.06)
    decay = np.exp(-t / (0.85 * dur_s))
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)

    if naive_mode:
        # 4 doublers (2 left, 2 right) cancelling identically to index 0: symmetric stereo A3+E4
        sig = (0.42 * np.sin(2.0 * np.pi * 220.0 * t) + 0.22 * np.sin(2.0 * np.pi * 330.0 * t)) * decay
        L += sig
        R += sig
    elif wilson_shift is not None:
        # Wilson shifts topological zero mode off zero by Re(lam) = wilson_shift -> detuned center!
        f_det = 220.0 * (1.0 + 3.0 * wilson_shift)  # audibly shifted off A3!
        sig = (0.42 * np.sin(2.0 * np.pi * f_det * t) + 0.18 * np.sin(2.0 * np.pi * 1.5 * f_det * t)) * decay
        L += 0.707 * sig
        R += 0.707 * sig
    else:
        # Soft Center backdrop of lowest 4 non-zero circle eigenvalues (exact zero chirality)
        base_thetas = circle_thetas[:4]
        center_sig = np.zeros(n, dtype=np.float64)
        for k, th in enumerate(base_thetas):
            fk = 275.0 + 180.0 * (th / math.pi)
            center_sig += (0.045 / (1.0 + 0.3 * k)) * np.sin(2.0 * np.pi * fk * t)
        L += 0.707 * center_sig * np.exp(-t / (0.7 * dur_s))
        R += 0.707 * center_sig * np.exp(-t / (0.7 * dur_s))

        # Exact IR zero modes: -1 purely Left, +1 purely Right
        z_freqs = [220.0, 330.0, 275.0, 440.0]
        n_l = 0
        n_r = 0
        for c in z_chirs:
            if c < -0.5:
                f = z_freqs[n_l % len(z_freqs)]
                n_l += 1
                L += 0.46 * (np.sin(2.0 * np.pi * f * t) + 0.25 * np.sin(2.0 * np.pi * 2.0 * f * t)) * decay
            elif c > 0.5:
                f = z_freqs[n_r % len(z_freqs)]
                n_r += 1
                R += 0.46 * (np.sin(2.0 * np.pi * f * t) + 0.25 * np.sin(2.0 * np.pi * 2.0 * f * t)) * decay

        # Heavy lam = 2 UV doubler bank (only net chiral excess!) two octaves up in the opposite ear
        d_net = sum(1 for c in d_chirs if c > 0.5) - sum(1 for c in d_chirs if c < -0.5)
        if d_net != 0:
            uv_freqs = [880.0, 1320.0]
            uv_sig = np.zeros(n, dtype=np.float64)
            for j in range(abs(d_net)):
                f = uv_freqs[j % len(uv_freqs)]
                uv_sig += 0.14 * np.sin(2.0 * np.pi * f * t) * np.exp(-t / (0.45 * dur_s))
            if d_net > 0:
                R += uv_sig
            else:
                L += uv_sig

    return np.column_stack([env * L, env * R])


def silence(dur_s: float) -> np.ndarray:
    return np.zeros((int(round(dur_s * SR)), 2), dtype=np.float64)


def write_wav_stereo(path: Path, data: np.ndarray) -> float:
    peak = float(np.max(np.abs(data)))
    if peak > 0.0:
        data = 0.88 * data / peak
    pcm = np.clip(np.round(data * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return len(data) / SR


# =============================================================================
# 5. Main Experiment & Verification Report
# =============================================================================

def main() -> None:
    print("=" * 78)
    print("EXPERIMENT 11: THE BRILLOUIN KEYHOLE")
    print("Fermion Doubling, Bulk-Boundary Split, and the Ginsparg-Wilson Circle")
    print("=" * 78)

    # -------------------------------------------------------------------------
    # Part I: 1D Scattering (Naive Smooth, Naive Sharp, SLAC Sharp)
    # -------------------------------------------------------------------------
    N = 101
    x0 = 25
    x_wall = 50
    sigma = 4.0
    V0 = 2.0
    t_max_1d = 46.0
    times_1d = np.linspace(0.0, t_max_1d, 231)

    H_naive = make_naive_1d(N)
    H_slac = make_slac_1d(N)
    psi0_1d = gaussian_packet_1d(N, x0, sigma, k0=0.0)

    xs = np.arange(N, dtype=float)
    dx_w = ((xs - x_wall + N // 2) % N) - (N // 2)
    V_smooth = np.exp(-0.5 * (dx_w / 3.5) ** 2)
    V_smooth = V0 * V_smooth / V_smooth.sum()

    V_sharp = np.zeros(N, dtype=float)
    V_sharp[x_wall] = V0

    frames_m1 = evolve_hermitian_frames(H_naive + np.diag(V_smooth), psi0_1d, times_1d)
    frames_m2 = evolve_hermitian_frames(H_naive + np.diag(V_sharp), psi0_1d, times_1d)
    frames_m3 = evolve_hermitian_frames(H_slac + np.diag(V_sharp), psi0_1d, times_1d)

    d_m1 = decompose_1d_frames(frames_m1, x_wall)
    d_m2 = decompose_1d_frames(frames_m2, x_wall)
    d_m3 = decompose_1d_frames(frames_m3, x_wall)

    T1, R1, corr1 = measure_1d_tr(frames_m1[-1], x_wall)
    T2, R2, corr2 = measure_1d_tr(frames_m2[-1], x_wall)
    T3, R3, corr3 = measure_1d_tr(frames_m3[-1], x_wall)

    # Exact analytic wavepacket prediction for Naive + 1-site wall
    k_grid = 2.0 * np.pi * np.fft.fftfreq(N)
    psi0_k = np.fft.fft(psi0_1d) / math.sqrt(N)
    ck = np.cos(k_grid)
    T2_exact = float(np.sum(np.abs(psi0_k) ** 2 * (ck ** 2 / (ck ** 2 + V0 ** 2))))
    R2_exact = float(np.sum(np.abs(psi0_k) ** 2 * (V0 ** 2 / (ck ** 2 + V0 ** 2))))

    # Lieb-Robinson single-site impulse check: half-tick vs integer-tick stroboscopic keyhole
    delta0 = np.zeros(N, dtype=np.complex128)
    delta0[x0] = 1.0
    far_imp = np.abs(((xs - x0 + N // 2) % N) - (N // 2)) >= 25
    lr_naive_05 = float(np.sum(np.abs((expm(-1j * H_naive * 0.5) @ delta0)[far_imp]) ** 2))
    lr_slac_05 = float(np.sum(np.abs((expm(-1j * H_slac * 0.5) @ delta0)[far_imp]) ** 2))
    lr_naive_10 = float(np.sum(np.abs((expm(-1j * H_naive * 1.0) @ delta0)[far_imp]) ** 2))
    lr_slac_10 = float(np.sum(np.abs((expm(-1j * H_slac * 1.0) @ delta0)[far_imp]) ** 2))

    # Impact-time (t = 25.0, frame index 125) far-zone spillover (|x - x_wall| >= 30)
    i_imp = int(np.argmin(np.abs(times_1d - 25.0)))
    far_hit_naive = float(d_m2["p_far"][i_imp])
    far_hit_slac = float(d_m3["p_far"][i_imp])

    print("\n--- PART I (1D): SMOOTH VS SHARP BARRIER (N=101, area V0=2.0) ---")
    print(f"M1 Naive + smooth (w=3.5):  T={T1:.8f}, R={R1:.3e}")
    print(f"M2 Naive + 1-site wall:     T={T2:.8f}, R={R2:.8f}, R_stag_corr={corr2:+.6f}")
    print(f"   Analytic k=0 limit:      T={1/(1+V0**2):.8f}, R={V0**2/(1+V0**2):.8f}")
    print(f"   Analytic wp-weighted:    T={T2_exact:.8f}, R={R2_exact:.8f} (|err|={abs(R2 - R2_exact):.2e})")
    print(f"M3 SLAC  + 1-site wall:     T={T3:.8f}, R={R3:.3e}")
    print(f"   Impulse far-zone (|dx|>=25) at t=0.5: naive={lr_naive_05:.3e}, SLAC={lr_slac_05:.3e} ({lr_slac_05/lr_naive_05:.2e}x)")
    print(f"   Impulse far-zone (|dx|>=25) at t=1.0: naive={lr_naive_10:.3e}, SLAC={lr_slac_10:.3e} (stroboscopic hide!)")
    print(f"   Wall-hit t=25.0 far-zone (|x-xw|>=30): naive={far_hit_naive:.3e}, SLAC={far_hit_slac:.3e} ({far_hit_slac/far_hit_naive:.2e}x)")

    # -------------------------------------------------------------------------
    # Part I (2D): QWZ Chern Insulator Slab (M = 1.5, C = +1, 2-row V0 = 10 wall)
    # -------------------------------------------------------------------------
    Lx = 64
    x0_2d = 16
    xw_2d = 32
    sigma_2d = 3.5
    M_qwz = 1.5
    V_wall_2d = 10.0
    t_max_2d = 30.0
    n_frames_2d = 151

    print("\n--- PART I (2D): CHERN INSULATOR SLAB (QWZ M=1.5, C=+1, 2-row V0=10 wall) ---")
    print("kx=0 edge hybridization gap vs exact asymptote 1.5 * 2^(-Ly):")
    for ly_chk in (2, 3, 5, 8, 12, 16):
        gap = qwz_kx0_gap(ly_chk, mass=M_qwz)
        asymp = 1.5 * (0.5 ** ly_chk)
        print(f"  Ly={ly_chk:2d}: gap={gap:.8e}, 1.5*2^(-Ly)={asymp:.8e}, ratio={gap / asymp:.6f}")

    qwz_results = {}
    for label, Ly in (("M4_thick", 12), ("M5_thin", 3)):
        H_sp = make_qwz_slab(Lx, Ly, mass=M_qwz, v_wall=V_wall_2d, x_wall=xw_2d, wall_rows=(0, 1))
        psi0_2d = edge_packet_2d(Lx, Ly, x0_2d, sigma_2d, mass=M_qwz)
        frames_2d = expm_multiply(-1j * H_sp, psi0_2d, start=0.0, stop=t_max_2d, num=n_frames_2d, endpoint=True)
        dec_2d = decompose_2d_frames(frames_2d, Lx, Ly)
        prob_f = np.sum(np.abs(frames_2d[-1].reshape(Ly, Lx, 2)) ** 2, axis=2)
        xs2 = np.arange(Lx)
        p_T = float(prob_f[:, xs2 > xw_2d].sum())
        p_R = float(prob_f[:, xs2 < xw_2d].sum())
        p_top_R = float(prob_f[Ly // 2:, xs2 < xw_2d].sum())
        y_peak = float(np.max(dec_2d["y_mean"]))
        qwz_results[label] = (dec_2d, p_T, p_R, p_top_R, y_peak)
        print(f"{label:8s} (Ly={Ly:2d}): T={p_T:.6f}, R={p_R:.6f} (far_wall_R={p_top_R:.6f}), "
              f"final |+>_x={dec_2d['w_plus'][-1]:.6f}, |->_x={dec_2d['w_minus'][-1]:.6f}, max <y>={y_peak:.3f}")

    # -------------------------------------------------------------------------
    # Part II: 2D Euclidean Neuberger Overlap & Exact Lattice Index (L=12, m0=1)
    # -------------------------------------------------------------------------
    print("\n--- PART II: 2D EUCLIDEAN NEUBERGER OVERLAP & EXACT LATTICE INDEX (L=12, m0=1.0) ---")
    ov_res = {}
    for Q in (0, 1, 2, -1):
        res = analyze_overlap_2d(12, Q=Q, m0=1.0)
        ov_res[Q] = res
        print(
            f"Q={Q:+d}: GW={res['gw_err']:.1e}, circ={res['circ_err']:.1e}, "
            f"max|c_cplx|={res['max_complex_chir']:.1e} | "
            f"IR(lam=0) net={res['z_net']:+d} {np.round(res['z_chirs'], 4).tolist()} | "
            f"UV(lam=2) net={res['d_net']:+d} | "
            f"-1/2 Tr(g5 Dov)={res['index_tr']:+.10f} | "
            f"Naive zeros={res['naive_zeros']} idx={res['naive_idx']:+.4f} | "
            f"Wilson min|Re|={res['wilson_min_real']:.6f}"
        )

    loc_prof = overlap_locality_profile(24, m0=1.0)
    print("\nLocality comparison on L=24 (||D_ov(0, r)||_2 vs SLAC 1/r):")
    for r, dov_n, slac_n in loc_prof:
        if r in (1, 2, 4, 6, 8, 10):
            print(f"  r={r:2d}: ||D_ov(r)||={dov_n:.6e}, SLAC 1/r={slac_n:.4f} (ratio SLAC/ov = {slac_n/dov_n:8.1f}x)")

    # -------------------------------------------------------------------------
    # Audio Assembly (7 Movements, 44.1 kHz Stereo)
    # -------------------------------------------------------------------------
    t_wall_frac_1d = (x_wall - x0) / t_max_1d       # 25 / 46 ~ 0.543
    t_wall_frac_2d = (xw_2d - x0_2d) / t_max_2d     # 16 / 30 ~ 0.533

    # M1: Naive 1D + Smooth Barrier
    m1 = synth_scattering_movement(
        dur_s=4.2,
        w_fwd=d_m1["w_ir"], pan_fwd=d_m1["pan_ir"],
        w_twin=d_m1["w_uv"], pan_twin=d_m1["pan_uv"],
        t_wall_frac=t_wall_frac_1d,
    )
    # M2: Naive 1D + 1-Site Wall (80.5% bounces back as staggered k=pi twin!)
    m2 = synth_scattering_movement(
        dur_s=4.6,
        w_fwd=d_m2["w_ir"], pan_fwd=d_m2["pan_ir"],
        w_twin=d_m2["w_uv"], pan_twin=d_m2["pan_uv"],
        t_wall_frac=t_wall_frac_1d,
    )
    # M3: SLAC Nonlocal 1D + 1-Site Wall (impulse nonlocal flash + 100% pass with impact halo)
    m3 = synth_scattering_movement(
        dur_s=4.4,
        w_fwd=d_m3["w_ir"], pan_fwd=d_m3["pan_ir"],
        w_twin=d_m3["w_uv"], pan_twin=d_m3["pan_uv"],
        t_wall_frac=t_wall_frac_1d,
        halo_prob=d_m3["p_far"],
        intro_impulse_halo=1.0,
    )
    # M4: 2D Chern Slab Thick (Ly=12, 2-row V0=10 wall -> 99.87% forward detour!)
    dec_thick = qwz_results["M4_thick"][0]
    m4 = synth_scattering_movement(
        dur_s=4.4,
        w_fwd=dec_thick["w_plus"], pan_fwd=dec_thick["pan_plus"],
        w_twin=dec_thick["w_minus"], pan_twin=dec_thick["pan_minus"],
        t_wall_frac=t_wall_frac_2d,
        y_detour=dec_thick["y_mean"],
    )
    # M5: 2D Chern Slab Thin (Ly=3, same V0=10 wall -> 72.8% tunnels to far wall & reflects!)
    dec_thin = qwz_results["M5_thin"][0]
    m5 = synth_scattering_movement(
        dur_s=4.6,
        w_fwd=dec_thin["w_plus"], pan_fwd=dec_thin["pan_plus"],
        w_twin=dec_thin["w_minus"], pan_twin=dec_thin["pan_minus"],
        t_wall_frac=t_wall_frac_2d,
        y_detour=dec_thin["y_mean"],
    )
    # M6: Three Dirac Operators in Flux Q=+1 (Naive -> Wilson -> Neuberger Overlap)
    r1 = ov_res[1]
    m6 = np.vstack([
        synth_index_beat(1.5, [], [], r1["circle_thetas"], naive_mode=True),
        silence(0.25),
        synth_index_beat(1.5, [], [], r1["circle_thetas"], wilson_shift=r1["wilson_min_real"]),
        silence(0.25),
        synth_index_beat(1.8, r1["z_chirs"], r1["d_chirs"], r1["circle_thetas"]),
    ])
    # M7: Exact Atiyah-Singer Lattice Index Ladder (Q = 0, +1, +2, -1)
    m7_beats = []
    for Q in (0, 1, 2, -1):
        rq = ov_res[Q]
        m7_beats.append(synth_index_beat(1.45, rq["z_chirs"], rq["d_chirs"], rq["circle_thetas"]))
        m7_beats.append(silence(0.22))
    m7 = np.vstack(m7_beats[:-1])

    audio = np.vstack([
        silence(0.20),
        m1, silence(0.45),
        m2, silence(0.45),
        m3, silence(0.55),
        m4, silence(0.45),
        m5, silence(0.65),
        m6, silence(0.55),
        m7, silence(0.30),
    ])

    dur_total = write_wav_stereo(OUT_WAV, audio)
    print(f"\nWrote {OUT_WAV} ({dur_total:.2f} s, 44.1 kHz stereo, {OUT_WAV.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
