"""
Experiment 14: The Anomaly Keyhole — Principal-Angle Ghosts, Antipodal Nonlocality,
and the S^3 Winding Loop
===================================================================================

Chiral anomalies and reflection-positivity obstructions rarely announce themselves
through local, low-momentum, or naive gauge-invariance checks. Looking through the
wrong keyhole, a broken theory can look 100% healthy to machine precision (~1e-15).
This 6-movement stereo lab exposes three exact, independent blind spots from 2D
chiral U(1) lattice gauge theory — and the precise second aperture that breaks each:

  Part I — The Principal-Angle Keyhole (Crossing-Row Reflection Positivity, M1-M2):
    - M1 (Bochner S^1 Fourier Sweep, alpha = 0.35): On a single crossing plaquette,
      the Villain-unwrapped Gaussian w_V(th) = sum_m exp(-alpha (th + 2pi m)^2) (L)
      has strictly positive Fourier coefficients exp(-k^2 / (4 alpha)) / (2 sqrt(pi alpha))
      for every k in Z. Cutting the Gaussian at +-pi (principal angle w_prin(th) =
      exp(-alpha th^2), R) stays pointwise positive everywhere and agrees on the bulk,
      yet develops oscillating NEGATIVE Fourier modes at k = 4, 6, 8, 10, 12, 14 (even
      when multiplied by the positive-definite Wilson weight exp(beta (cos th - 1))).
    - M2 (Exact L_t = 4, L_x = 1 Reflection Gram Matrix, beta = 0.5):
      * 3-4-5-0 (3^2 + 4^2 = 5^2) with Villain lift (VX): q = (3,4,5) lies in the
        neutral lattice Lambda_0 = {3 n3 + 4 n4 - 5 n5 = 0}, giving exact 2pi lift
        shift invariance (~1e-16), exact reflection symmetry (~1e-16), and exact
        reflection positivity (#neg = 0).
      * 3-4-5-0 with Principal-angle lift mutant (VXp): keeps reflection symmetry
        to ~1e-16 yet spawns genuine negative reflection eigenvalues.
      * Anomalous 3-4-5-1 (3^2 + 4^2 - 5^2 - 1^2 = -1 != 0) even WITH Villain lift:
        q not in Lambda_0 breaks 2pi shift invariance (~1.00), reflection symmetry
        (~6%), and reflection positivity (min/max ~ -2e-3).

  Part II — The Locality Keyhole (Global Integrability vs. Antipodal Nonlocality, M3-M4):
    Exact 2D overlap fermion (H_T kernel, m = 0.7, AP-AP, L = 10, quantum Q = 0 field
    at e*l = 0.08) comparing anomaly-free 3-4-5-0 (sum chi q^2 = 0) against anomalous
    3-4-5-1 (-1) and (1 | 0) (+1):
    - M3 (Global Keyhole S1a — Blind to the Anomaly): Solving for the Kadoh-Kikukawa
      kernel K(x, z) with zero-mode subtraction (Kf[:,0,0] = 0) closes the integrability
      condition |d*k - q| to ~1e-15 for ALL THREE charge sets, hiding a nonlocal global
      constant -(sum chi q^2)/(2 pi L^2) inside K(x, z).
    - M4 (Antipodal Locality Keyhole S1b — The Quantized Shelf): Sweeping separation r
      across the torus out to the antipode (L/2, L/2), 2 pi L^2 K(0, r) collapses
      exponentially to 0 for 3-4-5-0 (L), while locking onto flat quantized nonlocal
      shelves at -1 (3-4-5-1) and +1 ((1 | 0)) across the opposite side of the torus (R),
      causing the truly local current k_loc to fail |d*k_loc - q| at O(1).

  Part III — The Homotopy / Winding Keyhole (The S^3 Degree-1 Frame Loop, M5-M6):
    Exact 2D overlap chiral pairing B(U, z) = W_L(U)^dag (M(z) x I_spin) W_R(U) on a
    nontrivial L = 6 U(1) gauge field U != 1, comparing three charge sets with matched
    n_L = n_R and c_1 = 0 (sum q_L = sum q_R), ALL admitting exact smooth det = 1,
    U(1)-equivariant unitary pairings M(z): S^3 -> SU(n):
      * Anomaly-free  (1, 1, 1, -1 | 2, 0, 0, 0), A = 1/2 sum chi q^2 =  0 (deg 0)
      * Anomalous     (2, 0 | 1, 1),              A =                   +1 (deg +1)
      * Double-anom.  (3, 0 | 2, 1),              A =                   +2 (deg +2)
    All three satisfy exact local gauge invariance (err ~ 1e-15) and stay uniformly
    invertible (min singular value >= 0.24) everywhere on S^3.
    - M5 (Contractible Loop Control, deg = 0): Around a contractible loop T^2 x S^1 -> S^3,
      all three return to exact phase 0.000000 — local gauge invariance and small loops
      cannot tell anomalous from anomaly-free.
    - M6 (Degree-1 Loop Around S^3): Around a degree-1 map T^2 x S^1 -> S^3, the
      unwrapped chiral determinant phase winds by EXACTLY -A full turns:
      0.000000 for (1,1,1,-1|2,0,0,0) (L), -1.000000 (-2pi) for (2,0|1,1) (R),
      and -2.000000 (-4pi) for (3,0|2,1) (R) — exposing the 2D anomaly directly at
      the measure level via pi_3(SU(n)) = Z.

Run:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -I -B 14_anomaly_keyhole.py
Produces:
    14_anomaly_keyhole.wav  (44.1 kHz, 16-bit stereo)
"""

from __future__ import annotations

import math
import time
import wave
from pathlib import Path

import numpy as np
import scipy.linalg as sla

SR = 44100
OUT_WAV = Path(__file__).with_suffix(".wav")

G0 = np.array([[0, 1], [1, 0]], complex)
G1 = np.array([[0, -1j], [1j, 0]], complex)
G5 = np.array([[1, 0], [0, -1]], complex)
I2 = np.eye(2, dtype=complex)
E_VECS = [
    (np.array([1.0, -1.0], complex) / np.sqrt(2.0), np.array([1.0, 1.0], complex) / np.sqrt(2.0)),
    (np.array([1.0, -1j], complex) / np.sqrt(2.0), np.array([1.0, 1j], complex) / np.sqrt(2.0)),
]


# =============================================================================
# 1. Audio Helpers
# =============================================================================

def silence(dur_s: float) -> np.ndarray:
    return np.zeros((int(round(dur_s * SR)), 2), dtype=np.float64)


def fade(sig: np.ndarray, in_s: float = 0.025, out_s: float = 0.04) -> np.ndarray:
    out = sig.copy()
    n = out.shape[0]
    ni = min(n, int(round(in_s * SR)))
    no = min(n, int(round(out_s * SR)))
    if ni > 1:
        env = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ni)))
        out[:ni] *= env[:, None] if out.ndim == 2 else env
    if no > 1:
        env = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, no)))
        out[-no:] *= env[:, None] if out.ndim == 2 else env
    return out


def pan_mono(mono: np.ndarray, pan: float) -> np.ndarray:
    """Constant-power pan in [-1 (L), +1 (R)]."""
    ang = 0.25 * math.pi * (pan + 1.0)
    return np.column_stack([math.cos(ang) * mono, math.sin(ang) * mono])


def chime(freq: float, dur_s: float, amp: float = 0.4, decay: float = 6.0,
          overtones: tuple[tuple[float, float], ...] = ((1.0, 1.0), (2.0, 0.25), (3.0, 0.08))) -> np.ndarray:
    n = int(round(dur_s * SR))
    t = np.arange(n) / SR
    att = 1.0 - np.exp(-t / 0.004)
    y = np.zeros(n, dtype=np.float64)
    for mult, w in overtones:
        y += w * np.exp(-decay * (0.7 + 0.3 * mult) * t) * np.sin(2.0 * np.pi * freq * mult * t)
    return amp * att * y


def write_wav_stereo(path: Path, stereo: np.ndarray, peak_db: float = -1.2) -> float:
    peak = float(np.max(np.abs(stereo)))
    scale = (10.0 ** (peak_db / 20.0)) / max(peak, 1e-12)
    clipped = np.clip(stereo * scale, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return stereo.shape[0] / SR


# =============================================================================
# 2. Part I: Bochner S^1 Cut & L_t = 4, L_x = 1 Reflection Gram Matrix
# =============================================================================

def wrap(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def compute_part1() -> dict:
    # Ia: Bochner Fourier coefficients on S^1
    M = 512
    th = np.linspace(-np.pi, np.pi, M, endpoint=False)
    alpha = 0.35
    beta_w = 0.5
    w_prin = np.exp(-alpha * th ** 2)
    w_vil = sum(np.exp(-alpha * (th + 2.0 * np.pi * m) ** 2) for m in range(-6, 7))
    w_wprin = np.exp(beta_w * (np.cos(th) - 1.0)) * w_prin
    w_wvil = np.exp(beta_w * (np.cos(th) - 1.0)) * w_vil

    ks = np.arange(0, 15)
    fh_vil = np.array([float(np.mean(w_vil * np.cos(k * th))) for k in ks])
    fh_prin = np.array([float(np.mean(w_prin * np.cos(k * th))) for k in ks])
    fh_wvil = np.array([float(np.mean(w_wvil * np.cos(k * th))) for k in ks])
    fh_wprin = np.array([float(np.mean(w_wprin * np.cos(k * th))) for k in ks])
    fh_vil_exact = (1.0 / (2.0 * np.sqrt(np.pi * alpha))) * np.exp(-(ks ** 2) / (4.0 * alpha))
    vil_poisson_err = float(np.max(np.abs(fh_vil - fh_vil_exact)))
    assert vil_poisson_err < 1e-15
    assert np.all(fh_vil > -1e-15) and np.all(fh_wvil > -1e-15)
    assert int(np.sum(fh_prin < -1e-12)) >= 5
    assert int(np.sum(fh_wprin < -1e-12)) >= 4

    # Ib: L_t = 4, L_x = 1 exact reflection Gram matrix
    def Z0_3450(h_seq: np.ndarray, c: float = np.pi / 4.0) -> np.ndarray:
        a = np.arange(-7, 8)
        b = np.arange(-7, 8)
        AA, BB = np.meshgrid(a, b, indexing="ij")
        n3 = (3 * AA + 2 * BB).ravel()
        n4 = (4 * AA + 1 * BB).ravel()
        n5 = (5 * AA + 2 * BB).ravel()
        T = h_seq.shape[-1]
        ht = h_seq / (2.0 * np.pi)
        hm = np.mean(ht, axis=-1, keepdims=True)
        var_h = np.sum((ht - hm) ** 2, axis=-1)
        hm0 = hm[..., 0][..., None]
        d_sq = (n3 + 3.0 * hm0) ** 2 + (n4 + 4.0 * hm0) ** 2 + (n5 + 5.0 * hm0) ** 2
        ex = -c * (T * d_sq + 50.0 * var_h[..., None])
        return np.sum(np.exp(ex), axis=-1)

    def Z0_3451(h_seq: np.ndarray, c: float = np.pi / 4.0) -> np.ndarray:
        r = np.arange(-6, 7)
        N3, N4, N5 = np.meshgrid(r, r, r, indexing="ij")
        N1 = (3 * N3 + 4 * N4 - 5 * N5).ravel()
        n3, n4, n5 = N3.ravel(), N4.ravel(), N5.ravel()
        T = h_seq.shape[-1]
        ht = h_seq / (2.0 * np.pi)
        hm = np.mean(ht, axis=-1, keepdims=True)
        var_h = np.sum((ht - hm) ** 2, axis=-1)
        hm0 = hm[..., 0][..., None]
        d_sq = (n3 + 3.0 * hm0) ** 2 + (n4 + 4.0 * hm0) ** 2 + (n5 + 5.0 * hm0) ** 2 + (N1 + 1.0 * hm0) ** 2
        ex = -c * (T * d_sq + 51.0 * var_h[..., None])
        return np.sum(np.exp(ex), axis=-1)

    h_probe = np.array([0.3, -0.7, 1.1, 0.2])
    shift_3450 = float(abs(Z0_3450(h_probe + 2.0 * np.pi) - Z0_3450(h_probe)) / Z0_3450(h_probe))
    shift_3451 = float(abs(Z0_3451(h_probe + 2.0 * np.pi) - Z0_3451(h_probe)) / Z0_3451(h_probe))
    assert shift_3450 < 1e-14
    assert shift_3451 > 0.50

    def build_gram(beta: float, M_grid: int, principal_lift: bool, charge_set: str) -> dict:
        pts = np.linspace(-np.pi, np.pi, M_grid, endpoint=False) + np.pi / M_grid
        H0, H1 = np.meshgrid(pts, pts, indexing="ij")
        h0 = H0.ravel()
        h1 = H1.ravel()
        D = len(h0)
        h0i = h0[:, None]
        h1i = h1[:, None]
        h0j = h0[None, :]
        h1j = h1[None, :]
        th_p = wrap(h1i - h0i)
        th_m = wrap(h0j - h1j)
        th_c0 = wrap(h1j - h1i)
        th_c1 = wrap(h0i - h0j)
        w_int = np.exp(beta * (np.cos(th_p) - 1.0) + beta * (np.cos(th_m) - 1.0))
        G = np.zeros((D, D), dtype=np.float64)
        Zfn = Z0_3450 if charge_set == "3450" else Z0_3451
        for m0 in range(-3, 4):
            for m1 in range(-3, 4):
                Th_c0 = th_c0 + 2.0 * np.pi * m0
                Th_c1 = th_c1 + 2.0 * np.pi * m1
                QV = np.round((th_p + Th_c0 + th_m + Th_c1) / (2.0 * np.pi)).astype(int)
                mask = QV == 0
                if not np.any(mask):
                    continue
                w_vil_c = np.exp(-0.5 * beta * (Th_c0[mask] ** 2 + Th_c1[mask] ** 2))
                hh0 = np.broadcast_to(h0i, (D, D))[mask]
                hh1 = hh0 + np.broadcast_to(th_p, (D, D))[mask]
                step_c0 = th_c0[mask] if principal_lift else Th_c0[mask]
                hh2 = hh1 + step_c0
                hh3 = hh2 + np.broadcast_to(th_m, (D, D))[mask]
                Zval = Zfn(np.stack([hh0, hh1, hh2, hh3], axis=-1))
                G[mask] += w_int[mask] * w_vil_c * Zval
        asym = float(np.max(np.abs(G - G.T)) / np.max(np.abs(G)))
        ev = sla.eigvalsh(0.5 * (G + G.T))
        ev_norm = ev / ev[-1]
        n_neg = int(np.sum(ev_norm < -1e-12))
        return {
            "min_ratio": float(ev_norm[0]),
            "n_neg": n_neg,
            "asym": asym,
            "eigs_norm": ev_norm,
        }

    beta_toy = 0.5
    M_toy = 11
    g_vx = build_gram(beta_toy, M_toy, principal_lift=False, charge_set="3450")
    g_vxp = build_gram(beta_toy, M_toy, principal_lift=True, charge_set="3450")
    g_3451 = build_gram(beta_toy, M_toy, principal_lift=False, charge_set="3451")
    assert g_vx["n_neg"] == 0 and g_vx["asym"] < 1e-14
    assert g_vxp["n_neg"] > 0 and g_vxp["min_ratio"] < -1e-6 and g_vxp["asym"] < 1e-14
    assert g_3451["n_neg"] > 0 and g_3451["min_ratio"] < -1e-3 and g_3451["asym"] > 0.03

    return {
        "alpha": alpha,
        "beta_w": beta_w,
        "ks": ks,
        "fh_vil": fh_vil,
        "fh_prin": fh_prin,
        "fh_wvil": fh_wvil,
        "fh_wprin": fh_wprin,
        "vil_poisson_err": vil_poisson_err,
        "shift_3450": shift_3450,
        "shift_3451": shift_3451,
        "beta_toy": beta_toy,
        "M_toy": M_toy,
        "g_vx": g_vx,
        "g_vxp": g_vxp,
        "g_3451": g_3451,
    }


# =============================================================================
# 3. Part II: 2D Overlap Locality Keyhole (S1a vs. S1b Antipodal Shelf)
# =============================================================================

def wilson_D(L: int, U: np.ndarray, M: float) -> np.ndarray:
    V = L * L
    D = np.zeros((2 * V, 2 * V), complex)
    for t in range(L):
        for x in range(L):
            i = t * L + x
            D[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] += (2.0 + M) * I2
            sgn0 = -1.0 if t == L - 1 else 1.0
            sgn1 = -1.0 if x == L - 1 else 1.0
            u0 = sgn0 * U[0, t, x]
            j0 = ((t + 1) % L) * L + x
            D[2 * i : 2 * i + 2, 2 * j0 : 2 * j0 + 2] += -0.5 * (I2 - G0) * u0
            D[2 * j0 : 2 * j0 + 2, 2 * i : 2 * i + 2] += -0.5 * (I2 + G0) * np.conj(u0)
            u1 = sgn1 * U[1, t, x]
            j1 = t * L + ((x + 1) % L)
            D[2 * i : 2 * i + 2, 2 * j1 : 2 * j1 + 2] += -0.5 * (I2 - G1) * u1
            D[2 * j1 : 2 * j1 + 2, 2 * i : 2 * i + 2] += -0.5 * (I2 + G1) * np.conj(u1)
    return D


def make_AT(L: int, th: np.ndarray) -> np.ndarray:
    kt = 2.0 * np.pi * np.fft.fftfreq(L)
    kx = 2.0 * np.pi * np.fft.fftfreq(L)
    KT, KX = np.meshgrid(kt, kx, indexing="ij")
    lam = 4.0 * np.sin(KT / 2.0) ** 2 + 4.0 * np.sin(KX / 2.0) ** 2
    th_f = np.fft.fft2(th)
    inv_lam = np.where(lam > 1e-14, 1.0 / np.maximum(lam, 1e-30), 0.0)
    A0T = np.fft.ifft2(-(np.exp(-1j * KX) - 1.0) * inv_lam * th_f).real
    A1T = np.fft.ifft2((np.exp(-1j * KT) - 1.0) * inv_lam * th_f).real
    return np.stack([A0T, A1T], axis=0)


def build_poincare_op(L: int) -> tuple[np.ndarray, np.ndarray]:
    coords = np.arange(L)
    s_coords = np.where(coords < L // 2, coords, coords - L)
    V = L * L
    P0_base = np.zeros((V, V))
    P1_base = np.zeros((V, V))

    def add_path(col: int, r0: int, r1: int, order: tuple[int, int], w: float) -> None:
        c0, c1 = r0, r1
        for axis in order:
            if axis == 0:
                while c0 != 0:
                    if c0 > 0:
                        P0_base[((c0 - 1) % L) * L + (c1 % L), col] -= w
                        c0 -= 1
                    else:
                        P0_base[(c0 % L) * L + (c1 % L), col] += w
                        c0 += 1
            else:
                while c1 != 0:
                    if c1 > 0:
                        P1_base[(c0 % L) * L + ((c1 - 1) % L), col] -= w
                        c1 -= 1
                    else:
                        P1_base[(c0 % L) * L + (c1 % L), col] += w
                        c1 += 1

    for t in range(L):
        for x in range(L):
            r0, r1 = int(s_coords[t]), int(s_coords[x])
            col = t * L + x
            r0_list = [(-L // 2, 0.5), (L // 2, 0.5)] if r0 == -L // 2 else [(r0, 1.0)]
            r1_list = [(-L // 2, 0.5), (L // 2, 0.5)] if r1 == -L // 2 else [(r1, 1.0)]
            for a0, w0 in r0_list:
                for a1, w1 in r1_list:
                    add_path(col, a0, a1, (0, 1), 0.5 * w0 * w1)
                    add_path(col, a0, a1, (1, 0), 0.5 * w0 * w1)
    P0 = np.zeros((V, V))
    P1 = np.zeros((V, V))
    idx = np.arange(V)
    ts, xs = idx // L, idx % L
    for dt in (0, 1):
        for dx in (0, 1):
            sh = ((ts - dt) % L) * L + ((xs - dx) % L)
            P0 += 0.25 * P0_base[np.ix_(sh, sh)]
            P1 += 0.25 * P1_base[np.ix_(sh, sh)]
    return P0, P1


def eval_q_and_J(L: int, U: np.ndarray, m: float = 0.7, need_J: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    V = L * L
    G5f = np.kron(np.eye(V), G5)
    Dw = wilson_D(L, U, -m)
    inv2 = np.linalg.inv(2.0 * np.eye(2 * V) + Dw)
    H = G5f @ Dw @ inv2
    H = 0.5 * (H + H.conj().T)
    w, v = sla.eigh(H)
    sgn = np.sign(w)
    sgnH = (v * sgn[None, :]) @ v.conj().T
    qL = -0.5 * np.einsum("ii->i", sgnH).reshape(V, 2).sum(axis=1).real
    if not need_J:
        return qL, None

    pos = w > 0
    neg = ~pos
    Vp, Vm = v[:, pos], v[:, neg]
    C = 2.0 / (w[pos][:, None] - w[neg][None, :])
    Uc, sc, Vct = sla.svd(C, full_matrices=False)
    r = int(np.sum(sc > 1e-15 * sc[0]))
    Uk = Uc[:, :r] * np.sqrt(sc[:r])[None, :]
    Vk = Vct[:r, :].T * np.sqrt(sc[:r])[None, :]
    Ap = (Vp.conj().T @ (2.0 * G5f @ inv2)).reshape(V, V, 2)
    Bm = (inv2 @ Vm).reshape(V, 2, V)
    Am = (Vm.conj().T @ (2.0 * G5f @ inv2)).reshape(V, V, 2)
    Bp = (inv2 @ Vp).reshape(V, 2, V)
    idx_i = np.arange(V)
    t_i, x_i = idx_i // L, idx_i % L
    J = np.zeros((2, V, V))
    for mu in range(2):
        em, ep = E_VECS[mu]
        if mu == 0:
            idx_j = ((t_i + 1) % L) * L + x_i
            sgn_bc = np.where(t_i == L - 1, -1.0, 1.0)
        else:
            idx_j = t_i * L + ((x_i + 1) % L)
            sgn_bc = np.where(x_i == L - 1, -1.0, 1.0)
        u = sgn_bc * U[mu].ravel()
        P1 = (-1j * u)[None, :] * (Ap[:, idx_i, :] @ em)
        Q1 = (em.conj() @ Bm[idx_j, :, :]).T
        P2 = (1j * np.conj(u))[None, :] * (Ap[:, idx_j, :] @ ep)
        Q2 = (ep.conj() @ Bm[idx_i, :, :]).T
        p1m = (-1j * u)[None, :] * (Am[:, idx_i, :] @ em)
        q1m = (em.conj() @ Bp[idx_j, :, :]).T
        p2m = (1j * np.conj(u))[None, :] * (Am[:, idx_j, :] @ ep)
        q2m = (ep.conj() @ Bp[idx_i, :, :]).T
        pairs = [(P1, Q1), (P2, Q2), (q1m.conj(), p1m.conj()), (q2m.conj(), p2m.conj())]
        acc = np.zeros((2 * V, V), dtype=float)
        for k in range(r):
            Vp_k = Vp * Uk[:, k][None, :]
            Vm_k = Vm.conj() * Vk[:, k][None, :]
            for P_mat, Q_mat in pairs:
                acc += ((Vp_k @ P_mat) * (Vm_k @ Q_mat)).real
        J[mu] = -0.5 * acc.reshape(V, 2, V).sum(axis=1)
    return qL, J


def solve_K_from_J(L: int, J: np.ndarray) -> np.ndarray:
    V = L * L
    kt = 2.0 * np.pi * np.fft.fftfreq(L)
    kx = 2.0 * np.pi * np.fft.fftfreq(L)
    KT, KX = np.meshgrid(kt, kx, indexing="ij")
    d0s = 1.0 - np.exp(-1j * KT)
    d1s = 1.0 - np.exp(-1j * KX)
    denom = np.abs(d0s) ** 2 + np.abs(d1s) ** 2
    denom[0, 0] = 1.0
    J0f = np.fft.fft2(J[0].reshape(V, L, L), axes=(1, 2))
    J1f = np.fft.fft2(J[1].reshape(V, L, L), axes=(1, 2))
    Kf = (np.conj(d1s)[None, :, :] * J0f - np.conj(d0s)[None, :, :] * J1f) / denom[None, :, :]
    Kf[:, 0, 0] = 0.0
    return np.fft.ifft2(Kf, axes=(1, 2)).real.reshape(V, V)


def apply_shifted_poincare(L: int, P0: np.ndarray, P1: np.ndarray,
                           K: np.ndarray, F: np.ndarray, subtract_mean: bool = True) -> tuple[np.ndarray, np.ndarray]:
    k0 = np.zeros((L, L))
    k1 = np.zeros((L, L))
    K4 = K.reshape(L, L, L, L)
    for tz in range(L):
        for xz in range(L):
            f_sh = np.roll(np.roll(K4[:, :, tz, xz], -tz, axis=0), -xz, axis=1)
            if subtract_mean:
                f_sh = f_sh - f_sh.mean()
            v0_sh = (P0 @ f_sh.ravel()).reshape(L, L)
            v1_sh = (P1 @ f_sh.ravel()).reshape(L, L)
            k0 += np.roll(np.roll(v0_sh, tz, axis=0), xz, axis=1) * F[tz, xz]
            k1 += np.roll(np.roll(v1_sh, tz, axis=0), xz, axis=1) * F[tz, xz]
    return k0, k1


def compute_part2() -> dict:
    L = 10
    V = L * L
    el = 0.08
    h = np.array([0.37, 0.83])
    rng = np.random.default_rng(271127314)
    th = rng.normal(0.0, el / L, (L, L))
    th -= th.mean()
    AT = make_AT(L, th)
    Uh = np.stack([np.full((L, L), np.exp(1j * h[0] / L)), np.full((L, L), np.exp(1j * h[1] / L))], axis=0)
    U1 = np.exp(1j * AT) * Uh

    P0, P1 = build_poincare_op(L)
    xs_gl, ws_gl = np.polynomial.legendre.leggauss(4)
    ss_gl, wts_gl = 0.5 * (xs_gl + 1.0), 0.5 * ws_gl

    q_end = {}
    J_avg_q = {}
    for q in (1, 3, 4, 5):
        q_end[q], _ = eval_q_and_J(L, U1 ** q, m=0.7, need_J=False)
        Ja = np.zeros((2, V, V))
        for s, w_gl in zip(ss_gl, wts_gl):
            Us = np.exp(1j * s * AT) * Uh
            _, Jq = eval_q_and_J(L, Us ** q, m=0.7, need_J=True)
            Ja += w_gl * Jq
        J_avg_q[q] = Ja

    idx = np.arange(V)
    ts, xs = idx // L, idx % L
    dt = np.minimum(ts, L - ts)
    dx = np.minimum(xs, L - xs)
    dist = np.sqrt(dt ** 2 + dx ** 2)
    unique_r = np.unique(np.round(dist, 6))

    sets = [
        ("3-4-5-0", [(+1, 3), (+1, 4), (-1, 5)], 0),
        ("3-4-5-1", [(+1, 3), (+1, 4), (-1, 5), (-1, 1)], -1),
        ("(1 | 0)", [(+1, 1)], +1),
    ]
    results = {}
    for name, spec, anom in sets:
        q_tot = sum(chi * q * q_end[q] for chi, q in spec)
        J_avg = sum(chi * (q ** 2) * J_avg_q[q] for chi, q in spec)
        K_zmean = solve_K_from_J(L, J_avg)
        K4 = K_zmean.reshape(L, L, L, L)
        anti_vals = np.array([K4[t, x, (t + L // 2) % L, (x + L // 2) % L] for t in range(L) for x in range(L)])
        k_anti_scaled = float(2.0 * np.pi * V * np.mean(anti_vals))

        # S1a: shifted Poincare WITH z-mean subtraction
        k0_a, k1_a = apply_shifted_poincare(L, P0, P1, K_zmean, th, subtract_mean=True)
        div_a = (k0_a - np.roll(k0_a, 1, axis=0)) + (k1_a - np.roll(k1_a, 1, axis=1))
        err_s1a = float(np.max(np.abs(div_a.ravel() - q_tot)))

        # S1b: true antipode-anchored local kernel, NO mean subtraction
        K_loc4 = np.zeros_like(K4)
        for t in range(L):
            for x in range(L):
                K_loc4[t, x] = K4[t, x] - K4[t, x, (t + L // 2) % L, (x + L // 2) % L]
        K_loc = K_loc4.reshape(V, V)
        sum_K_loc = float(np.mean(np.sum(K_loc, axis=0)))
        k0_b, k1_b = apply_shifted_poincare(L, P0, P1, K_loc, th, subtract_mean=False)
        div_b = (k0_b - np.roll(k0_b, 1, axis=0)) + (k1_b - np.roll(k1_b, 1, axis=1))
        err_s1b = float(np.max(np.abs(div_b.ravel() - q_tot)))
        max_q = float(np.max(np.abs(q_tot)))

        # Radial profile of 2*pi*L^2 * K_zmean(x, x + delta) averaged over x
        profile = []
        for r_val in unique_r:
            vals = []
            rel_idx = np.where(np.abs(dist - r_val) < 1e-5)[0]
            for d_idx in rel_idx:
                dt_i, dx_i = d_idx // L, d_idx % L
                z_idx = ((ts + dt_i) % L) * L + ((xs + dx_i) % L)
                vals.append(np.mean(K_zmean[idx, z_idx]))
            profile.append(float(2.0 * np.pi * V * np.mean(vals)))

        results[name] = {
            "anom": anom,
            "max_q": max_q,
            "err_s1a": err_s1a,
            "err_s1b": err_s1b,
            "ratio_s1b": err_s1b / max_q,
            "k_anti_scaled": k_anti_scaled,
            "sum_K_loc": sum_K_loc,
            "profile_r": unique_r,
            "profile_val": np.array(profile),
        }

    assert results["3-4-5-0"]["err_s1a"] < 1e-13
    assert results["3-4-5-1"]["err_s1a"] < 1e-13
    assert results["(1 | 0)"]["err_s1a"] < 1e-13
    assert abs(results["3-4-5-0"]["k_anti_scaled"]) < 0.02
    assert abs(results["3-4-5-1"]["k_anti_scaled"] + 1.0) < 0.02
    assert abs(results["(1 | 0)"]["k_anti_scaled"] - 1.0) < 0.02
    assert results["3-4-5-1"]["err_s1b"] > 50.0 * results["3-4-5-0"]["err_s1b"]

    return {"L": L, "el": el, "sets": results}


# =============================================================================
# 4. Part III: The S^3 Degree-1 Winding Loop (Measure-Level Anomaly)
# =============================================================================

def get_W_overlap(L: int, U: np.ndarray, m: float = 0.7) -> np.ndarray:
    V = L * L
    Dw = wilson_D(L, U, -m)
    H = np.kron(np.eye(V), G5) @ Dw
    H = 0.5 * (H + H.conj().T)
    w, v = sla.eigh(H)
    return v[:, w > 0]


def map_T2xS1_to_S3(L: int, tau: float, degree: int = 1) -> tuple[np.ndarray, np.ndarray]:
    ts = np.linspace(-np.pi, np.pi, L, endpoint=False) + np.pi / L
    xs = np.linspace(-np.pi, np.pi, L, endpoint=False) + np.pi / L
    T, X = np.meshgrid(ts, xs, indexing="ij")
    # degree == 1: shift = 2.0 puts ONLY (0,0,0) at north pole (+1,0,0,0) -> deg = +1
    # degree == 0: shift = 4.0 keeps q0 < 0 everywhere (never hits north pole) -> contractible!
    shift = 2.0 if degree == 1 else 4.0
    q0 = np.cos(T) + np.cos(X) + np.cos(tau) - shift
    q1 = np.sin(T)
    q2 = np.sin(X)
    q3 = np.sin(tau) * np.ones_like(T)
    nrm = np.sqrt(q0 ** 2 + q1 ** 2 + q2 ** 2 + q3 ** 2)
    return ((q0 + 1j * q1) / nrm).ravel(), ((q2 + 1j * q3) / nrm).ravel()


def M_af4(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    z0 = np.zeros_like(z1)
    return np.array([
        [z1.conj(), z0,        z0,        -z2],
        [z2.conj(), z0,        z0,         z1],
        [z0,        z2,       -z1,         z0],
        [z0,        z1.conj(), z2.conj(),  z0],
    ])


def M_20_11(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    return np.array([[z1, z2], [-z2.conj(), z1.conj()]])


def M_30_21(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    nrm = np.sqrt(np.abs(z1) ** 2 + np.abs(z2) ** 4)
    return np.array([[z1 / nrm, (z2 ** 2) / nrm], [-(z2.conj() ** 2) / nrm, z1.conj() / nrm]])


def compute_part3() -> dict:
    L = 6
    V = L * L
    rng = np.random.default_rng(20261127)
    A = rng.normal(0.0, 0.06, (2, L, L))
    U = np.exp(1j * A)
    om = rng.uniform(-np.pi, np.pi, (L, L))
    g = np.exp(1j * om)
    U_g = U.copy()
    U_g[0] = g * U[0] * np.conj(np.roll(g, -1, axis=0))
    U_g[1] = g * U[1] * np.conj(np.roll(g, -1, axis=1))

    # Cache overlap subspaces by charge
    all_q = sorted({-1, 0, 1, 2, 3})
    W_u = {q: get_W_overlap(L, U ** q) for q in all_q}
    W_g = {q: get_W_overlap(L, U_g ** q) for q in all_q}

    specs = [
        ("AF (1,1,1,-1|2,0,0,0)", [1, 1, 1, -1], [2, 0, 0, 0], 0, M_af4),
        ("AN (2,0|1,1)",          [2, 0],        [1, 1],       1, M_20_11),
        ("AN (3,0|2,1)",          [3, 0],        [2, 1],       2, M_30_21),
    ]
    n_tau = 64
    taus = np.linspace(-np.pi, np.pi, n_tau, endpoint=False)
    g_flat = g.ravel()
    out = {}

    for label, qL, qR, anom, Mfn in specs:
        n = len(qL)
        WL = [W_u[q] for q in qL]
        WR = [W_u[q] for q in qR]
        WL_g = [W_g[q] for q in qL]
        WR_g = [W_g[q] for q in qR]

        def eval_det(WL_: list[np.ndarray], WR_: list[np.ndarray],
                     z1: np.ndarray, z2: np.ndarray) -> tuple[complex, float, float]:
            M = Mfn(z1, z2)
            B = np.zeros((n * V, n * V), complex)
            for a in range(n):
                for b in range(n):
                    ms = np.repeat(M[a, b], 2)[:, None]
                    B[a * V : (a + 1) * V, b * V : (b + 1) * V] = WL_[a].conj().T @ (ms * WR_[b])
            s, ld = np.linalg.slogdet(B)
            return complex(s), float(ld), float(sla.svdvals(B)[-1])

        # Exact local gauge invariance check of det B(U, z_1) / det B(U, z_0)
        z1_0, z2_0 = map_T2xS1_to_S3(L, 0.0, degree=1)
        z1_1, z2_1 = map_T2xS1_to_S3(L, 0.7, degree=1)
        s0, ld0, _ = eval_det(WL, WR, z1_0, z2_0)
        s1, ld1, _ = eval_det(WL, WR, z1_1, z2_1)
        s0g, ld0g, _ = eval_det(WL_g, WR_g, g_flat * z1_0, g_flat * z2_0)
        s1g, ld1g, _ = eval_det(WL_g, WR_g, g_flat * z1_1, g_flat * z2_1)
        r_orig = (s1 / s0) * np.exp(ld1 - ld0)
        r_g = (s1g / s0g) * np.exp(ld1g - ld0g)
        gi_err = float(abs(r_orig - r_g) / abs(r_orig))
        assert gi_err < 1e-13

        deg_data = {}
        for deg in (0, 1):
            phs = []
            smins = []
            for tau in taus:
                z1, z2 = map_T2xS1_to_S3(L, float(tau), degree=deg)
                s, _, sm = eval_det(WL, WR, z1, z2)
                phs.append(float(np.angle(s)))
                smins.append(sm)
            phs_u = np.unwrap(np.array(phs + [phs[0]]))
            phs_u = phs_u - phs_u[0]
            winding = float(phs_u[-1] / (2.0 * np.pi))
            expected = 0.0 if deg == 0 else -float(anom)
            assert abs(winding - expected) < 1e-9, f"{label} deg={deg}: got {winding}, exp {expected}"
            deg_data[deg] = {
                "phi_unwrapped": phs_u,
                "winding": winding,
                "min_smin": float(min(smins)),
                "max_dph": float(np.max(np.abs(np.diff(phs_u)))),
            }

        out[label] = {
            "anom": anom,
            "gi_err": gi_err,
            "deg0": deg_data[0],
            "deg1": deg_data[1],
        }

    return {"L": L, "taus": taus, "cases": out}


# =============================================================================
# 5. Sonification (6 Stereo Movements, ~36 s)
# =============================================================================

def synth_m1_bochner(p1: dict) -> np.ndarray:
    """M1: Bochner Fourier sweep k = 0..14 — Villain (L) vs Principal cut (R)."""
    ks = p1["ks"]
    fh_v = p1["fh_vil"]
    fh_p = p1["fh_prin"]
    step_s = 0.34
    n_step = int(round(step_s * SR))
    total_n = n_step * len(ks) + int(round(0.45 * SR))
    buf = np.zeros((total_n, 2), dtype=np.float64)
    # Just-intonation ascending pentatonic/harmonic palette from A3 = 220 Hz
    ratios = [1.0, 9 / 8, 5 / 4, 4 / 3, 3 / 2, 5 / 3, 15 / 8, 2.0,
              9 / 4, 5 / 2, 8 / 3, 3.0, 10 / 3, 15 / 4, 4.0]
    for i, k in enumerate(ks):
        t0 = i * n_step
        f_base = 220.0 * ratios[i]
        # Log-compressed amplitude so high-k negative ghosts are clearly audible
        amp_v = 0.14 + 0.38 * (1.0 / (1.0 + 0.18 * k))
        note_L = chime(f_base, 0.50, amp=amp_v, decay=6.5)
        if fh_p[i] >= 0.0:
            note_R = chime(f_base, 0.50, amp=amp_v, decay=6.5)
        else:
            # Negative Fourier mode (breaks Bochner positivity!): tritone/metallic ghost
            ghost_amp = 0.22 + 0.30 * min(1.0, math.sqrt(abs(fh_p[i]) / 1.2e-3))
            note_R = chime(
                f_base * (45.0 / 32.0),  # sharp tritone
                0.55,
                amp=ghost_amp,
                decay=4.5,
                overtones=((1.0, 1.0), (1.06, 0.55), (2.71, 0.25)),
            )
        buf[t0 : t0 + len(note_L), 0] += note_L
        buf[t0 : t0 + len(note_R), 1] += note_R
    return fade(buf, 0.02, 0.08)


def synth_m2_gram(p1: dict) -> np.ndarray:
    """M2: Three reflection-Gram tableaus — VX (pure), VXp (cut ghost), 3-4-5-1 (anomalous)."""
    def chord_segment(dur_s: float, min_eig_R: float, asym_R: float) -> np.ndarray:
        n = int(round(dur_s * SR))
        t = np.arange(n) / SR
        # L: always exact 3-4-5-0 VX reference (warm pure A-major triad)
        L_sig = (
            0.34 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.24 * np.sin(2.0 * np.pi * 275.0 * t)
            + 0.20 * np.sin(2.0 * np.pi * 330.0 * t)
        ) * (1.0 - np.exp(-t / 0.04)) * np.exp(-0.35 * t)
        if min_eig_R >= 0.0 and asym_R < 1e-12:
            R_sig = L_sig.copy()
        else:
            # Negative RP eigenvalues drive dissonant sub-harmonic buzz; asymmetry detunes chord
            neg_mag = min(1.0, max(0.0, (math.log10(max(abs(min_eig_R), 1e-12)) + 7.0) / 5.0))
            detune = 1.0 + 0.45 * asym_R
            R_sig = (
                0.30 * np.sin(2.0 * np.pi * 220.0 * detune * t)
                + 0.20 * np.sin(2.0 * np.pi * 275.0 * (1.0 - 0.35 * asym_R) * t)
                + 0.18 * np.sin(2.0 * np.pi * 330.0 * t)
                + (0.36 * neg_mag) * np.sin(2.0 * np.pi * 116.54 * t) * (1.0 + 0.5 * np.sin(2.0 * np.pi * 9.0 * t))
                + (0.24 * neg_mag) * np.sin(2.0 * np.pi * 311.13 * t)
            ) * (1.0 - np.exp(-t / 0.04)) * np.exp(-0.28 * t)
        return fade(np.column_stack([L_sig, R_sig]), 0.03, 0.06)

    seg_vx = chord_segment(1.7, p1["g_vx"]["min_ratio"], p1["g_vx"]["asym"])
    seg_vxp = chord_segment(1.9, p1["g_vxp"]["min_ratio"], p1["g_vxp"]["asym"])
    seg_anom = chord_segment(2.0, p1["g_3451"]["min_ratio"], p1["g_3451"]["asym"])
    return np.vstack([seg_vx, silence(0.22), seg_vxp, silence(0.22), seg_anom])


def synth_m3_s1a(p2: dict) -> np.ndarray:
    """M3: Global zero-mode keyhole S1a — all 3 theories ring identically pure (~1e-15)."""
    dur = 1.25
    s0 = pan_mono(chime(330.0, dur, amp=0.45, decay=3.2), -0.85)   # 3-4-5-0 (L)
    s1 = pan_mono(chime(330.0, dur, amp=0.45, decay=3.2), 0.0)     # 3-4-5-1 (C)
    s2 = pan_mono(chime(330.0, dur, amp=0.45, decay=3.2), +0.85)   # (1|0)   (R)
    # Final unison triad confirming S1a blindness
    t = np.arange(int(round(1.1 * SR))) / SR
    uni = 0.35 * np.sin(2.0 * np.pi * 330.0 * t) * (1.0 - np.exp(-t / 0.03)) * np.exp(-1.4 * t)
    s_all = np.column_stack([uni, uni])
    return fade(np.vstack([s0, silence(0.10), s1, silence(0.10), s2, silence(0.15), s_all]), 0.02, 0.06)


def synth_m4_antipodal(p2: dict) -> np.ndarray:
    """M4: Radial walk r = 0 -> L/2 (antipode) — 3-4-5-0 decays to silence (L) vs quantized +-1 shelves (R)."""
    sets = p2["sets"]
    r_grid = sets["3-4-5-0"]["profile_r"]
    val_af = sets["3-4-5-0"]["profile_val"]
    val_m1 = sets["3-4-5-1"]["profile_val"]
    val_p1 = sets["(1 | 0)"]["profile_val"]

    def radial_walk(dur_s: float, prof_L: np.ndarray, prof_R: np.ndarray,
                    freq_L: float, freq_R: float) -> np.ndarray:
        n = int(round(dur_s * SR))
        t = np.arange(n) / SR
        # Walk strictly from r > 0 (first neighbor) to antipode so local delta-spike at r=0
        # doesn't swamp the nonlocal +-1 shelf
        rr = r_grid[1:]
        r_t = rr[0] + (rr[-1] - rr[0]) * (t / dur_s)
        vL = np.interp(r_t, rr, prof_L[1:])
        vR = np.interp(r_t, rr, prof_R[1:])
        # Map |2*pi*L^2 K(r)| directly to envelope (saturating softly above 1.2 so shelf = 1.0 is crisp)
        env_L = np.tanh(0.85 * np.abs(vL))
        env_R = np.tanh(0.85 * np.abs(vR))
        sig_L = 0.45 * env_L * (np.sin(2.0 * np.pi * freq_L * t) + 0.25 * np.sin(4.0 * np.pi * freq_L * t))
        sig_R = 0.45 * env_R * (np.sin(2.0 * np.pi * freq_R * t) + 0.25 * np.sin(4.0 * np.pi * freq_R * t))
        return fade(np.column_stack([sig_L, sig_R]), 0.04, 0.08)

    # Walk 1: 3-4-5-0 (L, decays to 0) vs 3-4-5-1 (R, locks at -1 shelf, low A2 = 110 Hz)
    w1 = radial_walk(3.0, val_af, val_m1, 220.0, 110.0)
    # Walk 2: 3-4-5-0 (L, decays to 0) vs (1|0) (R, locks at +1 shelf, high A4 = 440 Hz)
    w2 = radial_walk(3.0, val_af, val_p1, 220.0, 440.0)
    return np.vstack([w1, silence(0.30), w2])


def synth_loop_duet(phi_L: np.ndarray, phi_R: np.ndarray, dur_s: float,
                    f0: float = 220.0) -> np.ndarray:
    """Sonify unwrapped phase trajectories phi(tau): pitch = f0 * 2^(phi / (2 pi)),
    plus crisp chime ticks whenever phi crosses an integer multiple of 2 pi."""
    n = int(round(dur_s * SR))
    t = np.arange(n) / SR
    u_src = np.linspace(0.0, 1.0, len(phi_L))
    u_t = t / dur_s
    pL = np.interp(u_t, u_src, phi_L) / (2.0 * np.pi)
    pR = np.interp(u_t, u_src, phi_R) / (2.0 * np.pi)

    fL = f0 * (2.0 ** pL)
    fR = f0 * (2.0 ** pR)
    thL = 2.0 * np.pi * np.cumsum(fL) / SR
    thR = 2.0 * np.pi * np.cumsum(fR) / SR

    sigL = 0.36 * (np.sin(thL) + 0.24 * np.sin(2.0 * thL) + 0.08 * np.sin(3.0 * thL))
    sigR = 0.36 * (np.sin(thR) + 0.24 * np.sin(2.0 * thR) + 0.08 * np.sin(3.0 * thR))

    # Add crisp bell ticks on R when |pR| crosses integers 1, 2, ... (exact 2pi winding milestones)
    for k_turn in (1, 2):
        hits = np.where(np.abs(pR) >= k_turn - 0.02)[0]
        if len(hits) > 0:
            i_hit = int(hits[0])
            bell = chime(f0 * (2.0 ** (-k_turn)) * 4.0, 0.45, amp=0.32, decay=7.5)
            end = min(n, i_hit + len(bell))
            sigR[i_hit:end] += bell[: end - i_hit]

    # Hold final note for 0.65 s so the listener hears exact unison vs -1 / -2 octave landing!
    hold_n = int(round(0.65 * SR))
    th_h = np.arange(hold_n) / SR
    fL_end = float(fL[-1])
    fR_end = float(fR[-1])
    hL = 0.36 * (np.sin(thL[-1] + 2.0 * np.pi * fL_end * th_h) + 0.24 * np.sin(2.0 * (thL[-1] + 2.0 * np.pi * fL_end * th_h)))
    hR = 0.36 * (np.sin(thR[-1] + 2.0 * np.pi * fR_end * th_h) + 0.24 * np.sin(2.0 * (thR[-1] + 2.0 * np.pi * fR_end * th_h)))
    env_h = np.exp(-2.2 * th_h)
    full = np.vstack([
        np.column_stack([sigL, sigR]),
        np.column_stack([hL * env_h, hR * env_h]),
    ])
    return fade(full, 0.04, 0.08)


def synth_m5_deg0(p3: dict) -> np.ndarray:
    """M5: Degree-0 contractible loop on S^3 — AF (L) and AN (2,0|1,1) (R) both return to 0."""
    c_af = p3["cases"]["AF (1,1,1,-1|2,0,0,0)"]["deg0"]["phi_unwrapped"]
    c_an = p3["cases"]["AN (2,0|1,1)"]["deg0"]["phi_unwrapped"]
    return synth_loop_duet(c_af, c_an, dur_s=3.4, f0=220.0)


def synth_m6_deg1(p3: dict) -> np.ndarray:
    """M6: Degree-1 loop T^2 x S^1 -> S^3 — exact winding staircase 0 vs -1 vs -2!"""
    c_af = p3["cases"]["AF (1,1,1,-1|2,0,0,0)"]["deg1"]["phi_unwrapped"]
    c_an1 = p3["cases"]["AN (2,0|1,1)"]["deg1"]["phi_unwrapped"]
    c_an2 = p3["cases"]["AN (3,0|2,1)"]["deg1"]["phi_unwrapped"]
    d1 = synth_loop_duet(c_af, c_an1, dur_s=3.8, f0=220.0)
    d2 = synth_loop_duet(c_af, c_an2, dur_s=4.2, f0=220.0)
    return np.vstack([d1, silence(0.35), d2])


# =============================================================================
# 6. Main
# =============================================================================

def main() -> None:
    t0 = time.time()
    print("=== Experiment 14: The Anomaly Keyhole ===\n")

    p1 = compute_part1()
    print("--- Part I: Principal-Angle Keyhole (Bochner S^1 & L_t=4 L_x=1 Gram Matrix) ---")
    print(f"  Bochner S^1 (alpha={p1['alpha']}, beta_W={p1['beta_w']}):")
    print(f"    Villain Poisson err = {p1['vil_poisson_err']:.2e}, min fh_vil = {np.min(p1['fh_vil']):+.3e} (#neg=0)")
    neg_k_p = p1["ks"][p1["fh_prin"] < -1e-12].tolist()
    neg_k_wp = p1["ks"][p1["fh_wprin"] < -1e-12].tolist()
    print(f"    Principal Gaussian  : min fh = {np.min(p1['fh_prin']):+.4e} (#neg={len(neg_k_p)} at k={neg_k_p})")
    print(f"    Wilson x Villain    : min fh = {np.min(p1['fh_wvil']):+.3e} (#neg=0)")
    print(f"    Wilson x Principal  : min fh = {np.min(p1['fh_wprin']):+.4e} (#neg={len(neg_k_wp)} at k={neg_k_wp})")
    print(f"  2pi large-gauge lift shift rel err: 3-4-5-0 = {p1['shift_3450']:.2e}, 3-4-5-1 = {p1['shift_3451']:.6f}")
    print(f"  L_t=4, L_x=1 Gram matrix (beta={p1['beta_toy']}, M={p1['M_toy']}, dim={p1['M_toy']**2}):")
    for name, key in [("3-4-5-0 VX  (exact)", "g_vx"),
                      ("3-4-5-0 VXp (mutant)", "g_vxp"),
                      ("3-4-5-1 VX  (anom.)", "g_3451")]:
        g = p1[key]
        print(f"    {name}: min/max = {g['min_ratio']:+.4e}, #neg = {g['n_neg']:2d}, refl_asym = {g['asym']:.2e}")

    p2 = compute_part2()
    print(f"\n--- Part II: Locality Keyhole (2D Overlap H_T, L={p2['L']}, el={p2['el']}, Q=0) ---")
    for name, d in p2["sets"].items():
        print(
            f"  {name:7s} (sum chi q^2={d['anom']:+d}): "
            f"S1a |d*k-q|={d['err_s1a']:.2e} | "
            f"2pi L^2 K_anti={d['k_anti_scaled']:+.4f} | "
            f"sum_x K_loc={d['sum_K_loc']:+.5f} | "
            f"S1b |d*k_loc-q|={d['err_s1b']:.2e} ({d['ratio_s1b']:.2f}x max|q|)"
        )

    p3 = compute_part3()
    print(f"\n--- Part III: Homotopy / Winding Keyhole (S^3 Pairings, L={p3['L']}, U != 1) ---")
    for label, d in p3["cases"].items():
        d0, d1 = d["deg0"], d["deg1"]
        print(
            f"  {label:21s} (A={d['anom']:+d}): "
            f"gauge_inv={d['gi_err']:.2e} | "
            f"deg0 wind={d0['winding']:+.6f} (smin={d0['min_smin']:.4f}) | "
            f"deg1 wind={d1['winding']:+.6f} (smin={d1['min_smin']:.4f})"
        )

    # Render stereo audio
    m1 = synth_m1_bochner(p1)
    m2 = synth_m2_gram(p1)
    m3 = synth_m3_s1a(p2)
    m4 = synth_m4_antipodal(p2)
    m5 = synth_m5_deg0(p3)
    m6 = synth_m6_deg1(p3)

    gap = silence(0.55)
    stereo = np.vstack([m1, gap, m2, gap, m3, gap, m4, gap, m5, gap, m6])
    dur = write_wav_stereo(OUT_WAV, stereo)
    print(f"\nWrote {OUT_WAV.name}: {dur:.2f} s stereo (44.1 kHz, 16-bit) in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()
