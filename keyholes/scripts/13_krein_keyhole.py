"""
Experiment 13: The Krein Keyhole — Indefinite Inner Products, Zero-Energy Runaways,
and the Lattice Krein Pearl Necklace
==================================================================================

A Hermitian operator (positive-definite inner product <u, v>) has real eigenvalues
that REPEL when tuned together (avoided crossings). Replace the inner product with
an indefinite Krein metric J (J = J^dag = J^{-1}, with both +1 and -1 eigenvalues)
and look at a J-self-adjoint operator (J A = A^dag J):

  - Outside collision windows, ALL eigenvalues can still be 100% REAL. Looking
    through the eigenvalue keyhole alone, a Krein ghost is indistinguishable from
    a healthy Hermitian mode — yet each real eigenmode secretly carries a Krein
    signature sigma = sign(<v, J v>) in {+1, -1}.
  - When a positive-signature mode (+1) and a negative-signature ghost (-1) tune
    together, they do NOT repel: they ATTRACT, coalesce at an exact Krein
    exceptional point onto a null vector (<v0, J v0> = 0), and pop off the real
    axis into a complex-conjugate Krein bubble.

This 6-movement stereo lab connects the 2x2 textbook Krein collision directly to
the exact Euclidean transfer operator of our 2D U(1) lattice gauge theory with
L5 = 1 domain-wall fermions / Pauli-Villars ghosts (m = 0.7, a5 = 1.0):

  Part I — The 2x2 Krein Collision & Zero-Energy Runaway (M1-M3):
    - M1 (Stereo Sweep): Hermitian H_+(delta) (L, same signature, avoided crossing,
      min gap 2g = 110 Hz) vs J-self-adjoint H_-(delta) (R, opposite signatures,
      exact Krein EPs at delta = +-g with <v0, J v0> = 0 and complex bubble across
      |delta| < g).
    - M2 (Outside the Bubble, delta = 1.4 g): Exact expm dynamics i d_t psi = H psi.
      Both stay bounded forever; H_+ preserves ||psi||^2 == 1 while H_- surges to
      3.083x Euclidean norm every beat cycle while conserving Q_J = |psi1|^2 - |psi2|^2 == 1.
    - M3 (Inside the Bubble, delta = 0 — Zero-Energy Runaway): Starting from a null
      state psi(0) = (1, +i)/sqrt(2) with Q_J = 0, positive particle (L) and negative
      ghost (R) bloom together by ~36x (+31 dB, >1300x Euclidean energy) while
      conserving Q_J(t) = |psi1|^2 - |psi2|^2 == 0 to machine precision.

  Part II — The Lattice Krein Pearl Necklace (Exact Ls = 1, L5 = 1 Transfer Operator, M4-M5):
    - M4 (beta sweep in [0, 2.1]): OS-positive pure DW (L, all sigma = +1, 100% real
      forever) vs indefinite DW/PV ratio (R, stationary negative-Krein PV ghost near
      lam/lam_E ~ 0.09 punctured sequentially by rising positive-Krein gauge modes
      n = 1, 2, 3 in THREE exact Krein bubbles: [0.125, 0.287], [0.824, 1.050],
      [1.692, 1.887]).
    - M5 (The Euclidean Bell): Exact direct odd-sector correlator <Theta F*, F*>_d / Z_d
      for the 2-harmonic observable F*(theta) = a sin(theta) + b sin(2 theta) orthogonal
      to the single leading DW mode. At beta = 0 (real ghost): monotonic negative decay
      for all d = 0..24. At beta = 0.206 (center of Bubble 1, phi = 0.1798 rad):
      clean damped Euclidean cosine bell flipping sign every 8.74 lattice slices
      (++++++--------+++++++++--), impossible for any OS-positive transfer matrix.

  Part III — Spatial-Swap Parallax at Ls = 2 (M6):
    - Exact Ls = 2, L5 = 1 gauge-reduced transfer operator at beta = 2.0 (a5 = 1.0):
      symmetric (Sx = +1) local plaquette Im(P0 + P1) rides the Ls = 2 Krein bubble
      (L, s = -4.3576, complex pair phi = 0.0067 rad), while staggered (Sx = -1)
      local plaquette Im(P0 - P1) on the exact same lattice is symmetry-blind to the
      bubble and decays purely real and 1.20 faster (R, s = -5.5526).

Run:
    python 13_krein_keyhole.py
Produces:
    13_krein_keyhole.wav  (44.1 kHz, 16-bit stereo)
"""

from __future__ import annotations

import math
import time
import wave
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla
import scipy.special as sps

SR = 44100
OUT_WAV = Path(__file__).with_suffix(".wav")
S1 = np.array([[0.0, 1.0], [1.0, 0.0]], float)


# =============================================================================
# 1. Audio Helpers
# =============================================================================

def silence(dur_s: float) -> np.ndarray:
    return np.zeros((int(round(dur_s * SR)), 2), dtype=np.float64)


def fade(sig: np.ndarray, in_s: float = 0.03, out_s: float = 0.05) -> np.ndarray:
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
# 2. Part I — 2x2 Hermitian vs J-Self-Adjoint Krein Model
# =============================================================================

J2 = np.diag([1.0, -1.0])


def H_2x2(delta: float, omega0: float, g: float, krein: bool) -> np.ndarray:
    return np.array([[omega0 + delta, g], [-g if krein else g, omega0 - delta]], dtype=np.complex128)


def analyze_part1() -> dict:
    w0 = 2.0 * math.pi * 330.0
    g = 2.0 * math.pi * 55.0

    # Verify exact J-self-adjointness and Krein EP null eigenvector at delta = g
    Hm_g = H_2x2(g, w0, g, krein=True)
    jsa_err = float(np.max(np.abs(J2 @ Hm_g - Hm_g.conj().T @ J2)))
    # At delta = g: Hm_g - w0 I = [[g, g], [-g, -g]], null eigenvector v0 = (1, -1)/sqrt(2)
    v_ep = np.array([1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0)
    ep_res = float(np.linalg.norm((Hm_g - w0 * np.eye(2)) @ v_ep) / g)
    ep_jnorm = float(abs(np.vdot(v_ep, J2 @ v_ep)))

    # Outside bubble (delta = 1.4 g): compare bounded dynamics of H_+ vs H_-
    delta_out = 1.4 * g
    Hp_out = H_2x2(delta_out, w0, g, krein=False)
    Hm_out = H_2x2(delta_out, w0, g, krein=True)
    # Exact Krein signatures of H_-(1.4 g) eigenmodes
    ev_out, V_out = sla.eig(Hm_out)
    sigs_out = [float(np.real(np.vdot(V_out[:, k], J2 @ V_out[:, k]))) for k in range(2)]

    # Direct exact time evolution on t in [0, 2.3 s] starting at psi(0) = (1, 0)
    n_out = int(round(2.3 * SR))
    t_out = np.arange(n_out) / SR
    # Analytic diagonalization for fast exact evaluation at all SR samples
    ep_vals, Vp = sla.eigh(Hp_out)
    cp = np.linalg.solve(Vp, np.array([1.0, 0.0], dtype=np.complex128))
    psi_p = Vp @ (cp[:, None] * np.exp(-1j * ep_vals[:, None] * t_out[None, :]))
    norm_p = np.sum(np.abs(psi_p) ** 2, axis=0)

    cm = np.linalg.solve(V_out, np.array([1.0, 0.0], dtype=np.complex128))
    psi_m = V_out @ (cm[:, None] * np.exp(-1j * ev_out[:, None] * t_out[None, :]))
    norm_m = np.sum(np.abs(psi_m) ** 2, axis=0)
    qj_m = np.abs(psi_m[0]) ** 2 - np.abs(psi_m[1]) ** 2
    # Cross-check against matrix exponential at t = 1.0
    chk_expm = float(np.linalg.norm(sla.expm(-1j * Hm_out * 1.0) @ np.array([1.0, 0.0]) - psi_m[:, SR]))

    # Inside bubble (delta = 0): zero-energy runaway from null state psi(0) = (1, +i)/sqrt(2)
    w_run = 2.0 * math.pi * 275.0
    g_run = 0.72  # rad/s growth rate -> e^{0.72 * 5.0} = 36.6x amplitude (+31.3 dB)
    Hm_in = H_2x2(0.0, w_run, g_run, krein=True)
    psi0_null = np.array([1.0, 1j], dtype=np.complex128) / math.sqrt(2.0)
    n_run = int(round(5.0 * SR))
    t_run = np.arange(n_run) / SR
    # Exact: -i Hm_in = -i w_run I + g_run sigma_y, and sigma_y (1, i)^T = +(1, i)^T
    psi_run = psi0_null[:, None] * np.exp((-1j * w_run + g_run) * t_run[None, :])
    chk_run = float(np.linalg.norm(sla.expm(-1j * Hm_in * 2.5) @ psi0_null - psi_run[:, int(2.5 * SR)])
                    / np.linalg.norm(psi_run[:, int(2.5 * SR)]))
    norm_run = np.sum(np.abs(psi_run) ** 2, axis=0)
    qj_run = np.abs(psi_run[0]) ** 2 - np.abs(psi_run[1]) ** 2

    return {
        "w0": w0, "g": g, "jsa_err": jsa_err, "ep_res": ep_res, "ep_jnorm": ep_jnorm,
        "ev_out": ev_out, "sigs_out": sigs_out,
        "psi_p": psi_p, "norm_p": norm_p, "psi_m": psi_m, "norm_m": norm_m, "qj_m": qj_m, "chk_expm": chk_expm,
        "w_run": w_run, "g_run": g_run, "psi_run": psi_run, "norm_run": norm_run, "qj_run": qj_run, "chk_run": chk_run,
    }


# =============================================================================
# 3. Part II — Exact Ls = 1, L5 = 1 Lattice Transfer Operator & Krein Necklace
# =============================================================================

class SelfContainedLs1Transfer:
    """Exact 2D linear DW x 1D Cauchy-FFT polynomial PV transfer operator at Ls = 1, L5 = 1."""

    def __init__(self, M1: float, M2: float, N: int, D_pv: int, beta: float, kind: str = "ratio"):
        self.M1, self.M2, self.N, self.D_pv, self.beta, self.kind = M1, M2, N, D_pv, beta, kind
        self.th = 2.0 * np.pi * np.arange(N) / N
        w_plaq = np.exp(beta * (np.cos(self.th) - 1.0)) / N
        self.w_fft = np.fft.rfft(w_plaq)

        s = np.sin(self.th)
        f1 = (2.0 + M1 - np.cos(self.th)) ** 2 + s * s
        self.n_dw = 2
        self.D_dw = np.zeros((N, 2, 2))
        self.D_dw[:, 0, 0] = 1.0
        self.D_dw[:, 0, 1] = s
        self.D_dw[:, 1, 0] = s
        self.D_dw[:, 1, 1] = f1
        self.dw_e0 = np.array([0.0, 1.0])
        self.dw_C_sgn = np.array([-1.0, +1.0])

        if kind == "ratio":
            R_pv = 0.15
            self.n_pv = D_pv + 1
            self.P_pv = np.zeros((N, self.n_pv, self.n_pv))
            r_c = 0.45
            K = D_pv + 4
            z = r_c * np.exp(2j * np.pi * np.arange(K) / K)
            scale = (R_pv / r_c) ** np.arange(self.n_pv)
            for q in range(N):
                sq = math.sin(self.th[q])
                f2q = (2.0 + M2 - math.cos(self.th[q])) ** 2 + sq * sq
                w_val = 1.0 / (f2q + sq * z)
                phi_val = (z + sq) / (f2q + sq * z)
                for col in range(self.n_pv):
                    vals = w_val * ((phi_val / R_pv) ** col)
                    coeffs = np.fft.fft(vals) / K
                    self.P_pv[q, :, col] = (coeffs[:self.n_pv] * scale).real
            self.pv_C_sgn = np.array([(-1.0) ** j for j in range(self.n_pv)])
        else:
            self.n_pv = 1
            self.P_pv = np.ones((N, 1, 1))
            self.pv_C_sgn = np.array([+1.0])

        self.shape = (N, self.n_dw, self.n_pv)
        self.dim = N * self.n_dw * self.n_pv
        self.idx_neg = (-np.arange(N)) % N
        self.C_sgn_2d = np.outer(self.dw_C_sgn, self.pv_C_sgn)

    def apply_L(self, G: np.ndarray) -> np.ndarray:
        tmp = np.einsum("qab,qbm->qam", self.D_dw, G)
        return np.einsum("qmn,qan->qam", self.P_pv, tmp)

    def apply_LT(self, G: np.ndarray) -> np.ndarray:
        tmp = np.einsum("qba,qbm->qam", self.D_dw, G)
        return np.einsum("qnm,qan->qam", self.P_pv, tmp)

    def conv(self, G: np.ndarray) -> np.ndarray:
        return np.fft.irfft(np.fft.rfft(G, axis=0) * self.w_fft[:, None, None], n=self.N, axis=0)

    def project_C(self, G: np.ndarray, c_sgn: int) -> np.ndarray:
        return 0.5 * (G + c_sgn * G[self.idx_neg] * self.C_sgn_2d[None, :, :])

    def matvec_T(self, v: np.ndarray, c_sgn: int) -> np.ndarray:
        G = self.project_C(v.reshape(self.shape), c_sgn)
        return self.project_C(self.apply_L(self.conv(G)), c_sgn).ravel()

    def matvec_TT(self, v: np.ndarray, c_sgn: int) -> np.ndarray:
        G = self.project_C(v.reshape(self.shape), c_sgn)
        return self.project_C(self.conv(self.apply_LT(G)), c_sgn).ravel()

    def fourier_caps(self, c_sgn: int) -> tuple[np.ndarray, np.ndarray]:
        N = self.N
        cols = []
        if c_sgn == +1:
            cols.append(np.ones(N))
            for k in range(1, N // 2):
                cols.append(math.sqrt(2.0) * np.cos(k * self.th))
            cols.append(np.cos((N // 2) * self.th))
        else:
            for k in range(1, N // 2):
                cols.append(math.sqrt(2.0) * np.sin(k * self.th))
        F = np.column_stack(cols)
        n_obs = F.shape[1]
        e0 = np.zeros(self.shape)
        e0[:, :, 0] = self.dw_e0[None, :]
        Lg0 = self.apply_L(e0)
        H = (F[:, None, None, :] * Lg0[:, :, :, None]).reshape(self.dim, n_obs)
        L_rows = [self.conv(self.apply_LT((F[:, a][:, None, None] * e0) / N)).ravel() for a in range(n_obs)]
        return H, np.vstack(L_rows)

    def odd_spectrum(self, k_eigs: int = 16) -> tuple[float, list[dict]]:
        opR_e = spla.LinearOperator((self.dim, self.dim), matvec=lambda v: self.matvec_T(v, +1), dtype=float)
        lam_E = float(np.max(np.abs(spla.eigs(opR_e, k=2, which="LM", tol=1e-11)[0])))

        opR_o = spla.LinearOperator((self.dim, self.dim), matvec=lambda v: self.matvec_T(v, -1), dtype=float)
        opL_o = spla.LinearOperator((self.dim, self.dim), matvec=lambda v: self.matvec_TT(v, -1), dtype=float)
        H_e, L_e = self.fourier_caps(+1)
        H_o, L_o = self.fourier_caps(-1)
        Z1 = float(L_e[0] @ self.matvec_T(self.matvec_T(H_e[:, 0], +1), +1))

        vr, VR = spla.eigs(opR_o, k=k_eigs, which="LM", tol=1e-11, ncv=max(3 * k_eigs + 16, 80))
        vl, VL = spla.eigs(opL_o, k=k_eigs, which="LM", tol=1e-11, ncv=max(3 * k_eigs + 16, 80))
        ord_r = np.argsort(-np.abs(vr))
        vr, VR = vr[ord_r], VR[:, ord_r]

        modes = []
        used_r, used_l = set(), set()
        for i in range(len(vr)):
            if i in used_r:
                continue
            lam = vr[i]
            lm = max(abs(lam), 1e-14 * lam_E)
            is_cplx = abs(lam.imag) > 1e-7 * lm
            dists = [abs(vl[j] - lam) if j not in used_l else 1e99 for j in range(len(vl))]
            jl = int(np.argmin(dists))
            if dists[jl] > 1e-4 * lm:
                used_r.add(i)
                continue
            used_r.add(i); used_l.add(jl)
            if is_cplx:
                dr = [abs(vr[ii] - lam.conj()) if ii not in used_r else 1e99 for ii in range(len(vr))]
                if min(dr) < 1e-4 * lm:
                    used_r.add(int(np.argmin(dr)))
                dl = [abs(vl[j] - lam.conj()) if j not in used_l else 1e99 for j in range(len(vl))]
                if min(dl) < 1e-4 * lm:
                    used_l.add(int(np.argmin(dl)))
            ov = np.dot(VL[:, jl], VR[:, i])
            if abs(ov) < 1e-13:
                continue
            u = L_o @ VR[:, i]
            v = VL[:, jl] @ H_o
            C_mat = np.outer(u, v) / ov
            if is_cplx:
                w1 = 2.0 * float(np.linalg.norm(C_mat / Z1, "fro")) * (abs(lam) / lam_E) ** 2
                sgn = -1
            else:
                C_sym = 0.5 * (C_mat.real + C_mat.real.T)
                evs = np.linalg.eigvalsh(C_sym)
                ev_dom = evs[0] if abs(evs[0]) >= abs(evs[-1]) else evs[-1]
                w1 = abs(ev_dom / Z1) * (abs(lam.real) / lam_E) ** 2
                sgn = +1 if ev_dom > 0 else -1
            modes.append({
                "lam": lam, "ratio": lam / lam_E, "s": 2.0 * math.log(max(1e-300, abs(lam)) / lam_E),
                "is_cplx": is_cplx, "sign": sgn, "w1": w1, "C_mat": C_mat,
            })
        return lam_E, modes


def analyze_part2() -> dict:
    M1, M2 = 0.3, 1.3
    betas = np.linspace(0.0, 2.1, 85)
    dw_max_imag = 0.0
    dw_tracks = []     # top 4 real odd modes (lam / lam_E) of OS-positive dw
    ratio_ghost = []   # (Re lam/lamE, |Im lam/lamE|, is_cplx, s_neg)
    ratio_pos = []     # positive modes near [0.04, 0.25]

    for beta in betas:
        op_dw = SelfContainedLs1Transfer(M1, M2, N=36, D_pv=0, beta=float(beta), kind="dw")
        _, ms_dw = op_dw.odd_spectrum(k_eigs=10)
        dw_max_imag = max(dw_max_imag, max((abs(m["ratio"].imag) for m in ms_dw), default=0.0))
        dw_reals = sorted([abs(m["ratio"].real) for m in ms_dw if m["w1"] > 1e-10], reverse=True)
        dw_tracks.append((dw_reals + [0.0] * 4)[:4])

        op_r = SelfContainedLs1Transfer(M1, M2, N=44, D_pv=7, beta=float(beta), kind="ratio")
        _, ms_r = op_r.odd_spectrum(k_eigs=16)
        negs = [m for m in ms_r if m["sign"] < 0 and m["w1"] > 1e-6]
        negs.sort(key=lambda m: -abs(m["lam"]))
        g_m = negs[0]
        ratio_ghost.append((float(g_m["ratio"].real), abs(float(g_m["ratio"].imag)), g_m["is_cplx"], g_m["s"]))
        pos_l = sorted([float(m["ratio"].real) for m in ms_r
                        if (not m["is_cplx"]) and m["sign"] > 0 and m["w1"] > 1e-8 and 0.04 < m["ratio"].real < 0.28],
                       reverse=True)
        ratio_pos.append((pos_l + [0.0] * 3)[:3])

    # Bisect the 3 Krein bubbles precisely at N=48, D=8
    def probe_bubble(b: float):
        op = SelfContainedLs1Transfer(M1, M2, N=48, D_pv=8, beta=b, kind="ratio")
        _, ms = op.odd_spectrum(k_eigs=16)
        negs = [m for m in ms if m["sign"] < 0 and m["w1"] > 1e-6]
        negs.sort(key=lambda m: -abs(m["lam"]))
        m0 = negs[0]
        return m0["is_cplx"], m0["ratio"], m0["s"]

    bubbles = []
    for label, b_lo, b_in, b_hi in [
        ("Bubble 1 (n=1)", 0.10, 0.20, 0.30),
        ("Bubble 2 (n=2)", 0.80, 0.95, 1.10),
        ("Bubble 3 (n=3)", 1.60, 1.78, 1.92),
    ]:
        a, b = b_lo, b_in
        for _ in range(14):
            mid = 0.5 * (a + b)
            if probe_bubble(mid)[0]: b = mid
            else: a = mid
        b_start = 0.5 * (a + b)
        a, b = b_in, b_hi
        for _ in range(14):
            mid = 0.5 * (a + b)
            if probe_bubble(mid)[0]: a = mid
            else: b = mid
        b_end = 0.5 * (a + b)
        _, r_mid, s_mid = probe_bubble(0.5 * (b_start + b_end))
        phi_mid = abs(math.atan2(abs(r_mid.imag), r_mid.real))
        bubbles.append({
            "label": label, "b_start": b_start, "b_end": b_end,
            "b_mid": 0.5 * (b_start + b_end), "r_mid": r_mid, "s_mid": s_mid,
            "phi_mid": phi_mid, "half_period": math.pi / (2.0 * phi_mid),
        })

    # M5: Direct signed Euclidean correlator for 2-harmonic observable F*(theta) = a sin(th) + b sin(2 th)
    # orthogonal to the single leading DW odd mode, at beta = 0.000 vs Bubble 1 center beta = 0.206!
    bell_data = {}
    for key, beta_b in [("real", 0.0), ("bubble1", bubbles[0]["b_mid"])]:
        op = SelfContainedLs1Transfer(M1, M2, N=48, D_pv=8, beta=beta_b, kind="ratio")
        _, ms = op.odd_spectrum(k_eigs=16)
        negs = sorted([m for m in ms if m["sign"] < 0 and m["w1"] > 1e-6], key=lambda m: -abs(m["lam"]))
        s_neg = negs[0]["s"]
        pos_above = [m for m in ms if m["sign"] > 0 and m["s"] > s_neg + 0.1 and m["w1"] > 1e-12]
        # Build unit 2-harmonic vector orthogonal to the single leading positive DW mode
        ev, U = np.linalg.eigh(0.5 * (pos_above[0]["C_mat"].real + pos_above[0]["C_mat"].real.T))
        u_dw = U[:, -1][:2]
        f2 = np.array([-u_dw[1], u_dw[0]], dtype=float)
        f2 /= np.linalg.norm(f2)
        if f2[1] < 0:
            f2 = -f2
        H_e, L_e = op.fourier_caps(+1)
        H_o, L_o = op.fourier_caps(-1)
        f_full = np.zeros(H_o.shape[1]); f_full[:2] = f2
        he = H_e[:, 0].copy()
        ho = H_o @ f_full
        lo = f_full @ L_o
        raw_vals = []
        resc_vals = []
        for d in range(25):
            zd = float(L_e[0] @ he)
            kd = float(lo @ ho) / zd
            raw_vals.append(kd)
            resc_vals.append(kd * math.exp(-s_neg * d))
            he = op.matvec_T(op.matvec_T(he, +1), +1)
            ho = op.matvec_T(op.matvec_T(ho, -1), -1)
        bell_data[key] = {
            "beta": beta_b, "s_neg": s_neg, "r_neg": negs[0]["ratio"],
            "f2": f2, "raw": np.array(raw_vals), "resc": np.array(resc_vals),
            "signs": "".join("+" if v > 0 else "-" for v in resc_vals),
        }

    return {
        "betas": betas, "dw_max_imag": dw_max_imag,
        "dw_tracks": np.array(dw_tracks),
        "ratio_ghost": ratio_ghost, "ratio_pos": np.array(ratio_pos),
        "bubbles": bubbles, "bell": bell_data,
    }


# =============================================================================
# 4. Part III — Exact Ls = 2 Spatial-Swap Parallax at beta = 2.0 (a5 = 1.0)
# =============================================================================

_PAIRS4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]


def _ext2_4(A: np.ndarray) -> np.ndarray:
    E = np.zeros((6, 6), complex)
    for a, (i1, i2) in enumerate(_PAIRS4):
        for b, (j1, j2) in enumerate(_PAIRS4):
            E[a, b] = A[i1, j1] * A[i2, j2] - A[i1, j2] * A[i2, j1]
    return E


_B_DW = np.zeros((6, 5), complex)
_B_DW[5, 0] = 1.0; _B_DW[0, 1] = 1.0
_B_DW[2, 2] = 1.0; _B_DW[3, 2] = -1.0
_B_DW[1, 3] = 1.0; _B_DW[4, 3] = -1.0
_B_DW[1, 4] = 1j;  _B_DW[4, 4] = 1j
_B_DW_PINV = np.linalg.pinv(_B_DW)
_U_DW = np.eye(5, dtype=complex)
_U_DW[3, 3] = 1.0; _U_DW[3, 4] = 1j; _U_DW[4, 3] = 1.0; _U_DW[4, 4] = -1j
_U_DW_INV = np.linalg.inv(_U_DW)


def _dw5_chg(phi: float, M1: float) -> np.ndarray:
    C0 = (2.0 + M1) * np.eye(2) - math.cos(phi) * S1
    S0 = math.sin(phi) * S1
    C0i = np.linalg.inv(C0)
    T = np.block([[C0i, C0i @ S0], [S0 @ C0i, C0 + S0 @ C0i @ S0]])
    M5 = (_B_DW_PINV @ _ext2_4(T) @ _B_DW).real
    return float(np.linalg.det(C0)) * (_U_DW @ M5 @ _U_DW_INV).real


def _pv_pullback_ls2(phi: float, M2: float, D: int, monos: list, R: float = 0.15) -> np.ndarray:
    nM = len(monos)
    r, K = 0.45, D + 2
    z = r * np.exp(2j * np.pi * np.arange(K) / K)
    A, B, BC = np.meshgrid(z, z, z, indexing="ij")
    c = 2.0 + M2; cp, sp = math.cos(phi), math.sin(phi)
    detC = c * c - cp * cp
    p, q = sp * cp / detC, sp * c / detC
    f00 = c + p * A + q * (BC + sp); f01 = -cp + p * (B + sp) + q * A
    f10 = -cp + q * A + p * (BC + sp); f11 = c + q * (B + sp) + p * A
    detF = f00 * f11 - f01 * f10
    x00 = (c * A + cp * (BC + sp)) / detC; x01 = (c * (B + sp) + cp * A) / detC
    x10 = (cp * A + c * (BC + sp)) / detC; x11 = (cp * (B + sp) + c * A) / detC
    ap = (x00 * f11 - x01 * f10) / detF
    bp = (-x00 * f01 + x01 * f00) / detF
    bcp = (x10 * f11 - x11 * f10) / detF
    w = 1.0 / (detC * detF)
    ap_p = [(ap / R) ** k for k in range(D + 1)]
    bp_p = [(bp / R) ** k for k in range(D + 1)]
    bcp_p = [(bcp / R) ** k for k in range(D + 1)]
    scale = np.array([(R / r) ** (j + p_ + q_) for (j, p_, q_) in monos])
    ij = np.array([m[0] for m in monos]); ip = np.array([m[1] for m in monos]); iq = np.array([m[2] for m in monos])
    P = np.zeros((nM, nM), float)
    for col, (j, p_, q_) in enumerate(monos):
        cf = np.fft.fftn(w * ap_p[j] * bp_p[p_] * bcp_p[q_]) / (K ** 3)
        P[:, col] = (cf[ij, ip, iq] * scale).real
    return P


def analyze_part3_ls2(beta: float = 2.0) -> dict:
    """Compact self-contained Ls = 2 transfer spectrum at beta = 2.0 (a5 = 1.0, N_phi = 32, D = 6)."""
    M1, M2, N_phi, D = 0.3, 1.3, 32, 6
    phis = 2.0 * np.pi * np.arange(N_phi) / N_phi
    monos = [(j, p, q) for j in range(D + 1) for p in range(D + 1 - j) for q in range(D + 1 - j - p)]
    m2i = {m: idx for idx, m in enumerate(monos)}
    n_pv = len(monos)
    q_dw = np.array([0, 0, 0, +1, -1], dtype=int)
    q_pv = np.array([p - q for (j, p, q) in monos], dtype=int)
    charges = q_dw[:, None] + q_pv[None, :]
    abs_chg = np.abs(charges)

    D_dw = np.array([_dw5_chg(float(ph), M1).T for ph in phis])
    P_pv = np.array([_pv_pullback_ls2(float(ph), M2, D, monos) for ph in phis])

    cphi = np.cos(phis)
    max_m = int(abs_chg.max())
    K_by_m = np.array([np.fft.rfft(math.exp(-2.0 * beta) * sps.iv(mv, 2.0 * beta * cphi) / N_phi)
                       for mv in range(max_m + 1)])
    K_3d = K_by_m[abs_chg].transpose(2, 0, 1)

    perm_dw_Sx = np.array([0, 1, 2, 4, 3]); perm_pv_Sx = np.array([m2i[(j, q, p)] for (j, p, q) in monos])
    sgn_dw_C = np.array([1.0, 1.0, -1.0, -1.0, -1.0]); sgn_pv_C = np.array([(-1.0) ** (j + p + q) for (j, p, q) in monos])
    idx_neg = (-np.arange(N_phi)) % N_phi
    idx_pi = (np.arange(N_phi) + N_phi // 2) % N_phi
    sgn_D = ((-1.0) ** charges)[None, :, :]
    sgn_C = (sgn_dw_C[:, None] * sgn_pv_C[None, :])[None, :, :]

    def proj(G: np.ndarray, c_sgn: int, sx_sgn: int) -> np.ndarray:
        G = 0.5 * (G + G[idx_pi] * sgn_D)
        G = 0.5 * (G + sx_sgn * G[:, perm_dw_Sx][:, :, perm_pv_Sx])
        G = 0.5 * (G + c_sgn * G[idx_neg][:, perm_dw_Sx][:, :, perm_pv_Sx] * sgn_C)
        return G

    shape = (N_phi, 5, n_pv)
    dim = N_phi * 5 * n_pv

    def mv_T(v, c_sgn, sx_sgn):
        G = proj(v.reshape(shape), c_sgn, sx_sgn)
        Gc = np.fft.irfft(np.fft.rfft(G, axis=0) * K_3d, n=N_phi, axis=0)
        tmp = np.einsum("qab,qbm->qam", D_dw, Gc)
        out = np.einsum("qmn,qan->qam", P_pv, tmp)
        return proj(out, c_sgn, sx_sgn).ravel()

    def mv_TT(v, c_sgn, sx_sgn):
        G = proj(v.reshape(shape), c_sgn, sx_sgn)
        tmp = np.einsum("qba,qbm->qam", D_dw, G)
        out = np.einsum("qnm,qan->qam", P_pv, tmp)
        out = np.fft.irfft(np.fft.rfft(out, axis=0) * K_3d, n=N_phi, axis=0)
        return proj(out, c_sgn, sx_sgn).ravel()

    opR_pp = spla.LinearOperator((dim, dim), matvec=lambda v: mv_T(v, +1, +1), dtype=float)
    lam_E = float(np.max(np.abs(spla.eigs(opR_pp, k=2, which="LM", tol=1e-10)[0])))

    # Build the two fundamental local plaquette observables: Im(P0 + P1) in (-,+) and Im(P0 - P1) in (-,-)
    def conv_w(G, kp, tp, kd, td, cap_side):
        dphi_out = -phis if cap_side == "+" else phis
        f_phi = np.cos(kp * dphi_out) if tp == "cos" else np.sin(kp * dphi_out)
        m_min, m_max = int(charges.min()), int(charges.max())
        m_vals = np.arange(m_min, m_max + 1)
        Kf = np.zeros((len(m_vals), N_phi // 2 + 1), complex)
        for idx_m, mv in enumerate(m_vals):
            if td == "cos":
                bs = 0.5 * (sps.iv(abs(mv - kd), 2.0 * beta * cphi) + sps.iv(abs(mv + kd), 2.0 * beta * cphi))
            else:
                bs = 0.5 * (sps.iv(abs(mv - kd), 2.0 * beta * cphi) - sps.iv(abs(mv + kd), 2.0 * beta * cphi))
            Kf[idx_m] = np.fft.rfft(2.0 * f_phi * math.exp(-2.0 * beta) * bs / N_phi)
        K3 = Kf[charges - m_min].transpose(2, 0, 1)
        return np.fft.irfft(np.fft.rfft(G, axis=0) * K3, n=N_phi, axis=0)

    def apply_L_loc(G):
        return np.einsum("qmn,qan->qam", P_pv, np.einsum("qab,qbm->qam", D_dw, G))

    def apply_LT_loc(G):
        return np.einsum("qnm,qan->qam", P_pv, np.einsum("qba,qbm->qam", D_dw, G))

    e0 = np.zeros(shape); e0[:, 0, 0] = 1.0
    Lg0 = apply_L_loc(e0); LTe0 = apply_LT_loc(e0 / N_phi)

    # Z1 for normalization
    h_id = apply_L_loc(np.fft.irfft(np.fft.rfft(Lg0, axis=0) * K_3d, n=N_phi, axis=0)).ravel()
    l_id = np.fft.irfft(np.fft.rfft(apply_LT_loc(np.fft.irfft(np.fft.rfft(LTe0, axis=0) * K_3d, n=N_phi, axis=0)), axis=0) * K_3d, n=N_phi, axis=0).ravel()
    Z1 = float(l_id @ mv_T(mv_T(h_id, +1, +1), +1, +1))

    res_ls2 = {"lam_E": lam_E}
    for name, c_sgn, sx_sgn, spec in [
        ("sym_plaq", -1, +1, (1, "sin", 1, "cos")),  # 2 sin(dphi) cos(ddel) = -Im(P0 + P1)
        ("stg_plaq", -1, -1, (1, "cos", 1, "sin")),  # 2 cos(dphi) sin(ddel) = -Im(P0 - P1)
    ]:
        kp, tp, kd, td = spec
        hb = proj(apply_L_loc(conv_w(Lg0, kp, tp, kd, td, "+")), c_sgn, sx_sgn).ravel()
        la = proj(np.fft.irfft(np.fft.rfft(apply_LT_loc(conv_w(LTe0, kp, tp, kd, td, "+")), axis=0) * K_3d, n=N_phi, axis=0), c_sgn, sx_sgn).ravel()
        opR = spla.LinearOperator((dim, dim), matvec=lambda v, cs=c_sgn, ss=sx_sgn: mv_T(v, cs, ss), dtype=float)
        opL = spla.LinearOperator((dim, dim), matvec=lambda v, cs=c_sgn, ss=sx_sgn: mv_TT(v, cs, ss), dtype=float)
        vr, VR = spla.eigs(opR, k=16, which="LM", tol=1e-10, ncv=64)
        vl, VL = spla.eigs(opL, k=16, which="LM", tol=1e-10, ncv=64)
        ord_r = np.argsort(-np.abs(vr)); vr, VR = vr[ord_r], VR[:, ord_r]
        best_neg = None
        for i, lam in enumerate(vr):
            jl = int(np.argmin(np.abs(vl - lam)))
            if abs(vl[jl] - lam) > 1e-4 * abs(lam):
                continue
            ov = np.dot(VL[:, jl], VR[:, i])
            if abs(ov) < 1e-12:
                continue
            c_val = (np.dot(la, VR[:, i]) * np.dot(VL[:, jl], hb)) / (ov * Z1)
            is_cplx = abs(lam.imag) > 1e-6 * abs(lam)
            w1 = (2.0 if is_cplx else 1.0) * abs(c_val) * (abs(lam) / lam_E) ** 2
            if w1 > 1e-6 and (is_cplx or c_val.real < 0):
                best_neg = (lam / lam_E, 2.0 * math.log(abs(lam) / lam_E), is_cplx, w1)
                break
        res_ls2[name] = best_neg
    return res_ls2


# =============================================================================
# 5. Stereo Audio Synthesis (6 Movements, 44.1 kHz 16-bit Stereo)
# =============================================================================

def synth_m1_collision_sweep(p1: dict, dur_s: float = 6.0) -> np.ndarray:
    """M1: L = Hermitian avoided crossing, R = Krein collision + complex bubble."""
    n = int(round(dur_s * SR))
    t = np.arange(n) / SR
    f0 = p1["w0"] / (2.0 * math.pi)
    fg = p1["g"] / (2.0 * math.pi)
    # Sweep delta/g from +2.5 down to -2.5
    u = np.linspace(2.5, -2.5, n)
    # L: Hermitian eigenvalues f0 +- fg * sqrt(u^2 + 1)
    fL1 = f0 + fg * np.sqrt(u * u + 1.0)
    fL2 = f0 - fg * np.sqrt(u * u + 1.0)
    phL1 = 2.0 * math.pi * np.cumsum(fL1) / SR
    phL2 = 2.0 * math.pi * np.cumsum(fL2) / SR
    sigL = 0.42 * (np.sin(phL1) + np.sin(phL2)) + 0.08 * (np.sin(2.0 * phL1) + np.sin(2.0 * phL2))

    # R: Krein eigenvalues f0 +- fg * sqrt(max(0, u^2 - 1)), inside |u| < 1 complex bubble!
    re_sp = fg * np.sqrt(np.maximum(0.0, u * u - 1.0))
    im_sp = fg * np.sqrt(np.maximum(0.0, 1.0 - u * u))
    fR1 = f0 + re_sp
    fR2 = f0 - re_sp
    phR1 = 2.0 * math.pi * np.cumsum(fR1) / SR
    phR2 = 2.0 * math.pi * np.cumsum(fR2) / SR
    # Inside bubble: shimmering Krein instability modulation proportional to Im(lam)/g
    bubble_depth = im_sp / fg  # 0 outside, 1 at center u = 0
    shimmer = 1.0 + 0.55 * bubble_depth * np.sin(2.0 * math.pi * 11.0 * t)
    overtone = 0.30 * bubble_depth * np.sin(2.0 * math.pi * (1.5 * f0) * t)
    sigR = 0.42 * shimmer * (np.sin(phR1) + np.sin(phR2)) + overtone

    # Subtle crystalline ping at the two exact Krein EPs (u = +1 and u = -1)
    ep_pings = np.zeros(n)
    for u_ep in (+1.0, -1.0):
        idx = int(np.argmin(np.abs(u - u_ep)))
        dt = np.maximum(0.0, t - t[idx])
        mask = t >= t[idx]
        ep_pings[mask] += 0.25 * np.exp(-dt[mask] / 0.14) * np.sin(2.0 * math.pi * (2.0 * f0) * dt[mask])

    stereo = np.column_stack([0.88 * sigL + 0.18 * ep_pings, 0.88 * sigR + 0.35 * ep_pings])
    return fade(stereo, 0.04, 0.08)


def synth_m2_disguised_ghost(p1: dict) -> np.ndarray:
    """M2: Exact direct-waveform dynamics outside the bubble (delta = 1.4 g): Hermitian then Krein."""
    # Direct physical Re(psi_1) -> L, Re(psi_2) -> R!
    s_herm = np.column_stack([p1["psi_p"][0].real, p1["psi_p"][1].real]) * 0.72
    # Scale Krein slightly so peak (~1.75) fits cleanly without clipping while audible surge stands out!
    s_krein = np.column_stack([p1["psi_m"][0].real, p1["psi_m"][1].real]) * 0.45
    return np.vstack([fade(s_herm, 0.03, 0.05), silence(0.30), fade(s_krein, 0.03, 0.05)])


def synth_m3_zero_energy_runaway(p1: dict) -> np.ndarray:
    """M3: Exact direct-waveform zero-energy runaway inside delta = 0 bubble (Q_J == 0 throughout!)."""
    # Normalize peak to 0.85 so we hear the full +31 dB exponential bloom from -31 dB to 0 dB!
    psi = p1["psi_run"]
    peak = float(np.max(np.abs(psi)))
    s = np.column_stack([psi[0].real, psi[1].real]) * (0.85 / peak)
    return fade(s, 0.04, 0.08)


def synth_m4_krein_necklace(p2: dict, dur_s: float = 7.5) -> np.ndarray:
    """M4: Sweep beta in [0, 2.1] — L = OS-positive dw (real forever), R = DW/PV Krein pearl necklace."""
    n = int(round(dur_s * SR))
    t = np.arange(n) / SR
    betas = p2["betas"]
    t_grid = np.linspace(0.0, dur_s, len(betas))

    # Map eigenvalue modulus ratio r = |lam/lam_E| in [0.05, 0.25] -> pitch 165 Hz * (r / 0.06)^0.85
    def r_to_hz(r_arr: np.ndarray) -> np.ndarray:
        return 165.0 * np.power(np.clip(r_arr, 0.03, 0.35) / 0.06, 0.82)

    # L: OS-positive dw top 2 real modes in the crossing band
    dw_r0 = np.interp(t, t_grid, np.clip(p2["dw_tracks"][:, 1], 0.04, 0.30))
    dw_r1 = np.interp(t, t_grid, np.clip(p2["dw_tracks"][:, 2], 0.04, 0.30))
    ph_d0 = 2.0 * math.pi * np.cumsum(r_to_hz(dw_r0)) / SR
    ph_d1 = 2.0 * math.pi * np.cumsum(r_to_hz(dw_r1)) / SR
    sigL = 0.38 * np.sin(ph_d0) + 0.26 * np.sin(ph_d1)

    # R: DW/PV ratio ghost + crossing positive mode + complex Krein bubble shimmer!
    g_re = np.interp(t, t_grid, [x[0] for x in p2["ratio_ghost"]])
    g_im = np.interp(t, t_grid, [x[1] for x in p2["ratio_ghost"]])
    g_hz = r_to_hz(np.hypot(g_re, g_im))
    ph_g = 2.0 * math.pi * np.cumsum(g_hz) / SR

    # Normalized bubble intensity (boosted gently with sqrt so all 3 bubbles — 0.016, 0.008, 0.001 — are audible!)
    bub = np.clip(np.sqrt(g_im / 0.016), 0.0, 1.0)
    beat_hz = 6.0 + 18.0 * bub
    ph_b = 2.0 * math.pi * np.cumsum(beat_hz) / SR
    # Shimmering fifth + octave bloom inside each bubble of the pearl necklace
    sigR = (0.42 * (1.0 + 0.45 * bub * np.sin(ph_b)) * np.sin(ph_g)
            + 0.28 * bub * np.sin(1.5 * ph_g + 0.3 * np.sin(ph_b))
            + 0.16 * bub * np.sin(2.0 * ph_g))

    # Also subtly track the crossing positive gauge modes on R when outside bubbles
    p_r0 = np.interp(t, t_grid, np.clip(p2["ratio_pos"][:, 0], 0.04, 0.28))
    ph_p0 = 2.0 * math.pi * np.cumsum(r_to_hz(p_r0)) / SR
    sigR += 0.18 * (1.0 - 0.8 * bub) * np.sin(ph_p0)

    return fade(np.column_stack([sigL, sigR]), 0.04, 0.08)


def synth_m5_euclidean_bell(p2: dict) -> np.ndarray:
    """M5: Direct signed Euclidean correlator for d = 0..24: beta = 0 (real) vs beta = 0.206 (Bubble 1 bell!)."""
    def render_sequence(resc: np.ndarray, step_s: float = 0.115) -> np.ndarray:
        peak = float(np.max(np.abs(resc[1:])))
        segs = []
        n_step = int(round(step_s * SR))
        t_s = np.arange(n_step) / SR
        env = np.exp(-t_s / (0.42 * step_s)) * (1.0 - np.exp(-t_s / 0.004))
        for val in resc:
            amp = min(1.0, abs(val) / max(peak, 1e-12))
            if val >= 0:
                # Positive (OS-healthy): bright A4 (440 Hz) panned Left
                tone = (0.75 * np.sin(2.0 * math.pi * 440.0 * t_s)
                        + 0.25 * np.sin(2.0 * math.pi * 880.0 * t_s)) * env * amp
                segs.append(pan_mono(tone, -0.75))
            else:
                # Negative (OS-violating ghost): dark E3 (165 Hz) panned Right
                tone = (0.75 * np.sin(2.0 * math.pi * 165.0 * t_s)
                        + 0.25 * np.sin(2.0 * math.pi * 247.5 * t_s)) * env * amp
                segs.append(pan_mono(tone, +0.75))
        return np.vstack(segs)

    s_real = render_sequence(p2["bell"]["real"]["resc"], step_s=0.105)
    s_bell = render_sequence(p2["bell"]["bubble1"]["resc"], step_s=0.115)
    return np.vstack([fade(s_real, 0.02, 0.04), silence(0.35), fade(s_bell, 0.02, 0.05)])


def synth_m6_ls2_parallax(p3: dict, dur_s: float = 4.6) -> np.ndarray:
    """M6: Ls = 2 at beta = 2.0 — L = Sx=+1 local plaquette (Krein bubble), R = Sx=-1 (pure real, faster)."""
    n = int(round(dur_s * SR))
    t = np.arange(n) / SR
    r_sym, s_sym, _, _ = p3["sym_plaq"]
    r_stg, s_stg, _, _ = p3["stg_plaq"]
    # Map decay rate |s| to envelope decay rate in audio time (scaled so both are clearly heard)
    tau_scale = 0.22
    env_L = np.exp(-abs(s_sym) * tau_scale * t)
    env_R = np.exp(-abs(s_stg) * tau_scale * t)
    # L: Sx=+1 Krein bubble (shimmering complex beat on A3 = 220 Hz + E4 = 330 Hz)
    beat_L = 1.0 + 0.40 * np.sin(2.0 * math.pi * 7.5 * t)
    sig_L = 0.78 * env_L * beat_L * (0.72 * np.sin(2.0 * math.pi * 220.0 * t)
                                     + 0.28 * np.sin(2.0 * math.pi * 330.0 * t))
    # R: Sx=-1 pure real faster decay (pure C#4 = 275 Hz, no Krein beat, decays cleanly ahead of L!)
    sig_R = 0.78 * env_R * (0.85 * np.sin(2.0 * math.pi * 275.0 * t)
                            + 0.15 * np.sin(2.0 * math.pi * 550.0 * t))
    return fade(np.column_stack([sig_L, sig_R]), 0.02, 0.08)


# =============================================================================
# 6. Main Driver
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=== EXPERIMENT 13: THE KREIN KEYHOLE ===")

    p1 = analyze_part1()
    print("\n--- PART I: 2x2 HERMITIAN VS J-SELF-ADJOINT KREIN COLLISION ---")
    print(f"  J-self-adjointness max|J H_- - H_-^dag J| = {p1['jsa_err']:.2e}")
    print(f"  Exact Krein EP at delta=g: ||(H_- - w0 I) v0||/g = {p1['ep_res']:.2e}, |<v0, J v0>| = {p1['ep_jnorm']:.2e}")
    print(f"  Outside bubble (delta=1.4g): real eigs, Krein signatures = [{p1['sigs_out'][0]:+.4f}, {p1['sigs_out'][1]:+.4f}]")
    print(f"    Hermitian ||psi||^2 range = [{p1['norm_p'].min():.12f}, {p1['norm_p'].max():.12f}]")
    print(f"    Krein     ||psi||^2 range = [{p1['norm_m'].min():.6f}, {p1['norm_m'].max():.6f}] (exact (d^2+g^2)/(d^2-g^2)={((1.4**2+1)/(1.4**2-1)):.6f})")
    print(f"    Krein     conserved Q_J err = {np.max(np.abs(p1['qj_m'] - 1.0)):.2e} (expm chk={p1['chk_expm']:.2e})")
    print(f"  Inside bubble (delta=0, null state Q_J=0): 5.0s growth = {math.sqrt(p1['norm_run'][-1]):.2f}x amp ({p1['norm_run'][-1]:.1f}x energy, +{10*math.log10(p1['norm_run'][-1]):.1f} dB)")
    print(f"    Conserved Q_J(t) = |psi1|^2 - |psi2|^2 max|Q_J| = {np.max(np.abs(p1['qj_run'])):.2e} (expm chk={p1['chk_run']:.2e})")

    p2 = analyze_part2()
    print("\n--- PART II: LATTICE KREIN PEARL NECKLACE (Ls=1, L5=1, m=0.7, a5=1.0) ---")
    print(f"  OS-positive 'dw' sweep beta in [0, 2.1]: max |Im(lam/lam_E)| = {p2['dw_max_imag']:.2e} (100% real!)")
    for b in p2["bubbles"]:
        print(f"  {b['label']}: beta in [{b['b_start']:.5f}, {b['b_end']:.5f}] (width={b['b_end']-b['b_start']:.5f}) | "
              f"mid lam/lamE={b['r_mid'].real:+.5f}+/-{abs(b['r_mid'].imag):.5f}j, s={b['s_mid']:+.4f}, "
              f"phi={b['phi_mid']:.4f} rad, half-period={b['half_period']:.2f} steps")
    print("  Direct Euclidean signed correlator (2-harmonic F* = a sin(th) + b sin(2th) orth to DW mode):")
    for tag in ("real", "bubble1"):
        bd = p2["bell"][tag]
        print(f"    {tag:7s} (beta={bd['beta']:.4f}, s={bd['s_neg']:+.4f}, f={np.round(bd['f2'],4)}): signs d=0..24 = {bd['signs']}")

    p3 = analyze_part3_ls2(beta=2.0)
    r_sym, s_sym, c_sym, w_sym = p3["sym_plaq"]
    r_stg, s_stg, c_stg, w_stg = p3["stg_plaq"]
    phi_sym = abs(math.atan2(abs(r_sym.imag), r_sym.real))
    print("\n--- PART III: Ls = 2 SPATIAL-SWAP PARALLAX AT beta = 2.0 (a5 = 1.0) ---")
    print(f"  Sx=+1 local plaq Im(P0+P1): lam/lamE={r_sym.real:+.5f}+/-{abs(r_sym.imag):.5f}j (Krein={c_sym}), s={s_sym:+.4f}, phi={phi_sym:.4f} rad, w={w_sym:.2e}")
    print(f"  Sx=-1 local plaq Im(P0-P1): lam/lamE={r_stg.real:+.5f} (Krein={c_stg}), s={s_stg:+.4f}, w={w_stg:.2e} (faster by {s_sym-s_stg:+.4f})")

    # Assemble 6 stereo movements
    m1 = synth_m1_collision_sweep(p1, dur_s=6.0)
    m2 = synth_m2_disguised_ghost(p1)
    m3 = synth_m3_zero_energy_runaway(p1)
    m4 = synth_m4_krein_necklace(p2, dur_s=7.5)
    m5 = synth_m5_euclidean_bell(p2)
    m6 = synth_m6_ls2_parallax(p3, dur_s=4.6)

    audio = np.vstack([
        silence(0.20),
        m1, silence(0.45),
        m2, silence(0.45),
        m3, silence(0.55),
        m4, silence(0.55),
        m5, silence(0.50),
        m6, silence(0.30),
    ])
    dur = write_wav_stereo(OUT_WAV, audio)
    print(f"\nWrote {OUT_WAV} ({dur:.2f} s, 44.1 kHz stereo, {OUT_WAV.stat().st_size:,} bytes) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
