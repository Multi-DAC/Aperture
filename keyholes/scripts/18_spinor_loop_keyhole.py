"""
Keyhole #18 — The Spinor-Loop Keyhole
(Quaternion Phantoms, the 720-Degree Belt, and the Gnomonic Hypercube)

Three clean geometric/gauge keyholes inside SU(2) -> SO(3) where the local
description lies and only the global loop (or the right projection) tells the truth:

  Part I  (M1-M2) — The Q8 Phantom (Links vs. Loops, Even vs. Odd Torus):
      Put U_x = i sigma_x, U_y = i sigma_y on an L x L periodic torus.
      Locally, the links generate non-Abelian Q8 (centralizer {+-I}), while every
      elementary plaquette is [i sx, i sy] = -I (central!).
      - On even L (L = 4, 6): wrapping loops (i sigma_mu)^L = +I add nothing, so
        the entire holonomy group is {+-I} and ALL of SU(2) (dim K = 3) survives
        as an exact twisted symmetry U_k = diag(h_r^dag k h_r) (||[U_k, H]|| = 0).
        A bare-link observer sees <sigma_z> flop wildly (L), while the gauge-covariant
        twisted spin <h^dag sigma_z h> stays locked at +1.000000 forever (R).
      - On odd L (L = 3, 5): wrapping loops (i sigma_mu)^L = -i sigma_mu resurrect Q8!
        Local links and local plaquettes are 100% unchanged, yet ||[U_k, H]|| jumps
        from 0 to 0.940 and twisted spin shatters in true non-Abelian precession.

  Part II (M3-M4) — The 720-Degree Belt (SU(2) Spinor vs. SO(3) Vector & Flat Twist):
      Put 90-degree rotations U_e = exp(i pi/4 sigma_x) (and R_x(pi/2) in SO(3))
      on every link of an L-site ring, compared against a flat ring (I).
      Mapping energy E -> f(E) = 220 + 55 E Hz puts the flat L=4 ring on a pure
      just-intonation chord A2 (110 Hz) - A3 (220 Hz) - E4 (330 Hz).
      - At L = 4 (4 x 90 = 360 deg): SO(3) sees 360 deg = +I (spec diff 6.7e-16,
        pure A2-A3-E4 chord on L), while SU(2) sees 360 deg = -I (Dirac's belt!),
        wiping out A2, A3, and E4 completely and replacing them with the irrational
        antiperiodic doublet E = +-sqrt(2) (142.22 Hz & 297.78 Hz on R), plus an
        unremovable flat-ring cylinder twist energy E_min(4) = 4(2 - sqrt(2)) = 2.3431.
      - At L = 8 (8 x 90 = 720 deg): both SO(3) and SU(2) return to +I (spec diff
        0.00e+00, E_min(8) = 0), snapping L and R into exact unison!

  Part III (M5-M6) — The Chart Keyhole on S^3 (Hemispherical Wall vs. Gnomonic Cube):
      Travel at unit speed ||q'(t)|| === 1 along a smooth great circle of S^3
      crossing the equator q_0 = 0 at t = pi/2 and 3 pi/2.
      - Hemispherical graph chart q_0 = sqrt(1 - ||x||^2) (L): Jacobian stretch
        1/|cos t| blows up to infinity at the equator, screaming into a fake wall.
      - Gnomonic 4D hypercube partial[-1,1]^4 (R): radial stretch ||r(t)|| = 1/||q(t)||_inf
        stays smoothly bounded inside [1, 2] across the entire circle (hitting 2 at
        the hypercube corners |q_0| = |q_k| and sqrt(3) = 1.7321 right on the equator!).
"""

from pathlib import Path
import numpy as np
from scipy.linalg import eigh, expm
from scipy.io import wavfile

SR = 44100
I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def fade_env(n, sr=SR, attack=0.04, release=0.06):
    env = np.ones(n, dtype=float)
    na = min(int(attack * sr), n // 3)
    nr = min(int(release * sr), n // 3)
    if na > 0:
        env[:na] = 0.5 * (1.0 - np.cos(np.pi * np.arange(na) / na))
    if nr > 0:
        env[-nr:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(nr) / nr))
    return env


def synth_chord(freqs, amps, dur, sr=SR, attack=0.06, release=0.10):
    n = int(round(dur * sr))
    t = np.arange(n, dtype=float) / sr
    y = np.zeros(n, dtype=float)
    for idx, (f, a) in enumerate(zip(freqs, amps)):
        # Subtle warm 2nd harmonic so pure vs irrational intervals beat clearly
        ph = 0.17 * idx
        y += a * (np.sin(2.0 * np.pi * f * t + ph) + 0.14 * np.sin(4.0 * np.pi * f * t + ph))
    return y * fade_env(n, sr, attack, release)


def synth_fm_track(freq_curve, amp_curve=None, sr=SR, attack=0.05, release=0.08):
    n = len(freq_curve)
    phase = 2.0 * np.pi * np.cumsum(freq_curve) / sr
    y = np.sin(phase) + 0.16 * np.sin(2.0 * phase) + 0.05 * np.sin(3.0 * phase)
    if amp_curve is not None:
        y *= amp_curve
    return y * fade_env(n, sr, attack, release)


def build_2d_spinor_H(L, Ux, Uy):
    N = L * L
    H = np.zeros((2 * N, 2 * N), dtype=complex)
    def idx(x, y):
        return (x % L) * L + (y % L)
    for x in range(L):
        for y in range(L):
            i = idx(x, y)
            jx, jy = idx(x + 1, y), idx(x, y + 1)
            H[2*i:2*i+2, 2*jx:2*jx+2] -= Ux
            H[2*jx:2*jx+2, 2*i:2*i+2] -= Ux.conj().T
            H[2*i:2*i+2, 2*jy:2*jy+2] -= Uy
            H[2*jy:2*jy+2, 2*i:2*i+2] -= Uy.conj().T
    return H


def simulate_q8(L, t_grid):
    Ux, Uy = 1j * SX, 1j * SY
    H = build_2d_spinor_H(L, Ux, Uy)
    evals, evecs = eigh(H)

    # Check twisted SU(2) symmetry commutator ||[U_k, H]|| for generic k in SU(2)
    k = expm(1j * (0.37 * SX + 0.51 * SY + 0.29 * SZ))
    N = L * L
    Uk = np.zeros((2 * N, 2 * N), dtype=complex)
    H_paths = []
    for x in range(L):
        for y in range(L):
            h = np.linalg.matrix_power(Ux, x) @ np.linalg.matrix_power(Uy, y)
            H_paths.append(h)
            i = x * L + y
            Uk[2*i:2*i+2, 2*i:2*i+2] = h.conj().T @ k @ h
    comm = float(np.max(np.abs(Uk @ H - H @ Uk)))

    # Build bare and twisted global sigma_z observables
    O_bare = np.zeros((2 * N, 2 * N), dtype=complex)
    O_tw = np.zeros((2 * N, 2 * N), dtype=complex)
    for i, h in enumerate(H_paths):
        O_bare[2*i:2*i+2, 2*i:2*i+2] = SZ
        O_tw[2*i:2*i+2, 2*i:2*i+2] = h.conj().T @ SZ @ h

    # Launch spin-up packet localized at (0, 0)
    psi0 = np.zeros(2 * N, dtype=complex)
    psi0[0] = 1.0
    coeffs = evecs.conj().T @ psi0
    # Vectorized exact time evolution: psi(t) = evecs @ (exp(-i E t) * coeffs)
    phases = np.exp(-1j * np.outer(evals, t_grid)) * coeffs[:, None]
    psi_t = evecs @ phases  # (2N, T)

    sz_bare = np.real(np.sum(psi_t.conj() * (O_bare @ psi_t), axis=0))
    sz_tw = np.real(np.sum(psi_t.conj() * (O_tw @ psi_t), axis=0))
    # Origin return probability |psi_{(0,0)}(t)|^2
    p0 = np.real(np.abs(psi_t[0])**2 + np.abs(psi_t[1])**2)
    uniq, counts = np.unique(np.round(evals, 8), return_counts=True)
    return {
        "L": L, "comm": comm, "evals": evals, "uniq": uniq, "counts": counts,
        "sz_bare": sz_bare, "sz_tw": sz_tw, "p0": p0,
    }


def ring_spectra_and_twist(L):
    U_su2 = expm(1j * (np.pi / 4.0) * SX)
    R_so3 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
    H2 = np.zeros((2 * L, 2 * L), dtype=complex)
    H2_0 = np.zeros((2 * L, 2 * L), dtype=complex)
    H3 = np.zeros((3 * L, 3 * L), dtype=complex)
    H3_0 = np.zeros((3 * L, 3 * L), dtype=complex)
    for x in range(L):
        nx = (x + 1) % L
        H2[2*x:2*x+2, 2*nx:2*nx+2] -= U_su2
        H2[2*nx:2*nx+2, 2*x:2*x+2] -= U_su2.conj().T
        H2_0[2*x:2*x+2, 2*nx:2*nx+2] -= I2
        H2_0[2*nx:2*nx+2, 2*x:2*x+2] -= I2
        H3[3*x:3*x+3, 3*nx:3*nx+3] -= R_so3
        H3[3*nx:3*nx+3, 3*x:3*x+3] -= R_so3.T
        H3_0[3*x:3*x+3, 3*nx:3*nx+3] -= np.eye(3)
        H3_0[3*nx:3*nx+3, 3*x:3*x+3] -= np.eye(3)
    e2, e2_0 = np.sort(eigh(H2, eigvals_only=True)), np.sort(eigh(H2_0, eigvals_only=True))
    e3, e3_0 = np.sort(eigh(H3, eigvals_only=True)), np.sort(eigh(H3_0, eigvals_only=True))

    # Exact cylinder rung-plaquette minimum energy between top ring U_su2 and flat bottom I:
    # Holonomy mismatch around L steps is W_top = (U_su2)^L = (-1)^(L/4) I (for 4|L).
    W_top = np.linalg.matrix_power(U_su2, L)
    hol_tr = float(np.real(np.trace(W_top)) / 2.0)  # -1 for L=4, +1 for L=8
    angle_mismatch = float(np.arccos(np.clip(hol_tr, -1.0, 1.0)))  # pi for L=4, 0 for L=8
    e_twist_analytic = 2.0 * L * (1.0 - np.cos(angle_mismatch / L))

    # Verify numerically via direct SU(2) cooling on L rungs (top fixed to U_su2, bottom fixed to I2)
    rng = np.random.default_rng(18 + L)
    best_e = 1e9
    for _ in range(12):
        V = []
        for _ in range(L):
            q = rng.standard_normal(4); q /= np.linalg.norm(q)
            V.append(q[0]*I2 + 1j*(q[1]*SX + q[2]*SY + q[3]*SZ))
        for _ in range(150):
            for x in range(L):
                xp, xm = (x + 1) % L, (x - 1) % L
                S = U_su2.conj().T @ V[xm] + U_su2 @ V[xp]
                # Project S onto SU(2)
                w00 = S[0, 0] + S[1, 1].conj()
                w01 = S[0, 1] - S[1, 0].conj()
                d = np.sqrt(w00.real**2 + w00.imag**2 + w01.real**2 + w01.imag**2)
                V[x] = np.array([[w00/d, w01/d], [-w01.conj()/d, w00.conj()/d]], dtype=complex)
        e_num = sum(2.0 - float(np.real(np.trace(U_su2 @ V[(x+1)%L] @ V[x].conj().T))) for x in range(L))
        best_e = min(best_e, e_num)

    return {
        "L": L, "e2": e2, "e2_0": e2_0, "e3": e3, "e3_0": e3_0,
        "diff_so3": float(np.max(np.abs(e3 - e3_0))),
        "diff_su2": float(np.max(np.abs(e2 - e2_0))),
        "uniq_su2": np.unique(np.round(e2, 8)),
        "uniq_so3": np.unique(np.round(e3, 8)),
        "hol_tr": hol_tr,
        "e_twist_analytic": e_twist_analytic,
        "e_twist_num": best_e,
    }


def main():
    print("=" * 78)
    print("KEYHOLE #18 — THE SPINOR-LOOP KEYHOLE")
    print("=" * 78)

    # -----------------------------------------------------------------------
    # PART I: Q8 Phantom on L = 4 (even) vs L = 3 (odd)
    # -----------------------------------------------------------------------
    t_sim = np.linspace(0.0, 18.0, int(round(6.5 * SR)), endpoint=False)
    q8_4 = simulate_q8(4, t_sim)
    q8_3 = simulate_q8(3, t_sim)
    q8_5 = simulate_q8(5, np.linspace(0.0, 18.0, 400))
    q8_6 = simulate_q8(6, np.linspace(0.0, 18.0, 400))

    print("\n[Part I] Q8 links (U_x = i sigma_x, U_y = i sigma_y; every plaquette = -I):")
    for r in (q8_3, q8_4, q8_5, q8_6):
        dev_tw = float(np.max(np.abs(r["sz_tw"] - 1.0)))
        span_bare = float(np.max(r["sz_bare"]) - np.min(r["sz_bare"]))
        print(f"  L={r['L']} ({'even' if r['L']%2==0 else 'odd '}): "
              f"||[U_k, H]||={r['comm']:.2e} | max|sz_tw - 1|={dev_tw:.2e} "
              f"(min={np.min(r['sz_tw']):+.4f}) | bare span={span_bare:.4f} "
              f"| distinct_eigs={len(r['uniq'])} (min_mult={r['counts'].min()})")

    # -----------------------------------------------------------------------
    # PART II: 720-degree belt on L = 4 (360 deg) vs L = 8 (720 deg)
    # -----------------------------------------------------------------------
    r4 = ring_spectra_and_twist(4)
    r8 = ring_spectra_and_twist(8)
    print("\n[Part II] 90-deg/step ring (SU(2) spinor vs SO(3) vector) & cylinder twist:")
    for r in (r4, r8):
        f_su2 = 220.0 + 55.0 * r["uniq_su2"]
        f_so3 = 220.0 + 55.0 * r["uniq_so3"]
        print(f"  L={r['L']} ({90*r['L']} deg, (1/2)Tr W_top={r['hol_tr']:+.0f}): "
              f"SO(3) diff={r['diff_so3']:.2e} | SU(2) diff={r['diff_su2']:.6f} | "
              f"E_twist_num={r['e_twist_num']:.8f} (exact={r['e_twist_analytic']:.8f}, "
              f"err={abs(r['e_twist_num']-r['e_twist_analytic']):.2e})")
        print(f"       SO(3) freqs (Hz): {[round(float(x), 2) for x in f_so3]}")
        print(f"       SU(2) freqs (Hz): {[round(float(x), 2) for x in f_su2]}")

    # -----------------------------------------------------------------------
    # PART III: S^3 Geodesic — Hemispherical Chart vs Gnomonic 4D Hypercube
    # -----------------------------------------------------------------------
    dur_m5 = 7.0
    n_m5 = int(round(dur_m5 * SR))
    t_geo = np.linspace(0.0, 2.0 * np.pi, n_m5, endpoint=False)
    q_geo = np.column_stack([
        np.cos(t_geo),
        np.sin(t_geo) / np.sqrt(3.0),
        np.sin(t_geo) / np.sqrt(3.0),
        np.sin(t_geo) / np.sqrt(3.0),
    ])
    # Exact unit speed check: ||dq/dt|| === 1
    dq_geo = np.column_stack([
        -np.sin(t_geo),
        np.cos(t_geo) / np.sqrt(3.0),
        np.cos(t_geo) / np.sqrt(3.0),
        np.cos(t_geo) / np.sqrt(3.0),
    ])
    speed_err = float(np.max(np.abs(np.linalg.norm(dq_geo, axis=1) - 1.0)))
    hemi_stretch_raw = 1.0 / np.maximum(np.abs(q_geo[:, 0]), 1e-6)
    gnom_stretch = 1.0 / np.max(np.abs(q_geo), axis=1)
    eq_stretch = float(gnom_stretch[n_m5 // 4])
    print("\n[Part III] Unit-speed S^3 great circle (hemispherical vs gnomonic 4D cube):")
    print(f"  max |||q'(t)|| - 1| = {speed_err:.2e}")
    print(f"  Hemispherical stretch 1/|q_0(t)|: min={np.min(hemi_stretch_raw):.4f}, "
          f"max(grid)={np.max(hemi_stretch_raw):.1f} (diverges to +inf at t=pi/2, 3pi/2)")
    print(f"  Gnomonic cube stretch 1/||q||_inf: min={np.min(gnom_stretch):.4f}, "
          f"max={np.max(gnom_stretch):.6f} (at 4D corners t=pi/3,2pi/3,...), "
          f"equator(t=pi/2)={eq_stretch:.6f} (exact sqrt(3)={np.sqrt(3.0):.6f})")

    # -----------------------------------------------------------------------
    # AUDIO RENDERING (6 Movements, 44.1 kHz Stereo)
    # -----------------------------------------------------------------------
    gap = np.zeros((int(0.45 * SR), 2), dtype=float)
    segs = []

    # M1 (6.5s): Q8 on L=4 even torus — L = bare <sz> (wobbling), R = twisted <sz> (dead flat +1.000000)
    f_m1_L = 440.0 * (2.0 ** (0.35 * (q8_4["sz_bare"] - 1.0)))
    f_m1_R = 440.0 * (2.0 ** (0.35 * (q8_4["sz_tw"] - 1.0)))
    amp_m1 = 0.72 + 0.22 * np.sqrt(np.clip(q8_4["p0"], 0.0, 1.0))
    m1_L = synth_fm_track(f_m1_L, amp_m1)
    m1_R = synth_fm_track(f_m1_R, np.full_like(amp_m1, 0.80))
    segs.append(np.column_stack([m1_L, m1_R]))

    # M2 (6.5s): Exact same Q8 links & -I plaquettes — L = L=4 even (frozen +1), R = L=3 odd (Q8 wakes up!)
    f_m2_L = 440.0 * (2.0 ** (0.40 * (q8_4["sz_tw"] - 1.0)))
    f_m2_R = 440.0 * (2.0 ** (0.40 * (q8_3["sz_tw"] - 1.0)))
    # Add soft underlying harmonic bed of the distinct L=4 vs L=3 lattice spectra
    bed_4 = synth_chord(220.0 + 55.0 * q8_4["uniq"], np.full(len(q8_4["uniq"]), 0.14), 6.5)
    bed_3 = synth_chord(220.0 + 55.0 * q8_3["uniq"], np.full(len(q8_3["uniq"]), 0.14), 6.5)
    m2_L = 0.65 * synth_fm_track(f_m2_L, np.full_like(f_m2_L, 0.85)) + bed_4
    m2_R = 0.65 * synth_fm_track(f_m2_R, 0.70 + 0.25 * np.abs(q8_3["sz_tw"])) + bed_3
    segs.append(np.column_stack([m2_L, m2_R]))

    # M3 (5.8s): L=4 (360-degree turn) — L = SO(3) vector (pure A2-A3-E4), R = SU(2) spinor (irrational +-sqrt(2))
    dur_m3 = 5.8
    f_so3_4 = 220.0 + 55.0 * r4["uniq_so3"]
    f_su2_4 = 220.0 + 55.0 * r4["uniq_su2"]
    m3_L = synth_chord(f_so3_4, np.array([0.42, 0.45, 0.36]), dur_m3)
    m3_R = synth_chord(f_su2_4, np.array([0.52, 0.52]), dur_m3)
    # Slow breathing amplitude envelope to let the ear compare both chords cleanly
    t_m3 = np.arange(len(m3_L), dtype=float) / SR
    m3_L *= (0.85 + 0.15 * np.sin(2.0 * np.pi * 0.5 * t_m3))
    m3_R *= (0.85 - 0.15 * np.sin(2.0 * np.pi * 0.5 * t_m3))
    segs.append(np.column_stack([m3_L, m3_R]))

    # M4 (5.8s): L=8 (720-degree double turn) — L = SO(3), R = SU(2): exact unison!
    dur_m4 = 5.8
    f_so3_8 = 220.0 + 55.0 * r8["uniq_so3"]
    f_su2_8 = 220.0 + 55.0 * r8["uniq_su2"]
    amps_8 = np.array([0.34, 0.22, 0.36, 0.22, 0.30])
    m4_L = synth_chord(f_so3_8, amps_8, dur_m4)
    m4_R = synth_chord(f_su2_8, amps_8, dur_m4)
    segs.append(np.column_stack([m4_L, m4_R]))

    # M5 (7.0s): S^3 Geodesic — L = Hemispherical chart (wall scream at pi/2, 3pi/2), R = Gnomonic cube (smooth!)
    # Smoothly cap hemispherical stretch at 8x (3 octaves, 1760 Hz) so it shrieks clearly without aliasing
    hemi_capped = np.minimum(hemi_stretch_raw, 8.0)
    f_m5_L = 220.0 * hemi_capped
    f_m5_R = 220.0 * gnom_stretch
    amp_m5_L = 0.55 + 0.40 * np.clip((hemi_capped - 1.0) / 7.0, 0.0, 1.0)
    amp_m5_R = np.full(n_m5, 0.65, dtype=float)
    m5_L = synth_fm_track(f_m5_L, amp_m5_L)
    m5_R = synth_fm_track(f_m5_R, amp_m5_R)
    # Soft harmonic bell ping on R at exact gnomonic face seams (|q_0| = |q_k| -> tan(t) = +-sqrt(3), t = pi/3, 2pi/3, 4pi/3, 5pi/3)
    seam_angles = [np.pi / 3.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0, 5.0 * np.pi / 3.0]
    ping_len = int(0.18 * SR)
    tp = np.arange(ping_len, dtype=float) / SR
    ping = 0.22 * np.exp(-tp / 0.04) * np.sin(2.0 * np.pi * 880.0 * tp)
    for ang in seam_angles:
        idx0 = int(round((ang / (2.0 * np.pi)) * n_m5))
        end = min(idx0 + ping_len, n_m5)
        m5_R[idx0:end] += ping[:end - idx0]
    segs.append(np.column_stack([m5_L, m5_R]))

    # M6 (4.2s): Calm resolution — pure A2-A3-E4-A4 open unison chord
    dur_m6 = 4.2
    coda = synth_chord([110.0, 220.0, 330.0, 440.0], [0.30, 0.36, 0.26, 0.22], dur_m6, attack=0.15, release=0.80)
    segs.append(np.column_stack([coda, coda]))

    audio = segs[0]
    for s in segs[1:]:
        audio = np.vstack([audio, gap, s])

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
    print(f"  Peak = {20*np.log10(np.max(np.abs(pcm))/32767.0):.2f} dBFS | "
          f"RMS L = {20*np.log10(rms_L):.2f} dBFS, R = {20*np.log10(rms_R):.2f} dBFS")


if __name__ == "__main__":
    main()
