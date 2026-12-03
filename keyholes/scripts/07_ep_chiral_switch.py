"""Experiment 07: Exceptional Point Monodromy & Chiral Mode Switching.

Explores a non-Hermitian two-mode resonator driven along closed loops around an
Exceptional Point (EP), contrasting the STATIC EIGENVALUE KEYHOLE against the
TRUE DYNAMICAL EVOLUTION:

  H(theta) = [[ delta(theta)/2 - i*gamma(theta)/2,   g ],
              [ g,  -delta(theta)/2 + i*gamma(theta)/2 ]]

with g = 1, delta(theta) = r_d * sin(theta), gamma(theta) = 2*g*(1 - cos(theta)).
At theta = 0 (mod 2*pi), delta = gamma = 0 so H(0) = g * sigma_x is EXACTLY
HERMITIAN with orthonormal eigenmodes:
  |-> = (1, -1)^T / sqrt(2)   (lambda = -g  -> A3,  220 Hz, Left)
  |+> = (1, +1)^T / sqrt(2)   (lambda = +g  -> E4,  330 Hz, Right)
At theta = pi (PT-broken side, gamma = 4g > 2g), both frequencies coalesce onto
Re(lambda) = 0 -> C#4 (275 Hz, Center, completing a just 4:5:6 A-major triad)
while one instantaneous branch has gain (Im lambda > 0) and the other has loss.

The keyhole / null space:
  - Instantaneous spectrum {lambda_+(theta), lambda_-(theta)} predicts SYMMETRIC
    mode swapping (|-> <-> |+>) around the EP in EITHER loop direction (requiring
    2 loops, 4*pi, to return each frequency and 4 loops, 8*pi, to restore the
    exact eigenvector sign, since parallel transport around 2 loops flips sign
    by pi: <R(0)|R(4*pi)> = -1).
  - Reversing the loop (CCW vs CW) leaves the unordered instantaneous spectrum
    100% mirror-identical at every instant t (max diff = 0.00e+00).
  - Yet the TRUE DYNAMICAL ODE  d(psi)/dt = -i H(theta(t)) psi  breaks
    adiabaticity on the lossy branch! Regardless of which eigenmode you start
    in, CCW ALWAYS exits in one fixed mode and CW ALWAYS exits in the opposite
    mode—an asymmetric chiral mode switch completely invisible to the static
    eigenvalue keyhole.

Movements rendered to 07_ep_chiral_switch.wav:
  1. Trivial Loop (no EP enclosed): |-> returns to |->, |+> returns to |+>.
  2. Static Braid (2 loops around EP, 0 -> 4*pi): frequency Mobius swap
     A3 -> C#4 -> E4 -> C#4 -> A3 (taking 2 loops to come home).
  3. Dynamical ODE, CCW (0 -> +2*pi): starting in |-> AND starting in |+>
     BOTH converge to the same chiral output mode!
  4. Dynamical ODE, CW (0 -> -2*pi): starting in |-> AND starting in |+>
     BOTH converge to the OPPOSITE chiral output mode!
  5. Stereo Chiral Mirror: identical starting state (equal A3+E4 chord) and
     mirror-identical instantaneous spectra, with L = CCW and R = CW splitting
     purely by loop orientation into a clean stereo fifth (E4 vs A3).
"""
from __future__ import annotations

import math
import os
import wave
import numpy as np
from scipy.integrate import solve_ivp


SAMPLE_RATE = 44100
G = 1.0
F_CENTER = 275.0   # C#4 (coalescence frequency at Re(lambda) = 0)
F_SPAN = 55.0      # lambda = -g -> 220 Hz (A3), lambda = +g -> 330 Hz (E4)


def loop_params(theta: float, kind: str = "ep", r_d: float = 0.9, r_g: float = 2.0) -> tuple[float, float]:
    """Return (delta, gamma) along a closed loop starting/ending at (0, 0).

    - 'ep':      gamma = r_g*(1 - cos(theta)), delta = r_d*sin(theta).
                 With r_g = 2.0, centered on the single EP at (0, +2g).
    - 'trivial': gamma = 0.22*(1 - cos(theta)), delta = 0.60*sin(theta).
                 Stays strictly below gamma_EP = 2g (winding number = 0) and
                 inside the weak-non-Hermiticity adiabatic regime.
    """
    if kind == "ep":
        return r_d * math.sin(theta), r_g * (1.0 - math.cos(theta))
    elif kind == "trivial":
        return 0.60 * math.sin(theta), 0.22 * (1.0 - math.cos(theta))
    raise ValueError(kind)


def H_matrix(delta: float, gamma: float) -> np.ndarray:
    a = 0.5 * delta - 0.5j * gamma
    return np.array([[a, G], [G, -a]], dtype=np.complex128)


def continuous_eigenbranches(thetas: np.ndarray, kind: str = "ep") -> tuple[np.ndarray, np.ndarray]:
    """Analytically continue the two eigenpairs (lam_1, lam_2) & biorthogonal
    normalized right eigenvectors (R_1, R_2) smoothly along `thetas`,
    starting at theta=0 with branch 0 = |-> (lam = -g) and branch 1 = |+> (lam = +g).

    Uses parallel-transport gauge <L_j(theta) | dR_j/dtheta> = 0 (via small-step
    biorthogonal overlap normalization) so the geometric pi-phase after 2 loops
    is tracked cleanly without arbitrary branch-cut jumps!
    """
    n = len(thetas)
    lams = np.zeros((n, 2), dtype=np.complex128)
    vecs = np.zeros((n, 2, 2), dtype=np.complex128)  # [step, mode, component]

    # Exact Hermitian start at theta = 0
    lams[0, 0] = -G + 0j
    lams[0, 1] = +G + 0j
    vecs[0, 0] = np.array([1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0)
    vecs[0, 1] = np.array([1.0, +1.0], dtype=np.complex128) / math.sqrt(2.0)

    for k in range(1, n):
        d, gm = loop_params(float(thetas[k]), kind=kind)
        a = 0.5 * d - 0.5j * gm
        s = a * a + G * G
        root = np.sqrt(s)
        cand = np.array([-root, +root], dtype=np.complex128)
        # Match continuously to previous step's eigenvalues
        if abs(cand[0] - lams[k - 1, 0]) + abs(cand[1] - lams[k - 1, 1]) > \
           abs(cand[1] - lams[k - 1, 0]) + abs(cand[0] - lams[k - 1, 1]):
            cand = cand[::-1]
        lams[k] = cand

        for j in range(2):
            lam = lams[k, j]
            # Right eigenvector of complex-symmetric H = [[a, g], [g, -a]]:
            # choose numerically larger row to avoid cancellation near lam == a
            v1 = np.array([G, lam - a], dtype=np.complex128)
            v2 = np.array([lam + a, G], dtype=np.complex128)
            v = v1 if np.vdot(v1, v1).real >= np.vdot(v2, v2).real else v2
            # Normalize in biorthogonal (c-product) norm: v^T v = 1!
            # Since H = H^T, left eigenvector is L = R^T, and parallel transport
            # along a smooth loop with R^T R = 1 uniquely fixes the sign up to +-1!
            c_norm = np.sqrt(v[0] * v[0] + v[1] * v[1])
            v = v / c_norm
            # Pick sign smoothly by matching Euclidean overlap with previous step
            if np.vdot(vecs[k - 1, j], v).real < 0.0:
                v = -v
            vecs[k, j] = v

    return lams, vecs


def evolve_ode(
    psi0: np.ndarray,
    T_loop: float,
    direction: int = +1,
    kind: str = "ep",
    n_eval: int = 2000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate normalized non-Hermitian Schrodinger flow along a closed loop.

    Instead of letting ||psi|| overflow exponentially on the gain branch, we
    integrate the exact projective (unit-norm) Schrodinger equation:
        d(psi)/dt = -i H(t) psi - Re(<psi | -i H(t) | psi>) psi
    which preserves ||psi(t)|| = 1 identically and yields the EXACT same ray
    in CP^1 (exact relative mode amplitudes and phases) as d(psi)/dt = -i H psi!
    """
    t_eval = np.linspace(0.0, T_loop, n_eval)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        psi = y[:2] + 1j * y[2:]
        theta = direction * 2.0 * math.pi * (t / T_loop)
        d, gm = loop_params(theta, kind=kind)
        H = H_matrix(d, gm)
        dpsi = -1j * (H @ psi)
        # Projective renormalization term keeps ||psi|| == 1 without altering ray
        norm2 = float(np.vdot(psi, psi).real)
        proj = float(np.vdot(psi, dpsi).real) / norm2
        dpsi = dpsi - proj * psi
        return np.concatenate([dpsi.real, dpsi.imag])

    y0 = np.concatenate([psi0.real, psi0.imag])
    sol = solve_ivp(rhs, (0.0, T_loop), y0, t_eval=t_eval, method="DOP853", rtol=1e-11, atol=1e-13)
    assert sol.success, sol.message
    psis = sol.y[:2].T + 1j * sol.y[2:].T
    psis /= np.linalg.norm(psis, axis=1, keepdims=True)
    thetas = direction * 2.0 * math.pi * (t_eval / T_loop)
    return t_eval, thetas, psis


def biorthogonal_weights(psis: np.ndarray, vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose psi(t) = c_0 R_0 + c_1 R_1 using exact c-product R_j^T R_k = delta_jk.

    Returns (w0, w1) Euclidean-weighted mode magnitudes normalized so w0^2 + w1^2 = 1.
    """
    # Since R_j^T R_k = delta_jk (c-orthonormal), c_j = R_j^T psi (no conjugation!)
    c0 = np.sum(vecs[:, 0, :] * psis, axis=1)
    c1 = np.sum(vecs[:, 1, :] * psis, axis=1)
    # Weight by Euclidean norm of each instantaneous eigenvector so amplitudes
    # represent physical energy share in each instantaneous eigenmode
    a0 = np.abs(c0) * np.linalg.norm(vecs[:, 0, :], axis=1)
    a1 = np.abs(c1) * np.linalg.norm(vecs[:, 1, :], axis=1)
    denom = np.sqrt(a0 * a0 + a1 * a1) + 1e-30
    return a0 / denom, a1 / denom


def synth_two_branch_stereo(
    duration_s: float,
    f0_curve: np.ndarray,
    f1_curve: np.ndarray,
    w0_curve: np.ndarray,
    w1_curve: np.ndarray,
    lead_in_s: float = 0.25,
    hold_out_s: float = 0.45,
) -> np.ndarray:
    """Render two continuous eigenbranches in stereo with warm harmonic timbre.

    Pan follows instantaneous pitch smoothly:
      A3 (220 Hz) -> Left (-0.82), C#4 (275 Hz) -> Center (0.0), E4 (330 Hz) -> Right (+0.82).
    """
    n_in = int(round(lead_in_s * SAMPLE_RATE))
    n_mid = int(round(duration_s * SAMPLE_RATE))
    n_out = int(round(hold_out_s * SAMPLE_RATE))
    n_tot = n_in + n_mid + n_out

    idx_src = np.linspace(0.0, 1.0, len(f0_curve))
    idx_mid = np.linspace(0.0, 1.0, n_mid)

    def pad_hold(arr: np.ndarray) -> np.ndarray:
        mid = np.interp(idx_mid, idx_src, arr)
        return np.concatenate([np.full(n_in, mid[0]), mid, np.full(n_out, mid[-1])])

    f0 = pad_hold(f0_curve)
    f1 = pad_hold(f1_curve)
    w0 = pad_hold(w0_curve)
    w1 = pad_hold(w1_curve)

    ph0 = 2.0 * math.pi * np.cumsum(f0) / SAMPLE_RATE
    ph1 = 2.0 * math.pi * np.cumsum(f1) / SAMPLE_RATE

    # Warm bowed-resonator timbre (fundamental + gentle 2nd & 3rd partials)
    def timbre(ph: np.ndarray) -> np.ndarray:
        return 0.72 * np.sin(ph) + 0.20 * np.sin(2.0 * ph + 0.3) + 0.08 * np.sin(3.0 * ph + 0.7)

    s0 = w0 * timbre(ph0)
    s1 = w1 * timbre(ph1)

    # Constant-power stereo pan mapped from normalized frequency u in [-1, 1]
    def pan_gains(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = np.clip((f - F_CENTER) / F_SPAN, -1.0, 1.0) * 0.82
        ang = 0.25 * math.pi * (u + 1.0)
        return np.cos(ang), np.sin(ang)

    g0L, g0R = pan_gains(f0)
    g1L, g1R = pan_gains(f1)

    L = g0L * s0 + g1L * s1
    R = g0R * s0 + g1R * s1

    # Smooth 35 ms fade-in / fade-out envelope
    env = np.ones(n_tot, dtype=np.float64)
    n_fade = int(round(0.035 * SAMPLE_RATE))
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_fade)))
    env[:n_fade] = ramp
    env[-n_fade:] = ramp[::-1]

    return np.column_stack([L * env, R * env])


def synth_chime_marker(freq_hz: float = 550.0, dur_s: float = 0.22) -> np.ndarray:
    """Tiny soft C#5 bell cue separating movements."""
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    env = (1.0 - np.exp(-t / 0.004)) * np.exp(-t / 0.055)
    sig = 0.22 * env * (np.sin(2.0 * math.pi * freq_hz * t) + 0.25 * np.sin(4.0 * math.pi * freq_hz * t))
    return np.column_stack([sig, sig])


def silence(dur_s: float) -> np.ndarray:
    return np.zeros((int(round(dur_s * SAMPLE_RATE)), 2), dtype=np.float64)


def write_stereo_wav(path: str, stereo: np.ndarray) -> None:
    peak = float(np.max(np.abs(stereo))) + 1e-12
    norm = 0.88 * stereo / peak
    pcm = np.clip(np.round(norm * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    psi_minus = np.array([1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0)  # A3 (-g)
    psi_plus = np.array([1.0, +1.0], dtype=np.complex128) / math.sqrt(2.0)   # E4 (+g)
    psi_chord = (psi_minus + psi_plus) / math.sqrt(2.0)                      # equal A3 + E4

    T_LOOP = 24.0  # slow dimensionless loop time -> deep inside chiral switching regime

    print("=== EXPERIMENT 07: EXCEPTIONAL POINT MONODROMY & CHIRAL MODE SWITCHING ===")

    # -------------------------------------------------------------------------
    # 1. Static Eigenvalue & Monodromy Verification (0 -> 4*pi around EP)
    # -------------------------------------------------------------------------
    th_2loop = np.linspace(0.0, 4.0 * math.pi, 4001)
    lams_2, vecs_2 = continuous_eigenbranches(th_2loop, kind="ep")
    idx_1loop = 2000  # theta = 2*pi
    idx_2loop = 4000  # theta = 4*pi

    print("\n[1] STATIC EIGENVALUE KEYHOLE (2 closed loops around EP, 0 -> 4*pi):")
    print(f"  Start (0):     lam0 = {lams_2[0,0].real:+.6f}, lam1 = {lams_2[0,1].real:+.6f}")
    print(f"  After 1 loop:  lam0 = {lams_2[idx_1loop,0].real:+.6f}, lam1 = {lams_2[idx_1loop,1].real:+.6f}  (SWAPPED!)")
    print(f"  After 2 loops: lam0 = {lams_2[idx_2loop,0].real:+.6f}, lam1 = {lams_2[idx_2loop,1].real:+.6f}  (eigenvalues return)")
    ov_1 = np.vdot(vecs_2[0, 0], vecs_2[idx_1loop, 1])  # branch 0 at 0 vs branch 1 at 2pi
    ov_2_0 = np.vdot(vecs_2[0, 0], vecs_2[idx_2loop, 0])
    ov_2_1 = np.vdot(vecs_2[0, 1], vecs_2[idx_2loop, 1])
    print(f"  Parallel-transport overlap after 2 loops (4*pi):")
    print(f"    <R_-(0) | R_-(4*pi)> = {ov_2_0.real:+.12f} {ov_2_0.imag:+.2e}i  (exact geometric pi flip!)")
    print(f"    <R_+(0) | R_+(4*pi)> = {ov_2_1.real:+.12f} {ov_2_1.imag:+.2e}i  (4 loops = 8*pi to restore sign)")

    # Verify CCW vs CW instantaneous unordered spectrum identity
    th_ccw = np.linspace(0.0, +2.0 * math.pi, 2001)
    th_cw = np.linspace(0.0, -2.0 * math.pi, 2001)
    lams_ccw, vecs_ccw = continuous_eigenbranches(th_ccw, kind="ep")
    lams_cw, vecs_cw = continuous_eigenbranches(th_cw, kind="ep")
    # Compare unordered spectra at each t via sum of squared distances of sorted eigenvalues
    spec_diff = 0.0
    for k in range(len(th_ccw)):
        # Under theta -> -theta: delta -> -delta, gamma unchanged => a -> -conj(a)
        # => s = a^2 + g^2 -> conj(a)^2 + g^2 = conj(s) => Re(lambda) identical, Im(lambda) flips sign?
        # Check exact complex spectrum difference vs Re(lambda) difference!
        s_ccw = np.sort_complex(lams_ccw[k])
        s_cw_conj = np.sort_complex(np.conj(lams_cw[k]))
        spec_diff = max(spec_diff, float(np.max(np.abs(s_ccw - s_cw_conj))))
    re_diff = max(
        float(np.max(np.abs(np.sort(lams_ccw[k].real) - np.sort(lams_cw[k].real))))
        for k in range(len(th_ccw))
    )
    im_diff = max(
        float(np.max(np.abs(np.sort(lams_ccw[k].imag) - np.sort(lams_cw[k].imag))))
        for k in range(len(th_ccw))
    )
    print(f"  Instantaneous spectrum CCW vs CW (unordered at every t):")
    print(f"    max |Re(lam)_CCW - Re(lam)_CW| = {re_diff:.3e}  (identical pitch trajectories)")
    print(f"    max |Im(lam)_CCW - Im(lam)_CW| = {im_diff:.3e}  (identical gain/loss magnitudes)")
    print(f"    max |lam_CCW - conj(lam_CW)|   = {spec_diff:.3e}")

    # -------------------------------------------------------------------------
    # 2. Dynamical ODE Runs (Trivial, CCW, CW)
    # -------------------------------------------------------------------------
    print(f"\n[2] DYNAMICAL ODE EVOLUTION (T_loop = {T_LOOP:.1f} s, DOP853 rtol=1e-11):")
    results = {}
    for label, kind, direction, name_init, psi0 in [
        ("triv_minus", "trivial", +1, "|-> (A3)", psi_minus),
        ("triv_plus",  "trivial", +1, "|+> (E4)", psi_plus),
        ("ccw_minus",  "ep",      +1, "|-> (A3)", psi_minus),
        ("ccw_plus",   "ep",      +1, "|+> (E4)", psi_plus),
        ("cw_minus",   "ep",      -1, "|-> (A3)", psi_minus),
        ("cw_plus",    "ep",      -1, "|+> (E4)", psi_plus),
        ("ccw_chord",  "ep",      +1, "chord",    psi_chord),
        ("cw_chord",   "ep",      -1, "chord",    psi_chord),
    ]:
        t_ev, th_ev, psis = evolve_ode(psi0, T_LOOP, direction=direction, kind=kind, n_eval=2001)
        lams, vecs = continuous_eigenbranches(th_ev, kind=kind)
        w0, w1 = biorthogonal_weights(psis, vecs)
        # Exact final populations in Hermitian basis {|->, |+>} at theta = 0 (mod 2*pi)
        p_minus = float(abs(np.vdot(psi_minus, psis[-1])) ** 2)
        p_plus = float(abs(np.vdot(psi_plus, psis[-1])) ** 2)
        results[label] = (t_ev, lams, w0, w1, p_minus, p_plus)
        print(f"  {label:11s} [{kind:7s}, dir={direction:+d}, start={name_init:8s}] -> final P(|-> A3) = {p_minus:.6f}, P(|+> E4) = {p_plus:.6f}")

    mem_ccw = abs(results["ccw_minus"][5] - results["ccw_plus"][5])
    mem_cw = abs(results["cw_minus"][4] - results["cw_plus"][4])
    print(f"  Initial-state erasure: |P_+(CCW, |->) - P_+(CCW, |+>)| = {mem_ccw:.3e}")
    print(f"                         |P_-(CW,  |->) - P_-(CW,  |+>)| = {mem_cw:.3e}")

    # -------------------------------------------------------------------------
    # 3. Synthesize 5-Movement Stereo Audio Etude
    # -------------------------------------------------------------------------
    def freq_of(lam_col: np.ndarray) -> np.ndarray:
        return F_CENTER + F_SPAN * (lam_col.real / G)

    # Movement 1: Trivial loop (A3 -> A3, then E4 -> E4)
    _, l_tm, w0_tm, w1_tm, _, _ = results["triv_minus"]
    _, l_tp, w0_tp, w1_tp, _, _ = results["triv_plus"]
    m1a = synth_two_branch_stereo(2.4, freq_of(l_tm[:, 0]), freq_of(l_tm[:, 1]), w0_tm, w1_tm, 0.2, 0.35)
    m1b = synth_two_branch_stereo(2.4, freq_of(l_tp[:, 0]), freq_of(l_tp[:, 1]), w0_tp, w1_tp, 0.2, 0.35)

    # Movement 2: Static Eigenvalue Braid (2 loops around EP: A3 -> C#4 -> E4 -> C#4 -> A3)
    # Track branch 0 loudly (1.0) with faint ghost of partner branch 1 (0.28) so you hear the braid cross!
    m2 = synth_two_branch_stereo(
        5.2,
        freq_of(lams_2[:, 0]),
        freq_of(lams_2[:, 1]),
        np.full(len(th_2loop), 0.96),
        np.full(len(th_2loop), 0.28),
        0.30,
        0.45,
    )

    # Movement 3: Dynamical CCW (start A3 -> exits chiral target; start E4 -> ALSO exits SAME target!)
    _, l_cm, w0_cm, w1_cm, _, _ = results["ccw_minus"]
    _, l_cp, w0_cp, w1_cp, _, _ = results["ccw_plus"]
    m3a = synth_two_branch_stereo(3.2, freq_of(l_cm[:, 0]), freq_of(l_cm[:, 1]), w0_cm, w1_cm, 0.25, 0.50)
    m3b = synth_two_branch_stereo(3.2, freq_of(l_cp[:, 0]), freq_of(l_cp[:, 1]), w0_cp, w1_cp, 0.25, 0.50)

    # Movement 4: Dynamical CW (start E4 -> exits opposite target; start A3 -> ALSO exits opposite target!)
    _, l_wp, w0_wp, w1_wp, _, _ = results["cw_plus"]
    _, l_wm, w0_wm, w1_wm, _, _ = results["cw_minus"]
    m4a = synth_two_branch_stereo(3.2, freq_of(l_wp[:, 0]), freq_of(l_wp[:, 1]), w0_wp, w1_wp, 0.25, 0.50)
    m4b = synth_two_branch_stereo(3.2, freq_of(l_wm[:, 0]), freq_of(l_wm[:, 1]), w0_wm, w1_wm, 0.25, 0.50)

    # Movement 5: Stereo Chiral Mirror (L = CCW from equal chord, R = CW from equal chord)
    _, l_cc, w0_cc, w1_cc, _, _ = results["ccw_chord"]
    _, l_wc, w0_wc, w1_wc, _, _ = results["cw_chord"]
    mono_ccw = synth_two_branch_stereo(3.8, freq_of(l_cc[:, 0]), freq_of(l_cc[:, 1]), w0_cc, w1_cc, 0.35, 0.85)
    mono_cw = synth_two_branch_stereo(3.8, freq_of(l_wc[:, 0]), freq_of(l_wc[:, 1]), w0_wc, w1_wc, 0.35, 0.85)
    # Collapse each dynamical evolution to mono and place CCW strictly in L, CW strictly in R
    m5 = np.column_stack([
        0.5 * (mono_ccw[:, 0] + mono_ccw[:, 1]),
        0.5 * (mono_cw[:, 0] + mono_cw[:, 1]),
    ])

    cue = synth_chime_marker()
    track = np.vstack([
        silence(0.25),
        m1a, silence(0.20), m1b,
        silence(0.35), cue, silence(0.30),
        m2,
        silence(0.35), cue, silence(0.30),
        m3a, silence(0.22), m3b,
        silence(0.35), cue, silence(0.30),
        m4a, silence(0.22), m4b,
        silence(0.35), cue, silence(0.30),
        m5,
        silence(0.45),
    ])

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "07_ep_chiral_switch.wav")
    write_stereo_wav(out_path, track)
    print(f"\nWrote {out_path} ({len(track) / SAMPLE_RATE:.2f} s, 44.1 kHz 16-bit stereo).")


if __name__ == "__main__":
    main()
