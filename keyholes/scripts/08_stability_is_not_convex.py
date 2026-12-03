"""Experiment 08: Stability Is Not Convex (The Frozen-Instant Keyhole).

Explores how the FROZEN-INSTANT and TIME-AVERAGE keyholes fail in BOTH
directions for switched linear systems dx/dt = A(t) x because matrix
exponentials do not commute (exp(tau*A2) exp(tau*A1) != exp(tau*(A1 + A2))):

  PART I — STABLE + STABLE = EXPLOSION (Switched Hurwitz Paradox, f0 = 220 Hz)
    Two 2x2 matrices A1 and A2 (a 90-degree rotation of A1) with:
      - Identical strictly Hurwitz eigenvalues: -alpha +/- i*omega (-1.60 +/- i*2pi*220)
      - Nearly normal eigenvectors: cond(V) = sqrt(beta/gamma) = 1.00339 (< 0.34% from normal!)
      - ENTIRE convex hull (1-p)*A1 + p*A2 (p in [0, 1]) has Re(lambda) == -1.600 s^-1
      - Time average A_bar = (A1 + A2)/2 is strictly NORMAL with Re(lambda) == -1.600 s^-1
    Yet switching A1 <-> A2 every tau:
      - Fast switching (tau = tau_res / 7): averaging wins -> decays at -1.60 s^-1
      - Exact neutral tau_neut (rho(M) = 1): hangs forever with ZERO decay (lambda_Floq = 0)
      - Quarter-period resonant tau_res = pi/(2*omega) (440 Hz switch): parametric ratchet
        with exact mu_1 = -(beta/gamma)*exp(-2*alpha*tau_res), lambda_Floq = +1.38 s^-1 ->
        exponential bloom (+36 dB) out of two strictly decaying springs!

  PART II — UNSTABLE + UNSTABLE = TRAP (Switched Quadrupole / Paul Trap, w0 = 2pi*440)
    Two 2D hyperbolic saddle potentials S1 (V = +w0^2 (x^2 - y^2)/2) and S2 = -S1:
      - Every frozen instant has an exact unstable eigenvalue +w0 = +2764.6 s^-1
        (a 1e-12 thermal speck escapes to the trap wall in ~10.2 ms!)
      - Exact time average S_bar = (S1 + S2)/2 has V_bar == 0 (flat drift, zero trapping)
    Yet switching S1 <-> S2 every tau (Meissner / Paul quadrupole trap):
      - Exact monodromy trace: tr(M_x) = tr(M_y) = 2 * cos(phi) * cosh(phi), phi = w0 * tau
      - Exact stability boundary: cos(phi_c)*cosh(phi_c) = -1 ->
        phi_c = 1.875104068711961... (the Euler-Bernoulli cantilever beam constant!)
      - For 0 < phi < phi_c, all 4 Floquet multipliers lie strictly on the unit circle (|mu| = 1).
      - At the exact quarter-turn sweet spot phi = pi/2: tr(M) = 0 -> M^2 = -I (anti-periodic!),
        so the RAW PHYSICAL POSITION (x(t), y(t)) directly sings a luminous, eternally bound
        A-major harmonic chord: 220 Hz (A3 secular) + 660 Hz (E5) + 1100 Hz (C#6 micromotion)!
      - Sweeping phi slowly from 0.65 (deep fast-switching bass ~83 Hz) through pi/2 (220 Hz)
        up to and past the cantilever cliff phi_c = 1.875104 (368.6 Hz) flares dramatically
        and snaps into the electrode wall the moment |cos(phi)*cosh(phi)| exceeds 1.

Direct physical sonification:
  Every tone in 08_stability_is_not_convex.wav is the EXACT closed-form piecewise
  trajectory (x(t), y(t)) integrated with sub-sample switch-event stepping directly
  into stereo (L, R) audio—no external carrier synthesis (only a crisp physical
  wall-impact ping when a particle strikes the cylindrical trap wall r >= 1.0).
"""
from __future__ import annotations

import math
import os
import wave
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq


SAMPLE_RATE = 44100


# ---------------------------------------------------------------------------
# Part I: Switched Hurwitz Paradox (Stable + Stable -> Explosion)
# ---------------------------------------------------------------------------

def hurwitz_matrices(alpha: float, omega: float, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Return A1 and its 90-degree rotation A2 = R A1 R^-1 with beta/gamma = ratio."""
    eta = math.sqrt(ratio)
    beta = omega * eta
    gamma = omega / eta
    A1 = np.array([[-alpha, beta], [-gamma, -alpha]], dtype=np.float64)
    A2 = np.array([[-alpha, gamma], [-beta, -alpha]], dtype=np.float64)
    return A1, A2


def exp_hurwitz(h: float, alpha: float, omega: float, eta: float) -> np.ndarray:
    """Exact closed-form exp(h * A) for A = [[-alpha, omega*eta], [-omega/eta, -alpha]]."""
    e = math.exp(-alpha * h)
    c = math.cos(omega * h)
    s = math.sin(omega * h)
    return np.array(
        [[e * c, e * eta * s], [-e * (s / eta), e * c]],
        dtype=np.float64,
    )


def monodromy_hurwitz(tau: float, alpha: float, omega: float, ratio: float) -> np.ndarray:
    """Exact full-period monodromy M(tau) = exp(tau*A2) @ exp(tau*A1)."""
    eta = math.sqrt(ratio)
    U1 = exp_hurwitz(tau, alpha, omega, eta)
    U2 = exp_hurwitz(tau, alpha, omega, 1.0 / eta)
    return U2 @ U1


def floquet_rate_hurwitz(tau: float, alpha: float, omega: float, ratio: float) -> float:
    """Max Floquet Lyapunov exponent (1 / (2*tau)) * ln(rho(M(tau)))."""
    M = monodromy_hurwitz(tau, alpha, omega, ratio)
    rho = float(np.max(np.abs(np.linalg.eigvals(M))))
    return math.log(rho) / (2.0 * tau)


def simulate_hurwitz_static(
    A: np.ndarray, v0: np.ndarray, duration_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact sample-rate integration of dv/dt = A v via constant-step expm."""
    n = int(round(duration_s * SAMPLE_RATE))
    dt = 1.0 / SAMPLE_RATE
    step = expm(A * dt)
    out = np.empty((n, 2), dtype=np.float64)
    v = v0.astype(np.float64).copy()
    for i in range(n):
        out[i] = v
        v = step @ v
    return out[:, 0], out[:, 1]


def simulate_hurwitz_switched(
    alpha: float,
    omega: float,
    ratio: float,
    tau: float,
    v0: np.ndarray,
    duration_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact sub-sample event-accurate integration of periodic switching A1 <-> A2."""
    n = int(round(duration_s * SAMPLE_RATE))
    dt = 1.0 / SAMPLE_RATE
    eta = math.sqrt(ratio)
    etas = (eta, 1.0 / eta)

    # Precompute full-sample propagators for speed; use exact partial steps at switches
    U_full = (
        exp_hurwitz(dt, alpha, omega, etas[0]),
        exp_hurwitz(dt, alpha, omega, etas[1]),
    )

    out = np.empty((n, 2), dtype=np.float64)
    v = v0.astype(np.float64).copy()
    mode = 0
    t_curr = 0.0
    t_next = tau
    switch_idx = 1

    for i in range(n):
        out[i] = v
        t_target = (i + 1) * dt
        if t_target <= t_next:
            v = U_full[mode] @ v
            t_curr = t_target
        else:
            while t_next < t_target:
                h = t_next - t_curr
                if h > 0.0:
                    v = exp_hurwitz(h, alpha, omega, etas[mode]) @ v
                t_curr = t_next
                mode = 1 - mode
                switch_idx += 1
                t_next = switch_idx * tau
            h_rem = t_target - t_curr
            if h_rem > 0.0:
                v = exp_hurwitz(h_rem, alpha, omega, etas[mode]) @ v
            t_curr = t_target

    return out[:, 0], out[:, 1]


# ---------------------------------------------------------------------------
# Part II: Switched Quadrupole / Paul Trap (Unstable + Unstable -> Trap)
# ---------------------------------------------------------------------------

def prop_1d_osc(h: float, w0: float) -> np.ndarray:
    """Exact propagator for d^2 q / dt^2 = -w0^2 q in (q, dq/dt)."""
    c = math.cos(w0 * h)
    s = math.sin(w0 * h)
    return np.array([[c, s / w0], [-w0 * s, c]], dtype=np.float64)


def prop_1d_hyp(h: float, w0: float) -> np.ndarray:
    """Exact propagator for d^2 q / dt^2 = +w0^2 q in (q, dq/dt)."""
    ch = math.cosh(w0 * h)
    sh = math.sinh(w0 * h)
    return np.array([[ch, sh / w0], [w0 * sh, ch]], dtype=np.float64)


def monodromy_paul(phi: float, w0: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1-period (2*tau) monodromy matrices (M_x, M_y) for switched S1 <-> S2.

    S1: x unstable (+w0^2 x), y stable (-w0^2 y) on [0, tau]
    S2: x stable (-w0^2 x),   y unstable (+w0^2 y) on [tau, 2*tau]
    """
    tau = phi / w0
    U_hyp = prop_1d_hyp(tau, w0)
    U_osc = prop_1d_osc(tau, w0)
    M_x = U_osc @ U_hyp
    M_y = U_hyp @ U_osc
    return M_x, M_y


def paul_quadrature_ic(
    phi: float, w0: float, target_peak: float = 0.72
) -> tuple[np.ndarray, np.ndarray]:
    """Construct matched quadrature Floquet eigenmode initial states (sx0, sy0)
    for 0 < phi < phi_c so x(t) and y(t) orbit 90 degrees apart with equal peak."""
    tau = phi / w0
    U_hyp = prop_1d_hyp(tau, w0)
    M_x, _ = monodromy_paul(phi, w0)
    evals, evecs = np.linalg.eig(M_x)
    # Pick eigenvector with positive imaginary part (e^{+i theta_sec})
    idx = int(np.argmax(evals.imag))
    vx = evecs[:, idx]
    # Because M_y = U_hyp @ M_x @ U_hyp^-1, vy = U_hyp @ vx is the exact
    # matched eigenvector of M_y with identical normalization!
    vy = U_hyp @ vx

    sx0 = np.real(vx).astype(np.float64)
    sy0 = np.imag(vy).astype(np.float64)

    # Probe 4 secular periods to scale cleanly to target_peak
    tr_half = math.cos(phi) * math.cosh(phi)
    theta_sec = math.acos(max(-1.0, min(1.0, tr_half)))
    t_sec = (2.0 * math.pi / theta_sec) * (2.0 * tau)
    x_p, y_p, _ = simulate_paul(
        w0, sx0, sy0, min(0.25, 3.0 * t_sec), mode_kind="switched", phi_fn=lambda _: phi, wall_r=1e9
    )
    peak = float(max(np.max(np.abs(x_p)), np.max(np.abs(y_p))))
    scale = target_peak / peak
    return sx0 * scale, sy0 * scale


def wall_impact_ping(
    n_samples: int, impact_idx: int, x_hit: float, y_hit: float, dull: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a crisp damped metallic electrode-wall impact ping panned to hit angle."""
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)
    if impact_idx < 0 or impact_idx >= n_samples:
        return left, right

    dur = 0.28 if not dull else 0.18
    m = min(n_samples - impact_idx, int(round(dur * SAMPLE_RATE)))
    t = np.arange(m, dtype=np.float64) / SAMPLE_RATE

    if dull:
        # Soft low thud for zero-mean free drift hitting the wall
        sig = (
            0.38 * np.sin(2.0 * math.pi * 110.0 * t) * np.exp(-26.0 * t)
            + 0.18 * np.sin(2.0 * math.pi * 185.0 * t) * np.exp(-42.0 * t)
        )
    else:
        # Crisp metallic click-ping for exponential saddle ejection
        sig = (
            0.34 * np.sin(2.0 * math.pi * 1320.0 * t) * np.exp(-18.0 * t)
            + 0.20 * np.sin(2.0 * math.pi * 2110.0 * t) * np.exp(-28.0 * t)
            + 0.14 * np.sin(2.0 * math.pi * 3410.0 * t) * np.exp(-55.0 * t)
        )
    # 1.2 ms onset ramp so there is no DC click artifact
    onset = np.minimum(1.0, t / 0.0012)
    sig *= onset

    # Pan by horizontal/vertical dominance (|x| -> Left, |y| -> Right)
    ax, ay = abs(x_hit), abs(y_hit)
    pan_l = 0.5 if (ax + ay) == 0.0 else 0.15 + 0.70 * (ax / (ax + ay))
    left[impact_idx : impact_idx + m] = pan_l * sig
    right[impact_idx : impact_idx + m] = (1.0 - pan_l) * sig
    return left, right


def simulate_paul(
    w0: float,
    sx0: np.ndarray,
    sy0: np.ndarray,
    duration_s: float,
    mode_kind: str = "switched",
    phi_fn=None,
    wall_r: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Exact sub-sample event-accurate integration of the 2D quadrupole saddle trap.

    mode_kind:
      - 'S1':       frozen saddle S1 (x unstable, y stable)
      - 'S2':       frozen saddle S2 (x stable, y unstable)
      - 'avg':      time-average S_bar (V_bar == 0, free linear drift)
      - 'switched': alternating S1 <-> S2 with half-period tau = phi_fn(t) / w0
    """
    n = int(round(duration_s * SAMPLE_RATE))
    dt = 1.0 / SAMPLE_RATE
    x_arr = np.zeros(n, dtype=np.float64)
    y_arr = np.zeros(n, dtype=np.float64)
    sx = sx0.astype(np.float64).copy()
    sy = sy0.astype(np.float64).copy()

    U_osc_dt = prop_1d_osc(dt, w0)
    U_hyp_dt = prop_1d_hyp(dt, w0)

    def step_segment(
        sx_in: np.ndarray, sy_in: np.ndarray, h: float, state_mode: int, full_dt: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        if mode_kind == "avg":
            return (
                np.array([sx_in[0] + h * sx_in[1], sx_in[1]], dtype=np.float64),
                np.array([sy_in[0] + h * sy_in[1], sy_in[1]], dtype=np.float64),
            )
        if full_dt:
            Uo, Uh = U_osc_dt, U_hyp_dt
        else:
            Uo, Uh = prop_1d_osc(h, w0), prop_1d_hyp(h, w0)
        if state_mode == 0:  # S1: x hyp, y osc
            return Uh @ sx_in, Uo @ sy_in
        return Uo @ sx_in, Uh @ sy_in  # S2: x osc, y hyp

    state_mode = 0 if mode_kind != "S2" else 1
    t_curr = 0.0
    if mode_kind == "switched":
        assert phi_fn is not None
        t_next = float(phi_fn(0.0)) / w0
    else:
        t_next = float("inf")

    hit_idx = -1
    hit_t = float("nan")
    hit_phi = float("nan")
    hit_x = 0.0
    hit_y = 0.0
    max_r = 0.0

    for i in range(n):
        r = math.hypot(sx[0], sy[0])
        if r > max_r:
            max_r = r
        if r >= wall_r:
            hit_idx = i
            hit_t = i * dt
            hit_x = float(sx[0])
            hit_y = float(sy[0])
            if mode_kind == "switched" and phi_fn is not None:
                hit_phi = float(phi_fn(hit_t))
            break

        x_arr[i] = sx[0]
        y_arr[i] = sy[0]

        t_target = (i + 1) * dt
        if t_target <= t_next:
            sx, sy = step_segment(sx, sy, dt, state_mode, full_dt=True)
            t_curr = t_target
        else:
            while t_next < t_target:
                h = t_next - t_curr
                if h > 0.0:
                    sx, sy = step_segment(sx, sy, h, state_mode, full_dt=False)
                t_curr = t_next
                state_mode = 1 - state_mode
                tau_next = float(phi_fn(t_curr)) / w0
                t_next = t_curr + tau_next
            h_rem = t_target - t_curr
            if h_rem > 0.0:
                sx, sy = step_segment(sx, sy, h_rem, state_mode, full_dt=False)
            t_curr = t_target

    info = {
        "hit_idx": hit_idx,
        "hit_t": hit_t,
        "hit_phi": hit_phi,
        "hit_x": hit_x,
        "hit_y": hit_y,
        "max_r": max_r,
    }
    return x_arr, y_arr, info


# ---------------------------------------------------------------------------
# Audio Utilities
# ---------------------------------------------------------------------------

def apply_edge_fade(
    left: np.ndarray, right: np.ndarray, fade_in_s: float = 0.008, fade_out_s: float = 0.040
) -> tuple[np.ndarray, np.ndarray]:
    n = len(left)
    w = np.ones(n, dtype=np.float64)
    n_in = min(n // 2, int(round(fade_in_s * SAMPLE_RATE)))
    n_out = min(n // 2, int(round(fade_out_s * SAMPLE_RATE)))
    if n_in > 0:
        w[:n_in] *= np.linspace(0.0, 1.0, n_in)
    if n_out > 0:
        w[-n_out:] *= np.linspace(1.0, 0.0, n_out)
    return left * w, right * w


def silence(duration_s: float) -> tuple[np.ndarray, np.ndarray]:
    n = int(round(duration_s * SAMPLE_RATE))
    return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)


def save_stereo_wav(path: str, left: np.ndarray, right: np.ndarray, peak_target: float = 0.90) -> float:
    peak = float(max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-12))
    gain = peak_target / peak if peak > peak_target else 1.0
    l_int = np.clip(np.round(left * gain * 32767.0), -32767, 32767).astype("<i2")
    r_int = np.clip(np.round(right * gain * 32767.0), -32767, 32767).astype("<i2")
    interleaved = np.empty(2 * len(l_int), dtype="<i2")
    interleaved[0::2] = l_int
    interleaved[1::2] = r_int
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(interleaved.tobytes())
    return peak


def top_fft_peaks(signal: np.ndarray, k: int = 4) -> list[tuple[float, float]]:
    """Return top-k distinct frequency peaks (Hz, rel_dB) using Hann-windowed FFT."""
    n = len(signal)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(signal * win))
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    # Local maxima
    mask = (spec[1:-1] > spec[:-2]) & (spec[1:-1] > spec[2:])
    idxs = np.where(mask)[0] + 1
    idxs = idxs[np.argsort(spec[idxs])[::-1]]
    peaks: list[tuple[float, float]] = []
    max_mag = float(spec[idxs[0]]) if len(idxs) else 1.0
    for idx in idxs:
        f = float(freqs[idx])
        if f < 20.0:
            continue
        if any(abs(f - pf) < 25.0 for pf, _ in peaks):
            continue
        db = 20.0 * math.log10(max(float(spec[idx]) / max_mag, 1e-12))
        peaks.append((f, db))
        if len(peaks) >= k:
            break
    return peaks


# ---------------------------------------------------------------------------
# Main Experiment & Diagnostics
# ---------------------------------------------------------------------------

def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    wav_path = os.path.join(out_dir, "08_stability_is_not_convex.wav")

    print("=" * 76)
    print("EXPERIMENT 08: STABILITY IS NOT CONVEX (THE FROZEN-INSTANT KEYHOLE)")
    print("=" * 76)

    # ======================================================================
    # PART I: STABLE + STABLE -> EXPLOSION (Switched Hurwitz Paradox)
    # ======================================================================
    f0_h = 220.0  # A3
    omega_h = 2.0 * math.pi * f0_h
    alpha_h = 1.60
    ratio_h = 1.0068  # beta / gamma (0.68% anisotropy; cond(V) = 1.00339!)
    eta_h = math.sqrt(ratio_h)

    A1, A2 = hurwitz_matrices(alpha_h, omega_h, ratio_h)
    A_bar = 0.5 * (A1 + A2)

    # Verify the ENTIRE convex hull (1-p)*A1 + p*A2 has identical Re(lambda) = -alpha_h
    ps = np.linspace(0.0, 1.0, 201)
    hull_re = [float(np.max(np.linalg.eigvals((1.0 - p) * A1 + p * A2).real)) for p in ps]
    hull_dev = max(abs(r + alpha_h) for r in hull_re)

    _, V1 = np.linalg.eig(A1)
    cond_V1 = float(np.linalg.cond(V1))
    num_abs_A1 = float(np.max(np.linalg.eigvalsh(0.5 * (A1 + A1.T))))
    num_abs_bar = float(np.max(np.linalg.eigvalsh(0.5 * (A_bar + A_bar.T))))

    tau_res = math.pi / (2.0 * omega_h)   # quarter-period = 1 / (880 Hz)
    tau_fast = tau_res / 7.0              # fast switching -> averaging holds
    tau_half = 2.0 * tau_res              # half-period -> exact pure damping!

    # Find exact neutral boundary tau_neut in (tau_fast, tau_res) where lambda_Floq == 0
    tau_neut = brentq(
        lambda t: floquet_rate_hurwitz(t, alpha_h, omega_h, ratio_h),
        tau_fast,
        tau_res,
        xtol=1e-15,
        rtol=1e-15,
    )

    lam_fast = floquet_rate_hurwitz(tau_fast, alpha_h, omega_h, ratio_h)
    lam_half = floquet_rate_hurwitz(tau_half, alpha_h, omega_h, ratio_h)
    lam_neut = floquet_rate_hurwitz(tau_neut, alpha_h, omega_h, ratio_h)
    lam_res = floquet_rate_hurwitz(tau_res, alpha_h, omega_h, ratio_h)
    lam_res_analytic = (omega_h / math.pi) * math.log(ratio_h) - alpha_h

    M_res = monodromy_hurwitz(tau_res, alpha_h, omega_h, ratio_h)
    evals_res = np.sort(np.linalg.eigvals(M_res).real)
    mu_exact = np.sort(
        np.array([-ratio_h * math.exp(-2.0 * alpha_h * tau_res), -(1.0 / ratio_h) * math.exp(-2.0 * alpha_h * tau_res)])
    )
    mu_err = float(np.max(np.abs(evals_res - mu_exact)))

    # Leading eigenvector at tau_neut (so neutral mode starts cleanly on the |mu|=1 eigenray)
    M_neut = monodromy_hurwitz(tau_neut, alpha_h, omega_h, ratio_h)
    ev_n, vec_n = np.linalg.eig(M_neut)
    idx_n = int(np.argmax(np.abs(ev_n)))
    v0_neut = np.real(vec_n[:, idx_n])
    v0_neut = 0.52 * v0_neut / np.linalg.norm(v0_neut)

    print("\n--- PART I: STABLE + STABLE = EXPLOSION (Switched Hurwitz Paradox) ---")
    print(f"Natural frequency f0       : {f0_h:.1f} Hz (A3),  damping alpha = {alpha_h:.3f} s^-1")
    print(f"Anisotropy beta/gamma      : {ratio_h:.4f}  (cond(V) = {cond_V1:.6f}, < 0.34% from normal!)")
    print(f"Convex hull Re(lambda)     : -1.600000 s^-1 for ALL p in [0, 1] (max dev = {hull_dev:.2e})")
    print(f"Numerical abscissa         : omega(A1) = {num_abs_A1:+.4f} s^-1,  omega(A_bar) = {num_abs_bar:+.4f} s^-1")
    print(f"Fast switch (tau_res/7)    : tau = {tau_fast*1e3:.4f} ms -> lambda_Floq = {lam_fast:+.6f} s^-1 (decays)")
    print(f"Half-cycle  (2*tau_res)    : tau = {tau_half*1e3:.4f} ms -> lambda_Floq = {lam_half:+.6f} s^-1 (exact -alpha)")
    print(f"Exact neutral (tau_neut)   : tau = {tau_neut*1e3:.6f} ms -> lambda_Floq = {lam_neut:+.3e} s^-1 (perpetual!)")
    print(f"Resonant   (pi/(2*omega))  : tau = {tau_res*1e3:.4f} ms -> lambda_Floq = {lam_res:+.6f} s^-1 "
          f"(analytic {lam_res_analytic:+.6f}, mu err = {mu_err:.2e})")

    # Render Part I movements
    segments: list[tuple[np.ndarray, np.ndarray]] = []

    # Movement 1: Static A1 (L-leaning), Static A2 (R-leaning), Average A_bar (Center)
    v0_static = np.array([0.0, 0.78], dtype=np.float64)
    x1, y1 = simulate_hurwitz_static(A1, v0_static, 1.65)
    x2, y2 = simulate_hurwitz_static(A2, v0_static, 1.65)
    xb, yb = simulate_hurwitz_static(A_bar, v0_static, 1.65)
    segments.append(apply_edge_fade(0.84 * x1, 0.36 * y1, 0.005, 0.03))
    segments.append(silence(0.24))
    segments.append(apply_edge_fade(0.36 * x2, 0.84 * y2, 0.005, 0.03))
    segments.append(silence(0.24))
    segments.append(apply_edge_fade(0.68 * xb, 0.68 * yb, 0.005, 0.03))
    segments.append(silence(0.50))

    # Movement 2: Fast (decays) -> Neutral (floats!) -> Resonant (blooms +36 dB!)
    xf, yf = simulate_hurwitz_switched(alpha_h, omega_h, ratio_h, tau_fast, v0_static, 1.85)
    xn, yn = simulate_hurwitz_switched(alpha_h, omega_h, ratio_h, tau_neut, v0_neut, 2.40)
    # Seed resonant mode on exact growing eigenvector (0, 1)^T at tiny whisper 0.015
    v0_grow = np.array([0.0, 0.015], dtype=np.float64)
    xg, yg = simulate_hurwitz_switched(alpha_h, omega_h, ratio_h, tau_res, v0_grow, 3.00)

    n_neut_start = float(math.hypot(xn[0], yn[0]))
    n_neut_end = float(math.hypot(xn[-1], yn[-1]))
    n_grow_start = float(math.hypot(xg[0], yg[0]))
    n_grow_end = float(math.hypot(xg[-1], yg[-1]))
    print(f"Neutral trajectory norm    : start = {n_neut_start:.5f} -> end (2.4s) = {n_neut_end:.5f} "
          f"(ratio = {n_neut_end/n_neut_start:.6f})")
    print(f"Resonant bloom norm        : start = {n_grow_start:.5f} -> end (3.0s) = {n_grow_end:.5f} "
          f"({n_grow_end/n_grow_start:.1f}x, +{20*math.log10(n_grow_end/n_grow_start):.1f} dB!)")

    segments.append(apply_edge_fade(0.75 * xf, 0.75 * yf, 0.005, 0.03))
    segments.append(silence(0.28))
    segments.append(apply_edge_fade(0.75 * xn, 0.75 * yn, 0.008, 0.04))
    segments.append(silence(0.28))
    segments.append(apply_edge_fade(0.88 * xg, 0.88 * yg, 0.012, 0.05))
    segments.append(silence(0.95))

    # ======================================================================
    # PART II: UNSTABLE + UNSTABLE -> TRAP (Switched Quadrupole / Paul Trap)
    # ======================================================================
    f_saddle = 440.0  # A4
    w0 = 2.0 * math.pi * f_saddle

    # Exact cantilever stability boundary: cos(phi_c) * cosh(phi_c) = -1
    phi_c = brentq(lambda p: math.cos(p) * math.cosh(p) + 1.0, 1.5, 2.2, xtol=1e-15, rtol=1e-15)
    phi_sweet = 0.5 * math.pi

    Mx_sw, My_sw = monodromy_paul(phi_sweet, w0)
    tr_err = abs(float(np.trace(Mx_sw)) - 2.0 * math.cos(phi_sweet) * math.cosh(phi_sweet))
    antiper_err = float(np.max(np.abs(Mx_sw @ Mx_sw + np.eye(2))))
    mu_sw_x = np.linalg.eigvals(Mx_sw)
    mu_sw_y = np.linalg.eigvals(My_sw)
    unit_err = float(max(np.max(np.abs(np.abs(mu_sw_x) - 1.0)), np.max(np.abs(np.abs(mu_sw_y) - 1.0))))

    f_drive_sw = w0 / (2.0 * phi_sweet)   # 1 / (2*tau) = 880.0 Hz
    f_sec_sw = f_drive_sw / 4.0           # 220.0 Hz (A3!)
    f_drive_c = w0 / (2.0 * phi_c)        # 737.2 Hz
    f_sec_c = 0.5 * f_drive_c             # 368.6 Hz

    print("\n--- PART II: UNSTABLE + UNSTABLE = TRAP (Switched Quadrupole / Paul Trap) ---")
    print(f"Saddle frequency w0/(2pi)  : {f_saddle:.1f} Hz (A4), unstable eig = +{w0:.2f} s^-1")
    print(f"Cantilever threshold phi_c : {phi_c:.15f}  (cos(phi_c)*cosh(phi_c) = {math.cos(phi_c)*math.cosh(phi_c):.15f})")
    print(f"Boundary drive / sec pitch : f_drive = {f_drive_c:.2f} Hz,  f_sec_max = {f_sec_c:.2f} Hz")
    print(f"Sweet spot phi = pi/2      : f_drive = {f_drive_sw:.2f} Hz -> f_sec = {f_sec_sw:.3f} Hz (A3!)")
    print(f"Sweet spot checks          : tr err = {tr_err:.2e},  ||M^2 + I|| = {antiper_err:.2e},  max ||mu|-1| = {unit_err:.2e}")

    # Movement 3: Frozen S1 (escapes L in ~10 ms), Frozen S2 (escapes R in ~10 ms), Average S_bar (free drift!)
    # 3a: Frozen S1 with 1e-12 nudge on unstable x, 0.45 on stable y
    xs1, ys1, info_s1 = simulate_paul(
        w0,
        np.array([1e-12, 0.0]),
        np.array([0.45, 0.0]),
        0.55,
        mode_kind="S1",
        wall_r=1.0,
    )
    pl1, pr1 = wall_impact_ping(len(xs1), int(info_s1["hit_idx"]), info_s1["hit_x"], info_s1["hit_y"])
    segments.append((xs1 * 0.7 + pl1, ys1 * 0.7 + pr1))
    segments.append(silence(0.25))

    # 3b: Frozen S2 with 1e-12 nudge on unstable y, 0.45 on stable x
    xs2, ys2, info_s2 = simulate_paul(
        w0,
        np.array([0.45, 0.0]),
        np.array([1e-12, 0.0]),
        0.55,
        mode_kind="S2",
        wall_r=1.0,
    )
    pl2, pr2 = wall_impact_ping(len(xs2), int(info_s2["hit_idx"]), info_s2["hit_x"], info_s2["hit_y"])
    segments.append((xs2 * 0.7 + pl2, ys2 * 0.7 + pr2))
    segments.append(silence(0.25))

    # 3c: Too-slow switching just 2e-6 rad (~1 ppm) past the cantilever cliff phi_c!
    # Also compute zero-mean S_bar free drift for diagnostic comparison.
    _, _, info_av = simulate_paul(
        w0,
        np.array([0.0, 0.90]),
        np.array([0.0, 0.90]),
        1.15,
        mode_kind="avg",
        wall_r=1.0,
    )
    phi_over = phi_c + 2.0e-6
    Mx_ov, My_ov = monodromy_paul(phi_over, w0)
    ev_ov, vec_ov = np.linalg.eig(Mx_ov)
    idx_ov = int(np.argmax(np.abs(ev_ov)))
    rho_ov = float(abs(ev_ov[idx_ov]))
    lam_ov = math.log(rho_ov) / (2.0 * (phi_over / w0))
    # Seed growing eigenvector on x and conjugate growing eigenvector on y at small initial amplitude 0.05
    U_hyp_ov = prop_1d_hyp(phi_over / w0, w0)
    vx_ov = np.real(vec_ov[:, idx_ov]).astype(np.float64)
    vy_ov = U_hyp_ov @ vx_ov
    vx_ov = 0.045 * vx_ov / max(abs(vx_ov[0]), 1e-12)
    vy_ov = 0.045 * vy_ov / max(abs(vy_ov[0]), 1e-12)
    xov, yov, info_ov = simulate_paul(
        w0,
        vx_ov,
        vy_ov,
        1.80,
        mode_kind="switched",
        phi_fn=lambda _: phi_over,
        wall_r=1.0,
    )
    plov, prov = wall_impact_ping(
        len(xov), int(info_ov["hit_idx"]), info_ov["hit_x"], info_ov["hit_y"]
    )
    ov_end = len(xov)
    if info_ov["hit_idx"] >= 0:
        ov_end = min(len(xov), int(info_ov["hit_idx"]) + int(0.40 * SAMPLE_RATE))
    segments.append(apply_edge_fade((xov + plov)[:ov_end], (yov + prov)[:ov_end], 0.008, 0.03))
    segments.append(silence(0.55))

    print(f"Frozen S1 escape (1e-12)   : wall hit at t = {info_s1['hit_t']*1e3:.2f} ms  (x={info_s1['hit_x']:+.2f}, y={info_s1['hit_y']:+.2f})")
    print(f"Frozen S2 escape (1e-12)   : wall hit at t = {info_s2['hit_t']*1e3:.2f} ms  (x={info_s2['hit_x']:+.2f}, y={info_s2['hit_y']:+.2f})")
    print(f"Zero-mean S_bar drift      : wall hit at t = {info_av['hit_t']:.3f} s  (zero restoring force, diag)")
    print(f"Just-over cliff (+2e-6)    : phi = {phi_over:.7f} -> rho = {rho_ov:.6f}, lam = {lam_ov:+.3f} s^-1, "
          f"wall hit at t = {info_ov['hit_t']:.3f} s")

    # Movement 4: Trapped sweet spot (phi = pi/2), exact matched quadrature Floquet mode (4.5 s)
    sx_sw, sy_sw = paul_quadrature_ic(phi_sweet, w0, target_peak=0.72)
    x_tr, y_tr, info_tr = simulate_paul(
        w0, sx_sw, sy_sw, 4.50, mode_kind="switched", phi_fn=lambda _: phi_sweet, wall_r=1.0
    )
    peaks_tr = top_fft_peaks(x_tr, k=4)
    print(f"Trapped sweet spot (4.5s)  : hit_idx = {info_tr['hit_idx']} (NONE!), max_r = {info_tr['max_r']:.4f} < 1.0")
    print("Sweet-spot raw x(t) FFT    : " + ", ".join(f"{f:.1f} Hz ({db:+.1f} dB)" for f, db in peaks_tr))

    segments.append(apply_edge_fade(x_tr, y_tr, 0.015, 0.06))
    segments.append(silence(0.55))

    # Movement 5: Adiabatic Ponderomotive Sweep across the stability zone & over the cantilever cliff!
    # Sweep phi(t) smoothly from 0.65 (deep ~83 Hz bass) -> 1.8751 (368.6 Hz cliff) -> escape past phi_c!
    sweep_dur = 7.80
    t_cliff_target = 6.50

    def phi_sweep(t: float) -> float:
        if t <= t_cliff_target:
            u = t / t_cliff_target
            return 0.65 + (phi_c - 0.65) * u
        return phi_c + 0.015 * (t - t_cliff_target)

    # Start at peak 0.25 so adiabatic swelling stays smoothly inside wall_r=1.0 right up to phi_c,
    # then flares dramatically and hits the wall cleanly AFTER crossing phi_c!
    sx_swp, sy_swp = paul_quadrature_ic(0.65, w0, target_peak=0.25)
    x_swp, y_swp, info_swp = simulate_paul(
        w0, sx_swp, sy_swp, sweep_dur, mode_kind="switched", phi_fn=phi_sweep, wall_r=1.0
    )
    pl_swp, pr_swp = wall_impact_ping(
        len(x_swp), int(info_swp["hit_idx"]), info_swp["hit_x"], info_swp["hit_y"]
    )
    # Trim cleanly 0.45 s after impact ping finishes
    end_idx = len(x_swp)
    if info_swp["hit_idx"] >= 0:
        end_idx = min(len(x_swp), int(info_swp["hit_idx"]) + int(0.45 * SAMPLE_RATE))
    l_swp, r_swp = apply_edge_fade(
        (x_swp + pl_swp)[:end_idx], (y_swp + pr_swp)[:end_idx], fade_in_s=0.025, fade_out_s=0.04
    )
    segments.append((l_swp, r_swp))
    segments.append(silence(0.35))

    f_sec_start = (math.acos(math.cos(0.65) * math.cosh(0.65)) / (2.0 * math.pi)) * (w0 / (2.0 * 0.65))
    delta_phi_hit = info_swp["hit_phi"] - phi_c
    print(f"Ponderomotive sweep start  : phi = 0.650 -> f_sec = {f_sec_start:.1f} Hz (fast-switch deep bass)")
    print(f"Cantilever cliff crossed   : t = {t_cliff_target:.2f} s at phi_c = {phi_c:.6f} (f_sec = {f_sec_c:.1f} Hz)")
    print(f"Sweep escape into wall     : t = {info_swp['hit_t']:.3f} s (phi = {info_swp['hit_phi']:.6f}, "
          f"delta = {delta_phi_hit:+.5f} past cliff)")

    # Concatenate and save stereo WAV
    left_all = np.concatenate([s[0] for s in segments])
    right_all = np.concatenate([s[1] for s in segments])
    raw_peak = save_stereo_wav(wav_path, left_all, right_all, peak_target=0.90)
    total_s = len(left_all) / SAMPLE_RATE

    print("\n--- OUTPUT ---")
    print(f"Wrote {wav_path}")
    print(f"Duration: {total_s:.2f} s  |  Sample rate: {SAMPLE_RATE} Hz  |  Raw peak: {raw_peak:.4f}")


if __name__ == "__main__":
    main()
