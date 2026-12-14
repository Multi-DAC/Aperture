"""Experiment 16: The Holonomy Keyhole (Purcell's Scallop, The Falling Cat, and the Syntonic Comma Pump).

Explores how local conservation laws, identical endpoints, and 1D intuition
hide NON-HOLONOMIC / GEOMETRIC PHASE (curvature F = dA + (1/2)[A, A] != 0)
across three completely different physical and acoustic arenas:

  1. STOKES HYDRODYNAMICS (SE(2) Non-Abelian Gauge Curvature):
     - A 1-hinge scallop in Stokes flow (1D shape space) is governed by a
       time-reparameterization-invariant connection dx = A(a1) da1. Even when
       snapping shut >5x faster than opening, a 1D loop encloses zero area and
       returns to EXACT zero net displacement (|dx|, |dy|, |dtheta| ~ 1e-14).
     - Adding a second hinge (Purcell's 3-link swimmer, 2D shape space (a1,a2),
       L0=L1=L2=1, c_perp/c_par=2) opens nonzero non-Abelian SE(2) curvature:
         F_12^x(0,0) = (dA_2/da1 - dA_1/da2)_x - [A_1, A_2]_x
                     = -4/27 + 7/81 = -5/81 = -0.061728395...
       (note the non-Abelian Lie bracket +7/81 cancels more than half of the
       naive Abelian curl -4/27!). Tracing a symmetric closed loop returns the
       swimmer to its exact starting posture while translating steadily along
       +/-x, invariant under stroke speed warps and reversing identically on
       CCW <-> CW.

  2. RIGID-BODY 3D MECHANICS (SO(3) Falling Cat with L(t) === 0):
     - Modelled as two identical axisymmetric halves (axial I1, transverse I2)
       joined by a Kane-Scher no-twist waist joint, integrated directly via
       full 3x3 SO(3) rotation matrices (R_F, R_A, R_B) solving the full 3D
       inertia tensor at every step with |L(t)| <= 3e-15 throughout.
     - 1D flex (bend & unbend in one plane) produces exact 0.000000 deg turn.
     - 2D conical waist roll (arch by half-angle gamma0, roll bend 2*pi around
       waist with exact mirror zero-torsion symmetry, unbend straight) yields
         Delta_Theta = 2*pi * (1 - I1*cos(g0) / (I1*cos^2(g0) + I2*sin^2(g0))).
       * For isotropic spheres (I2 = I1), this collapses identically to the
         GAUSS-BONNET SOLID ANGLE of the cone on S^2: 2*pi*(1 - cos(g0)).
       * For a slender cat (I2/I1 = 4) at exact algebraic bend
         cos(g0) = (-1 + sqrt(13))/3  (g0 = 29.7132 deg, 2*g0 = 59.4265 deg),
         3.803x inertial leverage amplifies the 47.33 deg solid angle into an
         EXACT +180.000000 deg flip (R_A = R_B = diag(-1, -1, +1)) with exact
         zero angular momentum at every instant!

  3. 5-LIMIT HARMONIC GEOMETRY (The Syntonic Comma Pump on the Tonnetz):
     - Every chord is a 100% pure beatless just-intonation triad (4:5:6 major,
       10:12:15 minor), and every transition locks a shared common-tone anchor
       with EXACT 0.000000 cents pitch shift.
     - 1D fifth-chain scallop (C -> G -> C -> G -> C): encloses zero Tonnetz
       plaquette -> exact 1/1 (0.000000 cents) drift forever.
     - 2D Benedetti loop (C -> Am -> Dm -> G -> C): encloses one (3, 5)
       Tonnetz plaquette -> exact holonomy 80/81 (-21.506290 cents) per cycle,
       sliding steadily flat against a fixed 12-EDO reference (L) while every
       triad stays beatless and every anchor tone stays frozen.
     - Reversing the loop (C -> G -> Dm -> Am -> C) pumps UPWARD by +81/80
       (+21.506290 cents/cycle); after 6 cycles in stereo mirror (L = CCW,
       R = CW), two locally pure, anchor-locked C-major triads have parted by
       12 exact syntonic commas = (81/80)^12 = 258.075 cents (> a whole tone).

Movements rendered to 16_holonomy_keyhole.wav (44.1 kHz stereo, ~39 s):
  M1. The Asymmetric Scallop (1D Shape Space = Zero Swim):
      L = shape velocity/flap motion (slow open, fast snap), R = lab position
      x(t) around C4 (264 Hz) returning to exact 0.000000 every stroke.
  M2. Purcell's 3-Link Swimmer (2D Chiral Swim Mirror):
      4 closed cycles returning to exact starting pose; L = CW (+x climb),
      R = CCW (-x descent) parting purely from loop orientation.
  M3. The Falling Cat (L(t) === 0: 1D Arch vs 2D 180 deg Flip):
      L = 1D bend-and-unbend locked at A3 (220 Hz, 0 deg), R = 2D no-twist
      conical waist roll sweeping smoothly from A3 (0 deg) to E4 (330 Hz,
      exact 180.000 deg feet-first) at zero angular momentum.
  M4. Gauss-Bonnet Leverage (Sphere vs Slender Cat on Identical Cone):
      Same 29.71 deg cone; L = isotropic I2=I1 solid angle (47.33 deg),
      R = slender cat I2=4*I1 (180.000 deg, 3.803x leverage).
  M5. 1D Fifth-Chain Scallop vs 2D Syntonic Comma Pump:
      L = fixed 12-EDO flat connection, R = pure beatless 5-limit JI locking
      every common tone (0 cents anchor shift): flat on C-G-C, then sliding
      down -129.04 cents across 6 cycles of C-Am-Dm-G-C.
  M6. Chiral Comma Mirror (L = CCW Downward, R = CW Upward):
      Both channels 100% pure beatless JI starting in unison on C4 = 264 Hz;
      6 cycles pull them apart by 12 syntonic commas (258.08 cents).
"""
from __future__ import annotations

from fractions import Fraction
import math
import os
import time
import wave
import numpy as np
from scipy.integrate import solve_ivp


SAMPLE_RATE = 44100
F_A3 = 220.0
F_C4 = 264.0   # exact 6/5 above A3 (A3=220, C4=264, E4=330, G4=396)
F_E4 = 330.0
F_G4 = 396.0


# =============================================================================
# PART I: STOKES HYDRODYNAMICS — SCALLOP & PURCELL'S 3-LINK SWIMMER (EXACT RFT)
# =============================================================================

def rft_velocity(
    theta: float,
    a1: float,
    a2: float,
    da1: float,
    da2: float,
    L0: float = 1.0,
    L1: float = 1.0,
    L2: float = 1.0,
    c_par: float = 1.0,
    c_perp: float = 2.0,
) -> np.ndarray:
    """Exact Resistive Force Theory (RFT) force- and torque-free velocity
    (vx, vy, omega) in lab frame for Purcell's 3-link slender swimmer."""
    th0 = theta
    th1 = theta + math.pi - a1
    th2 = theta + a2
    u0 = np.array([math.cos(th0), math.sin(th0)])
    n0 = np.array([-u0[1], u0[0]])
    u1 = np.array([math.cos(th1), math.sin(th1)])
    n1 = np.array([-u1[1], u1[0]])
    u2 = np.array([math.cos(th2), math.sin(th2)])
    n2 = np.array([-u2[1], u2[0]])

    d0 = np.zeros(2)
    d1 = -0.5 * L0 * u0 + 0.5 * L1 * u1
    d2 =  0.5 * L0 * u0 + 0.5 * L2 * u2

    links = (
        (L0, u0, n0, d0, np.zeros(2), 0.0),
        (L1, u1, n1, d1, -0.5 * L1 * da1 * n1, -da1),
        (L2, u2, n2, d2,  0.5 * L2 * da2 * n2,  da2),
    )

    M = np.zeros((3, 3), dtype=np.float64)
    rhs = np.zeros(3, dtype=np.float64)
    for Lk, uk, nk, dk, svk, swk in links:
        Dk = c_par * np.outer(uk, uk) + c_perp * np.outer(nk, nk)
        J = np.array([[1.0, 0.0, -dk[1]],
                      [0.0, 1.0,  dk[0]]], dtype=np.float64)
        F_xi = Lk * (Dk @ J)
        F_sh = Lk * (Dk @ svk)
        M[0:2, :] += F_xi
        rhs[0:2] -= F_sh
        tau_xi = dk[0] * F_xi[1, :] - dk[1] * F_xi[0, :]
        tau_xi[2] += c_perp * (Lk ** 3) / 12.0
        tau_sh = dk[0] * F_sh[1] - dk[1] * F_sh[0] + c_perp * (Lk ** 3) / 12.0 * swk
        M[2, :] += tau_xi
        rhs[2] -= tau_sh

    return np.linalg.solve(M, rhs)


def scallop_stroke(t: float) -> tuple[float, float]:
    """Smooth periodic strongly asymmetric 1D flap stroke on period T = 1:
    slow opening, >6x faster snap closure (Hann-tapered sawtooth Fourier sum)."""
    w = 2.0 * math.pi
    # Smooth C^inf periodic wave: gentle positive ramp, rapid negative snap
    a1 = 0.0
    da1 = 0.0
    N = 10
    for k in range(1, N + 1):
        # Hann taper kills Gibbs ringing while keeping sharp snap asymmetry
        wk = 0.5 * (1.0 + math.cos(math.pi * (k - 1) / N))
        amp_k = 0.62 * wk / k
        a1 += amp_k * math.sin(k * w * t)
        da1 += amp_k * (k * w) * math.cos(k * w * t)
    return a1, da1


def simulate_scallop(n_cycles: int = 3, n_eval: int = 2401) -> dict:
    """Integrate the asymmetric 1D scallop (a2 === 0)."""
    def rhs(t, y):
        a1, da1 = scallop_stroke(t)
        return rft_velocity(y[2], a1, 0.0, da1, 0.0)

    t_eval = np.linspace(0.0, float(n_cycles), n_eval)
    sol = solve_ivp(rhs, [0.0, float(n_cycles)], [0.0, 0.0, 0.0],
                    method="DOP853", rtol=1e-12, atol=1e-14, t_eval=t_eval)
    a1_arr = np.array([scallop_stroke(t)[0] for t in t_eval])
    da1_arr = np.array([scallop_stroke(t)[1] for t in t_eval])
    vx_arr = np.array([
        rft_velocity(sol.y[2, i], a1_arr[i], 0.0, da1_arr[i], 0.0)[0]
        for i in range(len(t_eval))
    ])
    v_pos = float(np.max(da1_arr))
    v_neg = float(-np.min(da1_arr))
    return {
        "t": t_eval,
        "x": sol.y[0],
        "y": sol.y[1],
        "theta": sol.y[2],
        "a1": a1_arr,
        "da1": da1_arr,
        "vx": vx_arr,
        "asym_ratio": max(v_pos, v_neg) / min(v_pos, v_neg),
        "peak_excursion": float(np.max(np.abs(sol.y[0]))),
        "net_end": sol.y[:, -1].copy(),
    }


def simulate_purcell(
    amp: float = 1.0,
    sgn: int = -1,
    n_cycles: int = 4,
    n_eval: int = 2401,
    time_warp: float = 0.0,
) -> dict:
    """Integrate Purcell's 3-link swimmer on a U-symmetric circular loop
    (phi0 = pi/4 so Delta_y = 0, Delta_theta = 0 to machine precision).
    sgn = -1 (CW in (a1,a2)) swims +x; sgn = +1 (CCW) swims -x.
    Optional time_warp in (-0.8, 0.8) tests time-reparameterization invariance."""
    phi0 = math.pi / 4.0

    def phase_and_rate(t: float) -> tuple[float, float]:
        w = 2.0 * math.pi
        s = t + (time_warp / w) * math.sin(w * t)
        ds = 1.0 + time_warp * math.cos(w * t)
        return phi0 + sgn * w * s, sgn * w * ds

    def rhs(t, y):
        phi, dphi = phase_and_rate(t)
        a1 = amp * math.cos(phi)
        da1 = -amp * math.sin(phi) * dphi
        a2 = amp * math.sin(phi)
        da2 =  amp * math.cos(phi) * dphi
        return rft_velocity(y[2], a1, a2, da1, da2)

    t_eval = np.linspace(0.0, float(n_cycles), n_eval)
    sol = solve_ivp(rhs, [0.0, float(n_cycles)], [0.0, 0.0, 0.0],
                    method="DOP853", rtol=1e-13, atol=1e-15, t_eval=t_eval)
    return {
        "t": t_eval,
        "x": sol.y[0],
        "y": sol.y[1],
        "theta": sol.y[2],
        "net_end": sol.y[:, -1].copy(),
    }


def verify_purcell_curvature() -> dict:
    """Verify the exact non-Abelian SE(2) curvature F_12^x(0,0) = -4/27 + 7/81 = -5/81
    against finite-difference connection + Lie bracket AND small-amplitude ODE."""
    eps = 1e-6
    c1_0 = rft_velocity(0.0, 0.0, 0.0, 1.0, 0.0)
    c2_0 = rft_velocity(0.0, 0.0, 0.0, 0.0, 1.0)
    c2_p = rft_velocity(0.0,  eps, 0.0, 0.0, 1.0)
    c2_m = rft_velocity(0.0, -eps, 0.0, 0.0, 1.0)
    c1_p = rft_velocity(0.0, 0.0,  eps, 1.0, 0.0)
    c1_m = rft_velocity(0.0, 0.0, -eps, 1.0, 0.0)
    dA2_da1 = (c2_p - c2_m) / (2.0 * eps)
    dA1_da2 = (c1_p - c1_m) / (2.0 * eps)
    F_abelian = float(dA2_da1[0] - dA1_da2[0])
    F_bracket = float(-(c1_0[2] * c2_0[1] - c2_0[2] * c1_0[1]))
    F_total = F_abelian + F_bracket

    # Small-amplitude CCW loop (A = 0.01): dx / (pi * A^2) -> F_total = -5/81
    small = simulate_purcell(amp=0.01, sgn=+1, n_cycles=1, n_eval=201)
    ode_ratio = float(small["net_end"][0] / (math.pi * 0.01 ** 2))
    return {
        "F_abelian": F_abelian,
        "F_abelian_exact": -4.0 / 27.0,
        "F_bracket": F_bracket,
        "F_bracket_exact": 7.0 / 81.0,
        "F_total": F_total,
        "F_total_exact": -5.0 / 81.0,
        "ode_ratio_A001": ode_ratio,
    }


# =============================================================================
# PART II: RIGID-BODY 3D SO(3) — THE FALLING CAT (EXACT L(t) === 0)
# =============================================================================

def skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def quintic_step(s: float) -> tuple[float, float]:
    """C^2 smooth step from 0 to 1 on s in [0, 1] with zero vel/accel at endpoints."""
    return (
        10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5,
        30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4,
    )


def cat_exact_gamma0(ratio_I2_I1: float = 4.0) -> float:
    """Exact half-bend angle gamma0 producing a +/-180 deg flip in one cycle:
    cos(g0) / (cos^2(g0) + r*sin^2(g0)) = 1/2
    => (r - 1)*c^2 + 2*c - r = 0  =>  c = (-1 + sqrt(1 + r*(r - 1))) / (r - 1).
    For r = 4: cos(g0) = (-1 + sqrt(13)) / 3."""
    r = ratio_I2_I1
    c = (-1.0 + math.sqrt(1.0 + r * (r - 1.0))) / (r - 1.0)
    return math.acos(c)


def cat_analytic_flip(gamma0: float, ratio_I2_I1: float) -> float:
    """Exact analytic rotation angle (radians) after one conical waist roll."""
    c = math.cos(gamma0)
    s = math.sin(gamma0)
    return 2.0 * math.pi * (1.0 - c / (c * c + ratio_I2_I1 * s * s))


def cat_omega_full_3d(
    g: float,
    dg: float,
    dpsi: float,
    I1: float = 1.0,
    I2: float = 4.0,
    m: float = 1.0,
    d: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve full 3D inertia equation I_tot * Omega = -L_shape in bend Frame F
    (zero analytic shortcut) and return (Omega, wA, wB, L_residual_in_F)."""
    a = np.array([math.sin(g), 0.0,  math.cos(g)])
    b = np.array([math.sin(g), 0.0, -math.cos(g)])
    IA = I1 * np.outer(a, a) + I2 * (np.eye(3) - np.outer(a, a))
    IB = I1 * np.outer(b, b) + I2 * (np.eye(3) - np.outer(b, b))
    rA = np.array([0.0, 0.0,  d * math.cos(g)])
    rB = np.array([0.0, 0.0, -d * math.cos(g)])
    Iorb = (
        m * ((rA @ rA) * np.eye(3) - np.outer(rA, rA))
        + m * ((rB @ rB) * np.eye(3) - np.outer(rB, rB))
    )
    Itot = IA + IB + Iorb
    wA_rel = np.array([0.0,  dg, 0.0]) + dpsi * a
    wB_rel = np.array([0.0, -dg, 0.0]) - dpsi * b
    L_shape = IA @ wA_rel + IB @ wB_rel
    Omega = -np.linalg.solve(Itot, L_shape)

    # Independent residual check of full inertial angular momentum in Frame F
    wA = Omega + wA_rel
    wB = Omega + wB_rel
    vA = np.cross(Omega, rA) + np.array([0.0, 0.0, -d * math.sin(g) * dg])
    vB = np.cross(Omega, rB) + np.array([0.0, 0.0,  d * math.sin(g) * dg])
    L_tot = IA @ wA + IB @ wB + m * np.cross(rA, vA) + m * np.cross(rB, vB)
    return Omega, wA, wB, L_tot


def simulate_cat(
    gamma0: float,
    I2: float = 4.0,
    mode: str = "ccw",
    n_eval: int = 1201,
) -> dict:
    """Integrate full 27-state SO(3) kinematics (R_F, R_A, R_B) on t in [0, 3]:
      mode = 'ccw': arch 0->g0, roll psi 0->+2*pi, unbend g0->0
      mode = 'cw':  arch 0->g0, roll psi 0->-2*pi, unbend g0->0
      mode = '1d':  arch 0->g0 (t in [0, 1.5]), unbend g0->0 (t in [1.5, 3]), psi === 0
    """
    I1, m, d = 1.0, 1.0, 1.0

    def shape(t: float) -> tuple[float, float, float, float]:
        if mode == "1d":
            if t < 1.5:
                st, dst = quintic_step(t / 1.5)
                return gamma0 * st, gamma0 * dst / 1.5, 0.0, 0.0
            else:
                st, dst = quintic_step((t - 1.5) / 1.5)
                return gamma0 * (1.0 - st), -gamma0 * dst / 1.5, 0.0, 0.0
        sgn = +1.0 if mode == "ccw" else -1.0
        if t < 1.0:
            st, dst = quintic_step(t)
            return gamma0 * st, gamma0 * dst, 0.0, 0.0
        elif t < 2.0:
            st, dst = quintic_step(t - 1.0)
            return gamma0, 0.0, sgn * 2.0 * math.pi * st, sgn * 2.0 * math.pi * dst
        else:
            st, dst = quintic_step(t - 2.0)
            return gamma0 * (1.0 - st), -gamma0 * dst, sgn * 2.0 * math.pi, 0.0

    def ode(t, y):
        RF = y[0:9].reshape(3, 3)
        RA = y[9:18].reshape(3, 3)
        RB = y[18:27].reshape(3, 3)
        g, dg, _, dpsi = shape(t)
        Omega, wA, wB, _ = cat_omega_full_3d(g, dg, dpsi, I1=I1, I2=I2, m=m, d=d)
        dRF = RF @ skew(Omega)
        dRA = skew(RF @ wA) @ RA
        dRB = skew(RF @ wB) @ RB
        return np.concatenate([dRF.ravel(), dRA.ravel(), dRB.ravel()])

    y0 = np.concatenate([np.eye(3).ravel(), np.eye(3).ravel(), np.eye(3).ravel()])
    t_eval = np.linspace(0.0, 3.0, n_eval)
    sol = solve_ivp(ode, [0.0, 3.0], y0, method="DOP853", rtol=1e-13, atol=1e-15, max_step=0.05, t_eval=t_eval)

    # Track instantaneous spine-roll angle of cat's dorsal stripe in space,
    # angular momentum residual, waist-joint continuity, and mirror torsion.
    max_L = 0.0
    max_waist_err = 0.0
    max_mirror_err = 0.0
    roll_rad = np.zeros(n_eval)
    g_arr = np.zeros(n_eval)
    Mz = np.diag([1.0, 1.0, -1.0])

    # Unwrapped inertial orientation angle of the cat's front dorsal stripe
    # projected onto the inertial xy-plane (exact roll around z when unbent;
    # smooth monotonic sweep during the conical roll phase).
    for i, t in enumerate(t_eval):
        g, dg, psi, dpsi = shape(t)
        g_arr[i] = g
        RF = sol.y[0:9, i].reshape(3, 3)
        RA = sol.y[9:18, i].reshape(3, 3)
        RB = sol.y[18:27, i].reshape(3, 3)
        _, _, _, L_F = cat_omega_full_3d(g, dg, dpsi, I1=I1, I2=I2, m=m, d=d)
        max_L = max(max_L, float(np.linalg.norm(RF @ L_F)))

        # Waist-joint continuity in inertial space:
        # front waist = rA_space - d * (RA @ e3), rear waist = rB_space + d * (RB @ e3)
        rA_s = RF @ np.array([0.0, 0.0,  d * math.cos(g)])
        rB_s = RF @ np.array([0.0, 0.0, -d * math.cos(g)])
        w_front = rA_s - d * (RA[:, 2])
        w_rear = rB_s + d * (RB[:, 2])
        max_waist_err = max(max_waist_err, float(np.linalg.norm(w_front - w_rear)))

        # Mirror symmetry across Frame F's xy-plane (exact zero waist torsion):
        # For a mirror-symmetric pair, Mz @ (RF^T RA) @ Mz == (RF^T RB)
        RA_F = RF.T @ RA
        RB_F = RF.T @ RB
        max_mirror_err = max(max_mirror_err, float(np.max(np.abs(Mz @ RA_F @ Mz - RB_F))))

        # Exact cumulative net body rotation around inertial +z:
        # Frame F angle theta_F + body-in-frame roll psi!
        theta_F = math.atan2(RF[1, 0], RF[0, 0])
        roll_rad[i] = theta_F

    # Unwrap Frame F angle and add psi(t) to obtain continuous net cat orientation
    theta_F_unwrapped = np.unwrap(roll_rad)
    psi_arr = np.array([shape(t)[2] for t in t_eval])
    cat_angle = theta_F_unwrapped + psi_arr

    RA_end = sol.y[9:18, -1].reshape(3, 3)
    RB_end = sol.y[18:27, -1].reshape(3, 3)
    end_angle_deg = math.degrees(cat_angle[-1])
    so3_err = float(np.max(np.abs(RA_end.T @ RA_end - np.eye(3))))
    return {
        "t": t_eval,
        "gamma": g_arr,
        "cat_angle_rad": cat_angle,
        "end_angle_deg": end_angle_deg,
        "RA_end": RA_end,
        "RB_end": RB_end,
        "max_RA_RB_diff": float(np.max(np.abs(RA_end - RB_end))),
        "max_L": max_L,
        "max_waist_err": max_waist_err,
        "max_mirror_err": max_mirror_err,
        "so3_err": so3_err,
    }


# =============================================================================
# PART III: 5-LIMIT TONNETZ — THE SYNTONIC COMMA PUMP (EXACT RATIONAL ARITHMETIC)
# =============================================================================

def cents(ratio: float | Fraction) -> float:
    return 1200.0 * math.log2(float(ratio))


def octave_fold(r: Fraction, lo: Fraction = Fraction(3, 4), hi: Fraction = Fraction(3, 2)) -> Fraction:
    """Keep triad voicings inside a warm vocal/cello register [lo, hi]."""
    while r < lo:
        r *= 2
    while r > hi:
        r /= 2
    return r


def build_comma_progression(kind: str, n_cycles: int) -> dict:
    """Construct exact rational 5-limit Just Intonation chord sequences where:
      - Every major triad is exact 4:5:6, every minor triad is exact 10:12:15.
      - Every consecutive chord pair shares an exact common-tone anchor with
        0.000000 cents drift.
    Returns exact chord list, anchor verification, and final holonomy ratio.
    """
    # Store each chord as (label, root_ratio_exact, quality, [voices_folded])
    chords = []
    max_triad_err_cents = 0.0
    max_anchor_err_cents = 0.0

    def check_triad(root: Fraction, third: Fraction, fifth: Fraction, quality: str) -> None:
        nonlocal max_triad_err_cents
        expected_3 = Fraction(5, 4) if quality == "maj" else Fraction(6, 5)
        expected_5 = Fraction(3, 2)
        e3 = abs(cents((third / root) / expected_3))
        e5 = abs(cents((fifth / root) / expected_5))
        max_triad_err_cents = max(max_triad_err_cents, e3, e5)

    def check_shared(prev_notes: list[Fraction], next_notes: list[Fraction]) -> None:
        nonlocal max_anchor_err_cents
        # Check modulo octaves that at least one common tone matches identically
        def pc(x: Fraction) -> Fraction:
            while x >= 2:
                x /= 2
            while x < 1:
                x *= 2
            return x
        p_pcs = [pc(x) for x in prev_notes]
        n_pcs = [pc(x) for x in next_notes]
        best = min(abs(cents(a / b)) for a in p_pcs for b in n_pcs)
        max_anchor_err_cents = max(max_anchor_err_cents, best)

    def make_triad(root: Fraction, quality: str) -> list[Fraction]:
        r3 = root * (Fraction(5, 4) if quality == "maj" else Fraction(6, 5))
        r5 = root * Fraction(3, 2)
        check_triad(root, r3, r5, quality)
        return [root, r3, r5]

    cur_C = Fraction(1, 1)
    prev_notes = None

    if kind == "1d_fifth":
        # 1D scallop control: C -> G -> C (stay on 1D fifth axis, lock G = 3/2)
        for cyc in range(n_cycles):
            seq = [
                ("C", cur_C, "maj"),
                ("G", cur_C * Fraction(3, 4), "maj"),   # shares G (3/2 = 2 * 3/4)
            ]
            for label, root, qual in seq:
                notes = make_triad(root, qual)
                if prev_notes is not None:
                    check_shared(prev_notes, notes)
                chords.append((label, root, qual, notes))
                prev_notes = notes
        # Final closing C
        notes = make_triad(cur_C, "maj")
        check_shared(prev_notes, notes)
        chords.append(("C", cur_C, "maj", notes))

    elif kind == "ccw_down":
        # 2D Benedetti downward comma pump: C -> Am -> Dm -> G -> C' (C' = 80/81 C)
        for cyc in range(n_cycles):
            r_C = cur_C
            r_Am = r_C * Fraction(5, 6)    # locks C & E!
            r_Dm = r_Am * Fraction(4, 3)   # locks A (fifth of Dm = 4/3 * 3/2 = 2 = oct(A))
            r_G  = r_Dm * Fraction(2, 3)   # locks D (fifth of G = 2/3 * 3/2 = 1 = D)
            seq = [("C", r_C, "maj"), ("Am", r_Am, "min"), ("Dm", r_Dm, "min"), ("G", r_G, "maj")]
            for label, root, qual in seq:
                notes = make_triad(root, qual)
                if prev_notes is not None:
                    check_shared(prev_notes, notes)
                chords.append((label, root, qual, notes))
                prev_notes = notes
            # Next C locks G' as fifth: C' = (4/3) * r_G = 80/81 * r_C
            cur_C = r_G * Fraction(4, 3)
        notes = make_triad(cur_C, "maj")
        check_shared(prev_notes, notes)
        chords.append(("C", cur_C, "maj", notes))

    elif kind == "cw_up":
        # Exact reversed 2D loop: C -> G -> Dm -> Am -> C'' (C'' = 81/80 C)
        for cyc in range(n_cycles):
            r_C  = cur_C
            r_G  = r_C * Fraction(3, 4)    # locks G (root of G = 3/4, fifth of C = 3/2)
            r_Dm = r_G * Fraction(3, 2)    # locks D (fifth of G = 9/8 = root of Dm)
            r_Am = r_Dm * Fraction(3, 4)   # locks A (fifth of Dm = 27/16 = 2 * root of Am)
            seq = [("C", r_C, "maj"), ("G", r_G, "maj"), ("Dm", r_Dm, "min"), ("Am", r_Am, "min")]
            for label, root, qual in seq:
                notes = make_triad(root, qual)
                if prev_notes is not None:
                    check_shared(prev_notes, notes)
                chords.append((label, root, qual, notes))
                prev_notes = notes
            # Next C locks C'' & E'' of Am: C'' = (6/5) * r_Am = 81/80 * r_C
            cur_C = r_Am * Fraction(6, 5)
        notes = make_triad(cur_C, "maj")
        check_shared(prev_notes, notes)
        chords.append(("C", cur_C, "maj", notes))
    else:
        raise ValueError(kind)

    return {
        "kind": kind,
        "chords": chords,
        "final_ratio": cur_C,
        "final_cents": cents(cur_C),
        "max_triad_err_cents": max_triad_err_cents,
        "max_anchor_err_cents": max_anchor_err_cents,
    }


def edo12_triad_freqs(label: str, base_C: float = F_C4) -> list[float]:
    """Fixed flat 12-EDO reference triads (0 cents holonomy drift, +/-13.7c thirds)."""
    semi = {
        "C":  (0, 4, 7),
        "Am": (-3, 0, 4),
        "Dm": (2, 5, 9),
        "G":  (-5, -1, 2),
    }[label]
    return [base_C * (2.0 ** (s / 12.0)) for s in semi]


# =============================================================================
# AUDIO SYNTHESIS HELPERS (WARM, PHASE-CONTINUOUS, ZERO-CLICK STEREO)
# =============================================================================

def smooth_env(n: int, fade_in_s: float = 0.04, fade_out_s: float = 0.06) -> np.ndarray:
    env = np.ones(n, dtype=np.float64)
    ni = min(int(fade_in_s * SAMPLE_RATE), n // 3)
    no = min(int(fade_out_s * SAMPLE_RATE), n // 3)
    if ni > 0:
        env[:ni] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ni)))
    if no > 0:
        env[-no:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, no)))
    return env


def synth_pitch_track(
    freqs: np.ndarray,
    amp: np.ndarray | float = 0.25,
    harmonics: tuple[tuple[int, float], ...] = ((1, 1.0), (2, 0.34), (3, 0.14), (4, 0.05)),
) -> np.ndarray:
    """Warm additive voice following a continuous instantaneous frequency array."""
    phase = 2.0 * math.pi * np.cumsum(freqs) / SAMPLE_RATE
    sig = np.zeros_like(phase)
    norm = sum(w for _, w in harmonics)
    for k, w in harmonics:
        sig += (w / norm) * np.sin(k * phase)
    return sig * amp


def synth_chord_voice(
    freqs: list[float],
    dur_s: float,
    amp: float = 0.26,
    attack_s: float = 0.025,
    release_s: float = 0.045,
) -> np.ndarray:
    """Rich organ/string-like triad with gentle upper harmonics so pure JI
    beatlessness vs 12-EDO beating and comma pitch drift are crystal clear."""
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = np.zeros(n, dtype=np.float64)
    harmonics = ((1, 1.00), (2, 0.42), (3, 0.20), (4, 0.08), (5, 0.04))
    h_norm = sum(w for _, w in harmonics) * len(freqs)
    for f in freqs:
        for k, w in harmonics:
            sig += (w / h_norm) * np.sin(2.0 * math.pi * (k * f) * t)
    return sig * amp * smooth_env(n, fade_in_s=attack_s, fade_out_s=release_s)


def synth_chime(freqs: list[float], dur_s: float = 0.55, amp: float = 0.18) -> np.ndarray:
    """Soft bell separator between movements."""
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = np.zeros(n, dtype=np.float64)
    for f in freqs:
        sig += np.sin(2.0 * math.pi * f * t) + 0.28 * np.sin(2.0 * math.pi * 2.0 * f * t)
    sig /= (len(freqs) * 1.28)
    env = np.exp(-5.5 * t) * smooth_env(n, fade_in_s=0.008, fade_out_s=0.04)
    return np.column_stack([sig * amp * env, sig * amp * env])


def silence(dur_s: float) -> np.ndarray:
    return np.zeros((int(round(dur_s * SAMPLE_RATE)), 2), dtype=np.float64)


# =============================================================================
# RENDER ALL 6 MOVEMENTS
# =============================================================================

def render_m1_scallop(sc: dict, dur_s: float = 4.8) -> np.ndarray:
    """M1: Asymmetric 1D Scallop (3 strokes).
    L = flap shape a1(t) + subtle pulse on snap velocity (you hear slow open / fast snap).
    R = lab displacement x(t) mapped to pitch around C4 = 264 Hz (+ faint C4 drone),
        lunging on each snap and returning to exact unison every stroke."""
    n = int(round(dur_s * SAMPLE_RATE))
    t_sim = np.linspace(sc["t"][0], sc["t"][-1], n)
    a1 = np.interp(t_sim, sc["t"], sc["a1"])
    da1 = np.interp(t_sim, sc["t"], sc["da1"])
    x = np.interp(t_sim, sc["t"], sc["x"])

    # L: flap motion mapped around A3 = 220 Hz, brightness swells on fast snap
    f_L = F_A3 * (2.0 ** (0.35 * a1))
    amp_L = 0.22 + 0.12 * np.clip(np.abs(da1) / np.max(np.abs(da1)), 0.0, 1.0)
    left = synth_pitch_track(f_L, amp_L)

    # R: lab displacement x(t) around C4 = 264 Hz (excursion +/- 3.5 semitones, exact 0 at stroke end)
    x_scale = 0.30 / max(sc["peak_excursion"], 1e-12)
    f_R = F_C4 * (2.0 ** (x_scale * x))
    ref_R = synth_pitch_track(np.full(n, F_C4), 0.10, harmonics=((1, 1.0), (2, 0.2)))
    right = synth_pitch_track(f_R, 0.26) + ref_R

    env = smooth_env(n, 0.06, 0.12)
    return np.column_stack([left * env, right * env])


def render_m2_purcell(cw: dict, ccw: dict, dur_s: float = 4.8) -> np.ndarray:
    """M2: Purcell's 3-Link Swimmer Chiral Mirror (4 closed cycles).
    L = CW loop (swims +x -> rises cleanly from C4 to G4, pure fifth).
    R = CCW loop (swims -x -> descends mirror-symmetrically from C4 to F3).
    Both start and end in identical body posture every cycle."""
    n = int(round(dur_s * SAMPLE_RATE))
    t_sim = np.linspace(cw["t"][0], cw["t"][-1], n)
    x_cw = np.interp(t_sim, cw["t"], cw["x"])
    x_ccw = np.interp(t_sim, ccw["t"], ccw["x"])

    # Map final 4-cycle displacement to an exact musical fifth (+7/12 octave = log2(3/2))
    x_end = abs(float(cw["net_end"][0]))
    semi_span = math.log2(3.0 / 2.0) / x_end  # so +/- x_end maps to 3/2 (G4) and 2/3 (F3)
    f_L = F_C4 * (2.0 ** (semi_span * x_cw))
    f_R = F_C4 * (2.0 ** (semi_span * x_ccw))

    # Add a 0.8 s sustained hold at the end so the final parted fifth/interval rings clearly
    n_hold = int(round(0.85 * SAMPLE_RATE))
    f_L_full = np.concatenate([f_L, np.full(n_hold, f_L[-1])])
    f_R_full = np.concatenate([f_R, np.full(n_hold, f_R[-1])])
    n_tot = len(f_L_full)

    # Subtle shared C4 starting anchor fading gently so you feel both parting from home
    t_tot = np.arange(n_tot, dtype=np.float64) / SAMPLE_RATE
    anchor = synth_pitch_track(np.full(n_tot, F_C4), 0.07 * np.exp(-0.45 * t_tot), harmonics=((1, 1.0),))
    left = synth_pitch_track(f_L_full, 0.28) + anchor
    right = synth_pitch_track(f_R_full, 0.28) + anchor

    env = smooth_env(n_tot, 0.06, 0.16)
    return np.column_stack([left * env, right * env])


def render_m3_cat_flip(cat_1d: dict, cat_2d: dict, dur_s: float = 4.4) -> np.ndarray:
    """M3: The Falling Cat (exact L(t) === 0).
    L = 1D bend-and-unbend (locked at A3 = 220 Hz, 0.000 deg net rotation).
    R = 2D no-twist conical roll (sweeps from A3 = 0 deg to E4 = 330 Hz = exact 180.000 deg)."""
    n_move = int(round(dur_s * SAMPLE_RATE))
    n_hold = int(round(1.0 * SAMPLE_RATE))
    t_sim = np.linspace(0.0, 3.0, n_move)
    ang_1d = np.interp(t_sim, cat_1d["t"], cat_1d["cat_angle_rad"])
    ang_2d = np.interp(t_sim, cat_2d["t"], cat_2d["cat_angle_rad"])
    g_1d = np.interp(t_sim, cat_1d["t"], cat_1d["gamma"])
    g_2d = np.interp(t_sim, cat_2d["t"], cat_2d["gamma"])

    ang_1d_f = np.concatenate([ang_1d, np.full(n_hold, ang_1d[-1])])
    ang_2d_f = np.concatenate([ang_2d, np.full(n_hold, ang_2d[-1])])
    g_1d_f = np.concatenate([g_1d, np.zeros(n_hold)])
    g_2d_f = np.concatenate([g_2d, np.zeros(n_hold)])
    n_tot = len(ang_1d_f)

    # Map orientation angle 0 -> pi cleanly from A3 (220 Hz) to exact fifth E4 (330 Hz)
    span_oct = math.log2(3.0 / 2.0) / math.pi
    f_L = F_A3 * (2.0 ** (span_oct * ang_1d_f))
    f_R = F_A3 * (2.0 ** (span_oct * ang_2d_f))

    # Gentle upper-harmonic shimmer proportional to waist bend gamma(t) so you hear BOTH cats arch & unbend!
    shimmer_L = synth_pitch_track(2.0 * f_L, 0.09 * (g_1d_f / np.max(g_2d)), harmonics=((2, 1.0), (3, 0.4)))
    shimmer_R = synth_pitch_track(2.0 * f_R, 0.09 * (g_2d_f / np.max(g_2d)), harmonics=((2, 1.0), (3, 0.4)))

    left = synth_pitch_track(f_L, 0.28) + shimmer_L
    right = synth_pitch_track(f_R, 0.28) + shimmer_R
    env = smooth_env(n_tot, 0.06, 0.18)
    return np.column_stack([left * env, right * env])


def render_m4_gauss_bonnet(cat_sphere: dict, cat_slender: dict, dur_s: float = 4.0) -> np.ndarray:
    """M4: Gauss-Bonnet Leverage on the exact same 29.71 deg cone.
    L = isotropic sphere-halves (I2 = I1) -> pure solid angle 47.33 deg.
    R = slender cat (I2 = 4*I1) -> 3.803x leverage -> exact 180.000 deg flip (E4)."""
    n_move = int(round(dur_s * SAMPLE_RATE))
    n_hold = int(round(1.0 * SAMPLE_RATE))
    t_sim = np.linspace(0.0, 3.0, n_move)
    ang_sph = np.interp(t_sim, cat_sphere["t"], cat_sphere["cat_angle_rad"])
    ang_cat = np.interp(t_sim, cat_slender["t"], cat_slender["cat_angle_rad"])

    ang_sph_f = np.concatenate([ang_sph, np.full(n_hold, ang_sph[-1])])
    ang_cat_f = np.concatenate([ang_cat, np.full(n_hold, ang_cat[-1])])
    n_tot = len(ang_sph_f)

    span_oct = math.log2(3.0 / 2.0) / math.pi
    f_L = F_A3 * (2.0 ** (span_oct * ang_sph_f))
    f_R = F_A3 * (2.0 ** (span_oct * ang_cat_f))

    left = synth_pitch_track(f_L, 0.29)
    right = synth_pitch_track(f_R, 0.29)
    env = smooth_env(n_tot, 0.06, 0.18)
    return np.column_stack([left * env, right * env])


def render_m5_comma_vs_edo(prog_1d: dict, prog_down: dict) -> np.ndarray:
    """M5: 1D Fifth-Chain Scallop (2 cycles) followed by 2D Syntonic Comma Pump (6 cycles).
    L = fixed flat 12-EDO connection (returns to exact 264.00 Hz every cycle).
    R = 100% pure beatless 5-limit Just Intonation locking every common tone:
        zero drift on C-G-C, then sliding -21.51 cents/cycle to -129.04 cents!"""
    segs = []
    # Part 5a: 1D control C -> G -> C -> G -> C (zero drift)
    for i, (label, _, _, notes) in enumerate(prog_1d["chords"]):
        dur = 0.34 if i < len(prog_1d["chords"]) - 1 else 0.58
        f_L = edo12_triad_freqs(label)
        f_R = [F_C4 * float(x) for x in notes]
        segs.append(np.column_stack([synth_chord_voice(f_L, dur), synth_chord_voice(f_R, dur)]))

    segs.append(silence(0.22))

    # Part 5b: 6 cycles of 2D Benedetti loop C -> Am -> Dm -> G -> C'
    n_ch = len(prog_down["chords"])
    for i, (label, _, _, notes) in enumerate(prog_down["chords"]):
        dur = 0.21 if i < n_ch - 1 else 1.40   # hold final C so the -129c tear rings vividly
        f_L = edo12_triad_freqs(label)
        f_R = [F_C4 * float(x) for x in notes]
        segs.append(np.column_stack([synth_chord_voice(f_L, dur), synth_chord_voice(f_R, dur)]))

    return np.vstack(segs)


def render_m6_chiral_comma(prog_down: dict, prog_up: dict) -> np.ndarray:
    """M6: Chiral Comma Mirror (6 cycles).
    L = CCW downward pump (C-Am-Dm-G-C, -21.51 c/cycle -> -129.04 c).
    R = CW upward pump    (C-G-Dm-Am-C, +21.51 c/cycle -> +129.04 c).
    Both 100% pure beatless JI locking every common tone; final held C chords
    part by 12 exact syntonic commas = 258.08 cents (> a whole tone)."""
    segs = []
    n_ch = len(prog_down["chords"])
    assert len(prog_up["chords"]) == n_ch
    for i in range(n_ch):
        dur = 0.22 if i < n_ch - 1 else 1.60
        f_L = [F_C4 * float(x) for x in prog_down["chords"][i][3]]
        f_R = [F_C4 * float(x) for x in prog_up["chords"][i][3]]
        segs.append(np.column_stack([synth_chord_voice(f_L, dur), synth_chord_voice(f_R, dur)]))
    return np.vstack(segs)


def write_wav(path: str, stereo: np.ndarray) -> tuple[float, float]:
    peak = float(np.max(np.abs(stereo)))
    scale = 0.90 / peak if peak > 1e-12 else 1.0
    data = np.clip(stereo * scale, -1.0, 1.0)
    pcm = (data * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    rms = float(np.sqrt(np.mean(data ** 2)))
    return float(np.max(np.abs(data))), rms


# =============================================================================
# MAIN: RUN ALL EXACT VERIFICATIONS & RENDER STEREO WAV
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()

    # --- PART I ---
    sc = simulate_scallop(n_cycles=3)
    purcell_cw = simulate_purcell(amp=1.0, sgn=-1, n_cycles=4)
    purcell_ccw = simulate_purcell(amp=1.0, sgn=+1, n_cycles=4)
    purcell_warp = simulate_purcell(amp=1.0, sgn=-1, n_cycles=1, time_warp=0.65)
    purcell_1cyc = simulate_purcell(amp=1.0, sgn=-1, n_cycles=1, time_warp=0.0)
    curv = verify_purcell_curvature()

    # --- PART II ---
    g0 = cat_exact_gamma0(ratio_I2_I1=4.0)
    cat_1d = simulate_cat(g0, I2=4.0, mode="1d")
    cat_ccw = simulate_cat(g0, I2=4.0, mode="ccw")
    cat_cw = simulate_cat(g0, I2=4.0, mode="cw")
    cat_sph = simulate_cat(g0, I2=1.0, mode="ccw")
    solid_angle_deg = math.degrees(2.0 * math.pi * (1.0 - math.cos(g0)))
    analytic_cat_deg = math.degrees(cat_analytic_flip(g0, 4.0))

    # --- PART III ---
    prog_1d = build_comma_progression("1d_fifth", n_cycles=2)
    prog_down = build_comma_progression("ccw_down", n_cycles=6)
    prog_up = build_comma_progression("cw_up", n_cycles=6)

    # --- RENDER WAV ---
    gap = silence(0.35)
    chime_a = synth_chime([F_C4, F_E4, F_G4], dur_s=0.50)
    chime_b = synth_chime([F_A3, F_E4], dur_s=0.50)
    chime_c = synth_chime([F_C4, F_G4], dur_s=0.50)

    m1 = render_m1_scallop(sc)
    m2 = render_m2_purcell(purcell_cw, purcell_ccw)
    m3 = render_m3_cat_flip(cat_1d, cat_ccw)
    m4 = render_m4_gauss_bonnet(cat_sph, cat_ccw)
    m5 = render_m5_comma_vs_edo(prog_1d, prog_down)
    m6 = render_m6_chiral_comma(prog_down, prog_up)

    full = np.vstack([
        silence(0.20),
        m1, gap, chime_a, gap,
        m2, gap, chime_b, gap,
        m3, gap, chime_b, gap,
        m4, gap, chime_c, gap,
        m5, gap, chime_c, gap,
        m6, silence(0.30),
    ])

    out_wav = os.path.join(os.path.dirname(os.path.abspath(__file__)), "16_holonomy_keyhole.wav")
    peak, rms = write_wav(out_wav, full)
    dur_total = len(full) / SAMPLE_RATE
    elapsed = time.perf_counter() - t0

    # --- PRINT DIAGNOSTICS ---
    print("=" * 78)
    print("EXPERIMENT 16: THE HOLONOMY KEYHOLE")
    print("  Purcell's Scallop | The Falling Cat (L === 0) | The Syntonic Comma Pump")
    print("=" * 78)

    print("\n[PART I] STOKES HYDRODYNAMICS (Exact Resistive Force Theory, c_perp/c_par = 2)")
    print(f"  M1 Asymmetric 1D Scallop (3 cycles, snap/open speed ratio = {sc['asym_ratio']:.3f}x):")
    print(f"     peak transient excursion |x|_max = {sc['peak_excursion']:.6f}")
    print(f"     net end (dx, dy, dtheta)         = ({sc['net_end'][0]:+.3e}, {sc['net_end'][1]:+.3e}, {sc['net_end'][2]:+.3e})")
    print(f"  M2 Purcell 3-Link Swimmer (A = 1.0, U-symmetric loop, 4 cycles):")
    print(f"     CW  (+x swim): dx = {purcell_cw['net_end'][0]:+.12f}, |dy| = {abs(purcell_cw['net_end'][1]):.2e}, |dth| = {abs(purcell_cw['net_end'][2]):.2e}")
    print(f"     CCW (-x swim): dx = {purcell_ccw['net_end'][0]:+.12f}, |dy| = {abs(purcell_ccw['net_end'][1]):.2e}, |dth| = {abs(purcell_ccw['net_end'][2]):.2e}")
    print(f"     chiral symmetry |dx_CW + dx_CCW| = {abs(purcell_cw['net_end'][0] + purcell_ccw['net_end'][0]):.2e}")
    print(f"     time-reparam invariance (warp=0.65, 1 cyc): |dx_warp - dx_unif| = {abs(purcell_warp['net_end'][0] - purcell_1cyc['net_end'][0]):.2e}")
    print(f"     non-Abelian SE(2) curvature at (0,0):")
    print(f"       Abelian curl dA_2 - dA_1       = {curv['F_abelian']:+.12f} (exact -4/27 = {curv['F_abelian_exact']:+.12f})")
    print(f"       Lie bracket -[A_1, A_2]_x      = {curv['F_bracket']:+.12f} (exact +7/81 = {curv['F_bracket_exact']:+.12f})")
    print(f"       total F_12^x = dA - [A1,A2]    = {curv['F_total']:+.12f} (exact -5/81 = {curv['F_total_exact']:+.12f})")
    print(f"       small-loop ODE dx/(pi*A^2)     = {curv['ode_ratio_A001']:+.12f} (A = 0.01)")

    print("\n[PART II] 3D RIGID-BODY FALLING CAT (Full 27-state SO(3) ODE, L(t) === 0)")
    print(f"  Exact algebraic flip bend: cos(g0) = (-1+sqrt(13))/3 => g0 = {math.degrees(g0):.6f} deg (total 2g0 = {math.degrees(2*g0):.6f} deg)")
    print(f"  M3 1D Spine Arch Control (psi === 0):")
    print(f"     net flip = {cat_1d['end_angle_deg']:+.12f} deg, max |L(t)| = {cat_1d['max_L']:.2e}, max waist err = {cat_1d['max_waist_err']:.2e}")
    print(f"  M3 2D Slender Cat CCW (I2/I1 = 4, no-twist waist roll):")
    print(f"     net flip = {cat_ccw['end_angle_deg']:+.12f} deg (analytic = {analytic_cat_deg:+.12f} deg)")
    print(f"     max |L(t)| = {cat_ccw['max_L']:.2e}, waist err = {cat_ccw['max_waist_err']:.2e}, mirror torsion err = {cat_ccw['max_mirror_err']:.2e}")
    print(f"     |RA_end - RB_end| = {cat_ccw['max_RA_RB_diff']:.2e}, |RA_end - diag(-1,-1,1)| = {np.max(np.abs(cat_ccw['RA_end'] - np.diag([-1,-1,1]))):.2e}")
    print(f"     2D Slender Cat CW reverse: net flip = {cat_cw['end_angle_deg']:+.12f} deg, max |L(t)| = {cat_cw['max_L']:.2e}")
    print(f"  M4 Gauss-Bonnet Leverage (same g0 = {math.degrees(g0):.4f} deg cone):")
    print(f"     Isotropic spheres (I2/I1 = 1): net flip = {cat_sph['end_angle_deg']:+.10f} deg (solid angle 2pi(1-cos g0) = {solid_angle_deg:+.10f} deg)")
    print(f"     Slender cat       (I2/I1 = 4): net flip = {cat_ccw['end_angle_deg']:+.10f} deg (leverage = {cat_ccw['end_angle_deg']/cat_sph['end_angle_deg']:.4f}x)")

    print("\n[PART III] 5-LIMIT TONNETZ SYNTONIC COMMA PUMP (Exact Rational Fraction Arithmetic)")
    print(f"  M5a 1D Fifth-Chain Scallop (C-G-C x2):")
    print(f"     ratio = {prog_1d['final_ratio']} ({prog_1d['final_cents']:+.6f} cents), max triad err = {prog_1d['max_triad_err_cents']:.2e} c, max anchor err = {prog_1d['max_anchor_err_cents']:.2e} c")
    print(f"  M5b 2D Benedetti Loop CCW (C-Am-Dm-G-C x6, vs fixed 12-EDO):")
    print(f"     per-cycle holonomy = 80/81 ({cents(Fraction(80, 81)):+.6f} cents)")
    print(f"     after 6 cycles     = {prog_down['final_ratio']} = {float(prog_down['final_ratio']):.8f} ({prog_down['final_cents']:+.6f} cents, C4: 264.00 -> {F_C4*float(prog_down['final_ratio']):.2f} Hz)")
    print(f"     max triad err = {prog_down['max_triad_err_cents']:.2e} c, max common-tone anchor err = {prog_down['max_anchor_err_cents']:.2e} c")
    print(f"  M6 Chiral Comma Mirror (L = CCW x6, R = CW x6, both 100% pure JI):")
    print(f"     CW after 6 cycles  = {prog_up['final_ratio']} = {float(prog_up['final_ratio']):.8f} ({prog_up['final_cents']:+.6f} cents, C4: 264.00 -> {F_C4*float(prog_up['final_ratio']):.2f} Hz)")
    split_ratio = prog_up["final_ratio"] / prog_down["final_ratio"]
    print(f"     total L/R split    = (81/80)^12 = {float(split_ratio):.8f} ({cents(split_ratio):+.6f} cents = 12 syntonic commas!)")

    print("\n[AUDIO]")
    print(f"  Saved: {out_wav}")
    print(f"  Duration = {dur_total:.2f} s | Sample rate = {SAMPLE_RATE} Hz | Peak = {peak:.3f} | RMS = {rms:.4f} | Runtime = {elapsed:.2f} s")
    print("=" * 78)


if __name__ == "__main__":
    main()
