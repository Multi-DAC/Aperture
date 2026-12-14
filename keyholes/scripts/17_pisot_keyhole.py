"""Experiment 17: The Pisot Keyhole (Loop Cancellation, the Spectral Trinity, and the Rauzy Strip).

Inspired by Chunqing Liu & Chuyu Liu's Lean-verified proof of the Pisot
Substitution Conjecture via geometric loop cancellation on the integer grid,
and by Clawd's Drift essay "Every Gate a Machine Can Keep" (2026-12-12).

Explores four blind spots ("keyholes") in 1D symbolic dynamics & quasicrystal
diffraction where identical incidence matrices, identical eigenvectors and
letter frequencies, identical zero topological entropy, or identical flat white
power spectra hide completely different dynamical worlds:

  1. THE SAME-MATRIX KEYHOLE (Reducible Pisot: Periodic vs. Thue-Morse):
     - Both Periodic (a -> ab, b -> ab) and Thue-Morse (a -> ab, b -> ba) share
       the EXACT SAME incidence matrix M = [[1, 1], [1, 1]], eigenvalues {2, 0}
       (reducible Pisot: chi(x) = x(x - 2)), letter frequencies (1/2, 1/2), and
       zero topological entropy (h_top = 0).
     - On the unit-square grid loop (ab, ba), Periodic collapses to 0/2048
       non-coincident steps immediately, whereas Thue-Morse has ZERO coincidence
       anywhere (2048/2048 = 100%, one giant unpinched loop growing as 2^n).
     - In direct bandlimited crystal audio (raw +/-1 sequence clocked at
       f_c = 1470 Hz, no external synth: the audible spectrum IS the exact
       diffraction measure |S(f)|^2), Periodic locks 100% onto a single Bragg
       line at 735.0 Hz (alpha = 1.000), while Thue-Morse has ZERO Bragg peaks
       and produces a singular-continuous Riesz-product fractal shimmer centered
       at f_c/3 = 490.0 Hz scaling as exact N^(log_2(3/2)) = N^0.58496.

  2. THE PISOT DIVIDE (Fibonacci M_Fib vs. Shifted Fibonacci M_Fib + 3I):
     - Fibonacci (a -> ab, b -> a, M = [[1, 1], [1, 0]]) and Shifted Fibonacci
       (a -> aaaab, b -> abbb, M + 3I = [[4, 1], [1, 3]], chi = x^2 - 7x + 11,
       gcd(7, 11) = 1 so zero rational odometer) share the EXACT SAME
       eigenvectors, EXACT SAME letter frequencies (1/phi, 1/phi^2), EXACT SAME
       quadratic field Q(sqrt(5)), irreducibility over Q, and zero entropy.
     - Only the conjugate eigenvalue crosses the unit circle:
         Fibonacci:         lam1 = phi = 1.6180,  |lam2| = 1/phi = 0.6180 < 1 (Pisot)
         Shifted Fibonacci: lam1 = 3+phi = 4.6180, lam2  = 3-1/phi = 2.3820 > 1 (non-Pisot)
     - Consequences across three apertures:
         * Transverse walk Pi_perp W(k): Fibonacci stays trapped forever inside
           the exact Rauzy strip of width (1+phi)/sqrt(1+phi^2) = 1.3763819205;
           Shifted Fibonacci explodes super-diffusively as N^(ln lam2 / ln lam1)
           = N^0.5673 (290x wider by N = 32,768).
         * Unit-square loop (ab, ba): Fibonacci freezes at exact length 2
           (max_bubble = 2, 0.048% at n=16); Shifted Fibonacci refuses to pinch
           (72.3% in a single unpinched loop growing at full rate lam1^n).
         * Diffraction audio: Fibonacci sings a pure-point golden Bragg bell
           (alpha = 1.00, 70.5% in 561.50 Hz, 89.7% in top 10 golden peaks);
           Shifted Fibonacci dissolves into a continuous spectral cloud
           (max(I)/N -> 0, alpha ~ 0.75 < 1).

  3. THE 3-LETTER PISOT FRONTIER (Tribonacci vs. RauzyAlt, Same 3x3 Matrix):
     - Beyond 2 letters (settled by Barge-Diamond 2002 / Hollander-Solomyak 2003),
       d >= 3 irreducible Pisot substitutions project onto 2D Rauzy fractals.
     - Tribonacci (a -> ab, b -> ac, c -> a) and RauzyAlt (a -> ab, b -> ca, c -> a)
       share the EXACT SAME unimodular irreducible Pisot matrix M_Trib
       (lam1 = 1.83929, |lam_{2,3}| = 0.73735 < 1).
     - Unlike Fibonacci's constant length-2 loop, 3D walks separate into many
       pinched bubbles — yet BOTH freeze at finite maximum bubble size
       (max_bubble = 6 for Tribonacci, max_bubble = 19 for RauzyAlt) and both
       grow strictly slower than lam1^n (boundary rates ~1.40 vs ~1.73 < 1.8393),
       sending non-coincident loop density to 0.
     - Both have pure-point Bragg spectra (alpha ~ 0.99-1.00) on the EXACT SAME
       frequency lattice Z[lam1] (identical 670.78 Hz primary peak), while
       RauzyAlt's jagged 2D fractal boundary redistributes overtone power across
       higher Bragg harmonics — same quasicrystal pitch lattice, richer timbre.

  4. THE SPECTRAL TRINITY & WHITE-NOISE KEYHOLE (Rudin-Shapiro vs. i.i.d. Coins):
     - Deterministic zero-entropy substitutions span ALL THREE Lebesgue spectral
       types: Pure Point (Fibonacci), Singular Continuous (Thue-Morse), and
       Absolutely Continuous (Rudin-Shapiro, p(16) = 120 vs 14,463 for i.i.d.).
     - Rudin-Shapiro P_14 and i.i.d. random coin flips produce audibly twin flat
       white noise across the entire Brillouin zone [0, 735 Hz], while the
       deterministic Rudin-Shapiro twin pair (P_14, Q_14) satisfies exact
       frequency-by-frequency complementarity |P_14(k)|^2 + |Q_14(k)|^2 === 2N
       to ~1e-15 (and max |P_14|^2 / N <= 2.000 forever).

Movements rendered to 17_pisot_keyhole.wav (44.1 kHz stereo, ~43 s):
  M1. Same Matrix, Opposite Worlds (L = Periodic, R = Thue-Morse, direct crystal)
  M2. The Pisot Divide (L = Fibonacci M_Fib, R = Shifted Fibonacci M_Fib + 3I)
  M3. The Rauzy Strip Walk (L = Fibonacci trapped in 1.376 strip, R = Non-Pisot escape)
  M4. 3-Letter Pisot Frontier (L = Tribonacci, R = RauzyAlt, same 3x3 matrix)
  M5. The Lebesgue Spectral Trinity (all h_top = 0: Fibonacci -> Thue-Morse -> Rudin-Shapiro)
  M6. The White-Noise Keyhole (Rudin-Shapiro P_14 vs i.i.d. Coins, then P_14 + Q_14 twin)
"""
from __future__ import annotations

import math
import os
import time
import wave
import numpy as np


SAMPLE_RATE = 44100
CHIP_RATE = 1470          # exact divisor: 44100 / 1470 = 30 samples/symbol
UPSAMPLE = SAMPLE_RATE // CHIP_RATE
NYQUIST_HZ = CHIP_RATE / 2.0  # 735.0 Hz

PHI = (1.0 + math.sqrt(5.0)) / 2.0
F_A3 = 220.0
F_E4 = 330.0
F_B4 = 495.0


# =============================================================================
# SUBSTITUTION ENGINE & GEOMETRIC LOOP DIAGNOSTICS
# =============================================================================

def apply_subst(word: str, rules: dict[str, str], n: int) -> str:
    w = word
    for _ in range(n):
        w = "".join(rules[c] for c in w)
    return w


def incidence_matrix(rules: dict[str, str], alphabet: str) -> np.ndarray:
    d = len(alphabet)
    idx = {c: i for i, c in enumerate(alphabet)}
    M = np.zeros((d, d), dtype=np.int64)
    for j, ch in enumerate(alphabet):
        for c in rules[ch]:
            M[idx[c], j] += 1
    return M


def balanced_pair_decomp(u: str, v: str, alphabet: str) -> dict:
    """Walk u and v step by step on Z^d and measure grid-edge coincidence.
    Step k is coincident iff ab(u[:k]) == ab(v[:k]) AND u[k] == v[k].
    Max bubble is the longest contiguous non-coincident run (minimal pinched loop)."""
    idx = {c: i for i, c in enumerate(alphabet)}
    d = len(alphabet)
    cu = [0] * d
    cv = [0] * d
    coinc = 0
    max_bubble = 0
    cur_bubble = 0
    for a, b in zip(u, v):
        same_pos = (cu == cv)
        if same_pos and a == b:
            coinc += 1
            cur_bubble = 0
        else:
            cur_bubble += 1
            if cur_bubble > max_bubble:
                max_bubble = cur_bubble
        cu[idx[a]] += 1
        cv[idx[b]] += 1
    assert cu == cv, "Pair (u, v) is not abelianization-balanced!"
    L = len(u)
    non_coinc = L - coinc
    return {
        "length": L,
        "coinc": coinc,
        "non_coinc": non_coinc,
        "non_coinc_frac": non_coinc / L,
        "max_bubble": max_bubble,
    }


def rudin_shapiro_pair(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Shapiro complementary +/-1 sequences of length 2^m."""
    P = np.array([1.0], dtype=np.float64)
    Q = np.array([1.0], dtype=np.float64)
    for _ in range(m):
        P, Q = np.concatenate([P, Q]), np.concatenate([P, -Q])
    return P, Q


def word_complexity(arr: np.ndarray, lengths: tuple[int, ...] = (2, 4, 8, 12, 16)) -> list[int]:
    s = "".join("1" if v > 0 else "0" for v in arr)
    return [len({s[i : i + n] for i in range(len(s) - n + 1)}) for n in lengths]


def spectral_metrics(arr: np.ndarray, pad_factor: int = 4) -> dict:
    """Compute exact normalized diffraction periodogram I(xi) = |S_N(xi)|^2 / N
    for zero-mean unit-variance signal."""
    x = np.asarray(arr, dtype=np.float64)
    x = x - np.mean(x)
    s = np.std(x)
    if s > 0.0:
        x = x / s
    N = len(x)

    # Unpadded exact Parseval energy concentration
    F_exact = np.fft.rfft(x)
    I_exact = (np.abs(F_exact) ** 2) / N
    I_exact[0] = 0.0
    wts = np.full_like(I_exact, 2.0)
    wts[0] = 1.0
    if N % 2 == 0:
        wts[-1] = 1.0
    probs = (I_exact * wts) / np.sum(I_exact * wts)
    top1_frac = float(np.max(probs))
    top10_frac = float(np.sum(np.sort(probs)[-10:]))
    eff_bins = float(1.0 / np.sum(probs ** 2))

    # Zero-padded for accurate off-grid Bragg peak height & frequency
    F_pad = np.fft.rfft(x, n=pad_factor * N)
    I_pad = (np.abs(F_pad) ** 2) / N
    I_pad[0] = 0.0
    k_max = int(np.argmax(I_pad))
    peak_I = float(I_pad[k_max])
    peak_xi = k_max / (pad_factor * N)

    # Top 5 separated peaks
    idx_sorted = np.argsort(I_pad)[::-1]
    peaks = []
    min_sep = max(16, int(0.008 * pad_factor * N))
    for idx in idx_sorted:
        if all(abs(int(idx) - p[0]) > min_sep for p in peaks):
            xi = int(idx) / (pad_factor * N)
            peaks.append((int(idx), xi, xi * CHIP_RATE, float(I_pad[idx] / N)))
        if len(peaks) == 5:
            break

    return {
        "N": N,
        "peak_I": peak_I,
        "peak_I_over_N": peak_I / N,
        "peak_xi": peak_xi,
        "peak_hz": peak_xi * CHIP_RATE,
        "top1_frac": top1_frac,
        "top10_frac": top10_frac,
        "eff_bins": eff_bins,
        "top_peaks": peaks,
    }


def bragg_scaling_exponent(arr: np.ndarray, sizes: tuple[int, ...] = (512, 2048, 8192, 32768)) -> tuple[list[float], float]:
    """Measure max(I(xi)) ~ N^alpha across sizes.
    alpha = 1.0: pure point Bragg; 0 < alpha < 1: singular continuous; alpha ~ 0: abs continuous."""
    vals = []
    used = []
    for N in sizes:
        if N > len(arr):
            break
        m = spectral_metrics(arr[:N], pad_factor=4)
        vals.append(m["peak_I"])
        used.append(N)
    alpha = math.log(vals[-1] / vals[0]) / math.log(used[-1] / used[0])
    return vals, alpha


# =============================================================================
# DIRECT BANDLIMITED PHYSICAL CRYSTAL WAVEFORM SYNTHESIS
# =============================================================================

def smooth_env(n: int, fade_in_s: float = 0.045, fade_out_s: float = 0.055) -> np.ndarray:
    env = np.ones(n, dtype=np.float64)
    ni = min(int(fade_in_s * SAMPLE_RATE), n // 3)
    no = min(int(fade_out_s * SAMPLE_RATE), n // 3)
    if ni > 0:
        env[:ni] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ni)))
    if no > 0:
        env[-no:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, no)))
    return env


def crystal_waveform(seq: np.ndarray, target_rms: float = 0.14) -> tuple[np.ndarray, float]:
    """Exact Nyquist bandlimited interpolation of discrete crystal sequence seq[n]
    at CHIP_RATE = 1470 Hz (UPSAMPLE = 30 -> 44,100 Hz).

    No synthetic oscillators: the audible spectrum in (0, 735 Hz] IS the exact
    diffraction measure |S_N(f)|^2 of the substitution sequence.
    Returns (audio_array, max_interp_error_at_lattice_points)."""
    x = np.asarray(seq, dtype=np.float64)
    x = x - np.mean(x)
    s = np.std(x)
    if s > 0.0:
        x = x / s
    N = len(x)
    assert N % 2 == 0, "Use even crystal length for exact Nyquist halving"

    X = np.fft.rfft(x)
    X[0] = 0.0  # kill DC
    # Exact sinc-interpolation Nyquist halving for even N
    X_nyq_adj = X.copy()
    X_nyq_adj[-1] *= 0.5

    M = UPSAMPLE * N
    X_pad = np.zeros(M // 2 + 1, dtype=np.complex128)
    X_pad[: len(X_nyq_adj)] = X_nyq_adj * UPSAMPLE
    y_raw = np.fft.irfft(X_pad, n=M)

    # Verify exact lattice interpolation against zero-mean unit-var crystal
    interp_err = float(np.max(np.abs(y_raw[::UPSAMPLE] - x)))

    rms = float(np.sqrt(np.mean(y_raw ** 2)))
    y = y_raw * (target_rms / max(rms, 1e-12))
    # Soft safety limiter only if crest factor is unusually sharp (never hits for normal rms)
    peak = float(np.max(np.abs(y)))
    if peak > 0.85:
        y = y * (0.85 / peak)
    return y, interp_err


def take_slice(sig: np.ndarray, dur_s: float, fade_in_s: float = 0.045, fade_out_s: float = 0.055) -> np.ndarray:
    n = int(round(dur_s * SAMPLE_RATE))
    assert n <= len(sig), f"Requested {n} samples > crystal length {len(sig)}"
    return sig[:n] * smooth_env(n, fade_in_s=fade_in_s, fade_out_s=fade_out_s)


def synth_pitch_track(
    freqs: np.ndarray,
    amp: float = 0.22,
    harmonics: tuple[tuple[int, float], ...] = ((1, 1.0), (2, 0.30), (3, 0.12), (4, 0.04)),
) -> np.ndarray:
    phase = 2.0 * math.pi * np.cumsum(freqs) / SAMPLE_RATE
    sig = np.zeros_like(phase)
    norm = sum(w for _, w in harmonics)
    for k, w in harmonics:
        sig += (w / norm) * np.sin(k * phase)
    return sig * amp


def synth_chime(freqs: list[float], dur_s: float = 0.50, amp: float = 0.15) -> np.ndarray:
    n = int(round(dur_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = np.zeros(n, dtype=np.float64)
    for f in freqs:
        sig += np.sin(2.0 * math.pi * f * t) + 0.25 * np.sin(2.0 * math.pi * 2.0 * f * t)
    sig /= (len(freqs) * 1.25)
    env = np.exp(-5.8 * t) * smooth_env(n, fade_in_s=0.008, fade_out_s=0.04)
    return np.column_stack([sig * amp * env, sig * amp * env])


def silence(dur_s: float) -> np.ndarray:
    return np.zeros((int(round(dur_s * SAMPLE_RATE)), 2), dtype=np.float64)


def stereo_compare(
    sig_L: np.ndarray,
    sig_R: np.ndarray,
    solo_s: float = 2.0,
    duet_s: float = 2.2,
    gap_s: float = 0.14,
) -> np.ndarray:
    """Play L solo -> tiny breath -> R solo -> tiny breath -> L & R stereo parallax."""
    n_solo = int(round(solo_s * SAMPLE_RATE))
    n_duet = int(round(duet_s * SAMPLE_RATE))
    z_solo = np.zeros(n_solo, dtype=np.float64)

    part_L = np.column_stack([take_slice(sig_L, solo_s), z_solo])
    part_R = np.column_stack([z_solo, take_slice(sig_R, solo_s)])
    # Use a fresh offset for the duet so both keep flowing naturally
    off = n_solo
    duet_L = sig_L[off : off + n_duet] * smooth_env(n_duet)
    duet_R = sig_R[off : off + n_duet] * smooth_env(n_duet)
    part_duet = np.column_stack([duet_L, duet_R])

    g = silence(gap_s)
    return np.vstack([part_L, g, part_R, g, part_duet])


def render_m3_rauzy_walk(
    walk_fib: np.ndarray,
    walk_sfb: np.ndarray,
    dur_s: float = 5.4,
    n_steps: int = 2048,
) -> np.ndarray:
    """Direct pitch-track sonification of the exact transverse walk height
    h(k) = <W(k), u_2> across k = 0..2047 on the EXACT SAME logarithmic ruler
    (1 octave = 32 transverse units, anchored at h = 0 -> A3 = 220 Hz).
    L = Fibonacci (locked inside exact 1.3764 strip -> tight +/-26c shimmer).
    R = Shifted Fibonacci M_Fib + 3I (same u_2, breaks free across >2.5 octaves)."""
    h_fib = walk_fib[:n_steps] - np.mean(walk_fib[:n_steps])
    h_sfb = walk_sfb[:n_steps] - walk_sfb[0]

    # Gentle moving average (17 steps) to avoid discrete-step zipper while preserving
    # the true walk excursion (raw exact spans are printed in diagnostics).
    kern = np.hanning(19)
    kern /= np.sum(kern)
    h_fib_s = np.convolve(h_fib, kern, mode="same")
    h_sfb_s = np.convolve(h_sfb, kern, mode="same")

    n = int(round(dur_s * SAMPLE_RATE))
    idx_audio = np.linspace(0.0, n_steps - 1, n)
    idx_steps = np.arange(n_steps, dtype=np.float64)
    hf = np.interp(idx_audio, idx_steps, h_fib_s)
    hs = np.interp(idx_audio, idx_steps, h_sfb_s)

    # Identical pitch ruler for both channels: 38 transverse units = 1 octave,
    # centered around h = 0 -> A3 = 220 Hz (preserving raw relative excursion!).
    scale_units_per_oct = 38.0
    f_L = F_A3 * (2.0 ** (hf / scale_units_per_oct))
    f_R = F_A3 * (2.0 ** (hs / scale_units_per_oct))
    assert float(np.min(f_R)) >= 65.0 and float(np.max(f_R)) <= 1600.0, (
        f"M3 pitch out of sweet spot: [{np.min(f_R):.1f}, {np.max(f_R):.1f}] Hz"
    )

    env = smooth_env(n, fade_in_s=0.06, fade_out_s=0.08)
    left = synth_pitch_track(f_L, amp=0.22) * env
    right = synth_pitch_track(f_R, amp=0.22) * env
    return np.column_stack([left, right]), (float(np.min(f_L)), float(np.max(f_L)), float(np.min(f_R)), float(np.max(f_R)))


def render_m5_trinity(
    wav_fib: np.ndarray,
    wav_tm: np.ndarray,
    wav_rs: np.ndarray,
    seg_s: float = 2.4,
    gap_s: float = 0.22,
) -> np.ndarray:
    """Three deterministic zero-entropy worlds in sequence (center stereo):
    Pure Point (Fibonacci) -> Singular Continuous (Thue-Morse) -> Abs Continuous (Rudin-Shapiro)."""
    g = silence(gap_s)
    s1 = take_slice(wav_fib, seg_s)
    s2 = take_slice(wav_tm, seg_s)
    s3 = take_slice(wav_rs, seg_s)
    return np.vstack([
        np.column_stack([s1, s1]),
        g,
        np.column_stack([s2, s2]),
        g,
        np.column_stack([s3, s3]),
    ])


def render_m6_white_noise_keyhole(
    wav_rs_P: np.ndarray,
    wav_rs_Q: np.ndarray,
    wav_iid: np.ndarray,
    wav_fib: np.ndarray,
) -> np.ndarray:
    """Part A (2.8 s): L = Rudin-Shapiro P_14 (zero entropy) vs R = i.i.d. Coin Flips (ln 2 entropy).
    Part B (2.6 s): L = Rudin-Shapiro P_14 vs R = complementary twin Q_14 (|P|^2+|Q|^2 === 2N).
    Coda  (1.5 s): Pure-point Fibonacci golden Bragg crystal resolution."""
    g = silence(0.24)
    part_a = np.column_stack([take_slice(wav_rs_P, 2.8), take_slice(wav_iid, 2.8)])
    off = int(round(2.0 * SAMPLE_RATE))
    n_b = int(round(2.6 * SAMPLE_RATE))
    env_b = smooth_env(n_b)
    part_b = np.column_stack([wav_rs_P[off : off + n_b] * env_b, wav_rs_Q[off : off + n_b] * env_b])
    coda_sig = take_slice(wav_fib, 1.5, fade_in_s=0.08, fade_out_s=0.35)
    coda = np.column_stack([coda_sig, coda_sig])
    return np.vstack([part_a, g, part_b, g, coda])


def write_wav(path: str, stereo: np.ndarray) -> tuple[float, float]:
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.96:
        stereo = stereo * (0.96 / peak)
        peak = float(np.max(np.abs(stereo)))
    rms = float(np.sqrt(np.mean(stereo ** 2)))
    pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return peak, rms


# =============================================================================
# MAIN COMPUTATION, VERIFICATION & RENDER
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261212)

    # --- DEFINE ALL SUBSTITUTIONS ---
    rules_per  = {"a": "ab",    "b": "ab"}
    rules_tm   = {"a": "ab",    "b": "ba"}
    rules_fib  = {"a": "ab",    "b": "a"}
    rules_sfb  = {"a": "aaaab", "b": "abbb"}
    rules_trib = {"a": "ab",    "b": "ac", "c": "a"}
    rules_ralt = {"a": "ab",    "b": "ca", "c": "a"}

    # --- MATRIX & EIGENSTRUCTURE VERIFICATION ---
    M_per  = incidence_matrix(rules_per,  "ab")
    M_tm   = incidence_matrix(rules_tm,   "ab")
    M_fib  = incidence_matrix(rules_fib,  "ab")
    M_sfb  = incidence_matrix(rules_sfb,  "ab")
    M_trib = incidence_matrix(rules_trib, "abc")
    M_ralt = incidence_matrix(rules_ralt, "abc")

    assert np.array_equal(M_per, M_tm), "Periodic and Thue-Morse must share exact matrix!"
    assert np.array_equal(M_sfb, M_fib + 3 * np.eye(2, dtype=np.int64)), "ShiftedFib must be M_Fib + 3I!"
    assert np.array_equal(M_trib, M_ralt), "Tribonacci and RauzyAlt must share exact matrix!"

    # Verify Fibonacci and ShiftedFib share EXACT eigenvectors
    v1_fib = np.array([PHI, 1.0])
    v2_fib = np.array([-1.0 / PHI, 1.0])
    eig_err_fib = max(
        np.linalg.norm(M_fib @ v1_fib - PHI * v1_fib),
        np.linalg.norm(M_fib @ v2_fib - (-1.0 / PHI) * v2_fib),
    )
    eig_err_sfb = max(
        np.linalg.norm(M_sfb @ v1_fib - (3.0 + PHI) * v1_fib),
        np.linalg.norm(M_sfb @ v2_fib - (3.0 - 1.0 / PHI) * v2_fib),
    )

    eigs_trib = np.linalg.eigvals(M_trib.astype(float))
    lam_trib_pf = float(np.max(np.real(eigs_trib)))
    lam_trib_c = [e for e in eigs_trib if abs(e - lam_trib_pf) > 1e-6][0]

    # --- LOOP CANCELLATION (BALANCED-PAIR PINCHING ON UNIT SQUARE ab vs ba) ---
    loop_per  = balanced_pair_decomp(apply_subst("ab", rules_per,  10), apply_subst("ba", rules_per,  10), "ab")
    loop_tm   = balanced_pair_decomp(apply_subst("ab", rules_tm,   10), apply_subst("ba", rules_tm,   10), "ab")
    loop_fib  = balanced_pair_decomp(apply_subst("ab", rules_fib,  16), apply_subst("ba", rules_fib,  16), "ab")
    loop_sfb  = balanced_pair_decomp(apply_subst("ab", rules_sfb,   6), apply_subst("ba", rules_sfb,   6), "ab")
    loop_tr15 = balanced_pair_decomp(apply_subst("ab", rules_trib, 15), apply_subst("ba", rules_trib, 15), "abc")
    loop_tr16 = balanced_pair_decomp(apply_subst("ab", rules_trib, 16), apply_subst("ba", rules_trib, 16), "abc")
    loop_ra15 = balanced_pair_decomp(apply_subst("ab", rules_ralt, 15), apply_subst("ba", rules_ralt, 15), "abc")
    loop_ra16 = balanced_pair_decomp(apply_subst("ab", rules_ralt, 16), apply_subst("ba", rules_ralt, 16), "abc")

    # --- GENERATE LONG CRYSTAL SEQUENCES (N >= 32,768) ---
    N_LONG = 32768
    w_fib  = apply_subst("a", rules_fib,  23)[:N_LONG]
    w_sfb  = apply_subst("a", rules_sfb,   8)[:N_LONG]
    w_tm   = apply_subst("a", rules_tm,   15)[:N_LONG]
    w_trib = apply_subst("a", rules_trib, 18)[:N_LONG]
    w_ralt = apply_subst("a", rules_ralt, 18)[:N_LONG]

    seq_per  = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(N_LONG)], dtype=np.float64)
    seq_tm   = np.array([1.0 if c == "a" else -1.0 for c in w_tm], dtype=np.float64)
    seq_fib  = np.array([1.0 if c == "a" else -1.0 for c in w_fib], dtype=np.float64)
    seq_sfb  = np.array([1.0 if c == "a" else -1.0 for c in w_sfb], dtype=np.float64)
    seq_trib = np.array([1.0 if c == "a" else (-0.5 if c == "b" else -1.0) for c in w_trib], dtype=np.float64)
    seq_ralt = np.array([1.0 if c == "a" else (-0.5 if c == "b" else -1.0) for c in w_ralt], dtype=np.float64)

    P14, Q14 = rudin_shapiro_pair(14)  # exact complementary pair of length 16,384
    P15 = np.concatenate([P14, Q14])
    Q15 = np.concatenate([P14, -Q14])
    seq_iid  = rng.choice([-1.0, 1.0], size=N_LONG)

    # --- EXACT RUDIN-SHAPIRO COMPLEMENTARITY ---
    FP14 = np.fft.fft(P14)
    FQ14 = np.fft.fft(Q14)
    rs_sum_power = np.abs(FP14) ** 2 + np.abs(FQ14) ** 2
    rs_comp_rel_err = float(np.max(np.abs(rs_sum_power - 2.0 * len(P14))) / (2.0 * len(P14)))
    rs_max_flat = float(np.max(np.abs(FP14) ** 2) / len(P14))
    assert rs_comp_rel_err < 1e-13, f"Rudin-Shapiro complementarity failed: {rs_comp_rel_err}"

    # --- TRANSVERSE RAUZY-STRIP WALKS ---
    u2 = np.array([1.0, -PHI], dtype=np.float64) / math.sqrt(1.0 + PHI ** 2)
    walk_fib = np.cumsum(np.where(seq_fib > 0, u2[0], u2[1]))
    walk_sfb = np.cumsum(np.where(seq_sfb > 0, u2[0], u2[1]))
    exact_fib_strip = (1.0 + PHI) / math.sqrt(1.0 + PHI ** 2)
    span_fib_2k  = float(np.max(walk_fib[:2048]) - np.min(walk_fib[:2048]))
    span_sfb_2k  = float(np.max(walk_sfb[:2048]) - np.min(walk_sfb[:2048]))
    span_fib_32k = float(np.max(walk_fib) - np.min(walk_fib))
    span_sfb_32k = float(np.max(walk_sfb) - np.min(walk_sfb))

    # Tribonacci / RauzyAlt 2D Rauzy fractal radii
    vals_e, vecs_l = np.linalg.eig(M_trib.T.astype(float))
    idx_pf = int(np.argmax(np.real(vals_e)))
    idx_c = [i for i in range(3) if i != idx_pf][0]
    u_c = vecs_l[:, idx_c] / np.linalg.norm(vecs_l[:, idx_c])
    z_trib = np.cumsum(np.array([u_c[0] if c == "a" else (u_c[1] if c == "b" else u_c[2]) for c in w_trib]))
    z_ralt = np.cumsum(np.array([u_c[0] if c == "a" else (u_c[1] if c == "b" else u_c[2]) for c in w_ralt]))
    rad_trib = float(np.max(np.abs(z_trib - np.mean(z_trib))))
    rad_ralt = float(np.max(np.abs(z_ralt - np.mean(z_ralt))))

    # --- SPECTRAL METRICS & BRAGG SCALING EXPONENTS ---
    N_SPEC = 16384
    spec = {
        "Periodic":      spectral_metrics(seq_per[:N_SPEC]),
        "Thue-Morse":    spectral_metrics(seq_tm[:N_SPEC]),
        "Fibonacci":     spectral_metrics(seq_fib[:N_SPEC]),
        "ShiftedFib":    spectral_metrics(seq_sfb[:N_SPEC]),
        "Tribonacci":    spectral_metrics(seq_trib[:N_SPEC]),
        "RauzyAlt":      spectral_metrics(seq_ralt[:N_SPEC]),
        "Rudin-Shapiro": spectral_metrics(P14),
        "IID-Coin":      spectral_metrics(seq_iid[:N_SPEC]),
    }
    scaling = {
        "Periodic":      bragg_scaling_exponent(seq_per),
        "Fibonacci":     bragg_scaling_exponent(seq_fib),
        "Tribonacci":    bragg_scaling_exponent(seq_trib),
        "RauzyAlt":      bragg_scaling_exponent(seq_ralt),
        "Thue-Morse":    bragg_scaling_exponent(seq_tm),
        "ShiftedFib":    bragg_scaling_exponent(seq_sfb),
        "Rudin-Shapiro": bragg_scaling_exponent(P15),
        "IID-Coin":      bragg_scaling_exponent(seq_iid),
    }

    # Word complexities (zero entropy vs maximal entropy ln 2)
    comp_per = word_complexity(seq_per[:N_SPEC])
    comp_fib = word_complexity(seq_fib[:N_SPEC])
    comp_sfb = word_complexity(seq_sfb[:N_SPEC])
    comp_tm  = word_complexity(seq_tm[:N_SPEC])
    comp_rs  = word_complexity(P14)
    comp_iid = word_complexity(seq_iid[:N_SPEC])

    # --- SYNTHESIZE DIRECT BANDLIMITED CRYSTAL WAVEFORMS (N_WAV = 8192 -> 5.573 s) ---
    N_WAV = 8192
    # Also use true complementary pair (P13, Q13) of length 8192 so M6 Part B has exact 8192-point complementarity!
    P13, Q13 = rudin_shapiro_pair(13)
    wav_per,  err_per  = crystal_waveform(seq_per[:N_WAV],  target_rms=0.145)
    wav_tm,   err_tm   = crystal_waveform(seq_tm[:N_WAV],   target_rms=0.155)
    wav_fib,  err_fib  = crystal_waveform(seq_fib[:N_WAV],  target_rms=0.175)
    wav_sfb,  err_sfb  = crystal_waveform(seq_sfb[:N_WAV],  target_rms=0.150)
    wav_trib, err_trib = crystal_waveform(seq_trib[:N_WAV], target_rms=0.175)
    wav_ralt, err_ralt = crystal_waveform(seq_ralt[:N_WAV], target_rms=0.170)
    wav_rs_P, err_rsP  = crystal_waveform(P13,              target_rms=0.120)
    wav_rs_Q, err_rsQ  = crystal_waveform(Q13,              target_rms=0.120)
    wav_iid,  err_iid  = crystal_waveform(seq_iid[:N_WAV],  target_rms=0.120)
    max_interp_err = max(err_per, err_tm, err_fib, err_sfb, err_trib, err_ralt, err_rsP, err_rsQ, err_iid)

    # Verify rendered Fibonacci audio's own FFT peaks match theoretical diffraction
    fib_audio_fft = np.abs(np.fft.rfft(wav_fib)) ** 2
    fib_audio_freqs = np.fft.rfftfreq(len(wav_fib), d=1.0 / SAMPLE_RATE)
    fib_audio_peak_hz = float(fib_audio_freqs[int(np.argmax(fib_audio_fft))])
    fib_exact_bragg_hz = CHIP_RATE / (PHI ** 2)

    # --- ASSEMBLE ALL 6 MOVEMENTS ---
    gap = silence(0.32)
    chime_1 = synth_chime([F_A3, F_E4], dur_s=0.46)
    chime_2 = synth_chime([F_A3, F_A3 * PHI], dur_s=0.46)
    chime_3 = synth_chime([F_E4, F_B4], dur_s=0.46)

    m1 = stereo_compare(wav_per,  wav_tm,   solo_s=1.8, duet_s=2.0)
    m2 = stereo_compare(wav_fib,  wav_sfb,  solo_s=1.9, duet_s=2.1)
    m3, m3_range = render_m3_rauzy_walk(walk_fib, walk_sfb, dur_s=5.4, n_steps=2048)
    m4 = stereo_compare(wav_trib, wav_ralt, solo_s=1.9, duet_s=2.1)
    m5 = render_m5_trinity(wav_fib, wav_tm, wav_rs_P, seg_s=2.2, gap_s=0.20)
    m6 = render_m6_white_noise_keyhole(wav_rs_P, wav_rs_Q, wav_iid, wav_fib)

    full = np.vstack([
        silence(0.20),
        m1, gap, chime_1, gap,
        m2, gap, chime_2, gap,
        m3, gap, chime_2, gap,
        m4, gap, chime_3, gap,
        m5, gap, chime_3, gap,
        m6, silence(0.30),
    ])

    out_wav = os.path.join(os.path.dirname(os.path.abspath(__file__)), "17_pisot_keyhole.wav")
    peak, rms = write_wav(out_wav, full)
    dur_total = len(full) / SAMPLE_RATE
    elapsed = time.perf_counter() - t0

    # --- PRINT DIAGNOSTICS ---
    print("=" * 80)
    print("EXPERIMENT 17: THE PISOT KEYHOLE")
    print("  Loop Cancellation | The Lebesgue Spectral Trinity | The Rauzy Strip")
    print("=" * 80)

    print("\n[PART I] SAME-MATRIX KEYHOLE (Reducible Pisot: M = [[1,1],[1,1]], eigs = {2, 0})")
    print(f"  ||M_Periodic - M_ThueMorse|| = {int(np.max(np.abs(M_per - M_tm)))} (identical matrix, freqs 1/2:1/2, h_top = 0)")
    print(f"  Unit-square loop (ab, ba) at n=10 (L={loop_per['length']}):")
    print(f"    Periodic   (a->ab, b->ab): non_coinc = {loop_per['non_coinc']:4d}/{loop_per['length']} ({100*loop_per['non_coinc_frac']:6.2f}%), max_bubble = {loop_per['max_bubble']}")
    print(f"    Thue-Morse (a->ab, b->ba): non_coinc = {loop_tm['non_coinc']:4d}/{loop_tm['length']} ({100*loop_tm['non_coinc_frac']:6.2f}%), max_bubble = {loop_tm['max_bubble']}")
    print(f"  Diffraction (f_c = {CHIP_RATE} Hz, N = {N_SPEC}):")
    print(f"    Periodic   (Pure Point):  peak = {spec['Periodic']['peak_hz']:6.2f} Hz, top1 = {100*spec['Periodic']['top1_frac']:6.2f}%, eff_bins = {spec['Periodic']['eff_bins']:6.1f}, alpha = {scaling['Periodic'][1]:.4f}")
    print(f"    Thue-Morse (Sing. Cont.): peak = {spec['Thue-Morse']['peak_hz']:6.2f} Hz (f_c/3 = {CHIP_RATE/3:.2f}), top1 = {100*spec['Thue-Morse']['top1_frac']:6.2f}%, eff_bins = {spec['Thue-Morse']['eff_bins']:6.1f}, alpha = {scaling['Thue-Morse'][1]:.4f} (exact log2(3/2) = {math.log2(1.5):.4f})")

    print("\n[PART II] THE PISOT DIVIDE (Fibonacci M_Fib vs. Shifted Fibonacci M_Fib + 3I)")
    print(f"  Shared exact eigenvectors err: Fib = {eig_err_fib:.2e}, ShiftedFib = {eig_err_sfb:.2e} (field Q(sqrt(5)), freqs = (1/phi, 1/phi^2))")
    print(f"  Eigenvalues: Fib = ({PHI:.6f}, {-1/PHI:+.6f}) [Pisot |lam2|<1] | ShiftedFib = ({3+PHI:.6f}, {3-1/PHI:+.6f}) [non-Pisot lam2>1, gcd(7,11)=1]")
    print(f"  Unit-square loop (ab, ba):")
    print(f"    Fibonacci  (n=16, L={loop_fib['length']:5d}): non_coinc = {loop_fib['non_coinc']:5d} ({100*loop_fib['non_coinc_frac']:6.3f}%), max_bubble = {loop_fib['max_bubble']}")
    print(f"    ShiftedFib (n= 6, L={loop_sfb['length']:5d}): non_coinc = {loop_sfb['non_coinc']:5d} ({100*loop_sfb['non_coinc_frac']:6.3f}%), max_bubble = {loop_sfb['max_bubble']}")
    print(f"  Transverse Rauzy-strip span max|Pi_perp W| (exact Fib width = (1+phi)/sqrt(1+phi^2) = {exact_fib_strip:.10f}):")
    print(f"    N =  2,048: Fib = {span_fib_2k:7.4f} | ShiftedFib = {span_sfb_2k:7.4f} ({span_sfb_2k/span_fib_2k:5.1f}x wider)")
    print(f"    N = 32,768: Fib = {span_fib_32k:7.4f} | ShiftedFib = {span_sfb_32k:7.4f} ({span_sfb_32k/span_fib_32k:5.1f}x wider, Hurst ln(lam2)/ln(lam1) = {math.log(3-1/PHI)/math.log(3+PHI):.4f})")
    print(f"  Diffraction (f_c = {CHIP_RATE} Hz, N = {N_SPEC}):")
    print(f"    Fibonacci:  peak = {spec['Fibonacci']['peak_hz']:6.2f} Hz (exact f_c/phi^2 = {fib_exact_bragg_hz:.2f}), top1 = {100*spec['Fibonacci']['top1_frac']:5.2f}%, top10 = {100*spec['Fibonacci']['top10_frac']:5.2f}%, alpha = {scaling['Fibonacci'][1]:.4f}")
    print(f"    ShiftedFib: peak = {spec['ShiftedFib']['peak_hz']:6.2f} Hz, top1 = {100*spec['ShiftedFib']['top1_frac']:5.2f}%, top10 = {100*spec['ShiftedFib']['top10_frac']:5.2f}%, alpha = {scaling['ShiftedFib'][1]:.4f} (max(I)/N -> 0)")

    print("\n[PART III] 3-LETTER PISOT FRONTIER (Tribonacci vs. RauzyAlt, Identical 3x3 M_Trib)")
    print(f"  ||M_Tribonacci - M_RauzyAlt|| = {int(np.max(np.abs(M_trib - M_ralt)))}, det = +1, lam1 = {lam_trib_pf:.6f}, |lam_2,3| = {abs(lam_trib_c):.6f} < 1")
    print(f"  Balanced-pair loop (ab, ba) at n=16 (L={loop_tr16['length']}):")
    print(f"    Tribonacci (b->ac): non_coinc = {loop_tr16['non_coinc']:5d} ({100*loop_tr16['non_coinc_frac']:5.2f}%), rate = {loop_tr16['non_coinc']/loop_tr15['non_coinc']:.4f} < {lam_trib_pf:.4f}, max_bubble = {loop_tr16['max_bubble']}, 2D Rauzy R = {rad_trib:.4f}")
    print(f"    RauzyAlt   (b->ca): non_coinc = {loop_ra16['non_coinc']:5d} ({100*loop_ra16['non_coinc_frac']:5.2f}%), rate = {loop_ra16['non_coinc']/loop_ra15['non_coinc']:.4f} < {lam_trib_pf:.4f}, max_bubble = {loop_ra16['max_bubble']}, 2D Rauzy R = {rad_ralt:.4f}")
    print(f"  Shared Bragg frequency lattice (f_c = {CHIP_RATE} Hz):")
    print(f"    Tribonacci: primary Bragg = {spec['Tribonacci']['peak_hz']:6.2f} Hz, top1 = {100*spec['Tribonacci']['top1_frac']:5.2f}%, top10 = {100*spec['Tribonacci']['top10_frac']:5.2f}%, alpha = {scaling['Tribonacci'][1]:.4f}")
    print(f"    RauzyAlt:   primary Bragg = {spec['RauzyAlt']['peak_hz']:6.2f} Hz, top1 = {100*spec['RauzyAlt']['top1_frac']:5.2f}%, top10 = {100*spec['RauzyAlt']['top10_frac']:5.2f}%, alpha = {scaling['RauzyAlt'][1]:.4f}")

    print("\n[PART IV] SPECTRAL TRINITY & WHITE-NOISE KEYHOLE (Rudin-Shapiro vs. i.i.d. Coins)")
    print(f"  Bragg peak scaling alpha (N = 512..32768):")
    print(f"    Pure Point (Fibonacci):       alpha = {scaling['Fibonacci'][1]:+.4f}  (peaks: {[round(v, 1) for v in scaling['Fibonacci'][0]]})")
    print(f"    Singular Cont. (Thue-Morse):  alpha = {scaling['Thue-Morse'][1]:+.4f}  (peaks: {[round(v, 1) for v in scaling['Thue-Morse'][0]]})")
    print(f"    Abs. Cont. (Rudin-Shapiro):   alpha = {scaling['Rudin-Shapiro'][1]:+.4f}  (peaks: {[round(v, 2) for v in scaling['Rudin-Shapiro'][0]]})")
    print(f"    Random Control (i.i.d. Coin): alpha = {scaling['IID-Coin'][1]:+.4f}  (peaks: {[round(v, 2) for v in scaling['IID-Coin'][0]]})")
    print(f"  Rudin-Shapiro exact complementarity (N = 16,384):")
    print(f"    max |(|P|^2 + |Q|^2) - 2N| / (2N) = {rs_comp_rel_err:.3e}, max |P|^2 / N = {rs_max_flat:.6f} (strictly <= 2)")
    print(f"  Word complexity p([2, 4, 8, 12, 16]) (zero entropy vs ln 2 entropy):")
    print(f"    Periodic:      {comp_per}")
    print(f"    Fibonacci:     {comp_fib}  (Sturmian exact n + 1)")
    print(f"    Thue-Morse:    {comp_tm}")
    print(f"    ShiftedFib:    {comp_sfb}")
    print(f"    Rudin-Shapiro: {comp_rs}  (zero entropy, flat white spectrum!)")
    print(f"    i.i.d. Coins:  {comp_iid}  (entropy ln 2, same flat spectrum!)")

    print("\n[AUDIO — DIRECT BANDLIMITED CRYSTAL WAVEFORM]")
    print(f"  Exact Nyquist lattice interpolation max err = {max_interp_err:.3e}")
    print(f"  Rendered Fibonacci audio FFT peak           = {fib_audio_peak_hz:.2f} Hz (exact f_c/phi^2 = {fib_exact_bragg_hz:.2f} Hz)")
    print(f"  M3 Rauzy-walk pitch range (shared 38u/oct)  = L [{m3_range[0]:.1f}, {m3_range[1]:.1f}] Hz vs R [{m3_range[2]:.1f}, {m3_range[3]:.1f}] Hz")
    print(f"  Saved: {out_wav}")
    print(f"  Duration = {dur_total:.2f} s | Sample rate = {SAMPLE_RATE} Hz | Peak = {peak:.3f} | RMS = {rms:.4f} | Runtime = {elapsed:.2f} s")
    print("=" * 80)


if __name__ == "__main__":
    main()
