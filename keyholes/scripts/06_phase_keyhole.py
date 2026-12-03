"""Experiment 06: The Phase Keyhole (Same Power Spectrum, Four Different Worlds).

Constructs four real 4.0 s audio signals with the EXACT SAME discrete power
spectrum |X[k]|^2 and EXACT SAME circular autocorrelation R[tau] (~1e-15):

  1. Stationary Surrogate (randomized phases):
     Identical PSD and autocorrelation, yet timeless and featureless—a steady
     chordal pad with near-Gaussian marginals (excess kurtosis ~ 0) and zero
     arrow of time.
  2. Forward Struck Cadence (causal reference):
     Four crisp damped harmonic chimes (A3, E4, B4, C#5) with sharp 1.5 ms
     attacks, asymmetric envelopes, and brief broadband strike transients.
     High kurtosis and strong causal time-reversal asymmetry.
  3. Time-Reversed Twin (x_rev[n] = x_fwd[(-n) mod N], i.e. X_rev = conj(X)):
     Identical PSD, identical autocorrelation, AND identical 1-point amplitude
     distribution (every marginal moment—RMS, skew, kurtosis, peak—matches to
     0.00e+00). Only odd-order phase invariants flip sign: raw 3-point arrow
     A3(tau), energy-envelope arrow T_env(tau), and the imaginary bispectrum
     Im B(f1, f2).
  4. All-Pass Dispersed Twin (frozen-lake flexural dispersion):
     Pure unit-modulus phase filter Phi(f) = 2*pi*tau_span*fc*ln(1 + f/fc),
     giving group delay tau_g(f) = tau_span * fc / (f + fc): high frequencies
     arrive first and low fundamentals trail behind, turning each chime strike
     into a shimmering high-to-low ice-sheet sweep while preserving |X[k]|^2
     and R[tau] to machine precision.
  5. Stereo Parallax (L = Forward, R = Reversed):
     Both ears receive identical spectra, autocorrelations, and 1-point
     histograms while opposite arrows of time cross in stereo space.
"""
from __future__ import annotations

import math
import os
import wave
import numpy as np


SAMPLE_RATE = 44100
DURATION_S = 4.0
N_SAMPLES = int(round(DURATION_S * SAMPLE_RATE))

# Open fifths / major-9th chime cadence (same harmonic family as Experiment 05)
NOTE_FREQS_HZ = [220.0, 330.0, 495.0, 550.0]  # A3, E4, B4, C#5
NOTE_ONSETS_S = [0.20, 1.10, 2.00, 2.90]


def make_forward_cadence(rng: np.random.Generator) -> np.ndarray:
    """Build a crisp, asymmetric 4-strike harmonic chime cadence on [0, T)."""
    t = np.arange(N_SAMPLES, dtype=np.float64) / SAMPLE_RATE
    x = np.zeros(N_SAMPLES, dtype=np.float64)

    # Harmonic weights & decay rates (higher partials decay faster, like a struck bar)
    harmonics = [1, 2, 3, 4, 5, 6, 8]
    amps = [1.00, 0.58, 0.34, 0.22, 0.14, 0.09, 0.05]
    decays = [3.6, 5.2, 7.4, 10.0, 13.0, 16.5, 22.0]

    for idx, (f0, t0) in enumerate(zip(NOTE_FREQS_HZ, NOTE_ONSETS_S)):
        dt = t - t0
        mask = dt >= 0.0
        dt_pos = dt[mask]

        # Sharp 1.5 ms attack + harmonic exponential decays.
        # Using cosine partials creates mild positive waveform skewness so both
        # raw bispectral Im(B) and envelope time-asymmetry are cleanly nonzero.
        attack = 1.0 - np.exp(-dt_pos / 0.0015)
        note = np.zeros_like(dt_pos)
        for m, a, g in zip(harmonics, amps, decays):
            note += a * np.exp(-g * dt_pos) * np.cos(2.0 * math.pi * (m * f0) * dt_pos)

        # Short broadband mallet click (6 ms decay, band-limited below 5 kHz via soft sum)
        click_env = attack * np.exp(-dt_pos / 0.005)
        click = np.zeros_like(dt_pos)
        for k_f in np.linspace(1400.0, 4600.0, 14):
            phase_c = 0.7 * idx + 0.13 * k_f
            click += np.cos(2.0 * math.pi * k_f * dt_pos + phase_c)
        click *= 0.065 * click_env

        x[mask] += attack * note + click

    # Gentle 25 ms end taper so circular wrap is strictly silent at the boundary
    taper_n = int(0.025 * SAMPLE_RATE)
    x[-taper_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, taper_n)))

    # Normalize to exact zero mean and unit RMS
    x -= np.mean(x)
    x /= np.sqrt(np.mean(x * x))
    return x


def make_twins(x_fwd: np.ndarray, seed: int = 20261119) -> dict[str, np.ndarray]:
    """Generate exact isospectral twins sharing |X[k]|^2 and circular R[tau]."""
    n = len(x_fwd)
    X = np.fft.rfft(x_fwd)
    mag = np.abs(X)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)

    # 1. Phase-randomized stationary surrogate
    rng = np.random.default_rng(seed)
    rand_phases = rng.uniform(0.0, 2.0 * math.pi, size=len(X))
    rand_phases[0] = 0.0
    if n % 2 == 0:
        rand_phases[-1] = 0.0
    X_surr = mag * np.exp(1j * rand_phases)
    x_surr = np.fft.irfft(X_surr, n=n)

    # 2. Exact circular time-reversal: x_rev[n] = x_fwd[(-n) mod N] <=> X_rev = conj(X)
    x_rev = np.roll(x_fwd[::-1], 1)

    # 3. All-pass flexural ("frozen-lake") dispersion:
    #    group delay tau_g(f) = tau_span * fc / (f + fc)
    #    => phase shift Phi(f) = 2*pi*tau_span*fc*ln(1 + f/fc)
    #    High frequencies arrive early; fundamentals trail behind by ~0.35 s.
    tau_span = 0.65
    f_c = 380.0
    phi_disp = 2.0 * math.pi * tau_span * f_c * np.log1p(freqs / f_c)
    phi_disp[0] = 0.0
    if n % 2 == 0:
        phi_disp[-1] = 0.0
    X_disp = X * np.exp(-1j * phi_disp)
    x_disp = np.fft.irfft(X_disp, n=n)

    return {
        "surrogate": x_surr,
        "forward": x_fwd,
        "reversed": x_rev,
        "dispersed": x_disp,
    }


def circular_autocorr(x: np.ndarray) -> np.ndarray:
    X = np.fft.rfft(x)
    return np.fft.irfft(np.abs(X) ** 2, n=len(x)) / len(x)


def analytic_envelope(x: np.ndarray) -> np.ndarray:
    """Hilbert analytic amplitude envelope via rfft."""
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n, dtype=np.float64)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[1 : (n + 1) // 2] = 2.0
    z = np.fft.ifft(X * h)
    return np.abs(z)


def diagnostics(name: str, x: np.ndarray, ref_psd: np.ndarray, ref_ac: np.ndarray, ref_sorted: np.ndarray) -> dict[str, float]:
    """Compare second-order, 1-point marginal, and odd-order phase invariants."""
    X = np.fft.rfft(x)
    psd = np.abs(X) ** 2
    ac = circular_autocorr(x)

    psd_rel_err = float(np.max(np.abs(psd - ref_psd)) / np.max(ref_psd))
    ac_rel_err = float(np.max(np.abs(ac - ref_ac)) / np.max(np.abs(ref_ac)))
    hist_err = float(np.max(np.abs(np.sort(x) - ref_sorted)))

    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    skew = float(np.mean(x ** 3) / (rms ** 3))
    ex_kurt = float(np.mean(x ** 4) / (rms ** 4) - 3.0)

    # Raw 3-point time-reversal asymmetry at lag tau = 2 ms (88 samples)
    tau_raw = int(round(0.002 * SAMPLE_RATE))
    x_shift = np.roll(x, -tau_raw)
    a3_raw = float(np.mean(x * x * x_shift - x * x_shift * x_shift) / (rms ** 3))

    # Energy-envelope time-reversal asymmetry at lag tau = 15 ms (662 samples)
    env = analytic_envelope(x)
    u = env * env
    tau_env = int(round(0.015 * SAMPLE_RATE))
    u_shift = np.roll(u, -tau_env)
    t_env = float(np.mean(u * u * u_shift - u * u_shift * u_shift) / np.mean(u ** 3))

    # Bispectrum at the primary harmonic triad (f0 = 220 Hz, 220 Hz -> 440 Hz)
    k1 = int(round(220.0 * DURATION_S))
    k2 = int(round(440.0 * DURATION_S))
    # Sum over the 4 note fundamentals (f, f -> 2f)
    bisp_sum = 0.0j
    for f0 in NOTE_FREQS_HZ:
        ka = int(round(f0 * DURATION_S))
        kb = int(round(2.0 * f0 * DURATION_S))
        bisp_sum += X[ka] * X[ka] * np.conj(X[kb])
    bisp_norm = bisp_sum / (np.linalg.norm(X) ** 3)

    return {
        "psd_rel_err": psd_rel_err,
        "ac_rel_err": ac_rel_err,
        "hist_err": hist_err,
        "rms": rms,
        "peak": peak,
        "skew": skew,
        "ex_kurt": ex_kurt,
        "a3_raw": a3_raw,
        "t_env": t_env,
        "bisp_re": float(bisp_norm.real),
        "bisp_im": float(bisp_norm.imag),
        "bisp_abs": float(abs(bisp_norm)),
    }


def soft_edge_window(n: int, edge_ms: float = 15.0) -> np.ndarray:
    w = np.ones(n, dtype=np.float64)
    m = int(round((edge_ms / 1000.0) * SAMPLE_RATE))
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, m)))
    w[:m] = ramp
    w[-m:] = ramp[::-1]
    return w


def write_stereo_wav(path: str, left: np.ndarray, right: np.ndarray) -> None:
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-12)
    scale = 0.88 / peak
    interleaved = np.empty(2 * len(left), dtype=np.int16)
    interleaved[0::2] = np.clip(np.round(left * scale * 32767.0), -32767, 32767).astype(np.int16)
    interleaved[1::2] = np.clip(np.round(right * scale * 32767.0), -32767, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(interleaved.tobytes())


def main() -> None:
    out_dir = os.path.dirname(__file__)
    wav_path = os.path.join(out_dir, "06_phase_keyhole.wav")

    rng = np.random.default_rng(7)
    x_fwd = make_forward_cadence(rng)
    twins = make_twins(x_fwd)

    ref_psd = np.abs(np.fft.rfft(x_fwd)) ** 2
    ref_ac = circular_autocorr(x_fwd)
    ref_sorted = np.sort(x_fwd)

    order = ["surrogate", "forward", "reversed", "dispersed"]
    print("=== Experiment 06: The Phase Keyhole (Same Power Spectrum, Four Worlds) ===")
    print(
        f"{'Twin':<11} {'PSD err':>10} {'AC err':>10} {'Hist err':>10} "
        f"{'Peak':>7} {'ExKurt':>8} {'A3_raw':>10} {'T_env':>10} {'Im(B)':>11} {'|B|':>10}"
    )
    results: dict[str, dict[str, float]] = {}
    for name in order:
        d = diagnostics(name, twins[name], ref_psd, ref_ac, ref_sorted)
        results[name] = d
        print(
            f"{name:<11} {d['psd_rel_err']:>10.2e} {d['ac_rel_err']:>10.2e} {d['hist_err']:>10.2e} "
            f"{d['peak']:>7.3f} {d['ex_kurt']:>8.3f} {d['a3_raw']:>+10.5f} {d['t_env']:>+10.5f} "
            f"{d['bisp_im']:>+11.4e} {d['bisp_abs']:>10.4e}"
        )

    # Explicit invariance assertions
    for name in order:
        assert results[name]["psd_rel_err"] < 1e-13, f"PSD mismatch on {name}"
        assert results[name]["ac_rel_err"] < 1e-13, f"Autocorr mismatch on {name}"
    assert results["reversed"]["hist_err"] == 0.0, "Time-reversal must preserve 1-point distribution identically"
    assert abs(results["forward"]["a3_raw"] + results["reversed"]["a3_raw"]) < 1e-14
    assert abs(results["forward"]["t_env"] + results["reversed"]["t_env"]) < 1e-14
    assert abs(results["forward"]["bisp_im"] + results["reversed"]["bisp_im"]) < 1e-15
    assert abs(results["forward"]["bisp_abs"] - results["reversed"]["bisp_abs"]) < 1e-15

    # Surrogate ensemble check (64 draws): verifies E[ExKurt] ~ 0, E[A3_raw] ~ 0, E[T_env] ~ 0
    # while showing why a single narrow-band realization can still carry nonzero single-draw A3_raw.
    X_fwd = np.fft.rfft(x_fwd)
    mag_fwd = np.abs(X_fwd)
    ens_rng = np.random.default_rng(12345)
    ens_kurt, ens_a3, ens_tenv = [], [], []
    tau_raw = int(round(0.002 * SAMPLE_RATE))
    tau_env = int(round(0.015 * SAMPLE_RATE))
    for _ in range(64):
        ph = ens_rng.uniform(0.0, 2.0 * math.pi, size=len(X_fwd))
        ph[0] = 0.0
        ph[-1] = 0.0
        xs = np.fft.irfft(mag_fwd * np.exp(1j * ph), n=N_SAMPLES)
        rms_s = float(np.sqrt(np.mean(xs * xs)))
        ens_kurt.append(float(np.mean(xs ** 4) / (rms_s ** 4) - 3.0))
        xs_sh = np.roll(xs, -tau_raw)
        ens_a3.append(float(np.mean(xs * xs * xs_sh - xs * xs_sh * xs_sh) / (rms_s ** 3)))
        us = analytic_envelope(xs) ** 2
        us_sh = np.roll(us, -tau_env)
        ens_tenv.append(float(np.mean(us * us * us_sh - us * us_sh * us_sh) / np.mean(us ** 3)))

    print("\nSurrogate ensemble (64 random-phase draws, exact same PSD):")
    print(f"  ExKurt : mean {np.mean(ens_kurt):+.4f} +- {np.std(ens_kurt):.4f}  (forward: {results['forward']['ex_kurt']:+.3f})")
    print(f"  A3_raw : mean {np.mean(ens_a3):+.4f} +- {np.std(ens_a3):.4f}  (forward: {results['forward']['a3_raw']:+.5f}, dispersed: {results['dispersed']['a3_raw']:+.5f})")
    print(f"  T_env  : mean {np.mean(ens_tenv):+.4f} +- {np.std(ens_tenv):.4f}  (forward: {results['forward']['t_env']:+.5f}, reversed: {results['reversed']['t_env']:+.5f})")

    print("\nAll invariance checks PASSED:")
    print(f"  forward vs reversed Im(B) sum   : {results['forward']['bisp_im'] + results['reversed']['bisp_im']:+.2e}")
    print(f"  forward vs reversed T_env sum   : {results['forward']['t_env'] + results['reversed']['t_env']:+.2e}")
    print(f"  forward vs reversed A3_raw sum  : {results['forward']['a3_raw'] + results['reversed']['a3_raw']:+.2e}")
    print(f"  forward vs reversed |B| diff    : {abs(results['forward']['bisp_abs'] - results['reversed']['bisp_abs']):.2e}")

    # Assemble 5-movement stereo WAV with 0.65 s quiet pauses between movements:
    #   1. Stationary surrogate (centered)
    #   2. Forward struck cadence (centered)
    #   3. Time-reversed cadence (centered)
    #   4. Frozen-lake dispersed cadence (centered)
    #   5. Stereo parallax: L = forward, R = reversed
    gap = np.zeros(int(round(0.65 * SAMPLE_RATE)), dtype=np.float64)
    w = soft_edge_window(N_SAMPLES, edge_ms=15.0)

    segments_l = [
        twins["surrogate"] * w,
        gap,
        twins["forward"] * w,
        gap,
        twins["reversed"] * w,
        gap,
        twins["dispersed"] * w,
        gap,
        twins["forward"] * w,
    ]
    segments_r = [
        twins["surrogate"] * w,
        gap,
        twins["forward"] * w,
        gap,
        twins["reversed"] * w,
        gap,
        twins["dispersed"] * w,
        gap,
        twins["reversed"] * w,
    ]
    left = np.concatenate(segments_l)
    right = np.concatenate(segments_r)
    write_stereo_wav(wav_path, left, right)
    total_s = len(left) / SAMPLE_RATE
    print(f"\nWrote {wav_path} ({total_s:.2f} s stereo, {SAMPLE_RATE} Hz).")


if __name__ == "__main__":
    main()
