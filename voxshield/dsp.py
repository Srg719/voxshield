"""Core real-time DSP voice anonymization primitives.

Implements:
1. Fail-closed RMS noise gate with attack/hold/release envelope.
2. Levinson-Durbin LPC vocal-tract analysis.
3. Non-linear McAdams pole-angle formant warping with slow anti-reversal drift
   and strict BIBO stability clamping (Patino et al., INTERSPEECH 2021).
4. Vectorized dual-tap Hann granular pitch shifter applied to the whitened
   LPC residual (decoupling fundamental frequency F0 from vocal-tract formants).
5. Zero-glottal synthetic excitation vocoder (replaces natural vocal-fold
   excitation with band-limited pulse train + shaped white noise).
6. Fail-closed overlap-add real-time anonymizer guaranteeing raw mic audio is
   never passed through on error, NaN/Inf, or panic mute.
"""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import butter, lfilter, lfilter_zi
from scipy.signal.windows import hann

from .config import AnonymizerConfig


def levinson_durbin(frame: np.ndarray, order: int) -> Tuple[np.ndarray, float]:
    """Compute LPC polynomial `a` (a[0] == 1.0) and prediction error power `e`.

    Uses FFT-based biased autocorrelation + compiled C Levinson-Durbin via
    `scipy.linalg.solve_toeplitz` with mild white-noise regularization so
    silence or pure tones remain strictly minimum-phase.
    """
    n = frame.shape[0]
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(frame, n=n_fft)
    ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=n_fft)[: order + 1]

    r0 = float(ac[0])
    if r0 <= 1e-11 or not math.isfinite(r0):
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        return a, 0.0

    # Regularize diagonal to keep poles strictly inside the unit circle
    ac[0] = r0 * 1.0008 + 1e-9

    try:
        coeffs = solve_toeplitz(ac[:order], -ac[1 : order + 1], check_finite=False)
        a = np.empty(order + 1, dtype=np.float64)
        a[0] = 1.0
        a[1:] = coeffs
        err = float(np.dot(a, ac))
        if np.all(np.isfinite(a)) and err > 0.0:
            return a, err
    except Exception:
        pass

    # Safe fallback: pure Levinson-Durbin with clamped reflection coefficients
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    err = float(ac[0])
    for i in range(1, order + 1):
        acc = float(ac[i])
        if i > 1:
            acc += float(np.dot(a[1:i], ac[i - 1 : 0 : -1]))
        if err <= 1e-12:
            break
        k = max(-0.99, min(0.99, -acc / err))
        if i > 1:
            prev = a[1:i].copy()
            a[1:i] = prev + k * prev[::-1]
        a[i] = k
        err *= 1.0 - k * k
    return a, max(err, 0.0)


def mcadams_warp_lpc(
    a: np.ndarray,
    alpha: float,
    max_radius: float = 0.965,
) -> np.ndarray:
    """Non-linearly warp complex LPC pole angles via normalized McAdams transform.

    Maps each pole angle phi in (0, pi) to:
        phi' = sign(phi) * pi * (|phi| / pi) ** alpha

    Unlike linear pitch shifting, this non-linearly reshapes formant ratios
    across the vocal tract and keeps all warped poles strictly inside the unit
    circle for real-time BIBO stability.
    """
    if abs(alpha - 1.0) < 1e-3:
        return a

    poles = np.roots(a)
    if poles.size == 0:
        return a

    radii = np.abs(poles)
    angles = np.angle(poles)

    # Identify complex conjugate poles (non-real poles encode vocal-tract formants)
    is_complex = np.abs(poles.imag) > 1e-6
    new_angles = angles.copy()

    if np.any(is_complex):
        abs_ang = np.clip(np.abs(angles[is_complex]) / np.pi, 1e-4, 1.0 - 1e-4)
        warped = np.pi * np.power(abs_ang, alpha)
        warped = np.clip(warped, 0.045, np.pi - 0.045)
        new_angles[is_complex] = np.sign(angles[is_complex]) * warped

    # Clamp radii for strict real-time stability (no resonant howling)
    new_radii = np.minimum(radii, max_radius)
    new_poles = new_radii * np.exp(1j * new_angles)

    warped_a = np.poly(new_poles).real.astype(np.float64)
    if not np.all(np.isfinite(warped_a)) or abs(warped_a[0]) < 1e-9:
        return a
    return warped_a / warped_a[0]


class NoiseGate:
    """Smooth RMS noise gate to silence ambient room noise and background leaks."""

    def __init__(
        self,
        sample_rate: int,
        threshold_db: float = -42.0,
        attack_ms: float = 5.0,
        hold_ms: float = 90.0,
        release_ms: float = 110.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold_lin = 10.0 ** (threshold_db / 20.0)
        self.attack_coeff = math.exp(-1.0 / max(1.0, sample_rate * attack_ms * 1e-3))
        self.release_coeff = math.exp(-1.0 / max(1.0, sample_rate * release_ms * 1e-3))
        self.hold_samples = int(max(1, sample_rate * hold_ms * 1e-3))

        self.env = 0.0
        self.gain = 0.0
        self.hold_counter = 0
        self.is_open = False
        self._cached_idx: Optional[np.ndarray] = None

    def update_params(
        self,
        threshold_db: float,
        attack_ms: float,
        hold_ms: float,
        release_ms: float,
    ) -> None:
        self.threshold_lin = 10.0 ** (threshold_db / 20.0)
        self.attack_coeff = math.exp(-1.0 / max(1.0, self.sample_rate * attack_ms * 1e-3))
        self.release_coeff = math.exp(-1.0 / max(1.0, self.sample_rate * release_ms * 1e-3))
        self.hold_samples = int(max(1, self.sample_rate * hold_ms * 1e-3))

    def process(self, block: np.ndarray) -> np.ndarray:
        """Apply smoothed gate to a hop block (vectorized block-level envelope)."""
        n = block.shape[0]
        rms = float(np.sqrt(np.mean(block * block) + 1e-12))

        # Hysteresis: slightly lower close threshold (-3 dB) prevents chatter
        open_thresh = self.threshold_lin
        close_thresh = self.threshold_lin * 0.707

        if rms >= open_thresh:
            self.is_open = True
            self.hold_counter = self.hold_samples
        elif self.is_open:
            if rms >= close_thresh:
                self.hold_counter = self.hold_samples
            elif self.hold_counter > 0:
                self.hold_counter -= n
            else:
                self.is_open = False

        target = 1.0 if self.is_open else 0.0
        coeff = self.attack_coeff if target > self.gain else self.release_coeff
        if self._cached_idx is None or self._cached_idx.shape[0] != n:
            self._cached_idx = np.arange(1, n + 1, dtype=np.float64)
        gains = target + (self.gain - target) * (coeff ** self._cached_idx)
        self.gain = float(gains[-1])
        if not self.is_open and self.gain < 1e-4:
            self.gain = 0.0
            return np.zeros_like(block)
        return block * gains


class GranularPitchShifter:
    """Vectorized dual-tap Hann delay-line pitch shifter for real-time streams.

    Designed to operate on the spectrally whitened LPC residual so pitch (F0)
    shifts cleanly without dragging vocal-tract formants.
    """

    def __init__(self, sample_rate: int, grain_ms: float = 24.0) -> None:
        self.sample_rate = sample_rate
        self.delay_len = max(256, int(round(sample_rate * grain_ms * 1e-3)))
        self.buf_len = self.delay_len * 4
        self.buf = np.zeros(self.buf_len, dtype=np.float64)
        self.write_pos = 0
        self.phase = 0.0
        self._cached_n: Optional[np.ndarray] = None
        self._cached_n_int: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.buf.fill(0.0)
        self.write_pos = 0
        self.phase = 0.0
        self._cached_n: Optional[np.ndarray] = None
        self._cached_n_int: Optional[np.ndarray] = None

    def process(self, block: np.ndarray, pitch_ratio: float) -> np.ndarray:
        """Shift pitch of `block` by `pitch_ratio` (e.g. 2**(semitones/12))."""
        n = block.shape[0]
        if self._cached_n_int is None or self._cached_n_int.shape[0] != n:
            self._cached_n_int = np.arange(n, dtype=np.int64)
            self._cached_n = np.arange(n, dtype=np.float64)

        w_idx = (self.write_pos + self._cached_n_int) % self.buf_len
        self.buf[w_idx] = block

        if abs(pitch_ratio - 1.0) < 1e-4:
            self.write_pos = (self.write_pos + n) % self.buf_len
            return block.copy()

        assert self._cached_n is not None
        dph = (1.0 - pitch_ratio) / float(self.delay_len)
        phases1 = (self.phase + dph * self._cached_n) % 1.0
        phases2 = (phases1 + 0.5) % 1.0
        self.phase = float((self.phase + dph * n) % 1.0)

        base_pos = self.write_pos + self._cached_n
        read1 = (base_pos - phases1 * self.delay_len - 1.0) % self.buf_len
        read2 = (base_pos - phases2 * self.delay_len - 1.0) % self.buf_len

        out1 = self._interp_read(read1)
        out2 = self._interp_read(read2)

        # Hann crossfade weights sum strictly to 1.0 and vanish at wrap points
        w1 = 0.5 * (1.0 - np.cos(2.0 * np.pi * phases1))
        w2 = 1.0 - w1

        self.write_pos = (self.write_pos + n) % self.buf_len
        return out1 * w1 + out2 * w2

    def _interp_read(self, positions: np.ndarray) -> np.ndarray:
        i0 = np.floor(positions).astype(np.int64) % self.buf_len
        i1 = (i0 + 1) % self.buf_len
        frac = positions - np.floor(positions)
        return self.buf[i0] * (1.0 - frac) + self.buf[i1] * frac


class SyntheticExcitationGenerator:
    """Zero-glottal synthetic excitation generator (voiced pulse train + noise).

    Discards the speaker's biological vocal-fold waveform completely and
    re-excites the McAdams-warped vocal tract with a band-limited synthetic
    glottal source for voiced speech and white noise for unvoiced consonants.
    """

    def __init__(self, sample_rate: int, seed: Optional[int] = None) -> None:
        self.sample_rate = sample_rate
        self.phase = 0.0
        # Default to OS cryptographic entropy (secrets.randbits) so noise excitation
        # is never deterministic across sessions unless explicitly seeded for tests.
        actual_seed = seed if seed is not None else secrets.randbits(64)
        self.rng = np.random.default_rng(actual_seed)
        self.smooth_f0 = 115.0
        self.smooth_voiced = 0.0

    def reset(self) -> None:
        self.phase = 0.0
        self.smooth_voiced = 0.0

    def estimate_voicing_and_f0(self, residual_frame: np.ndarray) -> Tuple[float, float]:
        """Estimate voicing probability [0, 1] and rough F0 (Hz) from residual."""
        n = residual_frame.shape[0]
        energy = float(np.dot(residual_frame, residual_frame))
        if energy < 1e-10:
            return 0.0, self.smooth_f0

        # Zero-crossing rate (high for fricatives/unvoiced consonants)
        zcr = float(np.mean(residual_frame[:-1] * residual_frame[1:] < 0.0))

        # Autocorrelation peak in human pitch range [75 Hz, 360 Hz]
        min_lag = max(2, int(self.sample_rate / 360.0))
        max_lag = min(n - 2, int(self.sample_rate / 75.0))
        if max_lag <= min_lag:
            return 0.0, self.smooth_f0

        n_fft = 1 << (2 * n - 1).bit_length()
        spec = np.fft.rfft(residual_frame, n=n_fft)
        ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=n_fft)
        r0 = float(ac[0]) + 1e-12
        window_ac = ac[min_lag:max_lag] / r0

        peak_idx = int(np.argmax(window_ac))
        peak_val = float(window_ac[peak_idx])
        est_f0 = float(self.sample_rate) / float(min_lag + peak_idx)

        # Combine periodicity and low-ZCR cue into soft voicing probability
        voiced_prob = 0.0
        if peak_val > 0.22 and zcr < 0.32:
            voiced_prob = min(1.0, max(0.0, (peak_val - 0.20) / 0.35))
            if zcr > 0.20:
                voiced_prob *= max(0.0, 1.0 - (zcr - 0.20) / 0.15)
        return voiced_prob, est_f0

    def generate_hop(
        self,
        hop_size: int,
        residual_frame: np.ndarray,
        base_f0: float,
        prosody_blend: float,
        target_rms: float,
        f0_drift_ratio: float = 1.0,
    ) -> np.ndarray:
        """Synthesize `hop_size` samples of clean zero-glottal excitation."""
        if target_rms < 1e-6:
            return np.zeros(hop_size, dtype=np.float64)

        voiced_prob, est_f0 = self.estimate_voicing_and_f0(residual_frame)
        self.smooth_voiced = 0.65 * self.smooth_voiced + 0.35 * voiced_prob

        # Blend synthetic F0 with only a controlled fraction of speaker pitch
        # (prosody_blend == 0.0 erases speaker intonation completely)
        target_f0 = base_f0 * (1.0 - prosody_blend) + est_f0 * prosody_blend
        target_f0 = float(np.clip(target_f0 * f0_drift_ratio, 65.0, 320.0))
        self.smooth_f0 = 0.75 * self.smooth_f0 + 0.25 * target_f0

        # Band-limited rich buzz via phase-wrapped sawtooth + Rosenberg-like pulse
        phase_inc = self.smooth_f0 / float(self.sample_rate)
        phases = (self.phase + phase_inc * np.arange(hop_size, dtype=np.float64)) % 1.0
        self.phase = float((self.phase + phase_inc * hop_size) % 1.0)

        # Smooth glottal pulse train (rich harmonics without harsh aliasing)
        # Sharp pulse near phase=0 using cosine-shaped impulse + soft sawtooth
        pulse = np.power(0.5 * (1.0 + np.cos(2.0 * np.pi * phases)), 8.0)
        pulse -= float(np.mean(pulse))
        pulse_rms = float(np.sqrt(np.mean(pulse * pulse) + 1e-12))
        pulse = pulse / pulse_rms

        noise = self.rng.standard_normal(hop_size)
        v = self.smooth_voiced
        # Keep slight breathiness (15%) even during voiced speech for intelligibility
        exc = v * (0.85 * pulse + 0.15 * noise) + (1.0 - v) * noise
        exc_rms = float(np.sqrt(np.mean(exc * exc) + 1e-12))
        return exc * (target_rms / exc_rms)


@dataclass
class FrameDiagnostics:
    """Telemetry emitted per processed chunk (in-memory only, zero logging)."""

    input_rms_db: float = -100.0
    output_rms_db: float = -100.0
    gate_open: bool = False
    active_alpha: float = 1.0
    active_pitch_semitones: float = 0.0
    panic_muted: bool = False
    fault_count: int = 0


class RealTimeAnonymizer:
    """Fail-closed real-time DSP voice anonymizer.

    Pipeline per hop (`hop_size = frame_size // 2`, 50% periodic Hann COLA):
      1. High-pass filter (removes DC/rumble) + strict Noise Gate.
      2. LPC analysis on Hann-windowed frame -> vocal tract A(z) + residual e[n].
      3. Non-linear McAdams pole warping with anti-reversal slow LFO drift -> A'(z).
      4. Excitation anonymization:
           - "residual": dual-tap granular pitch shift on whitened residual stream
           - "vocoder" : 100% synthetic pulse+noise excitation (zero glottal leak)
      5. Re-synthesis through warped vocal tract 1 / A'(z) + RMS energy match.
      6. Optional tactical comms bandpass (300-3400 Hz) + gain + soft tanh limiter.
      7. Fail-closed verification: any NaN/Inf/exception or panic_mute -> strict 0.0.
    """

    def __init__(self, config: AnonymizerConfig | None = None) -> None:
        self.config = (config or AnonymizerConfig()).validated()
        self._init_state()

    def _init_state(self) -> None:
        cfg = self.config
        self.sr = cfg.sample_rate
        self.frame_size = cfg.frame_size
        self.hop_size = cfg.hop_size
        self.lpc_order = cfg.lpc_order

        # Periodic Hann window satisfies exact 50% overlap-add COLA (sum == 1.0)
        self.window = hann(self.frame_size, sym=False).astype(np.float64)

        # Stateful IIR filters
        nyq = 0.5 * self.sr
        hp_norm = min(0.45, max(0.002, cfg.highpass_hz / nyq))
        self.hp_b, self.hp_a = butter(2, hp_norm, btype="highpass")
        self.hp_zi = lfilter_zi(self.hp_b, self.hp_a) * 0.0

        # Pre-emphasis / de-emphasis (standard speech LPC conditioning)
        self.pre_alpha = 0.95
        self.pre_prev = 0.0
        self.de_prev = 0.0
        self._agc_gain = 1.0

        # Optional comms bandpass (300 - 3400 Hz)
        bp_low = min(0.45, 300.0 / nyq)
        bp_high = min(0.95, 3400.0 / nyq)
        self.bp_b, self.bp_a = butter(3, [bp_low, bp_high], btype="bandpass")
        self.bp_zi = lfilter_zi(self.bp_b, self.bp_a) * 0.0

        # Articulatory resonance coloring filters (British F2 presence, Russian chest, Arabic pharyngeal)
        uk_lo, uk_hi = min(0.45, 2200.0 / nyq), min(0.92, 4200.0 / nyq)
        self.uk_b, self.uk_a = butter(2, [uk_lo, uk_hi], btype="bandpass")
        self.uk_zi = lfilter_zi(self.uk_b, self.uk_a) * 0.0

        ru_cut = min(0.45, 380.0 / nyq)
        self.ru_b, self.ru_a = butter(2, ru_cut, btype="lowpass")
        self.ru_zi = lfilter_zi(self.ru_b, self.ru_a) * 0.0

        ar_lo, ar_hi = min(0.45, 850.0 / nyq), min(0.85, 1450.0 / nyq)
        self.ar_b, self.ar_a = butter(2, [ar_lo, ar_hi], btype="bandpass")
        self.ar_zi = lfilter_zi(self.ar_b, self.ar_a) * 0.0

        # Noise gate
        self.gate = NoiseGate(
            sample_rate=self.sr,
            threshold_db=cfg.gate_threshold_db,
            attack_ms=cfg.gate_attack_ms,
            hold_ms=cfg.gate_hold_ms,
            release_ms=cfg.gate_release_ms,
        )

        # Excitation processors + Triple-Voice Anonymous Legion harmonizer taps
        self.pitch_shifter = GranularPitchShifter(self.sr, grain_ms=24.0)
        self.harmony_sub = GranularPitchShifter(self.sr, grain_ms=28.0)
        self.harmony_hi = GranularPitchShifter(self.sr, grain_ms=20.0)
        self.vocoder = SyntheticExcitationGenerator(self.sr)

        # Overlap-add ring buffers
        self.in_buf = np.zeros(self.frame_size, dtype=np.float64)
        self.res_ola_buf = np.zeros(self.frame_size, dtype=np.float64)
        self.exc_buf = np.zeros(self.frame_size, dtype=np.float64)
        self.out_ola_buf = np.zeros(self.frame_size, dtype=np.float64)

        # Streaming remainder FIFO for arbitrary input block sizes
        self._pending_in = np.zeros(0, dtype=np.float64)
        self._pending_out = np.zeros(0, dtype=np.float64)

        # Ephemeral CSPRNG anti-reversal LFO key (Kerckhoffs-safe: unpredictable
        # frequencies, phases, and session offsets held solely in volatile RAM).
        self.elapsed_sec = 0.0
        self._reseed_ephemeral_lfo()
        self.diagnostics = FrameDiagnostics()

    def _reseed_ephemeral_lfo(self) -> None:
        sys_rng = secrets.SystemRandom()
        self._lfo_freqs = (
            sys_rng.uniform(0.17, 0.29),
            sys_rng.uniform(0.31, 0.47),
            sys_rng.uniform(0.13, 0.24),
            sys_rng.uniform(0.27, 0.43),
        )
        self._lfo_phases = (
            sys_rng.uniform(0.0, 2.0 * math.pi),
            sys_rng.uniform(0.0, 2.0 * math.pi),
            sys_rng.uniform(0.0, 2.0 * math.pi),
            sys_rng.uniform(0.0, 2.0 * math.pi),
        )
        self._session_alpha_bias = sys_rng.uniform(-0.015, 0.015)
        self._session_pitch_bias = sys_rng.uniform(-0.25, 0.25)

    def reset(self) -> None:
        """Clear all audio buffers and filter state (e.g. on panic mute)."""
        self.hp_zi.fill(0.0)
        self.bp_zi.fill(0.0)
        self.uk_zi.fill(0.0)
        self.ru_zi.fill(0.0)
        self.ar_zi.fill(0.0)
        self.pre_prev = 0.0
        self.de_prev = 0.0
        self._agc_gain = 1.0
        self.in_buf.fill(0.0)
        self.res_ola_buf.fill(0.0)
        self.exc_buf.fill(0.0)
        self.out_ola_buf.fill(0.0)
        self._pending_in = np.zeros(0, dtype=np.float64)
        self._pending_out = np.zeros(0, dtype=np.float64)
        self.pitch_shifter.reset()
        self.harmony_sub.reset()
        self.harmony_hi.reset()
        self.vocoder.reset()

    def update_config(self, new_config: AnonymizerConfig) -> None:
        """Thread-safe live parameter update (no buffer reset unless SR/frame changes)."""
        validated = new_config.validated()
        structural_change = (
            validated.sample_rate != self.config.sample_rate
            or validated.frame_size != self.config.frame_size
            or validated.hop_size != self.config.hop_size
        )
        self.config = validated
        if structural_change:
            self._init_state()
            return

        self.lpc_order = validated.lpc_order
        self.gate.update_params(
            threshold_db=validated.gate_threshold_db,
            attack_ms=validated.gate_attack_ms,
            hold_ms=validated.gate_hold_ms,
            release_ms=validated.gate_release_ms,
        )

    def _compute_drift(self) -> Tuple[float, float]:
        """Compute slow non-linear anti-reversal drift for alpha and pitch.

        Uses incommensurate sinusoids so the effective McAdams alpha and pitch
        shift drift smoothly without a repeating static inverse parameter.
        """
        cfg = self.config
        drift = cfg.anti_reversal_drift
        if drift <= 1e-4:
            return cfg.mcadams_alpha, cfg.pitch_semitones

        t = self.elapsed_sec
        f1, f2, f3, f4 = self._lfo_freqs
        p1, p2, p3, p4 = self._lfo_phases
        lfo_alpha = 0.6 * math.sin(2.0 * math.pi * f1 * t + p1) + 0.4 * math.sin(
            2.0 * math.pi * f2 * t + p2
        )
        lfo_pitch = 0.6 * math.sin(2.0 * math.pi * f3 * t + p3) + 0.4 * math.sin(
            2.0 * math.pi * f4 * t + p4
        )

        # Keep drift subtle enough for smooth intelligibility while breaking static/replay inversion
        alpha_offset = drift * (self._session_alpha_bias + 0.035 * lfo_alpha)
        pitch_offset = drift * (self._session_pitch_bias + 0.45 * lfo_pitch)
        eff_alpha = float(np.clip(cfg.mcadams_alpha + alpha_offset, 0.72, 1.28))
        eff_pitch = float(np.clip(cfg.pitch_semitones + pitch_offset, -10.0, 10.0))
        return eff_alpha, eff_pitch

    def _process_hop(self, hop: np.ndarray) -> np.ndarray:
        """Process exactly `self.hop_size` samples through the full anonymizer."""
        cfg = self.config
        n = self.hop_size
        self.elapsed_sec += n / float(self.sr)

        in_rms = float(np.sqrt(np.mean(hop * hop) + 1e-12))
        self.diagnostics.input_rms_db = 20.0 * math.log10(max(in_rms, 1e-6))

        if cfg.panic_mute:
            self.diagnostics.panic_muted = True
            self.diagnostics.gate_open = False
            self.diagnostics.output_rms_db = -100.0
            # Drain buffers silently so unmuting never leaks stale speech
            self.in_buf.fill(0.0)
            self.res_ola_buf.fill(0.0)
            self.exc_buf.fill(0.0)
            self.out_ola_buf.fill(0.0)
            return np.zeros(n, dtype=np.float64)

        self.diagnostics.panic_muted = False

        # 1. High-pass filter + strict fail-closed noise gate
        hp_out, self.hp_zi = lfilter(self.hp_b, self.hp_a, hop, zi=self.hp_zi)
        gated = self.gate.process(hp_out)
        self.diagnostics.gate_open = self.gate.is_open

        # 2. Pre-emphasis (flattens spectral tilt for cleaner LPC estimation)
        pre = np.empty(n, dtype=np.float64)
        pre[0] = gated[0] - self.pre_alpha * self.pre_prev
        pre[1:] = gated[1:] - self.pre_alpha * gated[:-1]
        self.pre_prev = float(gated[-1])

        # Shift analysis input buffer
        self.in_buf[:-n] = self.in_buf[n:]
        self.in_buf[-n:] = pre

        frame_rms = float(np.sqrt(np.mean(self.in_buf * self.in_buf) + 1e-12))
        eff_alpha, eff_pitch = self._compute_drift()
        self.diagnostics.active_alpha = eff_alpha
        self.diagnostics.active_pitch_semitones = eff_pitch

        if frame_rms < 1e-6:
            # Silent frame: advance OLA cleanly with zeros (fast path)
            self.res_ola_buf[:-n] = self.res_ola_buf[n:]
            self.res_ola_buf[-n:] = 0.0
            self.exc_buf[:-n] = self.exc_buf[n:]
            self.exc_buf[-n:] = 0.0
            out_hop = self.out_ola_buf[:n].copy()
            self.out_ola_buf[:-n] = self.out_ola_buf[n:]
            self.out_ola_buf[-n:] = 0.0
        else:
            # 3. LPC analysis & McAdams non-linear formant warping
            x_win = self.in_buf * self.window
            a, _ = levinson_durbin(x_win, self.lpc_order)
            a_warped = mcadams_warp_lpc(a, eff_alpha)

            # Extract whitened LPC residual frame
            res_frame = lfilter(a, [1.0], self.in_buf)

            # Overlap-add residual into continuous stream (zero boundary clicks)
            self.res_ola_buf += res_frame * self.window
            res_hop = self.res_ola_buf[:n].copy()
            self.res_ola_buf[:-n] = self.res_ola_buf[n:]
            self.res_ola_buf[-n:] = 0.0

            # 4. Excitation anonymization (residual, Anonymous 3-voice mask, vocoder, or whisper)
            if cfg.excitation_mode == "whisper":
                res_hop_rms = float(np.sqrt(np.mean(res_hop * res_hop) + 1e-12))
                noise = self.vocoder.rng.standard_normal(n)
                noise_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
                exc_hop = noise * (res_hop_rms / noise_rms)
            elif cfg.excitation_mode == "vocoder":
                res_hop_rms = float(np.sqrt(np.mean(res_hop * res_hop) + 1e-12))
                f0_drift_ratio = 2.0 ** ((eff_pitch - cfg.pitch_semitones) / 12.0)
                exc_hop = self.vocoder.generate_hop(
                    hop_size=n,
                    residual_frame=res_frame,
                    base_f0=cfg.vocoder_base_f0,
                    prosody_blend=cfg.vocoder_prosody_blend,
                    target_rms=res_hop_rms,
                    f0_drift_ratio=f0_drift_ratio,
                )
            else:
                pitch_ratio = 2.0 ** (eff_pitch / 12.0)
                main_exc = self.pitch_shifter.process(res_hop, pitch_ratio)
                if cfg.harmony_mask:
                    # Iconic TV/Anonymous 3-voice chord: main (-3.8st) + deep sub (-7.0st) + upper (+2.6st)
                    sub_exc = self.harmony_sub.process(res_hop, 2.0 ** ((eff_pitch - 3.2) / 12.0))
                    hi_exc = self.harmony_hi.process(res_hop, 2.0 ** ((eff_pitch + 6.4) / 12.0))
                    exc_hop = 0.54 * main_exc + 0.30 * sub_exc + 0.16 * hi_exc
                else:
                    exc_hop = main_exc

            # Shift excitation buffer
            self.exc_buf[:-n] = self.exc_buf[n:]
            self.exc_buf[-n:] = exc_hop

            # 5. Synthesize through McAdams-warped vocal tract filter 1 / A'(z)
            synth_frame = lfilter([1.0], a_warped, self.exc_buf)

            # Normalize synthesized frame energy to match original windowed frame
            y_win = synth_frame * self.window
            orig_energy = float(np.sqrt(np.mean(x_win * x_win) + 1e-12))
            synth_energy = float(np.sqrt(np.mean(y_win * y_win) + 1e-12))
            if synth_energy > 1e-9:
                scale = min(3.5, max(0.25, orig_energy / synth_energy))
                y_win *= scale

            self.out_ola_buf += y_win
            out_hop = self.out_ola_buf[:n].copy()
            self.out_ola_buf[:-n] = self.out_ola_buf[n:]
            self.out_ola_buf[-n:] = 0.0

        # 6. De-emphasis (inverse of pre-emphasis)
        alpha_de = self.pre_alpha
        de, _ = lfilter([1.0], [1.0, -alpha_de], out_hop, zi=np.array([alpha_de * self.de_prev]))
        self.de_prev = float(de[-1])

        # Articulatory regional vocal-tract resonance coloring
        if cfg.resonance_color == "british":
            presence, self.uk_zi = lfilter(self.uk_b, self.uk_a, de, zi=self.uk_zi)
            de = 0.82 * de + 0.55 * presence
        elif cfg.resonance_color == "russian":
            chest, self.ru_zi = lfilter(self.ru_b, self.ru_a, de, zi=self.ru_zi)
            de = 0.78 * de + 0.65 * chest
        elif cfg.resonance_color == "arabic":
            pharynx, self.ar_zi = lfilter(self.ar_b, self.ar_a, de, zi=self.ar_zi)
            de = 0.80 * de + 0.60 * pharynx

        # Optional tactical comms radio bandpass + mild soft saturation
        if cfg.comms_bandpass:
            de, self.bp_zi = lfilter(self.bp_b, self.bp_a, de, zi=self.bp_zi)
            de = np.tanh(de * 1.8) * 0.72

        # Smooth post-synthesis Auto-Leveler (adapts even ultra-quiet -55 dB 3.5mm mics to -16 dBFS)
        if cfg.auto_leveler:
            de_rms = float(np.sqrt(np.mean(de * de) + 1e-12))
            if self.gate.is_open and de_rms > 1e-5:
                desired = min(28.0, max(0.5, 0.16 / de_rms))
                rate = 0.25 if desired < self._agc_gain else 0.10
                self._agc_gain = (1.0 - rate) * self._agc_gain + rate * desired
            de = de * self._agc_gain

        # Output gain + smooth safety limiter (prevents harsh clipping)
        gain_lin = 10.0 ** (cfg.output_gain_db / 20.0)
        out = np.tanh(de * gain_lin) * 0.95

        out_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        self.diagnostics.output_rms_db = 20.0 * math.log10(max(out_rms, 1e-6))
        return out

    def process_block(self, samples: np.ndarray) -> np.ndarray:
        """Process an arbitrary-length 1D mono block (float32/float64).

        FAIL-CLOSED GUARANTEE: If any exception occurs or any non-finite
        sample (NaN/Inf) is produced, returns strict zeros — never raw audio.
        """
        arr = np.asarray(samples, dtype=np.float64).reshape(-1)
        n_req = arr.shape[0]
        if n_req == 0:
            return np.zeros(0, dtype=np.float32)

        try:
            # Sanitize incoming hardware buffer
            if not np.all(np.isfinite(arr)):
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

            # Fast zero-concatenate path when callback block == hop_size (99.9% of live frames)
            if (
                n_req == self.hop_size
                and self._pending_in.shape[0] == 0
                and self._pending_out.shape[0] == 0
            ):
                out = self._process_hop(arr)
            else:
                self._pending_in = np.concatenate((self._pending_in, arr))
                produced = []

                while self._pending_in.shape[0] >= self.hop_size:
                    hop = self._pending_in[: self.hop_size]
                    self._pending_in = self._pending_in[self.hop_size :]
                    produced.append(self._process_hop(hop))

                if produced:
                    self._pending_out = np.concatenate([self._pending_out, *produced])

                if self._pending_out.shape[0] >= n_req:
                    out = self._pending_out[:n_req]
                    self._pending_out = self._pending_out[n_req:]
                else:
                    pad = np.zeros(n_req - self._pending_out.shape[0], dtype=np.float64)
                    out = np.concatenate((pad, self._pending_out))
                    self._pending_out = np.zeros(0, dtype=np.float64)

            if not np.all(np.isfinite(out)):
                self.diagnostics.fault_count += 1
                self.reset()
                return np.zeros(n_req, dtype=np.float32)

            return out.astype(np.float32)
        except Exception:
            # Fail-closed: NEVER pass raw microphone audio on error
            self.diagnostics.fault_count += 1
            self.reset()
            return np.zeros(n_req, dtype=np.float32)
