"""Configuration dataclasses and 10-voice preset bank for VoxShield."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Literal

ExcitationMode = Literal["residual", "vocoder", "whisper"]
PerformanceTier = Literal["ultra_light", "balanced", "studio_hd"]
ResonanceColor = Literal["none", "british", "russian", "arabic"]


@dataclass
class AnonymizerConfig:
    """Parameters controlling real-time voice anonymization."""

    sample_rate: int = 24000
    frame_size: int = 512
    hop_size: int = 256
    lpc_order: int = 16

    # Non-linear formant warping (McAdams coefficient):
    #   < 1.0 shifts formants upward (smaller vocal tract)
    #   > 1.0 shifts formants downward (larger/deeper vocal tract)
    mcadams_alpha: float = 0.89

    # Independent pitch shift in semitones (-10 to +10) applied to whitened residual
    pitch_semitones: float = -3.5

    # Anti-reversal defense: CSPRNG time-varying drift on alpha and pitch
    anti_reversal_drift: float = 0.35

    # Excitation source:
    #   "residual": pitch-shifted LPC residual (natural speech)
    #   "vocoder" : 100% synthetic pulse/noise excitation (zero glottal leak)
    #   "whisper" : 100% aspirated noise excitation (zero vocal-cord pitch)
    excitation_mode: ExcitationMode = "residual"
    vocoder_base_f0: float = 118.0
    vocoder_prosody_blend: float = 0.15

    # Iconic "Anonymous / TV Witness Protection" multi-voice pitch harmonizer
    harmony_mask: bool = False

    # Articulatory vocal-tract EQ coloring ("none", "british", "russian", "arabic")
    resonance_color: ResonanceColor = "none"

    # Noise gate (default -58 dB opens reliably even on unboosted 3.5mm mics)
    gate_threshold_db: float = -58.0
    gate_attack_ms: float = 5.0
    gate_hold_ms: float = 110.0
    gate_release_ms: float = 130.0

    # Optional tactical radio bandpass (300-3400 Hz) + gentle saturation
    comms_bandpass: bool = False

    # Output conditioning + automatic speech leveler
    auto_leveler: bool = True
    output_gain_db: float = 0.0
    highpass_hz: float = 85.0

    # Safety / fail-closed controls
    panic_mute: bool = False
    fail_closed: bool = True
    performance_tier: PerformanceTier = "balanced"

    def validated(self) -> "AnonymizerConfig":
        """Return a clamped copy with guaranteed-safe DSP parameters."""
        sr = int(self.sample_rate)
        if sr not in (16000, 24000, 32000, 44100, 48000):
            sr = 24000

        frame = int(self.frame_size)
        if frame < 256:
            frame = 256
        elif frame > 2048:
            frame = 2048
        frame = frame - (frame % 2)
        hop = frame // 2

        default_order = max(12, min(22, int(round(sr / 1500.0))))
        order = int(self.lpc_order) if self.lpc_order > 0 else default_order
        order = max(10, min(26, order))

        tier: PerformanceTier = (
            self.performance_tier
            if self.performance_tier in ("ultra_light", "balanced", "studio_hd")
            else "balanced"
        )
        exc_mode: ExcitationMode = (
            self.excitation_mode
            if self.excitation_mode in ("residual", "vocoder", "whisper")
            else "residual"
        )
        res_col: ResonanceColor = (
            self.resonance_color
            if self.resonance_color in ("none", "british", "russian", "arabic")
            else "none"
        )

        return replace(
            self,
            sample_rate=sr,
            frame_size=frame,
            hop_size=hop,
            lpc_order=order,
            performance_tier=tier,
            mcadams_alpha=float(max(0.72, min(1.28, self.mcadams_alpha))),
            pitch_semitones=float(max(-10.0, min(10.0, self.pitch_semitones))),
            anti_reversal_drift=float(max(0.0, min(1.0, self.anti_reversal_drift))),
            excitation_mode=exc_mode,
            vocoder_base_f0=float(max(70.0, min(260.0, self.vocoder_base_f0))),
            vocoder_prosody_blend=float(max(0.0, min(0.45, self.vocoder_prosody_blend))),
            harmony_mask=bool(self.harmony_mask),
            resonance_color=res_col,
            gate_threshold_db=float(max(-70.0, min(-15.0, self.gate_threshold_db))),
            gate_attack_ms=float(max(1.0, min(50.0, self.gate_attack_ms))),
            gate_hold_ms=float(max(10.0, min(400.0, self.gate_hold_ms))),
            gate_release_ms=float(max(20.0, min(500.0, self.gate_release_ms))),
            output_gain_db=float(max(-18.0, min(18.0, self.output_gain_db))),
            highpass_hz=float(max(40.0, min(250.0, self.highpass_hz))),
            auto_leveler=bool(self.auto_leveler),
            comms_bandpass=bool(self.comms_bandpass),
            panic_mute=bool(self.panic_mute),
            fail_closed=True,
        )


PRESETS: Dict[str, AnonymizerConfig] = {
    "anonymous": AnonymizerConfig(
        mcadams_alpha=1.08,
        pitch_semitones=-3.8,
        anti_reversal_drift=0.55,
        excitation_mode="residual",
        harmony_mask=True,
        gate_threshold_db=-58.0,
        output_gain_db=2.5,
    ),
    "stealth": AnonymizerConfig(
        mcadams_alpha=0.89,
        pitch_semitones=-3.8,
        anti_reversal_drift=0.45,
        excitation_mode="residual",
        gate_threshold_db=-58.0,
        output_gain_db=1.5,
    ),
    "shadow": AnonymizerConfig(
        mcadams_alpha=1.18,
        pitch_semitones=-6.4,
        anti_reversal_drift=0.45,
        excitation_mode="residual",
        harmony_mask=False,
        gate_threshold_db=-58.0,
        output_gain_db=2.5,
    ),
    "ghost": AnonymizerConfig(
        mcadams_alpha=0.92,
        pitch_semitones=0.0,
        anti_reversal_drift=0.50,
        excitation_mode="whisper",
        gate_threshold_db=-58.0,
        output_gain_db=3.5,
    ),
    "phantom": AnonymizerConfig(
        mcadams_alpha=1.10,
        pitch_semitones=0.0,
        anti_reversal_drift=0.55,
        excitation_mode="vocoder",
        vocoder_base_f0=112.0,
        vocoder_prosody_blend=0.12,
        gate_threshold_db=-58.0,
        output_gain_db=3.0,
    ),
    "deep": AnonymizerConfig(
        mcadams_alpha=1.12,
        pitch_semitones=-5.2,
        anti_reversal_drift=0.40,
        excitation_mode="residual",
        gate_threshold_db=-58.0,
        output_gain_db=2.0,
    ),
    "androgynous": AnonymizerConfig(
        mcadams_alpha=0.87,
        pitch_semitones=3.8,
        anti_reversal_drift=0.45,
        excitation_mode="residual",
        gate_threshold_db=-58.0,
        output_gain_db=1.5,
    ),
    "cyber": AnonymizerConfig(
        mcadams_alpha=0.84,
        pitch_semitones=0.0,
        anti_reversal_drift=0.15,
        excitation_mode="vocoder",
        vocoder_base_f0=138.0,
        vocoder_prosody_blend=0.0,
        comms_bandpass=True,
        gate_threshold_db=-58.0,
        output_gain_db=2.5,
    ),
    "comms": AnonymizerConfig(
        mcadams_alpha=0.90,
        pitch_semitones=-4.2,
        anti_reversal_drift=0.50,
        excitation_mode="residual",
        comms_bandpass=True,
        gate_threshold_db=-58.0,
        output_gain_db=2.5,
    ),
    "british": AnonymizerConfig(
        mcadams_alpha=0.95,
        pitch_semitones=0.5,
        anti_reversal_drift=0.20,
        excitation_mode="residual",
        resonance_color="british",
        gate_threshold_db=-58.0,
        output_gain_db=1.5,
    ),
    "russian": AnonymizerConfig(
        mcadams_alpha=1.14,
        pitch_semitones=-2.8,
        anti_reversal_drift=0.25,
        excitation_mode="residual",
        resonance_color="russian",
        gate_threshold_db=-58.0,
        output_gain_db=2.0,
    ),
    "arabic": AnonymizerConfig(
        mcadams_alpha=1.06,
        pitch_semitones=-1.8,
        anti_reversal_drift=0.25,
        excitation_mode="residual",
        resonance_color="arabic",
        gate_threshold_db=-58.0,
        output_gain_db=2.0,
    ),
}


def get_preset(name: str, sample_rate: int = 24000) -> AnonymizerConfig:
    """Return a validated copy of a named preset configured for `sample_rate`."""
    key = name.strip().lower()
    if key not in PRESETS:
        valid = ", ".join(sorted(PRESETS.keys()))
        raise ValueError(f"Unknown preset '{name}'. Available presets: {valid}")
    base = PRESETS[key]
    order = max(12, min(22, int(round(sample_rate / 1500.0))))
    frame = 512 if sample_rate <= 24000 else 1024
    return replace(
        base,
        sample_rate=sample_rate,
        frame_size=frame,
        hop_size=frame // 2,
        lpc_order=order,
    ).validated()
