"""Unit tests for VoxShield DSP stability, fail-closed safety, and performance."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import lfilter

from voxshield.audio_engine import process_wav_file
from voxshield.config import AnonymizerConfig, PRESETS, get_preset
from voxshield.dsp import (
    GranularPitchShifter,
    NoiseGate,
    RealTimeAnonymizer,
    levinson_durbin,
    mcadams_warp_lpc,
)


def make_synthetic_speech(sr: int = 24000, duration_sec: float = 1.2, f0: float = 135.0) -> np.ndarray:
    """Generate synthetic vowel-like speech (glottal pulse train -> 3-formant vocal tract)."""
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / sr
    # Slight natural intonation vibrato
    inst_f0 = f0 * (1.0 + 0.04 * np.sin(2.0 * np.pi * 2.5 * t))
    phase = np.cumsum(inst_f0 / sr) % 1.0
    glottal = np.power(0.5 * (1.0 + np.cos(2.0 * np.pi * phase)), 10.0)
    glottal -= np.mean(glottal)

    # 3-formant all-pole vocal tract filter (F1=520 Hz, F2=1450 Hz, F3=2550 Hz)
    formants = [(520.0, 0.94), (1450.0, 0.92), (2550.0, 0.88)]
    poles = []
    for freq, radius in formants:
        ang = 2.0 * np.pi * freq / sr
        poles.extend([radius * np.exp(1j * ang), radius * np.exp(-1j * ang)])
    a_tract = np.poly(poles).real
    speech = lfilter([1.0], a_tract, glottal)
    speech /= np.max(np.abs(speech)) + 1e-9
    return (0.45 * speech).astype(np.float64)


def test_levinson_durbin_minimum_phase():
    speech = make_synthetic_speech(duration_sec=0.1)
    frame = speech[:512] * np.hanning(512)
    a, err = levinson_durbin(frame, order=18)
    assert a.shape == (19,)
    assert np.isclose(a[0], 1.0)
    assert err >= 0.0
    poles = np.roots(a)
    assert np.all(np.abs(poles) < 1.0)


def test_mcadams_warp_stability_and_shift():
    speech = make_synthetic_speech(duration_sec=0.1)
    frame = speech[:512] * np.hanning(512)
    a, _ = levinson_durbin(frame, order=18)
    a_warped = mcadams_warp_lpc(a, alpha=0.80)
    assert np.isclose(a_warped[0], 1.0)
    assert np.all(np.isfinite(a_warped))
    poles = np.roots(a_warped)
    assert np.all(np.abs(poles) < 0.99)
    # Warped polynomial must differ significantly from original
    assert np.linalg.norm(a - a_warped) > 0.05


def test_noise_gate_blocks_ambient_leak():
    gate = NoiseGate(sample_rate=24000, threshold_db=-35.0)
    quiet = np.random.default_rng(0).normal(0.0, 1e-4, size=256)
    for _ in range(10):
        out = gate.process(quiet)
    assert not gate.is_open
    assert np.allclose(out, 0.0)


def test_fail_closed_panic_mute_zeroes_output():
    cfg = get_preset("stealth", sample_rate=24000)
    anon = RealTimeAnonymizer(cfg)
    speech = make_synthetic_speech(duration_sec=0.5)

    # Warm up with active speech
    warm = anon.process_block(speech[:2048])
    assert np.max(np.abs(warm)) > 0.01

    # Activate panic mute -> must immediately output exact zeros
    cfg.panic_mute = True
    anon.update_config(cfg)
    muted_out = anon.process_block(speech[2048:4096])
    assert np.all(muted_out == 0.0)
    assert anon.diagnostics.panic_muted is True


def test_fail_closed_handles_nan_and_exceptions():
    anon = RealTimeAnonymizer(get_preset("stealth", sample_rate=24000))
    bad = np.array([np.nan, np.inf, -np.inf] + [0.1] * 509, dtype=np.float64)
    out = anon.process_block(bad)
    assert out.shape == bad.shape
    assert np.all(np.isfinite(out))

    # Force an internal exception and confirm fail-closed strict zeros (never raw passthrough)
    speech = make_synthetic_speech(duration_sec=0.2)
    anon._process_hop = lambda _h: (_ for _ in ()).throw(RuntimeError("simulated dsp fault"))  # type: ignore[method-assign]
    fault_out = anon.process_block(speech[:512])
    assert np.all(fault_out == 0.0)
    assert anon.diagnostics.fault_count >= 1


@pytest.mark.parametrize("preset_name", sorted(PRESETS.keys()))
def test_all_presets_produce_clean_bounded_audio(preset_name: str):
    cfg = get_preset(preset_name, sample_rate=24000)
    anon = RealTimeAnonymizer(cfg)
    speech = make_synthetic_speech(duration_sec=0.8)

    chunks = []
    for i in range(0, len(speech), 256):
        chunks.append(anon.process_block(speech[i : i + 256]))
    out = np.concatenate(chunks)

    assert out.shape == speech.shape
    assert np.all(np.isfinite(out))
    assert np.max(np.abs(out)) <= 0.96
    assert np.sqrt(np.mean(out[2000:] ** 2)) > 0.02
    assert anon.diagnostics.fault_count == 0


def test_granular_pitch_shifter_identity_and_shift():
    shifter = GranularPitchShifter(sample_rate=24000)
    x = np.sin(2.0 * np.pi * 200.0 * np.arange(1024) / 24000.0)
    same = shifter.process(x[:256], 1.0)
    assert np.allclose(same, x[:256])

    shifted = shifter.process(x[256:512], 1.25)
    assert shifted.shape == (256,)
    assert np.all(np.isfinite(shifted))


def test_realtime_cpu_budget():
    cfg = get_preset("stealth", sample_rate=24000)
    anon = RealTimeAnonymizer(cfg)
    speech = make_synthetic_speech(duration_sec=1.0)

    t0 = time.perf_counter()
    for i in range(0, len(speech), 256):
        anon.process_block(speech[i : i + 256])
    elapsed = time.perf_counter() - t0
    # Must comfortably beat real time (RTF < 0.50 even on low-spec CPUs)
    assert elapsed < 0.50, f"Too slow for real-time: 1.0s audio took {elapsed:.3f}s"


def test_offline_wav_roundtrip(tmp_path: Path):
    sr = 24000
    speech = make_synthetic_speech(sr=sr, duration_sec=0.5)
    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    wavfile.write(str(in_wav), sr, (speech * 32767.0).astype(np.int16))

    stats = process_wav_file(in_wav, out_wav, get_preset("phantom", sample_rate=sr))
    assert out_wav.exists()
    out_sr, out_data = wavfile.read(str(out_wav))
    assert out_sr == sr
    assert out_data.shape[0] == speech.shape[0]
    assert stats["rtf"] < 0.50


def test_ephemeral_csprng_drift_is_non_deterministic():
    """Two sessions with identical config must use distinct CSPRNG LFO trajectories."""
    cfg = get_preset("stealth", sample_rate=24000)
    a1 = RealTimeAnonymizer(cfg)
    a2 = RealTimeAnonymizer(cfg)
    speech = make_synthetic_speech(duration_sec=0.4)

    out1 = a1.process_block(speech)
    out2 = a2.process_block(speech)
    assert a1._lfo_freqs != a2._lfo_freqs
    assert not np.allclose(out1, out2)


def test_cli_blocks_unintended_speaker_routing(monkeypatch):
    """CLI `live` must refuse default speaker routing when no Virtual Cable is installed."""
    from voxshield import cli

    monkeypatch.setattr(cli, "find_preferred_virtual_output", lambda *_: None)
    rc = cli.main(["live", "--preset", "stealth"])
    assert rc == 2

