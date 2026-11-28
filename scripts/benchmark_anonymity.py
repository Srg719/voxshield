"""CPU Latency & Acoustic Voiceprint Anonymity Benchmark for VoxShield.

Evaluates every preset on the local CPU:
  1. Real-Time Factor (RTF) and per-hop processing time vs 10.67 ms budget.
  2. Mel-Cepstral Distortion (MCD, dB) on log-magnitude Mel cepstra c1..c13
     (higher dB = stronger acoustic voiceprint separation; same speaker < 5 dB).
  3. Vocal-Tract Cepstral Cosine Similarity on c3..c13 (excludes global slope
     c1..c2 so formant geometry is measured directly; lower = more anonymous).
  4. Attacker Naive Pitch-Reversal Test: applies exact inverse pitch shift to
     the anonymized audio and re-measures MCD & Vocal-Tract CosSim to prove
     resistance against trivial pitch-undo attacks.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voxshield.config import get_preset
from voxshield.dsp import GranularPitchShifter, RealTimeAnonymizer


def synthesize_test_speaker(sr: int = 24000, duration_sec: float = 3.0) -> np.ndarray:
    """Synthesize a multi-vowel speaker clip with realistic formants & F0 contour."""
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / sr

    f0 = 132.0 + 14.0 * np.sin(2.0 * np.pi * 1.4 * t) + 5.0 * np.sin(2.0 * np.pi * 3.1 * t)
    phase = np.cumsum(f0 / sr) % 1.0
    glottal = np.power(0.5 * (1.0 + np.cos(2.0 * np.pi * phase)), 10.0)
    glottal -= np.mean(glottal)

    vowel_specs = [
        [(730.0, 0.94), (1090.0, 0.92), (2440.0, 0.89)],  # /a/
        [(300.0, 0.95), (2290.0, 0.92), (3010.0, 0.89)],  # /i/
        [(320.0, 0.95), (870.0, 0.93), (2240.0, 0.89)],   # /u/
    ]
    seg_len = n // len(vowel_specs)
    out = np.zeros(n, dtype=np.float64)
    for idx, formants in enumerate(vowel_specs):
        s = idx * seg_len
        e = n if idx == len(vowel_specs) - 1 else (idx + 1) * seg_len
        poles = []
        for freq, r in formants:
            ang = 2.0 * np.pi * freq / sr
            poles.extend([r * np.exp(1j * ang), r * np.exp(-1j * ang)])
        a = np.poly(poles).real
        seg = lfilter([1.0], a, glottal[s:e])
        seg /= np.max(np.abs(seg)) + 1e-9
        out[s:e] = 0.45 * seg
    return out


def compute_mfcc_embedding(audio: np.ndarray, sr: int = 24000, n_mfcc: int = 13) -> np.ndarray:
    """Compute mean log-magnitude MFCC-1..13 speaker signature."""
    frame_len = 512
    hop = 256
    n_mels = 26
    win = np.hanning(frame_len)

    def hz_to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(np.array(80.0)), hz_to_mel(np.array(sr / 2.0)), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((frame_len + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, frame_len // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)

    mfccs = []
    for start in range(2048, len(audio) - frame_len, hop):
        fr = audio[start : start + frame_len] * win
        if np.sqrt(np.mean(fr * fr)) < 1e-3:
            continue
        mag = np.abs(np.fft.rfft(fr))
        mel_e = np.log(np.maximum(fb @ mag, 1e-8))
        cep = dct(mel_e, type=2, norm="ortho")[1 : n_mfcc + 1]
        mfccs.append(cep)

    if not mfccs:
        return np.zeros(n_mfcc, dtype=np.float64)
    return np.mean(np.vstack(mfccs), axis=0)


def mel_cepstral_distortion_db(c_orig: np.ndarray, c_test: np.ndarray) -> float:
    """Standard Mel-Cepstral Distortion (dB) over MFCC c1..c13."""
    return float((10.0 * np.sqrt(2.0) / np.log(10.0)) * np.linalg.norm(c_orig - c_test))


def vocal_tract_cos(c_orig: np.ndarray, c_test: np.ndarray) -> float:
    """Cosine similarity on c3..c13 (vocal tract formant geometry without c1..c2 tilt)."""
    u, v = c_orig[2:], c_test[2:]
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.dot(u, v) / denom) if denom > 1e-12 else 0.0


def estimate_median_f0(audio: np.ndarray, sr: int = 24000) -> float:
    frame_len = 1024
    hop = 512
    min_lag = int(sr / 380.0)
    max_lag = int(sr / 65.0)
    f0s = []
    for start in range(2048, len(audio) - frame_len, hop):
        fr = audio[start : start + frame_len]
        if np.sqrt(np.mean(fr * fr)) < 0.01:
            continue
        fr = fr - np.mean(fr)
        spec = np.fft.rfft(fr, n=2048)
        ac = np.fft.irfft(spec.real**2 + spec.imag**2, n=2048)
        if ac[0] <= 1e-10:
            continue
        seg = ac[min_lag:max_lag] / ac[0]
        pk = int(np.argmax(seg))
        if seg[pk] > 0.30:
            f0s.append(sr / float(min_lag + pk))
    return float(np.median(f0s)) if f0s else 0.0


def run_benchmark() -> None:
    sr = 24000
    duration = 3.0
    src = synthesize_test_speaker(sr=sr, duration_sec=duration)
    src_emb = compute_mfcc_embedding(src, sr=sr)
    src_f0 = estimate_median_f0(src, sr=sr)

    hop = 256
    hop_budget_ms = 1000.0 * hop / sr

    print(f"VoxShield Real-Time CPU & Voiceprint Anonymity Benchmark ({duration:.1f}s @ {sr} Hz)")
    print(f"Source Speaker: F0 = {src_f0:.1f} Hz | Hop budget = {hop_budget_ms:.2f} ms\n")

    header = (
        f"{'Preset':<12} | {'Mode':<8} | {'Avg Hop':>8} | {'RTF':>7} | "
        f"{'Out F0':>7} | {'MCD(dB)':>7} | {'VT-Cos':>6} | {'Atk-MCD':>7} | {'Atk-Cos':>7}"
    )
    print(header)
    print("-" * len(header))

    # Baseline: naive pitch shifter only (-3.8 st, no McAdams, no drift, no vocoder)
    naive = GranularPitchShifter(sr)
    naive_out = np.concatenate([naive.process(src[i : i + hop], 2.0 ** (-3.8 / 12.0)) for i in range(0, len(src), hop)])
    naive_emb = compute_mfcc_embedding(naive_out, sr=sr)

    inv_naive = GranularPitchShifter(sr)
    inv_out = np.concatenate(
        [inv_naive.process(naive_out[i : i + hop], 2.0 ** (3.8 / 12.0)) for i in range(0, len(naive_out), hop)]
    )
    inv_naive_emb = compute_mfcc_embedding(inv_out, sr=sr)
    print(
        f"{'naive-pitch':<12} | {'baseline':<8} | {'--':>8} | {'--':>7} | "
        f"{estimate_median_f0(naive_out, sr):5.1f}Hz | "
        f"{mel_cepstral_distortion_db(src_emb, naive_emb):7.2f} | "
        f"{vocal_tract_cos(src_emb, naive_emb):6.3f} | "
        f"{mel_cepstral_distortion_db(src_emb, inv_naive_emb):7.2f} | "
        f"{vocal_tract_cos(src_emb, inv_naive_emb):7.3f}"
    )

    for name in ("stealth", "deep", "androgynous", "phantom", "comms"):
        cfg = get_preset(name, sample_rate=sr)
        anon = RealTimeAnonymizer(cfg)

        t0 = time.perf_counter()
        chunks = [anon.process_block(src[i : i + hop]) for i in range(0, len(src), hop)]
        elapsed = time.perf_counter() - t0
        out = np.concatenate(chunks).astype(np.float64)

        avg_hop_ms = (elapsed / len(chunks)) * 1000.0
        rtf = elapsed / duration
        out_f0 = estimate_median_f0(out, sr=sr)
        out_emb = compute_mfcc_embedding(out, sr=sr)

        # Simulate attacker applying exact inverse pitch shift
        attacker = GranularPitchShifter(sr)
        inv_ratio = 2.0 ** (-cfg.pitch_semitones / 12.0)
        recovered = np.concatenate(
            [attacker.process(out[i : i + hop], inv_ratio) for i in range(0, len(out), hop)]
        )
        rec_emb = compute_mfcc_embedding(recovered, sr=sr)

        print(
            f"{name:<12} | {cfg.excitation_mode:<8} | {avg_hop_ms:5.2f} ms | {rtf:6.3f}x | "
            f"{out_f0:5.1f}Hz | "
            f"{mel_cepstral_distortion_db(src_emb, out_emb):7.2f} | "
            f"{vocal_tract_cos(src_emb, out_emb):6.3f} | "
            f"{mel_cepstral_distortion_db(src_emb, rec_emb):7.2f} | "
            f"{vocal_tract_cos(src_emb, rec_emb):7.3f}"
        )

    print("\nNotes:")
    print("  - Higher MCD (dB) & lower VT-Cos (c3..c13) = stronger vocal-tract anonymization.")
    print("  - Atk-MCD / Atk-Cos measure anonymity AFTER an attacker reverses the exact pitch shift.")
    print("  - Avg Hop << 10.67 ms (RTF << 1.0) confirms glitch-free real-time CPU headroom.")


if __name__ == "__main__":
    run_benchmark()
