"""Real-time full-duplex & dual-stream audio router for VoxShield.

Handles real-world Windows audio quirks transparently:
  1. WASAPI shared-mode sample-rate mismatches (e.g. 44.1 kHz Mic + 48 kHz Speakers)
     via `sd.WasapiSettings(auto_convert=True)` and an automatic decoupled
     `InputStream` + `OutputStream` ring-buffer fallback across different Host APIs.
  2. Dual-mono stereo output so 2-channel headphones and VB-Cable play centered
     audio in both Left and Right ears.
  3. Fail-closed safety: any DSP/driver fault or Panic Mute outputs strict 0.0.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter, lfilter_zi, resample_poly

from .config import AnonymizerConfig, PerformanceTier
from .dsp import FrameDiagnostics, RealTimeAnonymizer
from .system_profiler import AdaptiveSystemReport, analyze_system, apply_tier_to_config

TierChoice = Literal["auto", "ultra_light", "balanced", "studio_hd"]

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover
    sd = None


@dataclass
class AudioDeviceInfo:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    is_virtual_cable: bool


@dataclass
class StreamTelemetry:
    running: bool = False
    device_sample_rate: int = 24000
    dsp_sample_rate: int = 24000
    block_size: int = 256
    latency_ms: float = 0.0
    cpu_load_pct: float = 0.0
    underrun_count: int = 0
    input_rms_db: float = -100.0
    output_rms_db: float = -100.0
    gate_open: bool = False
    active_alpha: float = 1.0
    active_pitch_semitones: float = 0.0
    panic_muted: bool = False
    fault_count: int = 0
    last_error: str = ""
    active_tier: str = "balanced"
    governor_status: str = "Optimal"
    scope_samples: Tuple[float, ...] = ()


VIRTUAL_CABLE_HINTS = (
    "cable input",
    "vb-audio",
    "voicemeeter",
    "virtual cable",
    "blackhole",
    "virtual audio",
)


def list_audio_devices() -> List[AudioDeviceInfo]:
    """Return available PortAudio input/output devices with virtual-cable hints."""
    if sd is None:
        raise RuntimeError("sounddevice is not installed. Run inside the project .venv.")

    hostapis = sd.query_hostapis()
    raw_devices = sd.query_devices()
    devices: List[AudioDeviceInfo] = []

    for idx, dev in enumerate(raw_devices):
        name = str(dev["name"])
        host_idx = int(dev["hostapi"])
        host_name = str(hostapis[host_idx]["name"]) if 0 <= host_idx < len(hostapis) else "Unknown"
        lower_name = name.lower()
        is_vc = any(hint in lower_name for hint in VIRTUAL_CABLE_HINTS)
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                hostapi=host_name,
                max_input_channels=int(dev["max_input_channels"]),
                max_output_channels=int(dev["max_output_channels"]),
                default_samplerate=float(dev["default_samplerate"]),
                is_virtual_cable=is_vc,
            )
        )
    return devices


def find_preferred_virtual_output(devices: Optional[List[AudioDeviceInfo]] = None) -> Optional[int]:
    """Return device index of primary VB-Cable Input (preferring main 'CABLE Input' over '16ch')."""
    devs = devices if devices is not None else list_audio_devices()
    candidates = [d for d in devs if d.max_output_channels > 0 and d.is_virtual_cable]
    if not candidates:
        return None

    def rank(d: AudioDeviceInfo) -> Tuple[int, int]:
        low = d.name.lower()
        # Prefer standard 'cable input' over auxiliary '16ch' endpoints
        cable_rank = 0 if ("cable input" in low and "16ch" not in low) else (1 if "16ch" not in low else 2)
        api_rank = 3
        for idx, api in enumerate(("wasapi", "directsound", "mme")):
            if api in d.hostapi.lower():
                api_rank = idx
                break
        return (cable_rank, api_rank)

    candidates.sort(key=rank)
    return candidates[0].index


def _device_meta(device_idx: Optional[int], kind: str) -> Tuple[Dict[str, Any], str, Any]:
    """Return `(dev_dict, hostapi_name, extra_settings)` with WASAPI auto_convert enabled."""
    assert sd is not None
    dev = sd.query_devices(device_idx, kind) if device_idx is not None else sd.query_devices(kind=kind)
    hostapis = sd.query_hostapis()
    h_idx = int(dev["hostapi"])
    h_name = str(hostapis[h_idx]["name"]) if 0 <= h_idx < len(hostapis) else ""

    extra = None
    if "wasapi" in h_name.lower() and hasattr(sd, "WasapiSettings"):
        try:
            extra = sd.WasapiSettings(auto_convert=True)
        except Exception:
            extra = None
    return dev, h_name, extra


def _negotiate_endpoint_helper(
    device_idx: Optional[int],
    kind: str,
    target_sr: int = 24000,
) -> Tuple[int, int, Any]:
    """Negotiate `(sr, channels, extra_settings)` for standalone playback/capture."""
    assert sd is not None
    dev, _api, extra = _device_meta(device_idx, kind)
    native_sr = int(round(float(dev["default_samplerate"])))
    max_ch = max(1, int(dev["max_input_channels" if kind == "input" else "max_output_channels"]))
    pref_ch = [1, min(2, max_ch), max_ch] if kind == "input" else [min(2, max_ch), 1, max_ch]

    sr_candidates = [target_sr, native_sr, 48000, 44100, 24000, 16000]
    seen = set()
    ordered_srs = [s for s in sr_candidates if s > 0 and not (s in seen or seen.add(s))]
    check_fn = sd.check_input_settings if kind == "input" else sd.check_output_settings
    last_err = None
    for sr in ordered_srs:
        for ch in pref_ch:
            for ext in (extra, None):
                try:
                    check_fn(device=device_idx, channels=ch, dtype="float32", samplerate=sr, extra_settings=ext)
                    return sr, ch, ext
                except Exception as exc:
                    last_err = exc
    raise RuntimeError(f"Could not open {kind} audio device: {last_err}")


def _resample_block_linear(block: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Fast real-time block resampler for odd rate pairs (e.g. 44100 <-> 24000)."""
    if src_sr == dst_sr or block.shape[0] == 0:
        return block
    out_len = max(1, int(round(block.shape[0] * dst_sr / float(src_sr))))
    if block.shape[0] == 1:
        return np.repeat(block, out_len)
    x_old = np.linspace(0.0, 1.0, block.shape[0], dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, out_len, dtype=np.float64)
    return np.interp(x_new, x_old, block)


class _HalfRateAdapter:
    """Fast stateful 2x anti-aliased decimator/interpolator (48 kHz <-> 24 kHz)."""

    def __init__(self) -> None:
        self.dec_b, self.dec_a = butter(4, 0.45, btype="lowpass")
        self.dec_zi = lfilter_zi(self.dec_b, self.dec_a) * 0.0
        self.int_b, self.int_a = butter(4, 0.45, btype="lowpass")
        self.int_zi = lfilter_zi(self.int_b, self.int_a) * 0.0
        self._up_buf: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.dec_zi.fill(0.0)
        self.int_zi.fill(0.0)

    def downsample_2x(self, x: np.ndarray) -> np.ndarray:
        filtered, self.dec_zi = lfilter(self.dec_b, self.dec_a, x, zi=self.dec_zi)
        return filtered[::2]

    def upsample_2x(self, x: np.ndarray) -> np.ndarray:
        n2 = x.shape[0] * 2
        if self._up_buf is None or self._up_buf.shape[0] != n2:
            self._up_buf = np.zeros(n2, dtype=np.float64)
        else:
            self._up_buf.fill(0.0)
        self._up_buf[::2] = x * 2.0
        filtered, self.int_zi = lfilter(self.int_b, self.int_a, self._up_buf, zi=self.int_zi)
        return filtered


class _BoundedAudioFIFO:
    """Thread-safe bounded float32 ring buffer for decoupled dual-stream mode."""

    def __init__(self, capacity: int = 4096, max_backlog: int = 1536) -> None:
        self._lock = threading.Lock()
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._cap = capacity
        self._max_backlog = max_backlog
        self._r = 0
        self._w = 0
        self._size = 0

    def clear(self) -> None:
        with self._lock:
            self._buf.fill(0.0)
            self._r = 0
            self._w = 0
            self._size = 0

    def push(self, data: np.ndarray) -> None:
        n = data.shape[0]
        if n == 0:
            return
        arr = np.asarray(data, dtype=np.float32)
        with self._lock:
            if n >= self._cap:
                arr = arr[-self._cap :]
                n = self._cap
            # Prevent latency creep over long sessions by trimming stale backlog
            if self._size + n > self._max_backlog:
                drop = (self._size + n) - self._max_backlog
                drop = min(drop, self._size)
                self._r = (self._r + drop) % self._cap
                self._size -= drop

            first = min(n, self._cap - self._w)
            self._buf[self._w : self._w + first] = arr[:first]
            if first < n:
                rem = n - first
                self._buf[:rem] = arr[first:]
            self._w = (self._w + n) % self._cap
            self._size += n

    def pop(self, n: int) -> Tuple[np.ndarray, bool]:
        out = np.zeros(n, dtype=np.float32)
        with self._lock:
            if self._size < n:
                avail = self._size
                if avail > 0:
                    first = min(avail, self._cap - self._r)
                    out[:first] = self._buf[self._r : self._r + first]
                    if first < avail:
                        out[first:avail] = self._buf[: avail - first]
                    self._r = (self._r + avail) % self._cap
                    self._size = 0
                return out, True

            first = min(n, self._cap - self._r)
            out[:first] = self._buf[self._r : self._r + first]
            if first < n:
                out[first:] = self._buf[: n - first]
            self._r = (self._r + n) % self._cap
            self._size -= n
            return out, False


class AudioRouter:
    """Manages an adaptive, fail-closed real-time microphone -> anonymizer -> virtual-mic stream."""

    def __init__(
        self,
        config: Optional[AnonymizerConfig] = None,
        tier_choice: TierChoice = "auto",
        system_report: Optional[AdaptiveSystemReport] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._system_report = system_report or analyze_system()
        self._tier_choice: TierChoice = tier_choice
        base_cfg = config or AnonymizerConfig()
        self._config = apply_tier_to_config(base_cfg, tier_choice=tier_choice, report=self._system_report)
        self._pending_config: Optional[AnonymizerConfig] = None
        self._pending_reset: bool = False
        self._anonymizer = RealTimeAnonymizer(self._config)
        self._half_rate = _HalfRateAdapter()
        self._use_half_rate = False
        self._stream: Any = None
        self._in_stream: Any = None
        self._out_stream: Any = None
        self._fifo = _BoundedAudioFIFO()
        self._win_timer_active = False
        self._overload_streak = 0
        self._governor_throttled = False
        self._telemetry = StreamTelemetry(
            dsp_sample_rate=self._config.sample_rate,
            active_tier=self._config.performance_tier,
        )

    @property
    def system_report(self) -> AdaptiveSystemReport:
        return self._system_report

    @property
    def tier_choice(self) -> TierChoice:
        return self._tier_choice

    def refresh_system_analysis(self) -> AdaptiveSystemReport:
        self._system_report = analyze_system(force_refresh=True)
        if not self.is_running and self._tier_choice == "auto":
            self._config = apply_tier_to_config(self._config, "auto", self._system_report)
            self._anonymizer = RealTimeAnonymizer(self._config)
        return self._system_report

    def set_tier_choice(self, tier_choice: TierChoice) -> AnonymizerConfig:
        """Set adaptive performance tier ('auto', 'ultra_light', 'balanced', 'studio_hd')."""
        self._tier_choice = tier_choice
        new_cfg = apply_tier_to_config(self._config, tier_choice=tier_choice, report=self._system_report)
        with self._lock:
            self._config = new_cfg
            if not self.is_running:
                self._anonymizer = RealTimeAnonymizer(new_cfg)
        return new_cfg

    @property
    def is_running(self) -> bool:
        return self._stream is not None or self._in_stream is not None or self._out_stream is not None

    @property
    def config(self) -> AnonymizerConfig:
        with self._lock:
            return self._config

    def update_config(self, new_config: AnonymizerConfig) -> None:
        """Queue live parameter changes without blocking the real-time audio callback."""
        validated = new_config.validated()
        with self._lock:
            validated = AnonymizerConfig(
                **{**validated.__dict__, "sample_rate": self._config.sample_rate}
            ).validated()
            self._config = validated
            if not self.is_running:
                self._anonymizer.update_config(validated)
            else:
                self._pending_config = validated
            self._telemetry.panic_muted = validated.panic_mute

    def set_panic_mute(self, muted: bool) -> None:
        with self._lock:
            cfg = AnonymizerConfig(**{**self._config.__dict__, "panic_mute": bool(muted)}).validated()
            self._config = cfg
            if not self.is_running:
                self._anonymizer.update_config(cfg)
                if muted:
                    self._anonymizer.reset()
                    self._half_rate.reset()
                    self._fifo.clear()
            else:
                self._pending_config = cfg
                if muted:
                    self._pending_reset = True
                    self._fifo.clear()
            self._telemetry.panic_muted = bool(muted)

    def toggle_panic_mute(self) -> bool:
        with self._lock:
            new_state = not self._config.panic_mute
        self.set_panic_mute(new_state)
        return new_state

    def get_telemetry(self) -> StreamTelemetry:
        tel = self._telemetry
        return StreamTelemetry(**tel.__dict__)

    def _try_negotiate_unified(
        self,
        input_device: Optional[int],
        output_device: Optional[int],
    ) -> Optional[Tuple[int, int, bool, int, int, Any, Any]]:
        """Attempt single-stream negotiation ordered by the active hardware tier."""
        assert sd is not None
        in_dev, in_api, in_extra = _device_meta(input_device, "input")
        out_dev, out_api, out_extra = _device_meta(output_device, "output")

        if in_api != out_api:
            return None

        in_max_ch = max(1, int(in_dev["max_input_channels"]))
        out_max_ch = max(1, int(out_dev["max_output_channels"]))
        out_ch = min(2, out_max_ch)

        active_tier: PerformanceTier = (
            self._system_report.recommended_tier
            if self._tier_choice == "auto"
            else self._tier_choice
        )
        if active_tier == "ultra_light":
            candidates = [
                (16000, 16000, False),
                (24000, 24000, False),
                (48000, 24000, True),
                (44100, 44100, False),
            ]
        elif active_tier == "studio_hd":
            candidates = [
                (48000, 48000, False),
                (44100, 44100, False),
                (24000, 24000, False),
            ]
        else:
            candidates = [
                (24000, 24000, False),
                (48000, 24000, True),
                (44100, 44100, False),
                (16000, 16000, False),
            ]

        for dev_sr, dsp_sr, use_half in candidates:
            for in_ch in (1, min(2, in_max_ch)):
                try:
                    sd.check_input_settings(
                        device=input_device,
                        channels=in_ch,
                        dtype="float32",
                        samplerate=dev_sr,
                        extra_settings=in_extra,
                    )
                    sd.check_output_settings(
                        device=output_device,
                        channels=out_ch,
                        dtype="float32",
                        samplerate=dev_sr,
                        extra_settings=out_extra,
                    )
                    return dev_sr, dsp_sr, use_half, in_ch, out_ch, in_extra, out_extra
                except Exception:
                    continue
        return None

    def _negotiate_single_endpoint(
        self,
        device_idx: Optional[int],
        kind: str,
    ) -> Tuple[int, int, Any]:
        """Negotiate `(sr, channels, extra_settings)` across 8 kHz .. 192 kHz interfaces."""
        assert sd is not None
        dev, _api, extra = _device_meta(device_idx, kind)
        native_sr = int(round(float(dev["default_samplerate"])))
        max_ch = max(1, int(dev["max_input_channels" if kind == "input" else "max_output_channels"]))
        pref_ch = [1, min(2, max_ch), max_ch] if kind == "input" else [min(2, max_ch), 1, max_ch]

        target_sr = self._config.sample_rate
        sr_candidates = [target_sr, native_sr, 48000, 44100, 24000, 16000, 96000, 88200, 32000, 192000, 8000]
        seen = set()
        ordered_srs = [s for s in sr_candidates if s > 0 and not (s in seen or seen.add(s))]

        check_fn = sd.check_input_settings if kind == "input" else sd.check_output_settings
        last_err = None
        for sr in ordered_srs:
            for ch in pref_ch:
                for ext in (extra, None):
                    try:
                        check_fn(device=device_idx, channels=ch, dtype="float32", samplerate=sr, extra_settings=ext)
                        return sr, ch, ext
                    except Exception as exc:
                        last_err = exc
        raise RuntimeError(f"Could not open {kind} audio device: {last_err}")

    def _engage_os_realtime_scheduler(self) -> None:
        if os.name == "nt" and not self._win_timer_active:
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                self._win_timer_active = True
            except Exception:
                pass

    def _release_os_realtime_scheduler(self) -> None:
        if os.name == "nt" and self._win_timer_active:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._win_timer_active = False

    def start(
        self,
        input_device: Optional[int] = None,
        output_device: Optional[int] = None,
    ) -> StreamTelemetry:
        """Start fail-closed real-time audio anonymization (unified or dual-stream)."""
        if sd is None:
            raise RuntimeError("sounddevice is not installed.")
        if self.is_running:
            self.stop()

        # Refresh tier target before stream negotiation
        self._config = apply_tier_to_config(self._config, self._tier_choice, self._system_report)
        self._engage_os_realtime_scheduler()

        unified = self._try_negotiate_unified(input_device, output_device)
        if unified is not None:
            try:
                return self._start_unified(input_device, output_device, *unified)
            except Exception:
                self.stop()
                self._engage_os_realtime_scheduler()

        # Universal fallback: independent InputStream + OutputStream (handles mixed rates & APIs)
        return self._start_dual_streams(input_device, output_device)

    def _prepare_dsp(self, dev_sr: int, dsp_sr: int, dsp_frame: int, dev_block: int, use_half: bool) -> None:
        dsp_hop = dsp_frame // 2
        active_tier: PerformanceTier = (
            self._system_report.recommended_tier
            if self._tier_choice == "auto"
            else self._tier_choice
        )
        if active_tier == "ultra_light":
            lpc = 12
        elif active_tier == "studio_hd" and dsp_sr >= 44100:
            lpc = 22
        else:
            lpc = max(12, min(22, int(round(dsp_sr / 1500.0))))

        with self._lock:
            self._use_half_rate = use_half
            self._pending_config = None
            self._pending_reset = False
            self._overload_streak = 0
            self._governor_throttled = False
            self._half_rate.reset()
            self._fifo.clear()
            self._config = AnonymizerConfig(
                **{
                    **self._config.__dict__,
                    "sample_rate": dsp_sr,
                    "frame_size": dsp_frame,
                    "hop_size": dsp_hop,
                    "lpc_order": lpc,
                    "performance_tier": active_tier,
                }
            ).validated()
            self._anonymizer = RealTimeAnonymizer(self._config)
            self._telemetry = StreamTelemetry(
                running=True,
                device_sample_rate=dev_sr,
                dsp_sample_rate=dsp_sr,
                block_size=dev_block,
                panic_muted=self._config.panic_mute,
                active_tier=active_tier,
                governor_status="Optimal",
            )

    def _update_governor(self, cpu_pct: float) -> str:
        """Runtime self-healing governor: sheds secondary LPC order on sustained CPU spikes."""
        if cpu_pct > 78.0:
            self._overload_streak += 1
            if self._overload_streak >= 30 and not self._governor_throttled:
                self._governor_throttled = True
                self._anonymizer.lpc_order = max(10, self._anonymizer.lpc_order - 4)
        elif cpu_pct < 45.0:
            self._overload_streak = 0
        return "CPU Guard (LPC Reduced)" if self._governor_throttled else "Optimal"

    def _stream_latency_pref(self) -> str:
        if self._config.performance_tier == "ultra_light":
            return "high"
        return self._system_report.recommended_latency_mode

    def _apply_pending_commands(self) -> None:
        with self._lock:
            pending_cfg = self._pending_config
            pending_rst = self._pending_reset
            self._pending_config = None
            self._pending_reset = False
        if pending_cfg is not None:
            self._anonymizer.update_config(pending_cfg)
        if pending_rst:
            self._anonymizer.reset()
            self._half_rate.reset()
            self._fifo.clear()

    def _start_unified(
        self,
        input_device: Optional[int],
        output_device: Optional[int],
        dev_sr: int,
        dsp_sr: int,
        use_half: bool,
        in_ch: int,
        out_ch: int,
        in_extra: Any,
        out_extra: Any,
    ) -> StreamTelemetry:
        assert sd is not None
        dsp_frame = 512 if dsp_sr <= 24000 else 1024
        dsp_hop = dsp_frame // 2
        dev_block = dsp_hop * 2 if use_half else dsp_hop
        self._prepare_dsp(dev_sr, dsp_sr, dsp_frame, dev_block, use_half)
        block_duration_sec = dev_block / float(dev_sr)

        def callback(indata: np.ndarray, outdata: np.ndarray, frames: int, time_info, status) -> None:
            t0 = time.perf_counter()
            try:
                self._apply_pending_commands()
                mono_in = (
                    indata[:, 0].astype(np.float64, copy=False)
                    if in_ch == 1
                    else np.mean(indata[:, :in_ch], axis=1, dtype=np.float64)
                )

                if self._use_half_rate:
                    dsp_in = self._half_rate.downsample_2x(mono_in)
                    dsp_out = self._anonymizer.process_block(dsp_in).astype(np.float64)
                    dev_out = self._half_rate.upsample_2x(dsp_out)
                    if dev_out.shape[0] != frames:
                        dev_out = np.resize(dev_out, frames)
                else:
                    dev_out = self._anonymizer.process_block(mono_in)

                prev_tel = self._telemetry
                underruns = prev_tel.underrun_count + (
                    1 if (status.output_underflow or status.input_overflow) else 0
                )

                if not np.all(np.isfinite(dev_out)):
                    outdata.fill(0.0)
                    faults = prev_tel.fault_count + 1
                    preview: Tuple[float, ...] = (0.0,) * 16
                else:
                    clipped = np.clip(dev_out, -0.98, 0.98).astype(np.float32)
                    # Broadcast centered mono signal to all output channels (Left + Right)
                    outdata[:, :out_ch] = clipped[:, np.newaxis]
                    faults = self._anonymizer.diagnostics.fault_count
                    step = max(1, clipped.shape[0] // 16)
                    preview = tuple(float(x) for x in clipped[::step][:16])

                diag: FrameDiagnostics = self._anonymizer.diagnostics
                elapsed = time.perf_counter() - t0
                cpu_pct = 100.0 * elapsed / max(block_duration_sec, 1e-6)
                smooth_cpu = 0.8 * prev_tel.cpu_load_pct + 0.2 * cpu_pct
                gov = self._update_governor(cpu_pct)

                self._telemetry = StreamTelemetry(
                    running=True,
                    device_sample_rate=dev_sr,
                    dsp_sample_rate=dsp_sr,
                    block_size=dev_block,
                    latency_ms=prev_tel.latency_ms,
                    cpu_load_pct=smooth_cpu,
                    underrun_count=underruns,
                    input_rms_db=diag.input_rms_db,
                    output_rms_db=diag.output_rms_db,
                    gate_open=diag.gate_open,
                    active_alpha=diag.active_alpha,
                    active_pitch_semitones=diag.active_pitch_semitones,
                    panic_muted=diag.panic_muted,
                    fault_count=faults,
                    last_error=prev_tel.last_error,
                    active_tier=self._config.performance_tier,
                    governor_status=gov,
                    scope_samples=preview,
                )
            except Exception as exc:
                outdata.fill(0.0)
                prev_tel = self._telemetry
                self._telemetry = StreamTelemetry(
                    **{
                        **prev_tel.__dict__,
                        "fault_count": prev_tel.fault_count + 1,
                        "last_error": str(exc),
                    }
                )

        stream_kwargs: Dict[str, Any] = {
            "device": (input_device, output_device),
            "samplerate": dev_sr,
            "blocksize": dev_block,
            "dtype": "float32",
            "channels": (in_ch, out_ch),
            "latency": self._stream_latency_pref(),
            "callback": callback,
        }
        if in_extra is not None or out_extra is not None:
            stream_kwargs["extra_settings"] = (in_extra, out_extra)

        stream = sd.Stream(**stream_kwargs)
        stream.start()
        self._stream = stream

        algo_latency_ms = 1000.0 * dsp_frame / float(dsp_sr)
        io_latency_ms = 1000.0 * sum(stream.latency)
        self._telemetry = StreamTelemetry(
            **{**self._telemetry.__dict__, "latency_ms": algo_latency_ms + io_latency_ms}
        )
        return self.get_telemetry()

    def _start_dual_streams(
        self,
        input_device: Optional[int],
        output_device: Optional[int],
    ) -> StreamTelemetry:
        """Start decoupled InputStream + OutputStream across arbitrary rates or Host APIs."""
        assert sd is not None
        in_sr, in_ch, in_extra = self._negotiate_single_endpoint(input_device, "input")
        out_sr, out_ch, out_extra = self._negotiate_single_endpoint(output_device, "output")

        dsp_sr = self._config.sample_rate
        dsp_frame = 1024 if dsp_sr > 24000 else 512
        dsp_hop = dsp_frame // 2
        in_block = max(128, int(round(dsp_hop * in_sr / float(dsp_sr))))
        out_block = max(128, int(round(dsp_hop * out_sr / float(dsp_sr))))

        self._prepare_dsp(out_sr, dsp_sr, dsp_frame, out_block, use_half=False)
        in_block_sec = in_block / float(in_sr)

        def in_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            t0 = time.perf_counter()
            try:
                self._apply_pending_commands()
                mono_in = (
                    indata[:, 0].astype(np.float64, copy=False)
                    if in_ch == 1
                    else np.mean(indata[:, :in_ch], axis=1, dtype=np.float64)
                )
                dsp_in = _resample_block_linear(mono_in, in_sr, dsp_sr)
                dsp_out = self._anonymizer.process_block(dsp_in).astype(np.float64)
                out_chunk = _resample_block_linear(dsp_out, dsp_sr, out_sr)

                prev_tel = self._telemetry
                if not np.all(np.isfinite(out_chunk)):
                    self._fifo.push(np.zeros(out_chunk.shape[0], dtype=np.float32))
                    faults = prev_tel.fault_count + 1
                    preview: Tuple[float, ...] = (0.0,) * 16
                else:
                    clipped = np.clip(out_chunk, -0.98, 0.98).astype(np.float32)
                    self._fifo.push(clipped)
                    faults = self._anonymizer.diagnostics.fault_count
                    step = max(1, clipped.shape[0] // 16)
                    preview = tuple(float(x) for x in clipped[::step][:16])

                diag = self._anonymizer.diagnostics
                elapsed = time.perf_counter() - t0
                cpu_pct = 100.0 * elapsed / max(in_block_sec, 1e-6)
                smooth_cpu = 0.8 * prev_tel.cpu_load_pct + 0.2 * cpu_pct
                gov = self._update_governor(cpu_pct)

                self._telemetry = StreamTelemetry(
                    running=True,
                    device_sample_rate=out_sr,
                    dsp_sample_rate=dsp_sr,
                    block_size=out_block,
                    latency_ms=prev_tel.latency_ms,
                    cpu_load_pct=smooth_cpu,
                    underrun_count=prev_tel.underrun_count + (1 if status.input_overflow else 0),
                    input_rms_db=diag.input_rms_db,
                    output_rms_db=diag.output_rms_db,
                    gate_open=diag.gate_open,
                    active_alpha=diag.active_alpha,
                    active_pitch_semitones=diag.active_pitch_semitones,
                    panic_muted=diag.panic_muted,
                    fault_count=faults,
                    last_error=prev_tel.last_error,
                    active_tier=self._config.performance_tier,
                    governor_status=gov,
                    scope_samples=preview,
                )
            except Exception as exc:
                prev_tel = self._telemetry
                self._telemetry = StreamTelemetry(
                    **{
                        **prev_tel.__dict__,
                        "fault_count": prev_tel.fault_count + 1,
                        "last_error": str(exc),
                    }
                )

        def out_callback(outdata: np.ndarray, frames: int, time_info, status) -> None:
            try:
                if self._config.panic_mute:
                    outdata.fill(0.0)
                    return
                chunk, underflowed = self._fifo.pop(frames)
                if not np.all(np.isfinite(chunk)):
                    outdata.fill(0.0)
                else:
                    outdata[:, :out_ch] = chunk[:, np.newaxis]
                if status.output_underflow or underflowed:
                    prev_tel = self._telemetry
                    self._telemetry = StreamTelemetry(
                        **{**prev_tel.__dict__, "underrun_count": prev_tel.underrun_count + 1}
                    )
            except Exception:
                outdata.fill(0.0)

        lat_pref = self._stream_latency_pref()
        in_kwargs: Dict[str, Any] = {
            "device": input_device,
            "samplerate": in_sr,
            "blocksize": in_block,
            "dtype": "float32",
            "channels": in_ch,
            "latency": lat_pref,
            "callback": in_callback,
        }
        if in_extra is not None:
            in_kwargs["extra_settings"] = in_extra

        out_kwargs: Dict[str, Any] = {
            "device": output_device,
            "samplerate": out_sr,
            "blocksize": out_block,
            "dtype": "float32",
            "channels": out_ch,
            "latency": lat_pref,
            "callback": out_callback,
        }
        if out_extra is not None:
            out_kwargs["extra_settings"] = out_extra

        in_stream = sd.InputStream(**in_kwargs)
        out_stream = sd.OutputStream(**out_kwargs)
        out_stream.start()
        in_stream.start()
        self._in_stream = in_stream
        self._out_stream = out_stream

        algo_ms = 1000.0 * dsp_frame / float(dsp_sr)
        io_ms = 1000.0 * (float(in_stream.latency) + float(out_stream.latency))
        self._telemetry = StreamTelemetry(
            **{**self._telemetry.__dict__, "latency_ms": algo_ms + io_ms + 10.0}
        )
        return self.get_telemetry()

    def stop(self) -> None:
        """Cleanly stop and close live streams and zero all audio buffers."""
        for attr in ("_stream", "_in_stream", "_out_stream"):
            st = getattr(self, attr, None)
            if st is not None:
                try:
                    st.stop()
                    st.close()
                except Exception:
                    pass
                finally:
                    setattr(self, attr, None)

        self._release_os_realtime_scheduler()
        with self._lock:
            self._anonymizer.reset()
            self._half_rate.reset()
            self._fifo.clear()
            prev = self._telemetry
            self._telemetry = StreamTelemetry(
                running=False,
                dsp_sample_rate=prev.dsp_sample_rate,
                panic_muted=self._config.panic_mute,
                active_tier=self._config.performance_tier,
            )

    def run_voice_preview(
        self,
        input_device: Optional[int],
        output_device: Optional[int],
        duration_sec: float = 3.8,
        on_phase: Optional[Any] = None,
    ) -> None:
        """Record `duration_sec` via callback InputStream, anonymize in RAM, and play via OutputStream.

        Uses COM initialization (`CoInitializeEx`) + PortAudio callback streams
        instead of blocking `sd.rec`/`sd.play` so Windows WASAPI `auto_convert`
        works reliably from background GUI threads.
        """
        if sd is None:
            raise RuntimeError("sounddevice is not installed.")
        if self.is_running:
            self.stop()

        com_init = False
        if os.name == "nt":
            try:
                ctypes.windll.ole32.CoInitializeEx(None, 0)
                com_init = True
            except Exception:
                pass

        try:
            in_sr, in_ch, in_extra = self._negotiate_single_endpoint(input_device, "input")
            out_sr, out_ch, out_extra = self._negotiate_single_endpoint(output_device, "output")

            if on_phase is not None:
                on_phase("recording")

            rec_chunks: List[np.ndarray] = []

            def rec_cb(indata: np.ndarray, frames: int, time_info, status) -> None:
                mono_hop = (
                    indata[:, 0].astype(np.float64, copy=True)
                    if in_ch == 1
                    else np.mean(indata[:, :in_ch], axis=1, dtype=np.float64)
                )
                rec_chunks.append(mono_hop)
                rms = float(np.sqrt(np.mean(mono_hop * mono_hop) + 1e-12))
                db = 20.0 * float(np.log10(max(rms, 1e-6)))
                step = max(1, mono_hop.shape[0] // 16)
                prev_s = tuple(float(x) for x in np.clip(mono_hop[::step][:16] * 4.0, -0.95, 0.95))
                self._telemetry = StreamTelemetry(
                    running=True,
                    device_sample_rate=in_sr,
                    dsp_sample_rate=self._config.sample_rate,
                    input_rms_db=db,
                    output_rms_db=-100.0,
                    gate_open=db > self._config.gate_threshold_db,
                    active_tier=self._config.performance_tier,
                    scope_samples=prev_s,
                )

            in_kwargs: Dict[str, Any] = {
                "device": input_device,
                "samplerate": in_sr,
                "channels": in_ch,
                "dtype": "float32",
                "latency": "low",
                "callback": rec_cb,
            }
            if in_extra is not None:
                in_kwargs["extra_settings"] = in_extra

            with sd.InputStream(**in_kwargs):
                time.sleep(max(0.2, duration_sec))

            mono = np.concatenate(rec_chunks) if rec_chunks else np.zeros(int(in_sr * 0.5), dtype=np.float64)

            cfg = AnonymizerConfig(**{**self._config.__dict__, "panic_mute": False}).validated()
            if in_sr != cfg.sample_rate and mono.shape[0] > 0:
                gcd = int(np.gcd(in_sr, cfg.sample_rate))
                mono = resample_poly(mono, cfg.sample_rate // gcd, in_sr // gcd)

            anon = RealTimeAnonymizer(cfg)
            hop = anon.hop_size
            chunks = [anon.process_block(mono[i : i + hop]) for i in range(0, mono.shape[0], hop)]
            anon_audio = np.concatenate(chunks).astype(np.float64) if chunks else np.zeros(0, dtype=np.float64)

            if cfg.sample_rate != out_sr and anon_audio.shape[0] > 0:
                gcd2 = int(np.gcd(cfg.sample_rate, out_sr))
                anon_audio = resample_poly(anon_audio, out_sr // gcd2, cfg.sample_rate // gcd2)

            play_mono = np.clip(anon_audio, -0.98, 0.98).astype(np.float32)
            total_frames = play_mono.shape[0]
            cursor = [0]
            done_evt = threading.Event()

            if on_phase is not None:
                on_phase("playing")

            def play_cb(outdata: np.ndarray, frames: int, time_info, status) -> None:
                start_i = cursor[0]
                end_i = min(start_i + frames, total_frames)
                n = end_i - start_i
                outdata.fill(0.0)
                if n > 0:
                    seg = play_mono[start_i:end_i]
                    outdata[:n, :out_ch] = seg[:, np.newaxis]
                    cursor[0] = end_i
                    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                    db = 20.0 * float(np.log10(max(rms, 1e-6)))
                    step = max(1, seg.shape[0] // 16)
                    prev_s = tuple(float(x) for x in seg[::step][:16])
                    self._telemetry = StreamTelemetry(
                        running=True,
                        device_sample_rate=out_sr,
                        dsp_sample_rate=cfg.sample_rate,
                        input_rms_db=-100.0,
                        output_rms_db=db,
                        gate_open=True,
                        active_alpha=cfg.mcadams_alpha,
                        active_pitch_semitones=cfg.pitch_semitones,
                        active_tier=cfg.performance_tier,
                        scope_samples=prev_s,
                    )
                if cursor[0] >= total_frames:
                    done_evt.set()

            out_kwargs: Dict[str, Any] = {
                "device": output_device,
                "samplerate": out_sr,
                "channels": out_ch,
                "dtype": "float32",
                "latency": "low",
                "callback": play_cb,
            }
            if out_extra is not None:
                out_kwargs["extra_settings"] = out_extra

            if total_frames > 0:
                with sd.OutputStream(**out_kwargs):
                    done_evt.wait(timeout=max(1.0, duration_sec + 1.5))
                    time.sleep(0.08)
        finally:
            self._telemetry = StreamTelemetry(
                running=False,
                dsp_sample_rate=self._config.sample_rate,
                panic_muted=self._config.panic_mute,
                active_tier=self._config.performance_tier,
            )
            if com_init and os.name == "nt":
                try:
                    ctypes.windll.ole32.CoUninitialize()
                except Exception:
                    pass


def process_wav_file(
    input_path: str | Path,
    output_path: str | Path,
    config: AnonymizerConfig,
) -> Dict[str, float]:
    """Anonymize a mono or stereo WAV file offline using the exact live DSP engine."""
    in_p = Path(input_path)
    out_p = Path(output_path)

    orig_sr, data = wavfile.read(str(in_p))
    if data.ndim > 1:
        data = data.mean(axis=1)

    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        audio = data.astype(np.float64) / max_val
    else:
        audio = data.astype(np.float64)

    target_sr = config.validated().sample_rate
    if orig_sr != target_sr:
        gcd = int(np.gcd(orig_sr, target_sr))
        audio = resample_poly(audio, target_sr // gcd, orig_sr // gcd)

    anon = RealTimeAnonymizer(config.validated())
    block = anon.hop_size
    t0 = time.perf_counter()
    chunks = []
    for start in range(0, audio.shape[0], block):
        chunks.append(anon.process_block(audio[start : start + block]))
    elapsed = time.perf_counter() - t0

    out_audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    out_int16 = np.clip(out_audio * 32767.0, -32768, 32767).astype(np.int16)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out_p), target_sr, out_int16)

    duration = audio.shape[0] / float(target_sr)
    rtf = elapsed / max(duration, 1e-6)
    return {
        "duration_sec": duration,
        "process_sec": elapsed,
        "rtf": rtf,
        "sample_rate": float(target_sr),
    }
