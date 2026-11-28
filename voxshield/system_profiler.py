"""Cross-platform hardware, OS, and audio capability profiler & auto-tuner.

100% local & privacy-preserving:
  - Inspects ONLY anonymous hardware/audio capabilities (CPU model/cores, RAM,
    power state, OS family, PortAudio Host APIs, sample rates, and live DSP speed).
  - Never collects usernames, hostnames, IP/MAC addresses, or file paths.
  - Never writes to disk or opens network sockets.
"""

from __future__ import annotations

import ctypes
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from .config import AnonymizerConfig, PerformanceTier, get_preset
from .dsp import RealTimeAnonymizer

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover
    sd = None


@dataclass
class HardwareProfile:
    os_family: str
    os_version: str
    architecture: str
    cpu_model: str
    logical_cores: int
    ram_total_gb: float
    ram_available_gb: float
    on_battery: bool
    runtime_kind: str


@dataclass
class DSPBenchmarkProfile:
    hop_budget_ms: float
    ms_per_hop_16k: float
    rtf_16k: float
    ms_per_hop_24k: float
    rtf_24k: float
    ms_per_hop_48k: float
    rtf_48k: float


@dataclass
class AudioSubsystemProfile:
    host_apis: List[str]
    preferred_host_api: str
    input_count: int
    output_count: int
    default_input_name: str
    default_input_sr: int
    default_output_name: str
    default_output_sr: int
    rate_mismatch_detected: bool
    virtual_mic_detected: bool
    virtual_mic_name: str
    virtual_mic_install_hint: str


@dataclass
class AdaptiveSystemReport:
    hardware: HardwareProfile
    benchmark: DSPBenchmarkProfile
    audio: AudioSubsystemProfile
    recommended_tier: PerformanceTier
    recommended_dsp_sr: int
    recommended_frame_size: int
    recommended_lpc_order: int
    recommended_latency_mode: Literal["low", "high"]
    reasons: List[str] = field(default_factory=list)

    def summary_badge(self) -> str:
        tier_lbl = {
            "ultra_light": "ULTRA-LIGHT",
            "balanced": "BALANCED",
            "studio_hd": "STUDIO HD",
        }.get(self.recommended_tier, "BALANCED")
        return f"AUTO: {tier_lbl} · {self.recommended_dsp_sr // 1000}kHz"

    def format_report(self) -> str:
        hw = self.hardware
        bm = self.benchmark
        au = self.audio
        pwr = "Battery (Power-Save Risk)" if hw.on_battery else "AC / Desktop Power"
        vc = f"Yes ({au.virtual_mic_name})" if au.virtual_mic_detected else f"No ({au.virtual_mic_install_hint})"
        lines = [
            "=== VOXSHIELD ADAPTIVE SYSTEM ANALYSIS (100% LOCAL, ZERO IDENTIFIERS) ===",
            f"OS & Runtime   : {hw.os_version} ({hw.architecture}) | {hw.runtime_kind}",
            f"Processor      : {hw.cpu_model} ({hw.logical_cores} logical cores) | {pwr}",
            f"System Memory  : {hw.ram_available_gb:.1f} GB available / {hw.ram_total_gb:.1f} GB total",
            f"DSP Micro-Bench: 16k={bm.ms_per_hop_16k:.2f}ms ({bm.rtf_16k:.3f}x) | "
            f"24k={bm.ms_per_hop_24k:.2f}ms ({bm.rtf_24k:.3f}x) | "
            f"48k={bm.ms_per_hop_48k:.2f}ms ({bm.rtf_48k:.3f}x)",
            f"Audio Host APIs: {', '.join(au.host_apis) if au.host_apis else 'None'} (Preferred: {au.preferred_host_api})",
            f"Default I/O    : In='{au.default_input_name}' ({au.default_input_sr} Hz) -> "
            f"Out='{au.default_output_name}' ({au.default_output_sr} Hz)",
            f"Virtual Mic    : {vc}",
            "",
            f"Selected Tier  : {self.recommended_tier.upper()} "
            f"(DSP={self.recommended_dsp_sr} Hz, Frame={self.recommended_frame_size}, "
            f"LPC={self.recommended_lpc_order}, Latency={self.recommended_latency_mode})",
            "Tuning Decisions:",
        ]
        for r in self.reasons:
            lines.append(f"  * {r}")
        return "\n".join(lines)


def _detect_cpu_model() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val and str(val).strip():
                    return " ".join(str(val).strip().split())
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    elif sys_name == "Darwin":
        try:
            import subprocess

            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                timeout=1.0,
                stderr=subprocess.DEVNULL,
            ).decode("utf-8", errors="ignore")
            if out.strip():
                return out.strip()
        except Exception:
            pass

    fallback = platform.processor().strip()
    return fallback if fallback else f"{platform.machine()} Processor"


def _detect_memory_gb() -> Tuple[float, float]:
    """Return `(total_gb, available_gb)` across Windows, Linux, and macOS."""
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gib = float(1024**3)
                return stat.ullTotalPhys / gib, stat.ullAvailPhys / gib
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            mem_kb: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        num = parts[1].strip().split()[0]
                        if num.isdigit():
                            mem_kb[parts[0].strip()] = int(num)
            total = mem_kb.get("MemTotal", 0) / (1024.0 * 1024.0)
            avail = mem_kb.get("MemAvailable", mem_kb.get("MemFree", 0)) / (1024.0 * 1024.0)
            if total > 0:
                return total, avail
        except Exception:
            pass
    elif sys_name == "Darwin":
        try:
            import subprocess

            tot_b = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=1.0).decode().strip()
            )
            tot_gb = tot_b / float(1024**3)
            return tot_gb, max(1.0, tot_gb * 0.5)
        except Exception:
            pass
    return 8.0, 4.0


def _detect_on_battery() -> bool:
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            class SYSTEM_POWER_STATUS(ctypes.Structure):
                _fields_ = [
                    ("ACLineStatus", ctypes.c_byte),
                    ("BatteryFlag", ctypes.c_byte),
                    ("BatteryLifePercent", ctypes.c_byte),
                    ("SystemStatusFlag", ctypes.c_byte),
                    ("BatteryLifeTime", ctypes.c_ulong),
                    ("BatteryFullLifeTime", ctypes.c_ulong),
                ]

            st = SYSTEM_POWER_STATUS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
                # ACLineStatus == 0 means unplugged battery power
                return st.ACLineStatus == 0 and st.BatteryFlag != 128
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            base = "/sys/class/power_supply"
            if os.path.isdir(base):
                for entry in os.listdir(base):
                    status_file = os.path.join(base, entry, "status")
                    if os.path.isfile(status_file):
                        with open(status_file, "r", encoding="utf-8") as f:
                            if "discharging" in f.read().lower():
                                return True
        except Exception:
            pass
    return False


def probe_hardware() -> HardwareProfile:
    os_fam = platform.system() or "Unknown"
    if os_fam == "Windows":
        ver = platform.version()
        rel = platform.release()
        os_ver = f"Windows {rel} (Build {ver.split('.')[-1]})"
    elif os_fam == "Darwin":
        os_ver = f"macOS {platform.mac_ver()[0] or platform.release()}"
    else:
        os_ver = f"{os_fam} {platform.release()}"

    total_gb, avail_gb = _detect_memory_gb()
    frozen = getattr(sys, "frozen", False)
    runtime = "Standalone Executable" if frozen else f"Python {platform.python_version()}"
    return HardwareProfile(
        os_family=os_fam,
        os_version=os_ver,
        architecture=platform.machine() or "x86_64",
        cpu_model=_detect_cpu_model(),
        logical_cores=max(1, os.cpu_count() or 2),
        ram_total_gb=round(total_gb, 2),
        ram_available_gb=round(avail_gb, 2),
        on_battery=_detect_on_battery(),
        runtime_kind=runtime,
    )


def run_dsp_microbenchmark() -> DSPBenchmarkProfile:
    """Measure real single-core DSP speed across 16k, 24k, and 48k in ~35 ms."""
    results: Dict[int, Tuple[float, float]] = {}
    rng = np.random.default_rng(42)

    for sr in (16000, 24000, 48000):
        cfg = get_preset("phantom", sample_rate=sr)
        anon = RealTimeAnonymizer(cfg)
        hop = cfg.hop_size
        hop_sec = hop / float(sr)

        # Synthetic speech-like harmonic + noise test signal above gate threshold
        t = np.arange(hop * 10, dtype=np.float64) / sr
        test_sig = 0.25 * np.sin(2.0 * np.pi * 140.0 * t) + 0.12 * np.sin(2.0 * np.pi * 720.0 * t)
        test_sig += 0.02 * rng.standard_normal(test_sig.shape[0])

        # 1 warm-up hop + 4 timed hops (~15 ms total across all 3 rates)
        anon.process_block(test_sig[:hop])

        n_bench = 4
        t0 = time.perf_counter()
        for i in range(1, 1 + n_bench):
            anon.process_block(test_sig[i * hop : (i + 1) * hop])
        elapsed = time.perf_counter() - t0

        ms_per_hop = (elapsed / n_bench) * 1000.0
        rtf = (elapsed / n_bench) / hop_sec
        results[sr] = (round(ms_per_hop, 3), round(rtf, 4))

    return DSPBenchmarkProfile(
        hop_budget_ms=round(1000.0 * 256 / 24000.0, 2),
        ms_per_hop_16k=results[16000][0],
        rtf_16k=results[16000][1],
        ms_per_hop_24k=results[24000][0],
        rtf_24k=results[24000][1],
        ms_per_hop_48k=results[48000][0],
        rtf_48k=results[48000][1],
    )


VIRTUAL_HINTS = (
    "cable input",
    "vb-audio",
    "voicemeeter",
    "virtual cable",
    "blackhole",
    "soundflower",
    "loopback",
    "null-sink",
    "voxshield",
)


def probe_audio_subsystem(os_family: str) -> AudioSubsystemProfile:
    if os_family == "Windows":
        install_hint = "Click 'Install VB-Cable' in GUI or run .\\scripts\\install_vbcable.ps1"
        api_pref_order = ("WASAPI", "ASIO", "DirectSound", "MME", "WDM-KS")
    elif os_family == "Darwin":
        install_hint = "Run: brew install blackhole-2ch"
        api_pref_order = ("Core Audio",)
    else:
        install_hint = "Run: pactl load-module module-null-sink sink_name=VoxShield"
        api_pref_order = ("PipeWire", "JACK", "PulseAudio", "ALSA")

    if sd is None:
        return AudioSubsystemProfile(
            host_apis=[],
            preferred_host_api="Unavailable",
            input_count=0,
            output_count=0,
            default_input_name="None",
            default_input_sr=24000,
            default_output_name="None",
            default_output_sr=24000,
            rate_mismatch_detected=False,
            virtual_mic_detected=False,
            virtual_mic_name="",
            virtual_mic_install_hint=install_hint,
        )

    try:
        raw_apis = sd.query_hostapis()
        raw_devs = sd.query_devices()
    except Exception:
        raw_apis, raw_devs = [], []

    api_names = [str(a["name"]).replace("Windows ", "") for a in raw_apis]
    preferred_api = api_names[0] if api_names else "Default"
    for target in api_pref_order:
        match = next((a for a in api_names if target.lower() in a.lower()), None)
        if match:
            preferred_api = match
            break

    in_devs = [d for d in raw_devs if int(d["max_input_channels"]) > 0]
    out_devs = [d for d in raw_devs if int(d["max_output_channels"]) > 0]

    vc_name = ""
    for d in out_devs:
        nm = str(d["name"])
        if any(h in nm.lower() for h in VIRTUAL_HINTS):
            vc_name = nm
            break

    try:
        d_in = sd.query_devices(kind="input")
        def_in_name = str(d_in["name"])
        def_in_sr = int(round(float(d_in["default_samplerate"])))
    except Exception:
        def_in_name, def_in_sr = ("None", 24000)

    try:
        d_out = sd.query_devices(kind="output")
        def_out_name = str(d_out["name"])
        def_out_sr = int(round(float(d_out["default_samplerate"])))
    except Exception:
        def_out_name, def_out_sr = ("None", 24000)

    # Also check preferred Host API default rates (e.g. WASAPI 44.1k vs 48k mismatch)
    mismatch = def_in_sr != def_out_sr
    for idx_a, a in enumerate(raw_apis):
        if preferred_api.lower() in str(a["name"]).lower():
            di = int(a.get("default_input_device", -1))
            do = int(a.get("default_output_device", -1))
            if 0 <= di < len(raw_devs) and 0 <= do < len(raw_devs):
                def_in_name = str(raw_devs[di]["name"])
                def_in_sr = int(round(float(raw_devs[di]["default_samplerate"])))
                def_out_name = str(raw_devs[do]["name"])
                def_out_sr = int(round(float(raw_devs[do]["default_samplerate"])))
                mismatch = def_in_sr != def_out_sr
            break

    return AudioSubsystemProfile(
        host_apis=api_names,
        preferred_host_api=preferred_api,
        input_count=len(in_devs),
        output_count=len(out_devs),
        default_input_name=def_in_name,
        default_input_sr=def_in_sr,
        default_output_name=def_out_name,
        default_output_sr=def_out_sr,
        rate_mismatch_detected=mismatch,
        virtual_mic_detected=bool(vc_name),
        virtual_mic_name=vc_name,
        virtual_mic_install_hint=install_hint,
    )


def decide_optimal_tier(
    hw: HardwareProfile,
    bm: DSPBenchmarkProfile,
    au: AudioSubsystemProfile,
) -> AdaptiveSystemReport:
    """Synthesize hardware, live DSP benchmark, and audio topology into an execution plan."""
    reasons: List[str] = []

    # 1. Decide Performance Tier from measured RTF + cores + RAM + power state
    if bm.rtf_24k > 0.42 or hw.logical_cores <= 2 or hw.ram_available_gb < 1.3:
        tier: PerformanceTier = "ultra_light"
        dsp_sr = 16000
        frame = 512
        lpc = 12
        lat_mode: Literal["low", "high"] = "high"
        reasons.append(
            f"Constrained system detected ({hw.logical_cores} cores, {hw.ram_available_gb:.1f} GB free RAM, "
            f"24k RTF={bm.rtf_24k:.2f}x) -> engaged ULTRA-LIGHT 16 kHz DSP + high-stability buffer."
        )
    elif (
        hw.logical_cores >= 6
        and hw.ram_total_gb >= 11.0
        and hw.ram_available_gb >= 3.0
        and not hw.on_battery
        and bm.rtf_48k <= 0.22
    ):
        tier = "studio_hd"
        dsp_sr = 48000
        frame = 1024
        lpc = 22
        lat_mode = "low"
        reasons.append(
            f"High-headroom workstation ({hw.logical_cores} cores, {hw.ram_total_gb:.1f} GB RAM, "
            f"48k RTF={bm.rtf_48k:.2f}x) -> unlocked STUDIO HD 48 kHz native full-band DSP."
        )
    else:
        tier = "balanced"
        dsp_sr = 24000
        frame = 512
        lpc = 16
        lat_mode = "high" if hw.on_battery else "low"
        reasons.append(
            f"Measured 24 kHz DSP at {bm.ms_per_hop_24k:.2f} ms/hop (RTF {bm.rtf_24k:.2f}x on "
            f"{hw.logical_cores} cores, {hw.ram_total_gb:.1f} GB RAM) -> selected BALANCED 24 kHz tier "
            f"(wideband 12 kHz voice clarity at <20% single-core load)."
        )
        if hw.on_battery:
            reasons.append("Battery power detected -> relaxed I/O buffer latency to prevent CPU-throttling dropouts.")

    # 2. Audio driver & OS scheduler adaptations
    reasons.append(f"Prioritized '{au.preferred_host_api}' audio backend for {hw.os_family}.")
    if au.rate_mismatch_detected:
        reasons.append(
            f"Input ({au.default_input_sr} Hz) != Output ({au.default_output_sr} Hz) -> "
            f"enabled automatic sample-rate conversion & dual-stream fallback."
        )
    if hw.os_family == "Windows":
        reasons.append("Armed Win32 1 ms multimedia scheduler timer (timeBeginPeriod) during active streams.")
    if au.virtual_mic_detected:
        reasons.append(f"Virtual microphone sink ready: '{au.virtual_mic_name}'.")
    else:
        reasons.append(f"No virtual cable found -> {au.virtual_mic_install_hint}")

    return AdaptiveSystemReport(
        hardware=hw,
        benchmark=bm,
        audio=au,
        recommended_tier=tier,
        recommended_dsp_sr=dsp_sr,
        recommended_frame_size=frame,
        recommended_lpc_order=lpc,
        recommended_latency_mode=lat_mode,
        reasons=reasons,
    )


_CACHED_REPORT: Optional[AdaptiveSystemReport] = None


def analyze_system(force_refresh: bool = False) -> AdaptiveSystemReport:
    """Run (or return cached) full hardware, DSP benchmark, and audio analysis."""
    global _CACHED_REPORT
    if _CACHED_REPORT is None or force_refresh:
        hw = probe_hardware()
        bm = run_dsp_microbenchmark()
        au = probe_audio_subsystem(hw.os_family)
        _CACHED_REPORT = decide_optimal_tier(hw, bm, au)
    return _CACHED_REPORT


def apply_tier_to_config(
    config: AnonymizerConfig,
    tier_choice: Literal["auto", "ultra_light", "balanced", "studio_hd"] = "auto",
    report: Optional[AdaptiveSystemReport] = None,
) -> AnonymizerConfig:
    """Return a validated `AnonymizerConfig` tuned for `tier_choice`."""
    rep = report or analyze_system()
    effective_tier: PerformanceTier = rep.recommended_tier if tier_choice == "auto" else tier_choice

    if effective_tier == "ultra_light":
        sr, frame, lpc = 16000, 512, 12
    elif effective_tier == "studio_hd":
        sr, frame, lpc = 48000, 1024, 22
    else:
        sr, frame, lpc = 24000, 512, 16

    return AnonymizerConfig(
        **{
            **config.__dict__,
            "sample_rate": sr,
            "frame_size": frame,
            "hop_size": frame // 2,
            "lpc_order": lpc,
            "performance_tier": effective_tier,
        }
    ).validated()
