"""Unit tests for cross-platform hardware profiling and adaptive tier selection."""

from __future__ import annotations

import getpass
import socket

from voxshield import cli
from voxshield.config import get_preset
from voxshield.system_profiler import (
    AudioSubsystemProfile,
    DSPBenchmarkProfile,
    HardwareProfile,
    analyze_system,
    apply_tier_to_config,
    decide_optimal_tier,
)


def _dummy_audio(mismatch: bool = True) -> AudioSubsystemProfile:
    return AudioSubsystemProfile(
        host_apis=["MME", "DirectSound", "WASAPI"],
        preferred_host_api="WASAPI",
        input_count=2,
        output_count=2,
        default_input_name="Microphone",
        default_input_sr=44100 if mismatch else 48000,
        default_output_name="Speakers",
        default_output_sr=48000,
        rate_mismatch_detected=mismatch,
        virtual_mic_detected=False,
        virtual_mic_name="",
        virtual_mic_install_hint="Run: winget install VB-Audio.VirtualCable",
    )


def test_tier_selects_ultra_light_on_low_end_pc():
    hw = HardwareProfile(
        os_family="Windows",
        os_version="Windows 10 (Build 19045)",
        architecture="x86_64",
        cpu_model="Intel Atom x5",
        logical_cores=2,
        ram_total_gb=4.0,
        ram_available_gb=1.1,
        on_battery=True,
        runtime_kind="Standalone Executable",
    )
    bm = DSPBenchmarkProfile(
        hop_budget_ms=10.67,
        ms_per_hop_16k=2.8,
        rtf_16k=0.175,
        ms_per_hop_24k=5.4,
        rtf_24k=0.506,
        ms_per_hop_48k=11.9,
        rtf_48k=1.115,
    )
    rep = decide_optimal_tier(hw, bm, _dummy_audio())
    assert rep.recommended_tier == "ultra_light"
    assert rep.recommended_dsp_sr == 16000
    assert rep.recommended_lpc_order == 12
    assert rep.recommended_latency_mode == "high"

    cfg = apply_tier_to_config(get_preset("stealth"), "auto", rep)
    assert cfg.sample_rate == 16000
    assert cfg.lpc_order == 12
    assert cfg.performance_tier == "ultra_light"


def test_tier_selects_balanced_on_midrange_quadcore():
    hw = HardwareProfile(
        os_family="Windows",
        os_version="Windows 10 (Build 19045)",
        architecture="x86_64",
        cpu_model="Intel Core i5-3470S",
        logical_cores=4,
        ram_total_gb=8.0,
        ram_available_gb=4.5,
        on_battery=False,
        runtime_kind="Python 3.12",
    )
    bm = DSPBenchmarkProfile(
        hop_budget_ms=10.67,
        ms_per_hop_16k=1.1,
        rtf_16k=0.07,
        ms_per_hop_24k=1.9,
        rtf_24k=0.18,
        ms_per_hop_48k=4.2,
        rtf_48k=0.39,
    )
    rep = decide_optimal_tier(hw, bm, _dummy_audio())
    assert rep.recommended_tier == "balanced"
    assert rep.recommended_dsp_sr == 24000
    assert rep.recommended_lpc_order == 16
    assert rep.recommended_latency_mode == "low"


def test_tier_relaxes_latency_on_laptop_battery():
    hw = HardwareProfile(
        os_family="Windows",
        os_version="Windows 11 (Build 22631)",
        architecture="x86_64",
        cpu_model="Intel Core i7-1165G7",
        logical_cores=8,
        ram_total_gb=16.0,
        ram_available_gb=9.0,
        on_battery=True,
        runtime_kind="Standalone Executable",
    )
    bm = DSPBenchmarkProfile(
        hop_budget_ms=10.67,
        ms_per_hop_16k=0.6,
        rtf_16k=0.04,
        ms_per_hop_24k=1.0,
        rtf_24k=0.09,
        ms_per_hop_48k=1.8,
        rtf_48k=0.17,
    )
    rep = decide_optimal_tier(hw, bm, _dummy_audio())
    assert rep.recommended_tier == "balanced"
    assert rep.recommended_latency_mode == "high"


def test_tier_unlocks_studio_hd_on_high_end_workstation():
    hw = HardwareProfile(
        os_family="Linux",
        os_version="Linux 6.8",
        architecture="x86_64",
        cpu_model="AMD Ryzen 9 7950X",
        logical_cores=32,
        ram_total_gb=64.0,
        ram_available_gb=48.0,
        on_battery=False,
        runtime_kind="Python 3.12",
    )
    bm = DSPBenchmarkProfile(
        hop_budget_ms=10.67,
        ms_per_hop_16k=0.3,
        rtf_16k=0.02,
        ms_per_hop_24k=0.5,
        rtf_24k=0.05,
        ms_per_hop_48k=1.1,
        rtf_48k=0.10,
    )
    rep = decide_optimal_tier(hw, bm, _dummy_audio(mismatch=False))
    assert rep.recommended_tier == "studio_hd"
    assert rep.recommended_dsp_sr == 48000
    assert rep.recommended_frame_size == 1024
    assert rep.recommended_lpc_order == 22


def test_live_analyze_system_and_privacy_guarantee(capsys):
    rep = analyze_system(force_refresh=True)
    text = rep.format_report()
    assert rep.recommended_tier in ("ultra_light", "balanced", "studio_hd")
    assert "VOXSHIELD ADAPTIVE SYSTEM ANALYSIS" in text

    # Ensure personal identifiers (username) are never leaked into report
    username = getpass.getuser()
    if len(username) >= 3 and username.lower() not in ("user", "admin", "root"):
        assert username.lower() not in text.lower()
    _ = socket.gethostname()

    rc = cli.main(["sysinfo"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Selected Tier" in captured
