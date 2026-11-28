"""Command-line interface for VoxShield adaptive real-time voice anonymizer."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

from .audio_engine import (
    AudioRouter,
    find_preferred_virtual_output,
    list_audio_devices,
    process_wav_file,
)
from .config import PRESETS, get_preset
from .system_profiler import analyze_system, apply_tier_to_config


def _cmd_sysinfo() -> int:
    report = analyze_system(force_refresh=True)
    print(report.format_report())
    return 0


def _cmd_devices() -> int:
    report = analyze_system()
    devices = list_audio_devices()
    vc_idx = find_preferred_virtual_output(devices)

    print(f"\n[System Auto-Tuner] {report.summary_badge()} | Preferred Backend: {report.audio.preferred_host_api}")
    print("\n=== INPUT DEVICES (Microphones) ===")
    for d in devices:
        if d.max_input_channels > 0:
            print(f"  [{d.index:2d}] {d.name}  ({d.hostapi}, {int(d.default_samplerate)} Hz)")

    print("\n=== OUTPUT DEVICES (Speakers / Virtual Microphones) ===")
    for d in devices:
        if d.max_output_channels > 0:
            tag = "  <-- VIRTUAL CABLE DETECTED" if d.is_virtual_cable else ""
            rec = " [RECOMMENDED]" if d.index == vc_idx else ""
            print(f"  [{d.index:2d}] {d.name}  ({d.hostapi}, {int(d.default_samplerate)} Hz){tag}{rec}")

    if vc_idx is None:
        print(
            f"\n[!] No Virtual Audio Cable detected.\n"
            f"    To route VoxShield into Discord/OBS/Zoom as a live microphone:\n"
            f"      {report.audio.virtual_mic_install_hint}"
        )
    return 0


def _cmd_live(args: argparse.Namespace) -> int:
    report = analyze_system()
    cfg = apply_tier_to_config(get_preset(args.preset), tier_choice=args.tier, report=report)
    if args.alpha is not None:
        cfg.mcadams_alpha = args.alpha
    if args.pitch is not None:
        cfg.pitch_semitones = args.pitch
    if args.drift is not None:
        cfg.anti_reversal_drift = args.drift
    if args.gate is not None:
        cfg.gate_threshold_db = args.gate
    if args.mode is not None:
        cfg.excitation_mode = args.mode

    out_dev: Optional[int] = args.output
    if out_dev is None:
        vc_idx = find_preferred_virtual_output()
        if vc_idx is not None:
            out_dev = vc_idx
            print(f"[+] Auto-selected Virtual Cable output device [{out_dev}].")
        elif not args.allow_default_output:
            print(
                "[!] OPSEC BLOCK: No Virtual Audio Cable found and --output was not specified.\n"
                "    Refusing to route live mic to default speakers automatically (prevents acoustic\n"
                "    feedback or thinking Discord is anonymized when reading your raw mic).\n"
                f"    {report.audio.virtual_mic_install_hint}\n"
                "    Or pass `--allow-default-output` (with headphones) for local testing.",
                file=sys.stderr,
            )
            return 2

    router = AudioRouter(cfg, tier_choice=args.tier, system_report=report)
    tel = router.start(input_device=args.input, output_device=out_dev)
    print(
        f"\n[VoxShield ACTIVE | FAIL-CLOSED] Preset={args.preset} | Tier={tel.active_tier.upper()}\n"
        f"  Device SR: {tel.device_sample_rate} Hz -> DSP SR: {tel.dsp_sample_rate} Hz | "
        f"Est. Latency: {tel.latency_ms:.1f} ms\n"
        f"  Press Ctrl+C to stop cleanly.\n"
    )
    try:
        while True:
            t = router.get_telemetry()
            gate_str = "OPEN  " if t.gate_open else "CLOSED"
            mute_str = "MUTED" if t.panic_muted else "LIVE "
            sys.stdout.write(
                f"\r  [{mute_str}] Gate:{gate_str} | In:{t.input_rms_db:6.1f} dB | "
                f"Out:{t.output_rms_db:6.1f} dB | a={t.active_alpha:.3f} | "
                f"Pitch:{t.active_pitch_semitones:+5.2f} st | CPU:{t.cpu_load_pct:4.1f}% "
                f"({t.governor_status}) | Faults:{t.fault_count}   "
            )
            sys.stdout.flush()
            time.sleep(0.12)
    except KeyboardInterrupt:
        print("\n[+] Stopping VoxShield and zeroing audio buffers...")
    finally:
        router.stop()
    return 0


def _cmd_wav(args: argparse.Namespace) -> int:
    report = analyze_system()
    cfg = apply_tier_to_config(get_preset(args.preset), tier_choice=args.tier, report=report)
    if args.alpha is not None:
        cfg.mcadams_alpha = args.alpha
    if args.pitch is not None:
        cfg.pitch_semitones = args.pitch
    if args.drift is not None:
        cfg.anti_reversal_drift = args.drift
    if args.gate is not None:
        cfg.gate_threshold_db = args.gate
    if args.mode is not None:
        cfg.excitation_mode = args.mode

    stats = process_wav_file(args.input_wav, args.output_wav, cfg)
    print(
        f"[+] Anonymized WAV saved to: {args.output_wav} (Tier={cfg.performance_tier}, {int(stats['sample_rate'])} Hz)\n"
        f"    Duration: {stats['duration_sec']:.2f}s | Processed in: {stats['process_sec']:.3f}s "
        f"(RTF: {stats['rtf']:.3f}x, {1.0 / max(stats['rtf'], 1e-6):.1f}x faster than real-time)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voxshield",
        description="VoxShield — Adaptive Privacy-First Real-Time DSP Voice Anonymizer",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("gui", help="Launch the Studio Dark-Mode GUI (default).")
    sub.add_parser("sysinfo", help="Analyze CPU, RAM, OS, DSP speed, and audio topology.")
    sub.add_parser("doctor", help="Alias for `sysinfo`.")
    sub.add_parser("devices", help="List available input/output audio devices and Virtual Cables.")

    p_live = sub.add_parser("live", help="Start real-time microphone anonymization in CLI mode.")
    p_live.add_argument("--preset", choices=sorted(PRESETS.keys()), default="stealth")
    p_live.add_argument("--tier", choices=("auto", "ultra_light", "balanced", "studio_hd"), default="auto")
    p_live.add_argument("--input", type=int, default=None, help="Input device index.")
    p_live.add_argument("--output", type=int, default=None, help="Output device index (e.g. VB-Cable Input).")
    p_live.add_argument("--allow-default-output", action="store_true", help="Use default speaker if no virtual cable.")
    p_live.add_argument("--alpha", type=float, default=None, help="Override McAdams alpha (0.72 - 1.28).")
    p_live.add_argument("--pitch", type=float, default=None, help="Override pitch shift in semitones (-10 to +10).")
    p_live.add_argument("--drift", type=float, default=None, help="Override anti-reversal drift (0.0 - 1.0).")
    p_live.add_argument("--gate", type=float, default=None, help="Override noise gate threshold in dB.")
    p_live.add_argument("--mode", choices=("residual", "vocoder"), default=None, help="Excitation mode.")

    p_wav = sub.add_parser("wav", help="Anonymize an offline WAV recording using the live DSP engine.")
    p_wav.add_argument("input_wav", help="Path to source WAV file.")
    p_wav.add_argument("output_wav", help="Path to anonymized output WAV file.")
    p_wav.add_argument("--preset", choices=sorted(PRESETS.keys()), default="stealth")
    p_wav.add_argument("--tier", choices=("auto", "ultra_light", "balanced", "studio_hd"), default="auto")
    p_wav.add_argument("--alpha", type=float, default=None)
    p_wav.add_argument("--pitch", type=float, default=None)
    p_wav.add_argument("--drift", type=float, default=None)
    p_wav.add_argument("--gate", type=float, default=None)
    p_wav.add_argument("--mode", choices=("residual", "vocoder"), default=None)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in (None, "gui"):
        from .gui import launch_gui

        launch_gui()
        return 0
    if args.command in ("sysinfo", "doctor"):
        return _cmd_sysinfo()
    if args.command == "devices":
        return _cmd_devices()
    if args.command == "live":
        return _cmd_live(args)
    if args.command == "wav":
        return _cmd_wav(args)

    parser.print_help()
    return 1
