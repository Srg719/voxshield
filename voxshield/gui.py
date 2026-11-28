"""Studio-grade dark desktop UI for VoxShield (10 DSP Voices + Neural Accent Studio)."""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import sys
import tempfile
import threading
import tkinter as tk
import urllib.request
import zipfile
from collections import deque
from pathlib import Path
from tkinter import messagebox
from typing import Callable, Deque, Dict, List, Optional, Tuple

import customtkinter as ctk

from .accent_engine import (
    ACCENT_VOICES,
    play_pcm_to_devices,
    synthesize_accent_audio,
    transcribe_mic_phrase,
)
from .audio_engine import (
    AudioDeviceInfo,
    AudioRouter,
    TierChoice,
    find_preferred_virtual_output,
    list_audio_devices,
)
from .config import AnonymizerConfig, get_preset
from .system_profiler import analyze_system, apply_tier_to_config

# Obsidian Cyber-Studio Palette
BG_APP = "#090d16"
BG_CARD = "#111827"
BG_ELEVATED = "#1a2333"
BG_HOVER = "#243147"
BORDER_SUBTLE = "#1f2b3e"
BORDER_ACTIVE = "#06b6d4"

TEXT_PRIMARY = "#f8fafc"
TEXT_SECONDARY = "#94a3b8"
TEXT_MUTED = "#64748b"

ACCENT_CYAN = "#06b6d4"
ACCENT_CYAN_HOVER = "#0891b2"
ACCENT_EMERALD = "#10b981"
ACCENT_EMERALD_HOVER = "#059669"
ACCENT_EMERALD_BG = "#064e3b"
ACCENT_CRIMSON = "#ef4444"
ACCENT_CRIMSON_HOVER = "#dc2626"
ACCENT_CRIMSON_BG = "#7f1d1d"
ACCENT_AMBER = "#f59e0b"

# 12 Live Real-Time Offline DSP Voices (2 rows x 6 columns)
PRESET_META: List[Tuple[str, str, str, str, Optional[str]]] = [
    (
        "anonymous",
        "Anonymous",
        "LEGION 3X",
        "TV/Hacker 3-voice pitch harmonizer (-3.8 / -7.0 / +2.6 st) + McAdams warp.",
        "anonymous_ai",
    ),
    (
        "shadow",
        "Shadow",
        "ULTRA DEEP",
        "Expanded vocal tract (a=1.18) with deep sub-baritone shift (-6.4 st).",
        None,
    ),
    (
        "deep",
        "Deep Anon",
        "DEEP VTL",
        "Expanded vocal tract (a=1.12) with lowered pitch (-5.2 st) + drift.",
        None,
    ),
    (
        "ghost",
        "Ghost",
        "WHISPER",
        "100% unvoiced aspirated whisper resynthesis — zero vocal-cord pitch.",
        None,
    ),
    (
        "phantom",
        "Phantom",
        "VOCODER",
        "Zero-glottal synthetic pulse/noise vocoder — discards vocal-fold audio.",
        None,
    ),
    (
        "stealth",
        "Stealth",
        "NATURAL",
        "Balanced upward formant warp + lowered F0 + CSPRNG anti-reversal drift.",
        None,
    ),
    (
        "androgynous",
        "Androgyne",
        "NEUTRAL",
        "Shifted vocal-tract geometry into gender-ambiguous formant band (+3.8 st).",
        None,
    ),
    (
        "cyber",
        "Cyber",
        "ANDROID",
        "Quantized monotone robotic vocoder (138 Hz carrier + radio presence).",
        None,
    ),
    (
        "comms",
        "Tactical",
        "RADIO",
        "300–3400 Hz military comms bandpass + soft harmonic saturation.",
        None,
    ),
    (
        "british",
        "British",
        "UK CRISP",
        "Forward F2 RP presence filter (live <40ms) + synced UK Neural Accent below.",
        "british_male",
    ),
    (
        "russian",
        "Russian",
        "SLAVIC",
        "Deep Slavic velar/chest resonance (live <40ms) + synced RU Neural Accent below.",
        "russian_male",
    ),
    (
        "arabic",
        "Arabic",
        "ARABIC",
        "Warm pharyngeal throat resonance (live <40ms) + synced AR Neural Accent below.",
        "arabic_male",
    ),
]


def _enable_win32_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _apply_win32_dark_titlebar(window: tk.Misc) -> None:
    if os.name != "nt":
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        if not hwnd:
            hwnd = window.winfo_id()
        val = ctypes.c_int(1)
        for attr in (20, 19):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)
            )
    except Exception:
        pass


def _format_device_label(dev: AudioDeviceInfo) -> str:
    api = dev.hostapi.replace("Windows ", "").strip()
    clean_name = dev.name.strip()
    if len(clean_name) > 34:
        clean_name = clean_name[:33].rstrip() + "…"
    return f"{clean_name}  [{api}]"


def _sort_devices_for_studio(devices: List[AudioDeviceInfo], for_output: bool = True) -> List[AudioDeviceInfo]:
    """Prioritize physical WASAPI mics for Input, and Virtual Cables + Speakers for Output."""
    api_rank = {"WASAPI": 0, "ASIO": 0, "DirectSound": 1, "MME": 2, "WDM-KS": 3}

    def rank(d: AudioDeviceInfo) -> Tuple[int, int, int, int]:
        r = 4
        for key, val in api_rank.items():
            if key.lower() in d.hostapi.lower():
                r = val
                break
        low = d.name.lower()
        is_mapper = 1 if ("mapper" in low or "primary sound" in low) else 0
        if for_output:
            vc_rank = 0 if ("cable input" in low and "16ch" not in low) else (1 if d.is_virtual_cable else 2)
            spk_rank = 0 if ("speaker" in low or "headphone" in low) else 1
            return (vc_rank, r, is_mapper, spk_rank)
        else:
            vc_penalty = 1 if d.is_virtual_cable else 0
            mic_rank = 0 if "microphone" in low else 1
            return (vc_penalty, r, is_mapper, mic_rank)

    return sorted(devices, key=rank)


class StudioMeterCanvas(tk.Canvas):
    """28-segment hardware-style LED bar meter + live anonymized waveform scope."""

    def __init__(self, master: tk.Widget, **kwargs) -> None:
        super().__init__(
            master,
            bg="#0b101b",
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            height=175,
            **kwargs,
        )
        self._trace: Deque[float] = deque([0.0] * 96, maxlen=96)
        self._phase = 0.0
        self._in_peak = -100.0
        self._out_peak = -100.0

    def render_frame(
        self,
        running: bool,
        panic_muted: bool,
        gate_open: bool,
        in_db: float,
        out_db: float,
        samples: Tuple[float, ...],
        active_alpha: float,
        active_pitch: float,
    ) -> None:
        w = max(280, self.winfo_width())
        h = max(165, self.winfo_height())
        self.delete("all")

        self._in_peak = max(in_db, self._in_peak - 1.2) if running else -100.0
        self._out_peak = max(out_db if not panic_muted else -100.0, self._out_peak - 1.2) if running else -100.0

        self._draw_led_row(y=16, width=w, label="MIC IN", db=in_db if running else -100.0, peak_db=self._in_peak)
        self._draw_led_row(
            y=44,
            width=w,
            label="ANON OUT",
            db=out_db if (running and not panic_muted) else -100.0,
            peak_db=self._out_peak,
        )

        sx0, sy0, sx1, sy1 = 12, 74, w - 12, h - 10
        self.create_rectangle(sx0, sy0, sx1, sy1, fill="#070a12", outline="#192335")

        mid_y = 0.5 * (sy0 + sy1)
        for frac in (0.25, 0.5, 0.75):
            gx = sx0 + frac * (sx1 - sx0)
            self.create_line(gx, sy0, gx, sy1, fill="#111a29")
        self.create_line(sx0, mid_y, sx1, mid_y, fill="#162235", dash=(3, 3))

        if running and not panic_muted and samples:
            for s in samples[-8:]:
                self._trace.append(float(s))
        else:
            for _ in range(4):
                self._trace.append(0.0)

        self._phase = (self._phase + 0.14) % (2.0 * math.pi)
        span_w = max(1.0, sx1 - sx0 - 8)
        amp_h = 0.40 * (sy1 - sy0)

        if panic_muted:
            self.create_line(sx0 + 4, mid_y, sx1 - 4, mid_y, fill=ACCENT_CRIMSON, width=2)
            self.create_text(
                0.5 * (sx0 + sx1),
                mid_y - 12,
                text="KILL-SWITCH ENGAGED · STRICT ZERO OUTPUT",
                fill=ACCENT_CRIMSON,
                font=("Consolas", 8, "bold"),
            )
        elif running:
            pts: List[float] = []
            n_pts = len(self._trace)
            for idx, val in enumerate(self._trace):
                px = sx0 + 4 + (idx / max(1, n_pts - 1)) * span_w
                py = mid_y - max(-1.0, min(1.0, val * 1.35)) * amp_h
                pts.extend((px, py))
            if len(pts) >= 4:
                color = ACCENT_CYAN if gate_open else "#334155"
                self.create_line(*pts, fill=color, width=2, smooth=True)

            gate_txt = "GATE OPEN" if gate_open else "GATE CLOSED"
            gate_col = ACCENT_EMERALD if gate_open else TEXT_MUTED
            self.create_text(sx0 + 8, sy0 + 11, text=gate_txt, anchor="w", fill=gate_col, font=("Consolas", 8, "bold"))
            self.create_text(
                sx1 - 8,
                sy0 + 11,
                text=f"α={active_alpha:.3f}  ΔF0={active_pitch:+.2f}st",
                anchor="e",
                fill=ACCENT_CYAN,
                font=("Consolas", 8),
            )
        else:
            pts = []
            for idx in range(48):
                px = sx0 + 4 + (idx / 47.0) * span_w
                env = math.sin(math.pi * idx / 47.0)
                py = mid_y - math.sin(idx * 0.35 + self._phase) * env * 4.0
                pts.extend((px, py))
            self.create_line(*pts, fill="#1e293b", width=1.5, smooth=True)
            self.create_text(
                0.5 * (sx0 + sx1),
                sy0 + 12,
                text="STANDBY · FAIL-CLOSED GUARD READY",
                fill=TEXT_MUTED,
                font=("Consolas", 8),
            )

    def _draw_led_row(self, y: int, width: int, label: str, db: float, peak_db: float) -> None:
        self.create_text(12, y + 6, text=label, anchor="w", fill=TEXT_SECONDARY, font=("Consolas", 8, "bold"))
        db_str = f"{db:5.1f} dB" if db > -90.0 else " -inf dB"
        self.create_text(
            width - 12,
            y + 6,
            text=db_str,
            anchor="e",
            fill=TEXT_PRIMARY if db > -60 else TEXT_MUTED,
            font=("Consolas", 8),
        )

        x_start = 74
        x_end = width - 68
        n_segs = 28
        gap = 2
        seg_w = max(3.0, (x_end - x_start - gap * (n_segs - 1)) / n_segs)

        lit = int(round(max(0.0, min(1.0, (db + 60.0) / 60.0)) * n_segs))
        peak_idx = int(round(max(0.0, min(1.0, (peak_db + 60.0) / 60.0)) * n_segs)) - 1

        for i in range(n_segs):
            sx = x_start + i * (seg_w + gap)
            if i < 18:
                on_col, off_col = ACCENT_EMERALD, "#0d231f"
            elif i < 23:
                on_col, off_col = ACCENT_CYAN, "#0c222e"
            elif i < 26:
                on_col, off_col = ACCENT_AMBER, "#291f0c"
            else:
                on_col, off_col = ACCENT_CRIMSON, "#2b1116"

            fill = on_col if (i < lit or (i == peak_idx and peak_db > -58.0)) else off_col
            self.create_rectangle(sx, y, sx + seg_w, y + 12, fill=fill, outline="")


class VoxShieldStudioApp:
    """Modern 2-column studio controller with 10 Live DSP Voices + Neural Accent Studio."""

    def __init__(self, root: ctk.CTk) -> None:
        self.root = root
        self.root.title("VoxShield Studio — Real-Time Voice & Accent Anonymizer")
        self.root.geometry("1080x760")
        self.root.minsize(1000, 720)
        self.root.configure(fg_color=BG_APP)

        self._apply_window_icon()
        _apply_win32_dark_titlebar(self.root)

        self.sys_report = analyze_system()
        self.config = apply_tier_to_config(get_preset("anonymous"), tier_choice="auto", report=self.sys_report)
        self.router = AudioRouter(self.config, tier_choice="auto", system_report=self.sys_report)
        self._diag_window: Optional[ctk.CTkToplevel] = None

        self._input_map: Dict[str, int] = {}
        self._output_map: Dict[str, int] = {}
        self._preset_buttons: Dict[str, ctk.CTkButton] = {}
        self._active_preset: str = "anonymous"
        self._updating_sliders: bool = False
        self._preview_busy = False
        self._accent_busy = False
        self._cloud_stt_consented = False

        self._accent_label_to_key: Dict[str, str] = {v.label: k for k, v in ACCENT_VOICES.items()}
        self._accent_key_to_label: Dict[str, str] = {k: v.label for k, v in ACCENT_VOICES.items()}

        # Bound UI state
        self.in_dev_var = tk.StringVar()
        self.out_dev_var = tk.StringVar()
        self.comms_var = tk.BooleanVar(value=self.config.comms_bandpass)
        self.autolevel_var = tk.BooleanVar(value=self.config.auto_leveler)
        self.harmony_var = tk.BooleanVar(value=self.config.harmony_mask)
        self.accent_voice_var = tk.StringVar(value=ACCENT_VOICES["british_male"].label)
        self.accent_monitor_var = tk.BooleanVar(value=True)

        self._sliders: Dict[str, Tuple[ctk.CTkSlider, ctk.CTkLabel, Callable[[float], str]]] = {}

        self._build_ui()
        self._refresh_devices()
        self._select_preset("anonymous", push=False)

        self.root.bind_all("<space>", self._on_panic_hotkey)
        self.root.bind_all("<Escape>", self._on_panic_hotkey)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.root.after(120, lambda: _apply_win32_dark_titlebar(self.root))
        self._poll_telemetry()

    def _apply_window_icon(self) -> None:
        base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
        ico_path = base_dir / "assets" / "voxshield.ico"
        if ico_path.exists():
            try:
                self.root.iconbitmap(default=str(ico_path))
            except Exception:
                pass

    def _build_ui(self) -> None:
        self.root.grid_columnconfigure(0, weight=0, minsize=360)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        # ==================== TOP HEADER BAR ====================
        header = ctk.CTkFrame(
            self.root,
            fg_color=BG_CARD,
            corner_radius=0,
            border_width=1,
            border_color=BORDER_SUBTLE,
            height=58,
        )
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_propagate(False)

        brand_box = ctk.CTkFrame(header, fg_color="transparent")
        brand_box.pack(side="left", padx=18, pady=9)

        logo = tk.Canvas(brand_box, width=34, height=34, bg=BG_CARD, highlightthickness=0)
        logo.pack(side="left", padx=(0, 10))
        logo.create_polygon(17, 2, 31, 7, 29, 22, 17, 32, 5, 22, 3, 7, fill="#0c1526", outline=ACCENT_CYAN, width=2)
        for bx, bh in ((10, 5), (14, 10), (17, 7), (20, 11), (24, 5)):
            logo.create_line(bx, 17 - bh, bx, 17 + bh, fill=ACCENT_EMERALD, width=2)

        title_stack = ctk.CTkFrame(brand_box, fg_color="transparent")
        title_stack.pack(side="left")
        ctk.CTkLabel(
            title_stack,
            text="VOXSHIELD",
            font=ctk.CTkFont(family="Segoe UI", size=17, weight="bold"),
            text_color=TEXT_PRIMARY,
            height=20,
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_stack,
            text="REAL-TIME ANONYMIZER & NEURAL ACCENT STUDIO",
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
            text_color=TEXT_MUTED,
            height=14,
        ).pack(anchor="w")

        chips = ctk.CTkFrame(header, fg_color="transparent")
        chips.pack(side="right", padx=18)

        self.status_pill = ctk.CTkLabel(
            chips,
            text="●  STANDBY · FAIL-CLOSED",
            fg_color=BG_ELEVATED,
            text_color=TEXT_SECONDARY,
            corner_radius=14,
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            padx=14,
            pady=5,
        )
        self.status_pill.pack(side="right", padx=(8, 0))

        self.cpu_chip = ctk.CTkLabel(
            chips,
            text="CPU  0.0%",
            fg_color="#0b101b",
            text_color=ACCENT_CYAN,
            corner_radius=8,
            font=ctk.CTkFont(family="Consolas", size=11),
            padx=10,
            pady=5,
        )
        self.cpu_chip.pack(side="right", padx=4)

        self.lat_chip = ctk.CTkLabel(
            chips,
            text="LATENCY  -- ms",
            fg_color="#0b101b",
            text_color=TEXT_SECONDARY,
            corner_radius=8,
            font=ctk.CTkFont(family="Consolas", size=11),
            padx=10,
            pady=5,
        )
        self.lat_chip.pack(side="right", padx=4)

        self.sys_btn = ctk.CTkButton(
            chips,
            text=f"⚙  {self.sys_report.summary_badge()}",
            height=28,
            corner_radius=8,
            fg_color="#0e2233",
            hover_color="#16354f",
            border_width=1,
            border_color="#1e496b",
            text_color=ACCENT_CYAN,
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            command=self._open_system_inspector,
        )
        self.sys_btn.pack(side="right", padx=4)

        # ==================== LEFT COLUMN (I/O + SCOPE + TRANSPORT) ====================
        left_col = ctk.CTkFrame(self.root, fg_color="transparent")
        left_col.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=12)
        left_col.grid_rowconfigure(1, weight=1)
        left_col.grid_columnconfigure(0, weight=1)

        io_card = self._make_card(left_col, "SIGNAL ROUTING", row=0)
        in_hdr = ctk.CTkFrame(io_card, fg_color="transparent")
        in_hdr.pack(fill="x", pady=(2, 3))
        ctk.CTkLabel(
            in_hdr,
            text="MICROPHONE INPUT",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color=TEXT_SECONDARY,
        ).pack(side="left")
        ctk.CTkButton(
            in_hdr,
            text="↻ Refresh",
            width=72,
            height=22,
            corner_radius=6,
            fg_color=BG_ELEVATED,
            hover_color=BG_HOVER,
            text_color=TEXT_SECONDARY,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            command=self._refresh_devices,
        ).pack(side="right")

        self.in_menu = ctk.CTkOptionMenu(
            io_card,
            variable=self.in_dev_var,
            values=["Scanning…"],
            fg_color=BG_ELEVATED,
            button_color="#253248",
            button_hover_color="#31415d",
            dropdown_fg_color=BG_CARD,
            dropdown_hover_color=BG_HOVER,
            text_color=TEXT_PRIMARY,
            height=32,
            corner_radius=8,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            dynamic_resizing=False,
        )
        self.in_menu.pack(fill="x", pady=(0, 8))

        ctk.CTkLabel(
            io_card,
            text="OUTPUT SINK (VIRTUAL MICROPHONE)",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).pack(fill="x", pady=(0, 3))

        self.out_menu = ctk.CTkOptionMenu(
            io_card,
            variable=self.out_dev_var,
            values=["Scanning…"],
            fg_color=BG_ELEVATED,
            button_color="#253248",
            button_hover_color="#31415d",
            dropdown_fg_color=BG_CARD,
            dropdown_hover_color=BG_HOVER,
            text_color=TEXT_PRIMARY,
            height=32,
            corner_radius=8,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            dynamic_resizing=False,
        )
        self.out_menu.pack(fill="x", pady=(0, 6))

        vc_bar = ctk.CTkFrame(io_card, fg_color="#0b101b", corner_radius=7)
        vc_bar.pack(fill="x", pady=(2, 0))
        self.vc_status_lbl = ctk.CTkLabel(
            vc_bar,
            text="Checking Virtual Cable…",
            font=ctk.CTkFont(family="Segoe UI", size=10),
            text_color=ACCENT_AMBER,
            anchor="w",
        )
        self.vc_status_lbl.pack(side="left", padx=8, pady=5)
        self.copy_vc_btn = ctk.CTkButton(
            vc_bar,
            text="⚡ Install VB-Cable",
            width=118,
            height=24,
            corner_radius=6,
            fg_color="#1d3557",
            hover_color="#274673",
            border_width=1,
            border_color=ACCENT_CYAN,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            command=self._install_vbcable_flow,
        )
        self.copy_vc_btn.pack(side="right", padx=6, pady=4)

        mon_card = self._make_card(left_col, "LIVE ACOUSTIC TELEMETRY", row=1, pady=(10, 10), expand=True)
        self.scope_canvas = StudioMeterCanvas(mon_card)
        self.scope_canvas.pack(fill="both", expand=True, pady=(2, 4))

        self.footer_tel_lbl = ctk.CTkLabel(
            mon_card,
            text="Zero-Disk Mode  ·  CSPRNG Session Drift  ·  Faults: 0",
            font=ctk.CTkFont(family="Consolas", size=10),
            text_color=TEXT_MUTED,
            anchor="w",
        )
        self.footer_tel_lbl.pack(fill="x")

        trans = ctk.CTkFrame(left_col, fg_color="transparent")
        trans.grid(row=2, column=0, sticky="ew")

        top_btns = ctk.CTkFrame(trans, fg_color="transparent")
        top_btns.pack(fill="x", pady=(0, 8))
        top_btns.grid_columnconfigure(0, weight=3)
        top_btns.grid_columnconfigure(1, weight=2)

        self.start_btn = ctk.CTkButton(
            top_btns,
            text="▶  ENGAGE LIVE",
            height=44,
            corner_radius=10,
            fg_color=ACCENT_EMERALD,
            hover_color=ACCENT_EMERALD_HOVER,
            text_color="#032215",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            command=self._toggle_stream,
        )
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.preview_btn = ctk.CTkButton(
            top_btns,
            text="🎙  TEST 4s VOICE",
            height=44,
            corner_radius=10,
            fg_color="#0e2a3d",
            hover_color="#163e59",
            border_width=1,
            border_color=ACCENT_CYAN,
            text_color=ACCENT_CYAN,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            command=self._start_voice_preview,
        )
        self.preview_btn.grid(row=0, column=1, sticky="ew")

        self.panic_btn = ctk.CTkButton(
            trans,
            text="⊘   PANIC MUTE  [SPACE / ESC]",
            height=40,
            corner_radius=10,
            fg_color="#2a1218",
            hover_color=ACCENT_CRIMSON_BG,
            border_width=1,
            border_color=ACCENT_CRIMSON,
            text_color="#fca5a5",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            command=self._toggle_panic,
        )
        self.panic_btn.pack(fill="x")

        # ==================== RIGHT COLUMN (10-VOICE BANK + ACCENT AI + DSP RACK) ====================
        right_col = ctk.CTkFrame(self.root, fg_color="transparent")
        right_col.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=12)
        right_col.grid_rowconfigure(3, weight=1)
        right_col.grid_columnconfigure(0, weight=1)

        # 1. 12-Voice Anonymity & Resonance Bank (2 rows x 6 cols, 100% Offline)
        prof_card = self._make_card(right_col, "VOICE ANONYMITY BANK (12 LIVE <40ms OFFLINE VOICES)", row=0)
        tiles_grid = ctk.CTkFrame(prof_card, fg_color="transparent")
        tiles_grid.pack(fill="x", pady=(1, 6))
        for col_i in range(6):
            tiles_grid.grid_columnconfigure(col_i, weight=1, uniform="vbank")

        for idx, (key, title, badge, _desc, _acc) in enumerate(PRESET_META):
            r_i, c_i = divmod(idx, 6)
            btn = ctk.CTkButton(
                tiles_grid,
                text=f"{title}\n{badge}",
                width=68,
                height=44,
                corner_radius=8,
                fg_color=BG_ELEVATED,
                hover_color=BG_HOVER,
                border_width=1,
                border_color=BORDER_SUBTLE,
                text_color=TEXT_PRIMARY,
                font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
                command=lambda k=key: self._select_preset(k, push=True),
            )
            btn.grid(row=r_i, column=c_i, sticky="ew", padx=(0 if c_i == 0 else 4, 0), pady=(0 if r_i == 0 else 5, 0))
            self._preset_buttons[key] = btn

        desc_bar = ctk.CTkFrame(prof_card, fg_color="#0b101b", corner_radius=7)
        desc_bar.pack(fill="x")
        self.preset_desc_lbl = ctk.CTkLabel(
            desc_bar,
            text="",
            font=ctk.CTkFont(family="Segoe UI", size=10),
            text_color=TEXT_SECONDARY,
            anchor="w",
        )
        self.preset_desc_lbl.pack(side="left", padx=10, pady=5)
        ctk.CTkButton(
            desc_bar,
            text="Reset Voice",
            width=80,
            height=22,
            corner_radius=6,
            fg_color=BG_ELEVATED,
            hover_color=BG_HOVER,
            text_color=TEXT_SECONDARY,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            command=lambda: self._select_preset(self._active_preset, push=True),
        ).pack(side="right", padx=6, pady=4)

        # 2. Neural Accent & 100% Zero-Leak AI Studio (Optional Cloud HTTPS)
        acc_card = self._make_card(
            right_col,
            "NEURAL ACCENT STUDIO (CLOUD HTTPS — BRITISH · RUSSIAN · ARABIC · ANON AI)",
            row=1,
            pady=(8, 8),
        )
        acc_top = ctk.CTkFrame(acc_card, fg_color="transparent")
        acc_top.pack(fill="x", pady=(0, 6))

        self.accent_menu = ctk.CTkOptionMenu(
            acc_top,
            variable=self.accent_voice_var,
            values=list(self._accent_label_to_key.keys()),
            fg_color=BG_ELEVATED,
            button_color="#253248",
            button_hover_color="#31415d",
            dropdown_fg_color=BG_CARD,
            dropdown_hover_color=BG_HOVER,
            text_color=TEXT_PRIMARY,
            width=295,
            height=30,
            corner_radius=8,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        )
        self.accent_menu.pack(side="left")

        self.acc_mic_btn = ctk.CTkButton(
            acc_top,
            text="🎤 Speak 4s -> Accent",
            width=155,
            height=30,
            corner_radius=8,
            fg_color="#102c3e",
            hover_color="#174059",
            border_width=1,
            border_color=ACCENT_CYAN,
            text_color=ACCENT_CYAN,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            command=self._speak_mic_in_accent,
        )
        self.acc_mic_btn.pack(side="left", padx=8)

        ctk.CTkSwitch(
            acc_top,
            text="Hear Self",
            width=95,
            variable=self.accent_monitor_var,
            progress_color=ACCENT_CYAN,
            fg_color=BG_ELEVATED,
            text_color=TEXT_SECONDARY,
            font=ctk.CTkFont(family="Segoe UI", size=10),
        ).pack(side="right")

        acc_bot = ctk.CTkFrame(acc_card, fg_color="transparent")
        acc_bot.pack(fill="x")
        self.accent_entry = ctk.CTkEntry(
            acc_bot,
            placeholder_text="Type English text to speak in British / Russian / Arabic / Anonymous accent & press Enter…",
            fg_color="#0b101b",
            border_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            height=32,
            corner_radius=8,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        )
        self.accent_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.accent_entry.bind("<Return>", lambda _e: self._speak_text_in_accent())

        self.acc_say_btn = ctk.CTkButton(
            acc_bot,
            text="▶ Speak Accent",
            width=118,
            height=32,
            corner_radius=8,
            fg_color=ACCENT_CYAN,
            hover_color=ACCENT_CYAN_HOVER,
            text_color="#031d24",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            command=self._speak_text_in_accent,
        )
        self.acc_say_btn.pack(side="right")

        # 3. Excitation & Channel Architecture Card
        eng_card = self._make_card(right_col, "EXCITATION & CHANNEL ARCHITECTURE", row=2, pady=(0, 8))
        eng_row = ctk.CTkFrame(eng_card, fg_color="transparent")
        eng_row.pack(fill="x", pady=1)

        self.mode_seg = ctk.CTkSegmentedButton(
            eng_row,
            values=["Residual", "Vocoder", "Whisper"],
            fg_color="#0b101b",
            selected_color="#0e7490",
            selected_hover_color=ACCENT_CYAN_HOVER,
            unselected_color=BG_ELEVATED,
            unselected_hover_color=BG_HOVER,
            text_color=TEXT_PRIMARY,
            text_color_disabled=TEXT_MUTED,
            height=30,
            corner_radius=8,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            command=self._on_mode_changed,
        )
        self.mode_seg.pack(side="left", fill="x", expand=True, padx=(0, 10))

        self.comms_switch = ctk.CTkSwitch(
            eng_row,
            text="Radio EQ",
            width=88,
            variable=self.comms_var,
            progress_color=ACCENT_CYAN,
            fg_color=BG_ELEVATED,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            command=self._push_config,
        )
        self.comms_switch.pack(side="right", padx=(8, 0))

        self.harmony_switch = ctk.CTkSwitch(
            eng_row,
            text="3x Legion",
            width=92,
            variable=self.harmony_var,
            progress_color=ACCENT_AMBER,
            fg_color=BG_ELEVATED,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            command=self._push_config,
        )
        self.harmony_switch.pack(side="right", padx=(8, 0))

        self.autolevel_switch = ctk.CTkSwitch(
            eng_row,
            text="Auto-Gain",
            width=92,
            variable=self.autolevel_var,
            progress_color=ACCENT_EMERALD,
            fg_color=BG_ELEVATED,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            command=self._push_config,
        )
        self.autolevel_switch.pack(side="right")

        # 4. Precision DSP Parameter Rack
        rack_card = self._make_card(right_col, "PRECISION DSP PARAMETER RACK", row=3, expand=True)
        self._add_studio_slider(
            rack_card,
            key="alpha",
            title="McAdams Formant Warp",
            subtitle="Non-linear vocal-tract LPC pole exponent",
            lo=0.72,
            hi=1.28,
            steps=56,
            initial=self.config.mcadams_alpha,
            fmt=lambda v: f"{v:.2f} α",
        )
        self._add_studio_slider(
            rack_card,
            key="pitch",
            title="Decoupled Pitch Shift",
            subtitle="Residual F0 shift without dragging formants",
            lo=-9.0,
            hi=9.0,
            steps=180,
            initial=self.config.pitch_semitones,
            fmt=lambda v: f"{v:+.1f} st",
        )
        self._add_studio_slider(
            rack_card,
            key="drift",
            title="Anti-Reversal Drift",
            subtitle="CSPRNG time-varying LFO defense against inversion",
            lo=0.0,
            hi=1.0,
            steps=100,
            initial=self.config.anti_reversal_drift,
            fmt=lambda v: f"{v * 100:3.0f} %",
        )
        self._add_studio_slider(
            rack_card,
            key="gate",
            title="Strict Noise Gate",
            subtitle="Silences ambient room acoustics & breaths",
            lo=-70.0,
            hi=-15.0,
            steps=55,
            initial=self.config.gate_threshold_db,
            fmt=lambda v: f"{v:3.0f} dB",
        )
        self._add_studio_slider(
            rack_card,
            key="voc_f0",
            title="Synthetic Vocoder F0",
            subtitle="Target glottal pulse pitch in Zero-Glottal mode",
            lo=75.0,
            hi=240.0,
            steps=165,
            initial=self.config.vocoder_base_f0,
            fmt=lambda v: f"{v:3.0f} Hz",
        )
        self._add_studio_slider(
            rack_card,
            key="gain",
            title="Master Output Trim",
            subtitle="Post-limiter virtual microphone level",
            lo=-12.0,
            hi=12.0,
            steps=48,
            initial=self.config.output_gain_db,
            fmt=lambda v: f"{v:+.1f} dB",
        )

        for btn in (
            self.start_btn,
            self.preview_btn,
            self.panic_btn,
            self.sys_btn,
            self.acc_mic_btn,
            self.acc_say_btn,
            *self._preset_buttons.values(),
        ):
            try:
                btn._canvas.configure(takefocus=0)
            except Exception:
                pass

    def _make_card(
        self,
        parent: ctk.CTkFrame,
        title: str,
        row: int,
        pady: Tuple[int, int] = (0, 0),
        expand: bool = False,
    ) -> ctk.CTkFrame:
        outer = ctk.CTkFrame(
            parent,
            fg_color=BG_CARD,
            corner_radius=12,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        outer.grid(row=row, column=0, sticky="nsew" if expand else "ew", pady=pady)
        ctk.CTkLabel(
            outer,
            text=title,
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color=ACCENT_CYAN,
            anchor="w",
        ).pack(fill="x", padx=14, pady=(8, 3))
        body = ctk.CTkFrame(outer, fg_color="transparent")
        body.pack(fill="both", expand=expand, padx=14, pady=(0, 9))
        return body

    def _add_studio_slider(
        self,
        parent: ctk.CTkFrame,
        key: str,
        title: str,
        subtitle: str,
        lo: float,
        hi: float,
        steps: int,
        initial: float,
        fmt: Callable[[float], str],
    ) -> None:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=3)
        row.grid_columnconfigure(1, weight=1)

        meta = ctk.CTkFrame(row, fg_color="transparent", width=195)
        meta.grid(row=0, column=0, sticky="w", padx=(0, 10))
        meta.grid_propagate(False)
        meta.configure(height=30)

        ctk.CTkLabel(
            meta,
            text=title,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
            height=15,
        ).pack(fill="x")
        ctk.CTkLabel(
            meta,
            text=subtitle,
            font=ctk.CTkFont(family="Segoe UI", size=9),
            text_color=TEXT_MUTED,
            anchor="w",
            height=13,
        ).pack(fill="x")

        val_badge = ctk.CTkLabel(
            row,
            text=fmt(initial),
            width=74,
            height=25,
            corner_radius=7,
            fg_color="#0b101b",
            text_color=ACCENT_CYAN,
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
        )
        val_badge.grid(row=0, column=2, sticky="e", padx=(10, 0))

        def on_slide(val: float) -> None:
            val_badge.configure(text=fmt(float(val)))
            if not self._updating_sliders:
                self._push_config()

        slider = ctk.CTkSlider(
            row,
            from_=lo,
            to=hi,
            number_of_steps=steps,
            height=16,
            fg_color=BG_ELEVATED,
            progress_color=ACCENT_CYAN,
            button_color=TEXT_PRIMARY,
            button_hover_color=ACCENT_CYAN,
            command=on_slide,
        )
        slider.set(initial)
        slider.grid(row=0, column=1, sticky="ew")
        self._sliders[key] = (slider, val_badge, fmt)

    def _set_slider_val(self, key: str, value: float) -> None:
        slider, badge, fmt = self._sliders[key]
        slider.set(value)
        badge.configure(text=fmt(value))

    def _get_slider_val(self, key: str) -> float:
        return float(self._sliders[key][0].get())

    def _pick_physical_speaker_idx(self) -> Optional[int]:
        picked = None
        for lbl, idx in self._output_map.items():
            low = lbl.lower()
            if not any(h in low for h in ("cable", "vb-audio", "voicemeeter", "virtual")):
                if "speaker" in low or "headphone" in low:
                    return idx
                if picked is None:
                    picked = idx
        return picked

    def _speak_text_in_accent(self) -> None:
        text = self.accent_entry.get().strip()
        if not text:
            messagebox.showinfo(
                "Neural Accent Studio",
                "Type an English sentence in the box (or click '🎤 Speak 4s -> Accent' to speak into your mic)!",
            )
            return
        if self._accent_busy:
            return

        accent_key = self._accent_label_to_key.get(self.accent_voice_var.get(), "british_male")
        out_idx = self._output_map.get(self.out_dev_var.get())
        mon_idx = self._pick_physical_speaker_idx() if self.accent_monitor_var.get() else None

        self._accent_busy = True
        self.acc_say_btn.configure(text="Synthesizing…", state="disabled")

        def worker() -> None:
            try:
                pcm = synthesize_accent_audio(text, accent_key=accent_key, sample_rate=24000)
                self.root.after(0, lambda: self.acc_say_btn.configure(text="🔊 Speaking…"))
                play_pcm_to_devices(pcm, primary_out=out_idx, monitor_out=mon_idx, src_sr=24000)
            except Exception as exc:
                err_s = str(exc)
                self.root.after(0, lambda: messagebox.showerror("Neural Accent Error", err_s))
            finally:
                self.root.after(
                    0,
                    lambda: (
                        setattr(self, "_accent_busy", False),
                        self.acc_say_btn.configure(text="▶ Speak Accent", state="normal"),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _speak_mic_in_accent(self) -> None:
        """Listen to Mic for 4s -> Cloud STT -> Speak in selected British/Russian/Arabic/Anon accent!"""
        if self._accent_busy:
            return
        if not self._cloud_stt_consented:
            ok = messagebox.askyesno(
                "OPSEC Notice — Cloud Speech-to-Text",
                "'Speak 4s -> Accent' transcribes your 4-second phrase via HTTPS Speech-to-Text\n"
                "before re-synthesizing it in the selected accent.\n\n"
                "• For 100% offline zero-network operation, use the 12 Live DSP Voices above.\n"
                "• To use Neural Accents without sending mic audio, type text in the box below.\n\n"
                "Enable Cloud Mic-to-Accent for this session?",
            )
            if not ok:
                return
            self._cloud_stt_consented = True
        if self.router.is_running:
            self._toggle_stream()

        in_idx = self._input_map.get(self.in_dev_var.get())
        out_idx = self._output_map.get(self.out_dev_var.get())
        mon_idx = self._pick_physical_speaker_idx() if self.accent_monitor_var.get() else None
        accent_key = self._accent_label_to_key.get(self.accent_voice_var.get(), "british_male")

        self._accent_busy = True
        self.acc_mic_btn.configure(text="🎙 Speak Now (4s)…", fg_color="#7c2d12", text_color="#fed7aa")

        def worker() -> None:
            try:
                phrase = transcribe_mic_phrase(in_idx, duration_sec=4.0)
                if not phrase:
                    self.root.after(
                        0,
                        lambda: messagebox.showwarning(
                            "No Speech Detected",
                            "Could not hear clear words. Speak clearly into your mic and try again.",
                        ),
                    )
                    return
                self.root.after(0, lambda: (self.accent_entry.delete(0, "end"), self.accent_entry.insert(0, phrase)))
                self.root.after(
                    0,
                    lambda: self.acc_mic_btn.configure(
                        text="🔊 Speaking Accent…",
                        fg_color=ACCENT_EMERALD_BG,
                        text_color="#6ee7b7",
                    ),
                )
                pcm = synthesize_accent_audio(phrase, accent_key=accent_key, sample_rate=24000)
                play_pcm_to_devices(pcm, primary_out=out_idx, monitor_out=mon_idx, src_sr=24000)
            except Exception as exc:
                err_s = str(exc)
                self.root.after(0, lambda: messagebox.showerror("Accent Relay Error", err_s))
            finally:
                def restore() -> None:
                    self._accent_busy = False
                    self.acc_mic_btn.configure(
                        text="🎤 Speak 4s -> Accent",
                        fg_color="#102c3e",
                        text_color=ACCENT_CYAN,
                    )

                self.root.after(0, restore)

        threading.Thread(target=worker, daemon=True).start()

    def _install_vbcable_flow(self) -> None:
        if os.name != "nt":
            messagebox.showinfo("Virtual Microphone Setup", self.sys_report.audio.virtual_mic_install_hint)
            return

        confirm = messagebox.askyesno(
            "Install VB-Cable Virtual Microphone",
            "To use your changed voice on Websites (Chrome/Edge), Discord, or Zoom,\n"
            "Windows needs a Virtual Audio Cable driver ('CABLE Input' -> 'CABLE Output').\n\n"
            "VoxShield will download the official VB-Cable pack (1.3 MB) and launch\n"
            "VBCABLE_Setup_x64.exe (click 'Yes' on Windows Admin prompt, then 'Install Driver').\n\n"
            "Proceed?",
        )
        if not confirm:
            return

        self.copy_vc_btn.configure(text="Downloading…", state="disabled")

        def worker() -> None:
            exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
            try:
                stage_dir = exe_dir / ".vbcable_tmp"
                stage_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                stage_dir = Path(tempfile.mkdtemp(prefix="voxshield_vbc_"))

            zip_p = stage_dir / "VBCABLE_Driver_Pack45.zip"
            try:
                req = urllib.request.Request(
                    "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack45.zip",
                    headers={"User-Agent": "VoxShield/0.2"},
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    zip_p.write_bytes(resp.read(10 * 1024 * 1024))

                # Safe Zip-Slip-proof extraction with strict path & size bounds
                root_resolved = stage_dir.resolve()
                total_extracted = 0
                with zipfile.ZipFile(zip_p, "r") as zf:
                    for info in zf.infolist():
                        total_extracted += info.file_size
                        if total_extracted > 25 * 1024 * 1024:
                            raise RuntimeError("Archive exceeded safety size bound.")
                        dest = (stage_dir / info.filename).resolve()
                        if root_resolved not in dest.parents and dest != root_resolved:
                            raise RuntimeError(f"Blocked unsafe zip path: {info.filename}")
                        zf.extract(info, stage_dir)

                setup_name = "VBCABLE_Setup_x64.exe" if sys.maxsize > 2**32 else "VBCABLE_Setup.exe"
                setup_p = (stage_dir / setup_name).resolve()
                if not setup_p.exists():
                    raise FileNotFoundError(f"Expected installer {setup_name} not found in package.")

                # Native Win32 ShellExecuteExW ("runas") with WaitForSingleObject — zero shell injection surface
                class SHELLEXECUTEINFOW(ctypes.Structure):
                    _fields_ = [
                        ("cbSize", ctypes.c_ulong),
                        ("fMask", ctypes.c_ulong),
                        ("hwnd", ctypes.c_void_p),
                        ("lpVerb", ctypes.c_wchar_p),
                        ("lpFile", ctypes.c_wchar_p),
                        ("lpParameters", ctypes.c_wchar_p),
                        ("lpDirectory", ctypes.c_wchar_p),
                        ("nShow", ctypes.c_int),
                        ("hInstApp", ctypes.c_void_p),
                        ("lpIDList", ctypes.c_void_p),
                        ("lpClass", ctypes.c_wchar_p),
                        ("hkeyClass", ctypes.c_void_p),
                        ("dwHotKey", ctypes.c_ulong),
                        ("hIcon", ctypes.c_void_p),
                        ("hProcess", ctypes.c_void_p),
                    ]

                sei = SHELLEXECUTEINFOW()
                sei.cbSize = ctypes.sizeof(SHELLEXECUTEINFOW)
                sei.fMask = 0x00000040  # SEE_MASK_NOCLOSEPROCESS
                sei.lpVerb = "runas"
                sei.lpFile = str(setup_p)
                sei.lpDirectory = str(root_resolved)
                sei.nShow = 1
                if ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(sei)) and sei.hProcess:
                    ctypes.windll.kernel32.WaitForSingleObject(sei.hProcess, 300000)
                    ctypes.windll.kernel32.CloseHandle(sei.hProcess)
                self.root.after(200, self._on_vbcable_finished)
            except Exception as exc:
                err_msg = str(exc)
                self.root.after(0, lambda: messagebox.showerror("VB-Cable Setup Error", err_msg))
                self.root.after(0, lambda: self.copy_vc_btn.configure(text="⚡ Install VB-Cable", state="normal"))
            finally:
                shutil.rmtree(stage_dir, ignore_errors=True)

        threading.Thread(target=worker, daemon=True).start()

    def _on_vbcable_finished(self) -> None:
        self.copy_vc_btn.configure(text="⚡ Install VB-Cable", state="normal")
        self._refresh_devices()
        if "cable" in self.out_dev_var.get().lower():
            messagebox.showinfo(
                "VB-Cable Ready!",
                "Virtual Cable installed and auto-selected as VoxShield's Output Sink!\n\n"
                "Final Step:\n"
                "  1. Click '▶ ENGAGE LIVE' in VoxShield.\n"
                "  2. In Chrome or Discord, select 'CABLE Output (VB-Audio Virtual Cable)' as your Mic!",
            )

    def _start_voice_preview(self) -> None:
        if self._preview_busy:
            return
        if self.router.is_running:
            self._toggle_stream()

        in_idx = self._input_map.get(self.in_dev_var.get())
        out_label = self.out_dev_var.get()
        out_idx = self._output_map.get(out_label)
        if any(h in out_label.lower() for h in ("cable", "vb-audio", "voicemeeter", "virtual")):
            spk = self._pick_physical_speaker_idx()
            if spk is not None:
                out_idx = spk

        self._push_config()
        self._preview_busy = True
        self.preview_btn.configure(text="🎙 SPEAK NOW (4s)…", fg_color="#7c2d12", text_color="#fed7aa")

        def on_phase(phase: str) -> None:
            if phase == "playing":
                self.root.after(
                    0,
                    lambda: self.preview_btn.configure(
                        text="🔊 PLAYING ANON…",
                        fg_color=ACCENT_EMERALD_BG,
                        text_color="#6ee7b7",
                    ),
                )

        def worker() -> None:
            try:
                self.router.run_voice_preview(
                    input_device=in_idx,
                    output_device=out_idx,
                    duration_sec=3.8,
                    on_phase=on_phase,
                )
            except Exception as exc:
                msg = str(exc)
                self.root.after(0, lambda: messagebox.showerror("Preview Error", msg))
            finally:
                def restore() -> None:
                    self._preview_busy = False
                    self.preview_btn.configure(
                        text="🎙  TEST 4s VOICE",
                        fg_color="#0e2a3d",
                        text_color=ACCENT_CYAN,
                    )

                self.root.after(0, restore)

        threading.Thread(target=worker, daemon=True).start()

    def _open_system_inspector(self) -> None:
        if self._diag_window is not None and self._diag_window.winfo_exists():
            self._diag_window.focus_force()
            return

        win = ctk.CTkToplevel(self.root)
        win.title("VoxShield — Adaptive System & Hardware Analysis")
        win.geometry("690x500")
        win.configure(fg_color=BG_APP)
        win.transient(self.root)
        self._diag_window = win
        win.after(80, lambda: _apply_win32_dark_titlebar(win))

        top = ctk.CTkFrame(win, fg_color=BG_CARD, corner_radius=10, border_width=1, border_color=BORDER_SUBTLE)
        top.pack(fill="x", padx=16, pady=(14, 8))

        ctk.CTkLabel(
            top,
            text="ENGINE PERFORMANCE TIER",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color=ACCENT_CYAN,
        ).pack(side="left", padx=12, pady=10)

        tier_labels = {
            "auto": "Auto (Hardware-Tuned)",
            "ultra_light": "Ultra-Light (16 kHz)",
            "balanced": "Balanced (24 kHz)",
            "studio_hd": "Studio HD (48 kHz)",
        }
        rev_map: Dict[str, TierChoice] = {v: k for k, v in tier_labels.items()}  # type: ignore[misc]
        tier_var = tk.StringVar(value=tier_labels[self.router.tier_choice])

        report_box = ctk.CTkTextbox(
            win,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Consolas", size=11),
            corner_radius=10,
        )
        report_box.pack(fill="both", expand=True, padx=16, pady=(0, 14))

        def refresh_text() -> None:
            report_box.configure(state="normal")
            report_box.delete("1.0", "end")
            report_box.insert("1.0", self.sys_report.format_report())
            report_box.configure(state="disabled")

        def on_tier_select(label: str) -> None:
            choice = rev_map.get(label, "auto")
            new_cfg = self.router.set_tier_choice(choice)
            self.config = new_cfg
            if choice == "auto":
                self.sys_btn.configure(text=f"⚙  {self.sys_report.summary_badge()}")
            else:
                self.sys_btn.configure(
                    text=f"⚙  MANUAL: {new_cfg.performance_tier.upper()} · {new_cfg.sample_rate // 1000}kHz"
                )
            if self.router.is_running:
                in_idx = self._input_map.get(self.in_dev_var.get())
                out_idx = self._output_map.get(self.out_dev_var.get())
                self.router.start(input_device=in_idx, output_device=out_idx)

        ctk.CTkOptionMenu(
            top,
            variable=tier_var,
            values=list(tier_labels.values()),
            fg_color=BG_ELEVATED,
            button_color="#253248",
            dropdown_fg_color=BG_CARD,
            width=210,
            height=28,
            command=on_tier_select,
        ).pack(side="left", padx=6, pady=8)

        def rerun_probe() -> None:
            self.sys_report = self.router.refresh_system_analysis()
            if self.router.tier_choice == "auto":
                self.sys_btn.configure(text=f"⚙  {self.sys_report.summary_badge()}")
            refresh_text()

        ctk.CTkButton(
            top,
            text="↻ Re-Analyze System",
            width=145,
            height=28,
            corner_radius=7,
            fg_color=BG_ELEVATED,
            hover_color=BG_HOVER,
            text_color=TEXT_PRIMARY,
            command=rerun_probe,
        ).pack(side="right", padx=12, pady=8)

        refresh_text()

    def _refresh_devices(self) -> None:
        try:
            raw_devices = list_audio_devices()
        except Exception as exc:
            messagebox.showerror("Audio Engine Error", str(exc))
            return

        in_devs = _sort_devices_for_studio([d for d in raw_devices if d.max_input_channels > 0], for_output=False)
        out_devs = _sort_devices_for_studio([d for d in raw_devices if d.max_output_channels > 0], for_output=True)
        self._input_map.clear()
        self._output_map.clear()
        in_labels: List[str] = []
        out_labels: List[str] = []

        vc_idx = find_preferred_virtual_output(raw_devices)
        vc_label: Optional[str] = None

        for d in in_devs:
            base = _format_device_label(d)
            lbl = base if base not in self._input_map else f"{base} #{d.index}"
            self._input_map[lbl] = d.index
            in_labels.append(lbl)

        for d in out_devs:
            base = _format_device_label(d)
            lbl = base if base not in self._output_map else f"{base} #{d.index}"
            self._output_map[lbl] = d.index
            out_labels.append(lbl)
            if d.index == vc_idx:
                vc_label = lbl

        if not in_labels:
            in_labels = ["No Microphone Detected"]
        if not out_labels:
            out_labels = ["No Output Detected"]

        self.in_menu.configure(values=in_labels)
        self.out_menu.configure(values=out_labels)

        if self.in_dev_var.get() not in self._input_map:
            self.in_dev_var.set(in_labels[0])

        if vc_label is not None:
            self.out_dev_var.set(vc_label)
            self.vc_status_lbl.configure(
                text="✓ Virtual Cable Active — Set Discord/Chrome mic to 'CABLE Output'",
                text_color=ACCENT_EMERALD,
            )
            self.copy_vc_btn.pack_forget()
        else:
            if self.out_dev_var.get() not in self._output_map:
                self.out_dev_var.set(out_labels[0])
            self.vc_status_lbl.configure(
                text="⚡ No Virtual Mic — Install VB-Cable",
                text_color=ACCENT_AMBER,
            )

    def _select_preset(self, key: str, push: bool = True) -> None:
        self._active_preset = key
        cfg = get_preset(key, sample_rate=self.router.config.sample_rate)

        for k, btn in self._preset_buttons.items():
            if k == key:
                btn.configure(fg_color="#132a3a", border_color=BORDER_ACTIVE, text_color=TEXT_PRIMARY)
            else:
                btn.configure(fg_color=BG_ELEVATED, border_color=BORDER_SUBTLE, text_color=TEXT_SECONDARY)

        for k, _title, _badge, desc, paired_accent in PRESET_META:
            if k == key:
                self.preset_desc_lbl.configure(text=desc)
                if paired_accent and paired_accent in self._accent_key_to_label:
                    self.accent_voice_var.set(self._accent_key_to_label[paired_accent])
                break

        self._updating_sliders = True
        try:
            self._set_slider_val("alpha", cfg.mcadams_alpha)
            self._set_slider_val("pitch", cfg.pitch_semitones)
            self._set_slider_val("drift", cfg.anti_reversal_drift)
            self._set_slider_val("gate", cfg.gate_threshold_db)
            self._set_slider_val("voc_f0", cfg.vocoder_base_f0)
            self._set_slider_val("gain", cfg.output_gain_db)
            mode_label = {
                "vocoder": "Vocoder",
                "whisper": "Whisper",
            }.get(cfg.excitation_mode, "Residual")
            self.mode_seg.set(mode_label)
            self.comms_var.set(cfg.comms_bandpass)
            self.harmony_var.set(cfg.harmony_mask)
            self.autolevel_var.set(cfg.auto_leveler)
        finally:
            self._updating_sliders = False

        if push:
            self._push_config()

    def _on_mode_changed(self, _value: str) -> None:
        self._push_config()

    def _build_current_config(self) -> AnonymizerConfig:
        cur = self.router.config
        preset_cfg = get_preset(self._active_preset, sample_rate=cur.sample_rate)
        seg = self.mode_seg.get()
        mode_val = "vocoder" if seg == "Vocoder" else ("whisper" if seg == "Whisper" else "residual")
        return AnonymizerConfig(
            sample_rate=cur.sample_rate,
            frame_size=cur.frame_size,
            hop_size=cur.hop_size,
            lpc_order=cur.lpc_order,
            mcadams_alpha=self._get_slider_val("alpha"),
            pitch_semitones=self._get_slider_val("pitch"),
            anti_reversal_drift=self._get_slider_val("drift"),
            excitation_mode=mode_val,  # type: ignore[arg-type]
            vocoder_base_f0=self._get_slider_val("voc_f0"),
            vocoder_prosody_blend=preset_cfg.vocoder_prosody_blend,
            harmony_mask=bool(self.harmony_var.get()),
            resonance_color=preset_cfg.resonance_color,
            gate_threshold_db=self._get_slider_val("gate"),
            auto_leveler=bool(self.autolevel_var.get()),
            comms_bandpass=bool(self.comms_var.get()),
            output_gain_db=self._get_slider_val("gain"),
            panic_mute=cur.panic_mute,
            performance_tier=cur.performance_tier,
        ).validated()

    def _push_config(self) -> None:
        self.router.update_config(self._build_current_config())

    def _toggle_stream(self) -> None:
        if self.router.is_running:
            self.router.stop()
            self.start_btn.configure(
                text="▶  ENGAGE LIVE",
                fg_color=ACCENT_EMERALD,
                hover_color=ACCENT_EMERALD_HOVER,
                text_color="#032215",
            )
            self._sync_status_badges(running=False, muted=self.router.config.panic_mute)
            return

        in_idx = self._input_map.get(self.in_dev_var.get())
        out_label = self.out_dev_var.get()
        out_idx = self._output_map.get(out_label)

        if in_idx is None or out_idx is None:
            messagebox.showerror("Audio Routing", "Please select valid Input and Output devices.")
            return

        lower_out = out_label.lower()
        if not any(h in lower_out for h in ("cable", "vb-audio", "voicemeeter", "virtual")):
            proceed = messagebox.askyesno(
                "OPSEC Warning — Non-Virtual Output Sink",
                f"Selected output sink is:\n  {out_label}\n\n"
                "1. Wear headphones so speaker audio does not feed back into your mic.\n"
                "2. Discord/Zoom will STILL hear your RAW voice unless you route through\n"
                "   VB-Cable ('CABLE Input' -> 'CABLE Output').\n\n"
                "Start local monitoring stream anyway?",
            )
            if not proceed:
                return

        self._push_config()
        try:
            self.router.start(input_device=in_idx, output_device=out_idx)
            self.start_btn.configure(
                text="■  DISENGAGE",
                fg_color=BG_ELEVATED,
                hover_color=BG_HOVER,
                text_color=TEXT_PRIMARY,
            )
            self._sync_status_badges(running=True, muted=self.router.config.panic_mute)
        except Exception as exc:
            messagebox.showerror("Stream Start Failed", f"Could not open audio stream:\n{exc}")

    def _toggle_panic(self) -> None:
        muted = self.router.toggle_panic_mute()
        self._sync_status_badges(running=self.router.is_running, muted=muted)

    def _sync_status_badges(self, running: bool, muted: bool) -> None:
        if muted:
            self.panic_btn.configure(
                text="⊘   PANIC MUTED — CLICK OR [SPACE] TO UNMUTE",
                fg_color=ACCENT_CRIMSON,
                hover_color=ACCENT_CRIMSON_HOVER,
                text_color="white",
            )
            self.status_pill.configure(
                text="●  KILL-SWITCH · ZERO OUTPUT",
                fg_color=ACCENT_CRIMSON_BG,
                text_color="#fecaca",
            )
        else:
            self.panic_btn.configure(
                text="⊘   PANIC MUTE  [SPACE / ESC]",
                fg_color="#2a1218",
                hover_color=ACCENT_CRIMSON_BG,
                text_color="#fca5a5",
            )
            if running:
                self.status_pill.configure(
                    text="●  ARMED · FAIL-CLOSED",
                    fg_color=ACCENT_EMERALD_BG,
                    text_color="#6ee7b7",
                )
            else:
                self.status_pill.configure(
                    text="●  STANDBY · FAIL-CLOSED",
                    fg_color=BG_ELEVATED,
                    text_color=TEXT_SECONDARY,
                )

    def _on_panic_hotkey(self, event: tk.Event) -> Optional[str]:
        # Allow normal typing of spaces inside the Neural Accent text box!
        if getattr(event, "keysym", "") == "space" and isinstance(event.widget, tk.Entry):
            return None
        self._toggle_panic()
        return "break"

    def _poll_telemetry(self) -> None:
        t = self.router.get_telemetry()
        self.cpu_chip.configure(
            text=f"CPU  {t.cpu_load_pct:4.1f}%",
            text_color=ACCENT_CRIMSON if t.cpu_load_pct > 75.0 else ACCENT_CYAN,
        )
        if t.running:
            self.lat_chip.configure(text=f"LATENCY  {t.latency_ms:4.1f} ms", text_color=ACCENT_EMERALD)
            self.footer_tel_lbl.configure(
                text=(
                    f"Tier: {t.active_tier.upper()} ({t.device_sample_rate // 1000}k->{t.dsp_sample_rate // 1000}kHz)  ·  "
                    f"{t.governor_status}  ·  Underruns: {t.underrun_count}  ·  Faults: {t.fault_count}"
                )
            )
        else:
            self.lat_chip.configure(text="LATENCY  -- ms", text_color=TEXT_SECONDARY)
            self.footer_tel_lbl.configure(
                text=(
                    f"{self.sys_report.hardware.logical_cores}-Core CPU  ·  "
                    f"{self.sys_report.hardware.ram_available_gb:.1f}/{self.sys_report.hardware.ram_total_gb:.1f} GB RAM  ·  "
                    f"24k Bench: {self.sys_report.benchmark.ms_per_hop_24k:.2f}ms/hop"
                )
            )

        self.scope_canvas.render_frame(
            running=t.running,
            panic_muted=t.panic_muted,
            gate_open=t.gate_open,
            in_db=t.input_rms_db,
            out_db=t.output_rms_db,
            samples=t.scope_samples,
            active_alpha=t.active_alpha,
            active_pitch=t.active_pitch_semitones,
        )
        self.root.after(45, self._poll_telemetry)

    def _on_close(self) -> None:
        self.router.stop()
        self.root.destroy()


VoxShieldGUI = VoxShieldStudioApp


def launch_gui() -> None:
    _enable_win32_dpi_awareness()
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    root = ctk.CTk()
    VoxShieldStudioApp(root)
    root.mainloop()
