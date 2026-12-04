# VoxShield — Adaptive Privacy-First Real-Time Voice & Accent Anonymizer

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-38bdf8.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-0ea5e9.svg)](#adaptive-hardware-os--audio-auto-tuning)

**VoxShield** is a lightweight, **fail-closed** real-time voice anonymizer and accent studio built in Python (`NumPy`, `SciPy`, `sounddevice`, `CustomTkinter`). Unlike naive pitch changers—which anyone can invert by shifting pitch back—VoxShield combines **non-linear McAdams vocal-tract formant warping**, **decoupled LPC residual pitch shifting**, **CSPRNG time-varying anti-reversal drift**, a **3-voice Anonymous broadcast harmonizer**, **zero-glottal synthetic/whisper vocoders**, and an optional **Neural Accent Studio** (`British RP`, `Russian`, `Arabic`, `Anonymous Broadcast AI`).

![VoxShield Studio UI](assets/screenshot.png)

---

## Key Capabilities

### 1. 12 Live `< 40 ms` Offline DSP Voices
1. **`Anonymous` (`LEGION 3X`):** Iconic TV witness-protection / Anonymous 3-voice pitch harmonizer (`-3.8` / `-7.0` / `+2.6 st`) layered over non-linear McAdams formant warping.
2. **`Shadow` (`ULTRA DEEP`):** Expanded vocal tract ($\alpha = 1.18$) + `-6.4 st` sub-baritone shift.
3. **`Deep Anon` (`DEEP VTL`):** Deep vocal-tract expansion ($\alpha = 1.12$, `-5.2 st`).
4. **`Ghost` (`WHISPER`):** 100% unvoiced aspirated whisper resynthesis—physically removes vocal-cord pitch.
5. **`Phantom` (`VOCODER`):** Zero-glottal synthetic pulse/noise vocoder—discards biological vocal-fold audio.
6. **`Stealth` (`NATURAL`):** Natural everyday anonymization ($\alpha = 0.89$, `-3.8 st`, CSPRNG drift).
7. **`Androgyne` (`NEUTRAL`):** Shifts vocal-tract geometry into a gender-ambiguous formant band.
8. **`Cyber` (`ANDROID`):** Quantized monotone robotic vocoder (`138 Hz` carrier + bandpass).
9. **`Tactical` (`RADIO`):** `300–3400 Hz` comms channel filter + soft harmonic saturation.
10. **`British` / `Russian` / `Arabic` Resonance:** Real-time articulatory vocal-tract presence, Slavic chest, and pharyngeal throat filters.

### 2. Neural Accent Studio (Optional HTTPS — Zero GPU Needed)
- Re-synthesizes typed text or 4-second spoken phrases in **British Accent (RP Male/Female)**, **Russian Accent (Male/Female)**, **Arabic Accent (Male/Female)**, or **Anonymous Broadcast AI** (`100% Zero-Leak`: erases both biological voiceprint and personal accent/cadence), decoded strictly in RAM via `miniaudio` and routed directly to your Virtual Microphone.

### 3. Adaptive Hardware, OS & Audio Auto-Tuning (`system_profiler.py`)
- Benchmarks live single-core DSP speed (`16 kHz`, `24 kHz`, `48 kHz`) in ~15 ms on startup and inspects CPU cores, free/total RAM, AC vs. battery power, and audio Host APIs (`WASAPI`/`ASIO`, `CoreAudio`, `PipeWire`/`JACK`/`PulseAudio`/`ALSA`).
- Auto-selects **`ULTRA_LIGHT` (`16 kHz`)**, **`BALANCED` (`24 kHz`)**, or **`STUDIO_HD` (`48 kHz`)**, engages Windows `1 ms` scheduler precision (`timeBeginPeriod`), resolves mixed device sample rates (`44.1 kHz` Mic ↔ `48 kHz` Speakers) via `WasapiSettings(auto_convert=True)` + decoupled dual-stream fallback, and includes an **Auto-Gain** leveler for quiet 3.5 mm microphones.

---

## Architecture

```mermaid
flowchart LR
    Mic["Microphone Input"] --> Prof["Adaptive Rate & WASAPI SRC Adapter"]
    Prof --> Gate["85 Hz HPF + Strict Noise Gate (-58 dB)"]
    Gate --> LPC["Levinson-Durbin LPC Analysis A(z)"]
    LPC --> Warp["McAdams Non-Linear Pole Warp + CSPRNG Drift -> A'(z)"]
    LPC --> Res["Whitened LPC Residual e[n]"]
    Res --> Mode{"Excitation Engine"}
    Mode -->|Residual / 3x Legion| Pitch["Dual-Tap Pitch Shifter / 3-Voice Harmonizer"]
    Mode -->|Phantom Vocoder| Synth["Synthetic Pulse + Noise (Zero Glottal)"]
    Mode -->|Ghost Whisper| Whisp["Aspirated Noise Excitation (Zero F0)"]
    Pitch --> Filter["Warped Vocal-Tract Synthesis 1 / A'(z)"]
    Synth --> Filter
    Whisp --> Filter
    Warp --> Filter
    Filter --> Guard["Articulatory EQ + Auto-Gain + Limiter + Fail-Closed Guard"]
    Guard --> VMic["VB-Cable Virtual Mic -> Discord / Zoom / Browser"]
```

---

## Benchmarks (Intel Core i5-3rd-Gen, 8 GB RAM, CPU-Only)

Measured with `python scripts/benchmark_anonymity.py` on 3.0 s of multi-vowel speech at 24 kHz (`hop = 256`, real-time budget = **10.67 ms/hop**):

| Preset | Mode | Avg Hop | RTF | Output $F_0$ (Src: 133.3 Hz) | MCD (dB) ↑ | Post-Attack VT-Cos ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `naive-pitch` *(baseline)* | pitch only | — | — | 107.1 Hz | 76.29 | 0.652 *(recovers)* |
| `stealth` | `residual` | **1.92 ms** | **0.181x** | 106.7 Hz | 33.00 | **0.089** |
| `deep` | `residual` | **1.44 ms** | **0.135x** | 98.8 Hz | 23.49 | **-0.451** |
| `phantom` | `vocoder` | **1.81 ms** | **0.170x** | 114.8 Hz | **80.10** | **0.624** *(invariant)* |
| `comms` | `residual` | **1.77 ms** | **0.166x** | 104.8 Hz | 57.11 | **-0.090** |

---

## Quick Start

```powershell
git clone https://github.com/Srg719/voxshield.git
cd voxshield
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# Launch VoxShield Studio GUI
.\run_voxshield.ps1

# Inspect hardware, DSP micro-benchmark & audio topology
.\run_voxshield.ps1 sysinfo

# List audio devices / anonymize a WAV file offline
.\run_voxshield.ps1 devices
.\run_voxshield.ps1 wav input.wav anonymized.wav --preset anonymous
```

### Virtual Microphone Routing (Windows)
1. Click **`⚡ Install VB-Cable`** inside VoxShield Studio (or run `.\scripts\install_vbcable.ps1`).
2. VoxShield automatically selects **`CABLE Input (VB-Audio Virtual Cable)`** as its Output Sink—click **`▶ ENGAGE LIVE`**.
3. In **Discord / Zoom / Chrome**, set your Microphone to **`CABLE Output (VB-Audio Virtual Cable)`**.

### Build Windows `.exe`
```powershell
# Fast-launch unpacked bundle + native root VoxShield.exe launcher (default)
.\scripts\build_exe.ps1 -Mode onedir

# Single portable executable -> dist\VoxShield.exe
.\scripts\build_exe.ps1 -Mode onefile
```

---

## Security & Ethical Scope

See [SECURITY.md](SECURITY.md) for full threat-model boundaries, fail-closed guarantees, and our anti-impersonation policy.

## References
- J. Patino, N. Tomashenko, M. Todisco, A. Nautsch, and N. Evans, *"Speaker Anonymisation Using the McAdams Coefficient,"* in **Proc. INTERSPEECH 2021**, pp. 1099–1103.

## License
Released under the [MIT License](LICENSE).
