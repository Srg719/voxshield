# Security Policy & Threat Model

## Fail-Closed Design Principles

VoxShield is engineered around **defensive acoustic privacy**:

1. **Zero Raw Passthrough:** Any DSP exception, `NaN`/`Inf` output sample, or stream fault writes strict `0.0` silence to the output buffer—raw microphone audio is never passed through.
2. **Instant Kill-Switch (`Space` / `Esc`):** Engages Panic Mute immediately and flushes all internal overlap-add, pitch, and FIFO ring buffers so stale speech cannot leak upon unmuting.
3. **Kerckhoffs-Safe Session Entropy:** Anti-reversal LFO frequencies, initial phases, session biases, and synthetic vocoder noise seeds are generated per session from `secrets.SystemRandom()` / `secrets.randbits(64)` in volatile RAM.
4. **Local Capability Probing Only:** `voxshield/system_profiler.py` inspects anonymous hardware/audio capabilities (CPU cores, RAM, DSP hop speed, audio Host APIs) strictly in memory and never collects usernames, hostnames, MAC/IP addresses, or file paths.

## Network & Privacy Boundaries

| Component | Network Access | Notes |
| :--- | :---: | :--- |
| **12 Live Real-Time DSP Voices** (`dsp.py`, `audio_engine.py`) | **100% Offline** | Zero sockets, zero disk writes, `< 40 ms` latency. |
| **Offline WAV Anonymizer** (`voxshield wav`) | **100% Offline** | Local file-to-file processing only. |
| **Neural Accent Studio — Type-to-Mic** (`accent_engine.py`) | **HTTPS (Text Only)** | Sends typed text to Edge/Google Neural TTS; decodes MP3 in RAM (`miniaudio`, zero temp files). |
| **Neural Accent Studio — Speak 4s -> Accent** | **HTTPS (Opt-In Consent)** | Prompts for explicit session consent before sending a 4 s mic clip for Speech-to-Text transcription. |

## Ethical Use & Anti-Impersonation Policy

VoxShield is built strictly for **defensive speaker privacy and accessibility** (protecting whistleblowers, journalists, researchers, and everyday users from non-consensual voiceprint harvesting). It intentionally excludes voice cloning or impersonation of specific real individuals.

## Reporting a Vulnerability

Please report security issues responsibly to **swargosarker2000@gmail.com** or via GitHub Security Advisories on `Srg719/voxshield`.
