# 🎬 DialogFix

> *"Because watching a Polish film shouldn't require keeping your hand on the volume remote and turning on Polish subtitles."*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10+-brightgreen.svg)](https://www.python.org/)
[![Acceleration: DirectML & CUDA](https://img.shields.io/badge/Acceleration-DirectML%20%7C%20CUDA-orange.svg)](https://onnxruntime.ai/)

![DialogFix GUI](docs/screenshot.png)

---

## 📢 The Phenomenon: Why This Exists

If you have ever watched a Polish film, you already know the ritual:
1. **The Whisper**: Two characters are having a crucial conversation, mumbling unintelligibly under their breath. You crank your TV volume up to 80%.
2. **The Explosion**: Suddenly, dramatic background music swells or a car slams a door at 130 decibels, waking up the entire neighborhood.
3. **The Surrender**: You give up and turn on Polish subtitles... for a Polish-language movie.

This isn't just an issue with 1970s analog tape recordings or 1990s VHS classics. It is a persistent, time-honored tradition of Polish sound design that somehow survives in modern 4K streaming productions today.

**DialogFix** is an automated, AI-powered tool engineered to finally fix this once and for all.

> [!WARNING]
> **Artistic Intent & AI Artifact Disclaimer:** Automated full-movie AI stem separation, de-noising, and dynamic re-balancing prioritize dialogue intelligibility over strict fidelity to the original mix. Processing an entire film with uniform settings can introduce audible artifacts or distortions in **music, ambient sound effects, and occasionally voices** (e.g. pumping, gating, spectral hollowness, or over-attenuated score) that do not always match the filmmakers' original intent. Always audition key scenes with the built-in A/B preview first and keep **Preserve original** enabled so you can switch back to the untouched original audio track at any time.

---

## 🎧 Before & After Demo

### Demo 1 (English — Public Domain): *Night of the Living Dead* (1968), `01:16:09–01:16:29`
Settings: `Background Volume: 15%` · `Target Loudness: -14.7 LUFS` · `Multi-Notch De-Hum: ON` · `Vocal De-Noise: AI GTCRN (Complex STFT)` · `Background Clean: Hybrid Clean 1 (FFmpeg)`

<table>
<tr>
<th>🔴 Before (Original 1968)</th>
<th>🟢 After (DialogFix)</th>
</tr>
<tr>
<td>

https://github.com/user-attachments/assets/22ddf64e-134d-41ad-bcb7-9cceec92ba97

</td>
<td>

https://github.com/user-attachments/assets/ebf81bb0-6929-473b-bf3b-2d01cffac8cd

</td>
</tr>
</table>

### Demo 2 (Polish — classic TV series excerpt): *Wojna domowa* (1966), Ep. 14 (*Nowy nabytek*), `00:01:44–00:02:04`
Settings: `Background Volume: 6%` · `Target Loudness: -14.7 LUFS` · `Vocal De-Noise: AI DPDFNet-HR (18 dB - Strong)` · `Background Clean: Hybrid Clean 1 (FFmpeg)`  
> *Short archival excerpt quoted solely for audio-restoration demonstration under right of quotation / prawo cytatu (art. 29).*

<table>
<tr>
<th>🔴 Before (Original 1966)</th>
<th>🟢 After (DialogFix)</th>
</tr>
<tr>
<td>

https://github.com/user-attachments/assets/9fb9af2e-d6eb-47dc-84d9-6f1b6d34878b

</td>
<td>

https://github.com/user-attachments/assets/f0a1275d-0edf-420d-a6a9-6cfc49556f74

</td>
</tr>
</table>

---

## ⚙️ How It Works

```mermaid
flowchart TD
    A["🎥 Movie (MP4 / MKV)"] --> B["FFmpeg Audio Extract (WAV)"]
    B --> C["🧠 AI MDX-Net ONNX Separation"]

    C --> D["🗣️ Dialogue / Vocals"]
    C --> E["🎵 Background / Score & FX"]

    D --> F["AI De-Noise & Dynamic Compressor"]
    E --> G["STFT Background Clean & Volume Ducking (e.g. 20%)"]

    F --> H["FFmpeg amix & -16 LUFS Normalization"]
    G --> H

    A -.->|"Original Video Stream (-c:v copy)"| I["🎥 Video Remuxing"]
    H --> I

    I --> J["✨ Finished Movie (_FIXED.mp4)"]
```

---

## ✨ Features

- 🪶 **Zero PyTorch Bloat**: No 3.5+ GB PyTorch downloads. The entire AI runtime is built on pure **ONNX Runtime + sherpa-onnx + NumPy + SciPy**.
- 🚀 **Universal GPU Acceleration**: Built-in **DirectML** (and **CUDA**) support powers hardware acceleration on **NVIDIA**, **AMD Radeon**, and **Intel Arc** GPUs on Windows.
- 🎛️ **Dual-Audio Output**: Preserves the original audio stream alongside the reconstructed track, allowing instant A/B comparison in VLC or MPC-HC.
- 📦 **Automated FFmpeg**: Discovers system FFmpeg automatically, falling back to a bundled portable binary if missing.
- 🎥 **Embedded Preview Player**: Built-in libVLC preview with live scrubbing, floating video window, and instant A/B comparison of Original, Reconstructed, and Background Solo tracks.
- 🖥️ **Modern Dark GUI & CLI**: Batch processing for entire series or film collections; settings and window layout persist automatically in `config.json`.

---

## 🚀 Quick Start (Windows)

### Option 1: 1-Click Setup
1. Clone or download this repository:
   ```bash
   git clone https://github.com/TheMiniatureGamer/dialogfix.git
   cd dialogfix
   ```
2. Double-click **`install.bat`** (creates the virtual environment and installs lightweight dependencies).
3. Double-click **`run.bat`** to launch the GUI.

### Option 2: Manual Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app_gui.py
```

> **Preview player requirement:** the in-app player uses **libVLC**, so [VLC 3.x](https://www.videolan.org/vlc/) must be installed on the machine (the `python-vlc` wheel is only a binding). If VLC is missing, the app still runs and processes files; only preview playback is disabled.

> **GPU Acceleration (DirectML vs CUDA):** `requirements.txt` installs `onnxruntime-directml` out of the box (works on NVIDIA, AMD, and Intel GPUs on Windows). If you have an NVIDIA GPU and want **CUDA** (`CUDAExecutionProvider`) instead, swap the package inside your `venv` — the two packages cannot coexist in the same environment:
> ```bash
> pip uninstall -y onnxruntime-directml
> pip install onnxruntime-gpu>=1.16.0
> ```

---

## 🎛️ Preview Player & Controls (GUI)

| Control | Behaviour |
| --- | --- |
| `▶ Play Org` / click on the video / `Space` | Plays the original from the yellow marker. While playing, a click / `Space` **pauses/resumes**; pressing `▶ Play Org` again **stops** and snaps back to the marker. |
| `⚡ Play Ns Mod` (5–30 s) | Renders the AI-reconstructed N-second sample at the marker (cached per settings) and plays it against the same timeline. |
| `🎧 Play BG Solo` | Renders and plays the isolated, filtered background stem (boosted for headphone inspection) so you can tune `Background Clean` independently. |
| `⚡ Vocal De-Noise` | Choose between DSP filters (`6–14 dB`), `AI DPDFNet-HR (12 dB / 18 dB / Uncapped - Deep / Bidirectional - Zero Tail)`, or `AI GTCRN`. |
| `⚡ Background Clean` | Cleans the background stem across modes: `Cinema Bandpass`, `Gentle Expander`, `Spectral Subtraction` (P95 Band-Wiener STFT), `Hybrid Clean 1 (FFmpeg)` (classic 80–5500 Hz + `afftdn` + `agate`), `Hybrid Clean 2 (STFT)` (P95 STFT + Optical Mid-Scoop 700–3400 Hz), or `Muted (0%)`. |
| `↺ Default` | Resets sliders and audio filters to saved user defaults, or built-in defaults (`BG 15%`, `-14.7 LUFS`, `De-Hum ON`, `AI DPDFNet-HR 12 dB`, `Hybrid Clean 1 (FFmpeg)`). |
| Timeline scrub & Quick seek | **Live seek** on the timeline without restarting playback, plus fixed-step jump buttons (−1m … +1m). |
| `🪟 Float Video` | Undocks the picture into a separate topmost window (audio keeps playing); closing it docks the picture back into the GUI. |
| `⚙ Audio Codec` | Output format dialog: codec (AAC / AC-3 / MP3 / Opus), sample rate, bitrate. |
| `⏹ Stop` | Stops playback and snaps the playhead back to the marker. |

---

## 💻 CLI Usage

Process single movies or entire folders/series directly from the terminal:

```bash
# Process a single movie with default settings
python app_cli.py -i "path/to/movie.mp4"

# Process an entire folder with AI vocal denoise and STFT background cleanup
python app_cli.py -i "E:/Movies/" --bg_vol 0.20 --lufs -14.7 --dehum --denoise "AI DPDFNet-HR (Uncapped - Deep)" --background_filter "Hybrid Clean 2 (STFT)"
```

### CLI Parameters:
- `--input`, `-i`: Path to the video file or folder.
- `--bg_vol`: Background volume ratio (range `0.0` to `1.0`, default: `0.20`).
- `--lufs`: Target EBU R128 loudness in LUFS (default: `-16.0`).
- `--compressor`: Dialogue compressor parameters `th:ratio:attack:release:knee` (default: `-25:4:0.2:500:8`).
- `--dehum`: Enable the multi-notch 50–400 Hz de-hum filter.
- `--declick`: Enable Pre-MDX AR-24 Safe optical-film de-clicker before stem separation.
- `--denoise [MODE]`: Vocal de-noise mode (default: `Off`). Pass `--denoise` alone for `Medium DSP (10 dB)`, or pass an AI/DSP mode name such as `"AI DPDFNet-HR (Uncapped - Deep)"`, `"AI DPDFNet-HR (Bidirectional - Zero Tail)"`, or `"AI GTCRN (Complex STFT)"`.
- `--soft_expander`: Enable the soft downward expander on dialogue pauses.
- `--background_filter`: Background stem filter (`Off`, `Cinema Bandpass`, `Gentle Expander`, `Spectral Subtraction`, `Hybrid Clean 1 (FFmpeg)`, `Hybrid Clean 2 (STFT)`, `Muted (0%)`; default: `Off`).
- `--mix_mode`: Mix mastering mode (`Off (Standard)`, `FLOAT + Gate (Loudnorm)`, `FLOAT + Gate + Cap (+28 dB)`; default: `Off (Standard)`).
- `--audio_codec`: Output audio codec (`AAC`, `AC-3`, `MP3`, `Opus`; default: `AAC`).
- `--audio_bitrate`: Output audio bitrate (e.g. `192k`, `512k`; default per codec).
- `--sample_rate`: Output sample rate in Hz (`48000`, `44100`, `32000`, `96000`; default: `48000`).
- `--no_original`: Do not include the original audio track in the output file.
- `--model`: Path to the ONNX separation model (default: `models/UVR-MDX-NET-Inst_HQ_3.onnx`).

---

## 🧠 Model Weights

The application ships with three ONNX models in `models/` (~74 MB total):

| Model | Size | Purpose | Source & License |
| --- | --- | --- | --- |
| `UVR-MDX-NET-Inst_HQ_3.onnx` | 63.7 MB | MDX-Net stem separation (dialogue / background) | Ultimate Vocal Remover (`Anjok07` / `TRvlvr/model_repo`) — MIT code & community weights |
| `dpdfnet2_48khz_hr.onnx` | 10.1 MB | AI speech denoiser (Ceva DPDFNet-HR, 48 kHz) | `Ceva-DSP/DPDFNet` via `k2-fsa/sherpa-onnx` ONNX export — Apache-2.0 / MIT |
| `gtcrn_simple.onnx` | 0.5 MB | AI speech denoiser (GTCRN, complex STFT) | `Xiaobin-Rong/gtcrn` via `k2-fsa/sherpa-onnx` ONNX export — MIT |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full upstream attribution and license details.

---

## 📄 License & Third-Party Notices

This project's source code is distributed under the [MIT License](LICENSE) (`Copyright (c) 2026 TheMiniatureGamer`). Feel free to modify and share!

Bundled model weights and external dependencies remain subject to their respective original licenses (details in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)):
- **ONNX Runtime / DirectML** (`microsoft/onnxruntime`) — MIT License.
- **sherpa-onnx** (`k2-fsa/sherpa-onnx`) — Apache License 2.0.
- **CustomTkinter** (`TomSchimansky/CustomTkinter`) — MIT License.
- **Pillow** (`python-pillow/Pillow`) — MIT-CMU License.
- **NumPy / SciPy / SoundFile** — BSD-3-Clause License.
- **FFmpeg** & **VLC / libVLC** — LGPL / GPL (invoked as external runtime tools, not statically linked in this repository).
