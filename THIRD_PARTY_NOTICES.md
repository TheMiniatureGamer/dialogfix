# Third-Party Notices & Model Attributions

This repository's source code is licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 TheMiniatureGamer`).
The bundled ONNX model weights and runtime dependencies listed below remain the property of their respective authors and are distributed under their own licenses.

---

## Bundled ONNX Model Weights (`models/`)

| File | Size | Model | Upstream Source | License / Notes |
| --- | --- | --- | --- | --- |
| `UVR-MDX-NET-Inst_HQ_3.onnx` | 63.7 MB | MDX-Net Instrumental HQ v3 | [Anjok07/ultimatevocalremovergui](https://github.com/Anjok07/ultimatevocalremovergui) · [TRvlvr/model_repo](https://github.com/TRvlvr/model_repo) | UVR codebase is MIT-licensed; pretrained community checkpoint provided via UVR / TRvlvr model repository. |
| `dpdfnet2_48khz_hr.onnx` | 10.1 MB | Ceva DPDFNet-HR (48 kHz speech enhancement) | [Ceva-DSP/DPDFNet](https://github.com/Ceva-DSP/DPDFNet) · ONNX export via [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Upstream model & sherpa-onnx export distributed under permissive open-source licenses (MIT / Apache-2.0). |
| `gtcrn_simple.onnx` | 0.5 MB | GTCRN (Group Temporal Convolutional Recurrent Network) | [Xiaobin-Rong/gtcrn](https://github.com/Xiaobin-Rong/gtcrn) · ONNX export via [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | MIT License. |

---

## Python Packages & External Tools

- **ONNX Runtime / ONNX Runtime DirectML** ([microsoft/onnxruntime](https://github.com/microsoft/onnxruntime)) — MIT License
- **sherpa-onnx** ([k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)) — Apache License 2.0
- **CustomTkinter** ([TomSchimansky/CustomTkinter](https://github.com/TomSchimansky/CustomTkinter)) — MIT License
- **Pillow** ([python-pillow/Pillow](https://github.com/python-pillow/Pillow)) — MIT-CMU License
- **NumPy** & **SciPy** — BSD-3-Clause License
- **python-soundfile** — BSD-3-Clause License (bundles libsndfile under LGPL-2.1)
- **imageio-ffmpeg** — BSD-2-Clause License (optional FFmpeg binary fallback; LGPL / GPL FFmpeg builds)
- **python-vlc** & **VLC / libVLC** — LGPL-2.1+ / GPL (invoked only if VLC 3.x is installed on the host system)
- **FFmpeg / FFprobe** — LGPL / GPL (invoked as external CLI subprocesses)
