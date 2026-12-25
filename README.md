# FractalS0ul  
*Fast Reactive Art Creation Tool & Animation Layer*  
*(Fractal is an acronym for **F**lexible **R**eactive **A**rt **C**reation **T**ool **L**ayer)*  

---  

## Overview  

FractalS0ul is a lightweight Python application that generates complex, real‑time 2‑D patterns on the GPU, with CUDA or OpenGL (or, much more slowly, on the CPU).  It blends procedural graphics (Mandala, Perlin‑Noise, Cymatics) with optional neural‑style transfer, low‑frequency oscillators (LFOs), and audio‑reactive modulation.  The resulting visuals can be exported as PNG, short MP4 clips, or full‑track audio‑video movies.  

> The project was originally called **CUDA‑Perlin‑Mandala Studio** and is now released under the name **FractalS0ul**.  

> **Fast Neural Style examples are from the PyTorch Examples repository**  
> <https://github.com/pytorch/examples/tree/main/fast_neural_style>  

---  

## Features  

| Feature | What it gives you |
|---------|-------------------|
| **GPU‑powered rendering** | 1280 × 720 preview at ~30 fps on an RTX 2060 |
| **Procedural scenes** | *Mandala*, *Perlin Noise*, *Cymatics* |
| **Neural style transfer** | 4 pre‑trained models: Mosaic, Candy, Rain Princess, Udnie (examples taken from PyTorch's fast‑neural‑style repo) |
| **LFO modulation** | 4 LFOs (Zoom, Speed, Colour, Style) at 0.1 Hz |
| **Audio reactivity** | Bass → zoom, treble → frequency & colour |
| **Preset carousel** | Save & load 10 favorite presets; auto‑switch on bar boundaries |
| **Export** | PNG snapshots, 5 s / 30 s / 59 s MP4, full‑track audio‑video |
| **Preview window** | Separate canvas, fullscreen toggle |
| **Style comparison** | View all style models side‑by‑side |

---  

## System Requirements  

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 64‑bit, 2 GHz | 4+ cores |
| GPU | none (renders on the CPU, much slower) | NVIDIA RTX 3070 / A100; any GPU with OpenGL 3.3 for the procedural scenes |
| CUDA | 11.8 (with an NVIDIA GPU) | 12.x (if supported) |
| OS | Windows 10+, macOS 11+, Ubuntu 20.04+ | |
| Python | 3.10+ | 3.11 |
| Packages | `torch` (optional with OpenGL, see below), `moderngl`, `imageio`, `imageio‑ffmpeg`, `numpy`, `pillow` (see `requirements.txt`), `tkinter` | |

> **Audio playback** uses the built‑in `winsound` module on Windows and `afplay` on macOS.  On Linux it needs `paplay` (Debian/Ubuntu: `pulseaudio-utils`) or `ffplay` (`ffmpeg`).  Without a player you can still analyze audio and export audio‑video.  

---  

## Installation  

```bash
# 1. Clone the repo
git clone https://github.com/andreikiss/FractalS0ul.git
cd FractalS0ul

# 2. Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
# Linux: tkinter is a separate system package, e.g. on Debian/Ubuntu:
#   sudo apt install python3-tk

# 4. Check whether PyTorch sees a CUDA GPU
python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU, the app will use OpenGL or the CPU')"

# 5. Run the demo
python Mandala_Hz_toimg.py
```

> If step 4 reports no CUDA GPU although you have an NVIDIA GPU, reinstall PyTorch with a CUDA‑enabled wheel that matches your GPU’s driver.  

```bash
pip uninstall torch
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

*(Replace `cu126` with a CUDA version your driver supports; <https://pytorch.org/get-started/locally/> lists the current ones.)*  

**Without an NVIDIA GPU**, the CPU‑only build of PyTorch is a much smaller download:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The app picks the first renderer that works; the status bar shows which one is in use:

1. **CUDA** (PyTorch) renders everything.
2. **OpenGL 3.3+** (AMD, Intel, NVIDIA) renders *Mandala*, *Perlin Noise* and *Cymatics*. The style models still run on the CPU, which is much slower.
3. **CPU** (PyTorch) renders everything, much slower.

> With OpenGL, PyTorch is optional: leave out `torch` when installing the packages, and only the style scenes and *Compare Styles on Scene* are disabled.  

---  

## Usage  

1. **Launch** – `python Mandala_Hz_toimg.py` opens a 1280 × 720 preview window.  
2. **Choose a scene** – click any *Scene* button.  A 1‑second dissolve transition plays.  
3. **Adjust sliders** – tweak Petals, Frequency, Folds, Zoom, Colour, Speed, Style.  
4. **Toggle LFOs** – click the *LFO* button next to a slider; the LED indicates active/inactive.  
5. **Save presets** – use *Save Current to Favorite…* to store a full state. Load a preset by clicking its slot.  
6. **Add audio** – click *Browse Audio File…*, choose a track.  Press *Play* to hear it while the preview reacts.  
7. **Export** – choose export format (monitor / phone / 4K) and, if needed, another export folder with *Change...*, then click *Take Picture*, *Save 5 s*, *Save 30 s*, *Save 59 s*, or *Save Audio Video*.  Video exports show their progress and can be cancelled; a cancelled or failed export leaves no file behind.  
8. **Preview window** – double‑click the preview canvas to toggle fullscreen; *Show Preview* brings it back.  

---  

## Controls  

| Control | Purpose |
|---------|---------|
| **Scene buttons** | Switch between the 3 base engines and 4 style‑augmented variants |
| **Favorite slots** | Store 10 preset configurations; each includes scene, slider values, LFO states & depths |
| **LFO toggle** | Enable/disable 0.1 Hz modulation for a parameter |
| **LFO depth** | % influence (0–100) of the LFO on the base value |
| **Audio sensitivity** | 0–200 % scaling for bass/treble reactivity |
| **Audio influence** | Enable/disable bass‑zoom, treble‑frequency, treble‑colour |
| **Export format** | 1920×1080 (monitor), 1080×1920 (phone), 3840×2160 (4K) |
| **Export folder** | Where exports are saved; *Change...* picks another folder until the app is closed |
| **Take Picture** | Render a single frame at chosen resolution |
| **Record MP4** | Render 5 s / 30 s / 59 s clip |
| **Save Audio Video** | Render a full‑track MP4 with synchronized audio |

---  

## Audio  

* **Analysis** – FFmpeg decodes the track to mono float32, then a short‑time Fourier transform (2048‑point) extracts bass (32–256 Hz) and treble (500–9000 Hz) envelopes.  
* **Playback** – `winsound` on Windows, otherwise the first installed player of `afplay`, `paplay` and `ffplay`.  The GUI allows you to edit BPM (30–300) and preset interval (1–256 bars).  
* **Preset carousel** – During a full‑track export, the program automatically steps through your favorite presets every *N* bars.  

---  

## Export  

| Export type | Resolution | Frame rate | Notes |
|-------------|------------|------------|-------|
| **PNG** | Monitor / Phone / 4K | 1 frame | Snapshot |
| **MP4 (short)** | Monitor / Phone / 4K | 30 fps | 5 s, 30 s, or 59 s |
| **Audio‑video** | Monitor / Phone / 4K | 30 fps | Full track, audio muxed with FFmpeg |

Export files are saved to a `FractalS0ul` folder in your pictures directory (Windows: your *Pictures* folder, also when it is redirected, e.g. to OneDrive; Linux: the XDG pictures directory, e.g. `~/Bilder/FractalS0ul`; otherwise `~/Pictures/FractalS0ul`), created on first export. Use *Change...* next to *Export folder* to pick another folder; the choice is kept until the app is closed. Files get names like  
`fractals0ul_monitor_1920x1080_20240612_153045.png`.  

---  

## Extending the Demo  

| What to add | Where |
|-------------|-------|
| **New procedural engine** | Add to `PROCEDURAL_SCENE_NAMES`; implement logic in `render_engine_tensor` (PyTorch) and as a shader in `opengl_renderer.py` (`SCENE_SHADERS`). |
| **New style model** | Drop the `.pth` file into `fast_neural_style/saved_models/`; add an entry to `STYLE_SCENES`. |
| **New LFO** | Update `LFO_RATE_HZ`/`LFO_PHASES`; UI will auto‑detect. |
| **Custom audio analysis** | Replace `analyze_audio_samples` with your own algorithm. |

---  

## Contributing  

1. Fork the repo.  
2. Create a feature branch (`git checkout -b feature/…`).  
3. Commit your changes and run the demo.  
4. Open a Pull Request.  

All contributions—new engines, styles, UI tweaks, documentation—are welcome!  

---  

## License  

MIT – see [LICENSE](LICENSE).  

The bundled `fast_neural_style/` directory is third-party code under its own license (see [Credits](#credits)).  

---  

## Credits  

### Fast Neural Style (PyTorch Examples)

The `fast_neural_style/` directory is an unmodified copy of the
[fast_neural_style example](https://github.com/pytorch/examples/tree/main/fast_neural_style)
from the [PyTorch Examples](https://github.com/pytorch/examples) repository
(identical to commit [`993a98a`](https://github.com/pytorch/examples/tree/993a98a67a4850d6b2d45cb35a0e9d29332a66c3/fast_neural_style)).
This covers the source code and the example images. The pre-trained models in
`saved_models/` (and `saved_models.zip`) are the ones the example's
`download_saved_models.py` fetches from the PyTorch authors' download link.

* **Copyright:** © 2017, PyTorch contributors
* **License:** BSD 3-Clause, see [fast_neural_style/LICENSE](fast_neural_style/LICENSE).
  It is not covered by FractalS0ul's MIT license.
* **Method:** Johnson, Alahi, Fei-Fei,
  [Perceptual Losses for Real-Time Style Transfer and Super-Resolution](https://arxiv.org/abs/1603.08155) (2016),
  with [Instance Normalization](https://arxiv.org/abs/1607.08022) by Ulyanov, Vedaldi, Lempitsky (2016).

---