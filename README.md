# TrueSky

**Clean the sky. Keep it true.**

TrueSky is a beginner-friendly astrophotography cleaning and verification app built for the Cosmothon hackathon (organised by Cosmino, Pune). You upload a raw, FITS, or standard night-sky photo; TrueSky removes sensor defects, satellite trails, light-pollution glow, and background grain, then runs an automated **Truth Check** that compares every star against the calibrated photo and flags any faint galaxy or nebula glow that was dimmed, before explaining each change in plain English.

## Results (Cosmothon 2026 organiser data)
| Test | Result |
|---|---|
| Truth Score, 40-photo M51 stack | 99.1 / 100 |
| Stack stars backed by the 40 frames | 558 of 561 (3 flagged) |
| Grain reduction from stacking | ~6× less |
| Tamper test (5 fake + 5 dimmed stars planted) | 10 of 10 caught |
| Single photos: M51 · M31 · Lagoon | 99.2 · 97.7 · 97.6 (one area flagged) |
| GraXpert AI on one M51 photo | kept every star; faint glow dimmed ~1.3% — flagged |

---

## Core Rules

- **Original stays read-only:** Loaded pixel data is never modified; all Truth Check comparisons evaluate real linear data, never stretched previews.
- **No fake data, no LLM guesses:** Every score, coordinate, overlay, and plain-language explanation card is computed directly from deterministic image measurements and templates.
- **Honest verification:** If a star disappears, appears, or changes brightness, or a faint galaxy/nebula halo is dimmed, TrueSky flags the exact coordinates rather than hiding them.

---

## How Each Step Works

### Cleaning Pipeline (`truesky/backend/pipeline/`)

- **Loader (`loader.py`):** Reads FITS, DSLR RAW (linear 16-bit via `rawpy` with `gamma=(1,1)` and `no_auto_bright=True`), TIFF, PNG, and JPEG into a read-only `float32` linear array scaled to `[0, 1]`, keeping RGB color while deriving luminance for analysis.
- **Calibration (`calibrate.py`):** Matches `Master_Bias`, `Master_Dark`, and `Master_Flat` by filename/exposure on raw RGGB Bayer mosaics before debayering, subtracting dark/bias noise and dividing by per-subchannel normalized flats.
- **Hot Pixels (`hot_pixels.py`):** Detects isolated single-pixel sensor spikes (`> 8–9σ` above 3×3 neighborhood while neighbors stay near sky, excluding real `3σ` `npix >= 3` sources) on raw Bayer sub-channels pre-debayer (plus `Master_Dark > 5σ`) and post-debayer, replacing them with local medians.
- **Satellite Trails (`trails.py`):** Extracts long linear streaks (`> 15%` of image diagonal) via Canny edges and `cv2.HoughLinesP`, handles twin trails, fills masked pixels on `uint16` using Telea inpainting plus surrounding sky-matched Gaussian noise, and marks them yellow ("not real data").
- **Background Extraction (`background.py`, `ai_background.py`):** Masks stars and extended galaxy/nebula halos (`1.5σ` segmentation dilated 25 px) before fitting a smooth `photutils.Background2D` sky model (Classic), or runs the optional GraXpert AI model, then balances all RGB channels to a neutral dark sky floor.
- **Star-Safe Denoise (`denoise.py`):** Smooths background grain with mild Non-Local Means while protecting detected stars via a soft `sep` ellipse mask (`2.5×` radius) so stellar flux is preserved.
- **Multi-Frame Stacking (`stack.py`):** Calibrates all subframes on raw Bayer, picks the frame with the most stars as reference, aligns frames with `astroalign`, rejects outliers/trails via tiled iterative sigma clipping with a full PSF-wing segmentation guard, and crops to ≥ 80% coverage.
- **Display Stretch (`stretch.py`):** Computes matched `asinh` screen stretches anchored to each image's own sky `median − 2σ` strictly for visual comparison (never used for checks).

### Truth Check (`truesky/backend/truthcheck/`)

- **Star Audit (`stars.py`, `audit.py`):** Runs `sep.extract` with identical background-subtraction settings (`sep.Background`, box `shape // 16`, `5σ`, `minarea=5`) before and after cleaning, matching stars within `2 px` via `cKDTree` and separately reporting stars under trails and excised single-pixel hot pixels.
- **Residual Check (`residual.py`):** Examines `(before − after − smooth_background)` outside trail/hot-pixel masks at `5 × before_rms` for accidentally removed stars, and smooths with a `15 px` Gaussian (`> 3σ`) to catch faint galaxy/nebula halos reduced by background removal.
- **Stack Confirmation (`stack_audit.py`):** Measures local-sky-subtracted (`bkgann=(8, 14)`) forced aperture photometry at every stacked star position across aligned frames, requiring ≥ 80% frame coverage and `mean_flux > 3 × stderr`.
- **Change Map, Score & Tamper Test (`changemap.py`, `score.py`, `tamper.py`):** Renders color-coded overlays (blue glow, yellow trail, magenta hot pixels, green denoise), computes `score = 100 × kept / (kept + removed + invented) − 5 × residual_stars`, and tests sensitivity by injecting 5 synthetic stars and dimming 5 real stars by 80%.

---

## Installation

### 1. Python Backend (`Python 3.11+`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Frontend (`Node.js 18+`)

```bash
cd truesky/frontend
npm install
```

### 3. Optional AI Background Extraction (GraXpert `3.0.2`)

GraXpert is a separate GPL-3.0 app and is not bundled (nor published as a PyPI `pip` package). TrueSky runs cleanly in **Classic** mode without it; if **AI (GraXpert)** is selected when GraXpert or its model is absent, TrueSky explicitly falls back to Classic and labels the output `"Background: classic method (AI not available)"`.

Download the official release (`3.0.2`, *Umbriel*) from [GitHub Releases](https://github.com/Steffenhir/GraXpert/releases/tag/3.0.2):

- **macOS (Apple Silicon / Intel):** Download `graxpert-macos-arm64.dmg` (or `graxpert-macos-amd64.dmg`), drag `GraXpert.app` into `/Applications/`, and download the Background Extraction AI model (`1.0.1`) once via CLI:
  ```bash
  SSL_CERT_FILE=/etc/ssl/cert.pem /Applications/GraXpert.app/Contents/MacOS/GraXpert \
    -cli -cmd background-extraction -ai_version 1.0.1 /path/to/any.fits
  ```
  Model path: `~/Library/Application Support/GraXpert/bge-ai-models/1.0.1/model.onnx` (`~208 MB`).
- **Windows:** Download `graxpert-windows-amd64.msi`, run the installer, and invoke `GraXpert.exe -cli -cmd background-extraction -ai_version 1.0.1 <file.fits>` once while online to cache the AI model.
- **Linux:** Download `graxpert-linux-amd64.zip`, extract `GraXpert` onto your `PATH` (or set `TRUESKY_GRAXPERT_BIN`), and run once with `-cli -cmd background-extraction -ai_version 1.0.1` to cache `~/.local/share/GraXpert/bge-ai-models/1.0.1/model.onnx`.

*(TrueSky also honors `TRUESKY_GRAXPERT_BIN` and `TRUESKY_GRAXPERT_MODEL` environment overrides.)*

---

## Running TrueSky

### CLI (Single Image)

```bash
# Classic background method (default)
.venv/bin/python -m truesky.clean path/to/light.fits outputs/run1

# GraXpert AI background method
.venv/bin/python -m truesky.clean path/to/light.fits outputs/run1_ai --ai-background
```

### CLI (Multi-frame stacking)

```bash
.venv/bin/python -c "from truesky.backend.pipeline.stack import stack_frames; r = stack_frames('path/to/lights', calibration_dir='path/to/Calibration_frames', output_fits_path='outputs/stacked.fits'); print(r.frames_used, 'frames,', r.noise_improvement_factor, 'x less noise')"
```

### Web App (FastAPI + React)

Start the backend API (`http://127.0.0.1:8001`):

```bash
.venv/bin/uvicorn truesky.backend.app:app --host 127.0.0.1 --port 8001
```

In a second terminal, start the frontend (`http://127.0.0.1:5173`):

```bash
cd truesky/frontend
VITE_API_URL=http://127.0.0.1:8001 npm run dev -- --host 127.0.0.1 --port 5173
```

### Automated Tests

```bash
HOME=/tmp .venv/bin/pytest -v truesky/backend/tests
```

---

## Sample Data

The Cosmothon 2026 dataset is not included. It belongs to the organisers. The sample buttons need it locally; uploads and `sample_inputs/hubble_deep_field.png` work without it.

---

## Known Limitations

- **Single-image trail filling is an estimate:** Satellite trails filled via `cv2.inpaint` + matched sky noise in a single frame cannot recover true stars behind the streak; those pixels stay marked yellow and are excluded from star-preservation counts ("Under satellite trail — cannot verify"). Multi-frame stacking is needed to replace trails with real photons from uncontaminated frames.
- **No external astrometric catalog cross-match in this version:** Truth Check verifies stars against your own original exposure (and across aligned frames in stacking) rather than querying an external catalog such as Gaia DR3.
- **Single-frame AI halo sensitivity:** Neural background models run without calibration context may treat faint, smooth outer galaxy halos in low-SNR single exposures as background sky; TrueSky's extended-signal residual check detects and flags those areas automatically.

---

## License & Credits

- **TrueSky:** MIT License ([LICENSE](LICENSE)) — Copyright (c) 2026 Samarth Nakate.
- **Sample sky image (`hubble_deep_field.png`):** NASA/ESA Hubble Deep Field (public domain).
- **AI background model by GraXpert (GPL-3.0)** — [github.com/Steffenhir/GraXpert](https://github.com/Steffenhir/GraXpert) (GraXpert is a separate GPL-3.0 app and is not bundled).
- Built with `astropy`, `photutils`, `sep`, `astroalign`, `rawpy`, `scikit-image`, `OpenCV`, `FastAPI`, and `React`.
