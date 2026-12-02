# MIRROR — AI-Powered Image Authenticity Analyzer

MIRROR is a lightweight, CPU-only forensic workbench for inspecting digital images across five independent signal families without deep learning frameworks, GPU acceleration, or biometric tracking.

## Design Principles

1. **Hardware-Adaptive Execution**: Inspects host RAM and CPU via `psutil` (`core/runtime.py`) to select `ECO` (< 6 GB RAM: `1600px`, `8x8` grid, `800` ORB features), `BALANCED` (6–14 GB RAM: `2400px`, `12x12` grid, `1500` ORB features), or `ULTRA` (>= 14 GB RAM: `3200px`, `16x16` grid, `2500` ORB features), with a manual UI override.
2. **Responsive Workbench**: Built for smartphones, tablets, and wide desktop monitors with `@media (max-width: 768px)` stacking rules and collapsed sidebar defaults.
3. **Forensic Integrity**: MIRROR never declares an image `"100% Fake"` or `"Authentic"` from a single indicator. It aggregates multiple independent signals into a calibrated assessment (`Low Anomaly Indicators`, `Moderate Inconsistencies Detected`, or `Elevated Manipulation Signals`) and surfaces explicit limitations alongside every metric.
4. **Privacy by Design**: Zero facial recognition, identity matching, or people-tracking capabilities.

---

## Architecture

```text
mirror/
├── .streamlit/config.toml   # Dark forensic theme (#0B0D10 / #141820 / #E5E7EB / #38BDF8)
├── requirements.txt         # CPU-only dependencies
├── app.py                   # Streamlit forensic workbench UI
├── core/
│   ├── models.py            # Pydantic v2 schemas (SignalResult, ImageMetadataSummary, ForensicReport)
│   ├── loader.py            # JPG/PNG/WEBP validation, SHA-256, preserved bytes, <=1600px working copy
│   └── engine.py            # Orchestrator & calibrated multi-signal aggregation
├── analyzers/
│   ├── metadata.py          # EXIF, PNG chunks, XMP signatures, timestamp & stripping checks
│   ├── ela.py               # JPEG Error Level Analysis (Q90 resave + 8x8 grid dispersion + heatmap)
│   ├── noise.py             # 8x8 block-level OpenCV Laplacian variance
│   ├── cloning.py           # ORB keypoint self-matching + displacement vector clustering
│   └── hashing.py           # pHash, dHash, aHash + SQLite Hamming distance lookup
├── database/
│   └── history.py           # Lightweight SQLite persistence (data/mirror.db)
└── tests/
    └── test_analyzers.py    # Pytest verification suite on synthetic test images
```

---

## Forensic Methodology & Limitations

| Analyzer | Method | Key Limitations |
| --- | --- | --- |
| **Metadata & Provenance** | Parses EXIF IFDs, PNG text chunks, and XMP headers for camera info, timestamps, editing tools, and AI signatures. | Messaging apps (WhatsApp, Instagram, X) routinely strip EXIF from genuine photos; headers can also be forged or removed. |
| **Error Level Analysis (ELA)** | Re-saves JPEG inputs at quality `90` and inspects absolute pixel differentials and 8×8 grid variance. | Applicable to JPEG only (skipped for PNG/WEBP); sharp edges naturally yield brighter residuals; repeated re-saves flatten signal. |
| **Noise & Laplacian Variance** | Computes OpenCV Laplacian variance across an 8×8 spatial grid to detect unnatural smoothing or noise-floor shifts. | Shallow depth-of-field bokeh, clear skies, studio backdrops, and aggressive denoising naturally reduce local variance. |
| **Copy-Move Cloning (ORB)** | Detects ORB keypoints, self-matches with Hamming distance, excludes spatially nearby matches, and clusters `(dx, dy)` shifts. | Repetitive textures (brickwork, tiles, foliage, railings) can produce legitimate distant self-matches. |
| **Perceptual Hashing** | Computes `pHash`, `dHash`, and `aHash` via ImageHash and checks Hamming distance against `data/mirror.db`. | Compares only against previously analyzed local files; similarity does not establish which version is original. |

---

## Setup & Usage

```powershell
cd C:\Python\mirror
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run the Test Suite

```powershell
python -m pytest -v
```

### Launch the Streamlit Workbench

```powershell
streamlit run app.py
```
