"""Pytest verification suite for MIRROR using synthetic test images."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from analyzers.cloning import analyze_cloning
from analyzers.ela import analyze_ela
from analyzers.hashing import analyze_hashing
from analyzers.metadata import analyze_metadata
from analyzers.noise import analyze_noise
from core.engine import ForensicEngine
from core.loader import ImageValidationError, load_image
from core.runtime import detect_runtime_profile, get_profile_for_tier
from database.history import HistoryStore


def _encode_jpeg(arr: np.ndarray, quality: int = 95, exif_bytes: bytes | None = None) -> bytes:
    buf = io.BytesIO()
    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    kwargs: dict[str, object] = {"format": "JPEG", "quality": quality}
    if exif_bytes is not None:
        kwargs["exif"] = exif_bytes
    img.save(buf, **kwargs)
    return buf.getvalue()


def _encode_png(arr: np.ndarray, pnginfo: PngImagePlugin.PngInfo | None = None) -> bytes:
    buf = io.BytesIO()
    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _textured_image(width: int = 640, height: int = 480, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((height, width, 3), 120, dtype=np.int16)
    noise = rng.normal(0, 18, size=(height, width, 3))
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    # Add gentle gradients so image has natural structure across blocks.
    cv2.circle(arr, (width // 3, height // 2), 70, (180, 140, 100), 3)
    cv2.rectangle(arr, (width // 2, 80), (width // 2 + 120, 200), (90, 160, 200), 2)
    return arr


def test_loader_validates_and_downsamples() -> None:
    with pytest.raises(ImageValidationError):
        load_image(b"not an image", filename="bad.jpg")

    large = np.zeros((1000, 2000, 3), dtype=np.uint8)
    png_bytes = _encode_png(large)
    loaded = load_image(png_bytes, filename="wide.png")

    assert loaded.sha256 == hashlib.sha256(png_bytes).hexdigest()
    assert loaded.original_format == "PNG"
    assert loaded.original_width == 2000
    assert loaded.original_height == 1000
    assert loaded.downsampled is True
    assert loaded.working_width == 1600
    assert loaded.working_height == 800
    assert loaded.original_bytes == png_bytes


def test_metadata_extraction_and_stripping_caveats() -> None:
    arr = _textured_image(320, 240)

    # 1. Image with valid EXIF camera metadata
    exif = Image.Exif()
    exif[0x010F] = "Canon"  # Make
    exif[0x0110] = "EOS R6"  # Model
    exif[0x0131] = "Camera Firmware 1.8"  # Software
    exif[0x9003] = "2026:10:12 14:22:10"  # DateTimeOriginal
    jpg_with_exif = _encode_jpeg(arr, exif_bytes=exif.tobytes())
    loaded_exif = load_image(jpg_with_exif, filename="camera.jpg")
    sig_exif, extract = analyze_metadata(loaded_exif)

    assert extract.camera_make == "Canon"
    assert extract.camera_model == "EOS R6"
    assert extract.metadata_stripped is False
    assert sig_exif.status == "normal"

    # 2. PNG with generative-AI chunk
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("parameters", "Prompt: cinematic portrait\nSteps: 30, Model: ComfyUI")
    png_ai = _encode_png(arr, pnginfo=pnginfo)
    loaded_ai = load_image(png_ai, filename="gen.png")
    sig_ai, _ = analyze_metadata(loaded_ai)

    assert sig_ai.status == "anomaly"
    assert sig_ai.score >= 0.8

    # 3. Stripped JPEG
    jpg_stripped = _encode_jpeg(arr)
    loaded_stripped = load_image(jpg_stripped, filename="social.jpg")
    sig_stripped, extract_stripped = analyze_metadata(loaded_stripped)

    assert extract_stripped.metadata_stripped is True
    assert sig_stripped.status == "caution"
    assert any("strip" in lim.lower() for lim in sig_stripped.limitations)


def test_ela_jpeg_and_non_jpeg_handling() -> None:
    # Create a spliced JPEG: save low-quality base, paste a crisp high-contrast Q98 patch, save at Q95
    base = _textured_image(512, 512, seed=7)
    low_q_bytes = _encode_jpeg(base, quality=55)
    with Image.open(io.BytesIO(low_q_bytes)) as im:
        spliced = np.asarray(im.convert("RGB")).copy()

    rng = np.random.default_rng(99)
    patch = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    spliced[64:192, 64:192] = patch
    spliced_bytes = _encode_jpeg(spliced, quality=96)

    loaded_jpg = load_image(spliced_bytes, filename="spliced.jpg")
    ela_jpg = analyze_ela(loaded_jpg)

    assert ela_jpg.heatmap_rgb is not None
    assert ela_jpg.heatmap_rgb.shape == (512, 512, 3)
    assert ela_jpg.signal.status != "unavailable"
    assert ela_jpg.signal.metrics["max_to_median_ratio"] > 1.5

    # Non-JPEG (PNG) must degrade gracefully
    png_bytes = _encode_png(base)
    loaded_png = load_image(png_bytes, filename="lossless.png")
    ela_png = analyze_ela(loaded_png)

    assert ela_png.heatmap_rgb is None
    assert ela_png.signal.status == "unavailable"
    assert ela_png.signal.weight == 0.0
    assert any("PNG" in lim for lim in ela_png.signal.limitations)


def test_noise_variance_detects_inpainted_smoothing() -> None:
    clean = _textured_image(512, 512, seed=11)
    loaded_clean = load_image(_encode_png(clean), filename="clean_noise.png")
    sig_clean = analyze_noise(loaded_clean)

    # Smooth out a 160x160 patch to simulate heavy airbrushing / inpainting
    tampered = clean.copy()
    tampered[64:224, 64:224] = cv2.GaussianBlur(tampered[64:224, 64:224], (31, 31), 12.0)
    loaded_tampered = load_image(_encode_png(tampered), filename="smoothed.png")
    sig_tampered = analyze_noise(loaded_tampered)

    assert sig_tampered.metrics["near_zero_blocks"] > sig_clean.metrics["near_zero_blocks"]
    assert sig_tampered.score > sig_clean.score


def test_cloning_detects_copy_move_patch() -> None:
    rng = np.random.default_rng(123)
    canvas = np.full((480, 640, 3), 128, dtype=np.uint8)

    # Build a rich high-contrast texture patch so ORB generates dense keypoints.
    patch = np.full((120, 120, 3), 128, dtype=np.uint8)
    for _ in range(90):
        x, y = int(rng.integers(8, 112)), int(rng.integers(8, 112))
        r = int(rng.integers(3, 10))
        color = tuple(int(c) for c in rng.integers(20, 240, size=3))
        cv2.circle(patch, (x, y), r, color, -1)

    canvas[40:160, 40:160] = patch
    canvas[260:380, 380:500] = patch  # Cloned patch shifted far away

    loaded = load_image(_encode_png(canvas), filename="cloned.png")
    cloning = analyze_cloning(loaded)

    assert cloning.signal.metrics["largest_shift_cluster"] >= 5
    assert cloning.signal.status in ("caution", "anomaly")
    assert cloning.overlay_rgb is not None


def test_hashing_and_sqlite_duplicate_detection(tmp_path: Path) -> None:
    db_path = tmp_path / "mirror_test.db"
    store = HistoryStore(db_path=db_path)

    img_arr = _textured_image(480, 360, seed=55)
    # Draw distinct shapes so perceptual hashes are structured
    cv2.circle(img_arr, (120, 120), 60, (240, 200, 50), -1)
    cv2.rectangle(img_arr, (260, 140), (420, 300), (40, 180, 240), -1)

    orig_bytes = _encode_jpeg(img_arr, quality=95)
    loaded_orig = load_image(orig_bytes, filename="original.jpg")

    engine = ForensicEngine(history_store=store)
    report1, _ = engine.analyze(loaded_orig, save_to_history=True)
    assert report1.duplicate_matches == []

    # Re-compress at lower quality and slightly resize (different SHA-256, near-identical pHash)
    recompressed_bytes = _encode_jpeg(img_arr, quality=65)
    loaded_variant = load_image(recompressed_bytes, filename="recompressed.jpg")
    assert loaded_variant.sha256 != loaded_orig.sha256

    hash_res = analyze_hashing(loaded_variant, store)
    assert any(m.match_type == "perceptual_near_duplicate" for m in hash_res.duplicate_matches)
    assert hash_res.signal.status == "caution"

    # Exact SHA-256 re-check
    exact_res = analyze_hashing(loaded_orig, store)
    assert any(m.match_type == "exact_sha256" for m in exact_res.duplicate_matches)


def test_engine_calibrated_reporting_never_overclaims(tmp_path: Path) -> None:
    store = HistoryStore(db_path=tmp_path / "engine_test.db")
    engine = ForensicEngine(history_store=store)

    # Clean image with stripped EXIF alone must NOT trigger Elevated Manipulation Signals
    clean_stripped = _encode_jpeg(_textured_image(512, 512, seed=3), quality=92)
    loaded = load_image(clean_stripped, filename="whatsapp_photo.jpg")
    report, artifacts = engine.analyze(loaded, save_to_history=True)

    assert report.evidence_level in {
        "Low Anomaly Indicators",
        "Moderate Inconsistencies Detected",
        "Elevated Manipulation Signals",
    }
    assert report.evidence_level != "Elevated Manipulation Signals"
    assert len(report.signals) == 5
    assert len(report.caveats) >= 2
    assert report.runtime is not None
    assert report.runtime.tier in {"ECO", "BALANCED", "ULTRA"}
    assert artifacts.ela_heatmap_rgb is not None
    assert "100% fake" not in report.evidence_level.lower()


def test_runtime_profile_auto_detection_and_overrides() -> None:
    eco = detect_runtime_profile(total_ram_bytes=4 * (1024**3), cpu_count=2)
    assert eco.tier == "ECO"
    assert eco.max_working_dim == 1600
    assert eco.orb_features == 800
    assert eco.grid_size == 8
    assert eco.source == "auto"

    balanced = detect_runtime_profile(total_ram_bytes=8 * (1024**3), cpu_count=4)
    assert balanced.tier == "BALANCED"
    assert balanced.max_working_dim == 2400
    assert balanced.orb_features == 1500
    assert balanced.grid_size == 12
    assert balanced.source == "auto"

    ultra = detect_runtime_profile(total_ram_bytes=32 * (1024**3), cpu_count=16)
    assert ultra.tier == "ULTRA"
    assert ultra.max_working_dim == 3200
    assert ultra.orb_features == 2500
    assert ultra.grid_size == 16
    assert ultra.source == "auto"

    manual_ultra = detect_runtime_profile(override="Ultra", total_ram_bytes=4 * (1024**3), cpu_count=2)
    assert manual_ultra.tier == "ULTRA"
    assert manual_ultra.source == "manual"
    assert manual_ultra.max_working_dim == 3200


def test_eco_and_ultra_profiles_end_to_end(tmp_path: Path) -> None:
    arr = _textured_image(2000, 1000, seed=77)
    jpg_bytes = _encode_jpeg(arr, quality=92)

    eco = get_profile_for_tier("ECO", total_ram_gb=4.0, cpu_count=2)
    ultra = get_profile_for_tier("ULTRA", total_ram_gb=32.0, cpu_count=16)

    # Under ECO (1600px cap), a 2000x1000 image is downsampled to 1600x800
    loaded_eco = load_image(jpg_bytes, filename="wide_eco.jpg", profile=eco)
    assert loaded_eco.downsampled is True
    assert loaded_eco.working_width == 1600
    assert loaded_eco.working_height == 800

    # Under ULTRA (3200px cap), the same 2000x1000 image stays full-resolution
    loaded_ultra = load_image(jpg_bytes, filename="wide_ultra.jpg", profile=ultra)
    assert loaded_ultra.downsampled is False
    assert loaded_ultra.working_width == 2000
    assert loaded_ultra.working_height == 1000

    store = HistoryStore(db_path=tmp_path / "profiles.db")
    engine = ForensicEngine(history_store=store)

    report_eco, _ = engine.analyze(loaded_eco, profile=eco, save_to_history=False)
    report_ultra, _ = engine.analyze(loaded_ultra, profile=ultra, save_to_history=False)

    assert report_eco.runtime is not None and report_eco.runtime.tier == "ECO"
    assert report_ultra.runtime is not None and report_ultra.runtime.tier == "ULTRA"

    ela_eco = next(s for s in report_eco.signals if "ELA" in s.name)
    ela_ultra = next(s for s in report_ultra.signals if "ELA" in s.name)
    assert ela_eco.metrics["grid_size"] == "8x8"
    assert ela_ultra.metrics["grid_size"] == "16x16"

    noise_eco = next(s for s in report_eco.signals if "Noise" in s.name)
    noise_ultra = next(s for s in report_ultra.signals if "Noise" in s.name)
    assert noise_eco.metrics["grid_size"] == "8x8"
    assert noise_eco.metrics["total_blocks"] == 64
    assert noise_ultra.metrics["grid_size"] == "16x16"
    assert noise_ultra.metrics["total_blocks"] == 256

    clone_eco = next(s for s in report_eco.signals if "Clone" in s.name)
    clone_ultra = next(s for s in report_ultra.signals if "Clone" in s.name)
    assert clone_eco.metrics["orb_max_features"] == 800
    assert clone_ultra.metrics["orb_max_features"] == 2500

