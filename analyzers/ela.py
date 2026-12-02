"""Error Level Analysis (ELA) analyzer for JPEG compression consistency."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.loader import LoadedImage
from core.models import SignalResult
from core.runtime import RuntimeProfile

ELA_MAX_ORIGINAL_PIXELS = 12_000_000  # ~36 MB RGB buffer cap for 4 GB RAM safety
ELA_RESAVE_QUALITY = 90


@dataclass(slots=True)
class ELAResult:
    """Output of Error Level Analysis including signal summary and optional heatmap."""

    signal: SignalResult
    heatmap_rgb: np.ndarray | None
    scale_factor: float | None = None


def analyze_ela(
    loaded: LoadedImage,
    quality: int = ELA_RESAVE_QUALITY,
    profile: RuntimeProfile | None = None,
) -> ELAResult:
    """Run JPEG Error Level Analysis by re-saving at quality 90 and measuring grid variance."""
    grid_size = profile.grid_size if profile is not None else 8
    max_orig_pixels = profile.ela_max_pixels if profile is not None else ELA_MAX_ORIGINAL_PIXELS
    limitations: list[str] = [
        "ELA measures JPEG re-compression error differentials, not semantic truth; high-contrast edges and sharp text naturally glow brighter.",
        "Multiple social-media re-compressions homogenize error levels and can mask older edits.",
    ]

    if loaded.original_format != "JPEG":
        limitations.insert(
            0,
            f"Input format is {loaded.original_format}, not JPEG. Single-pass JPEG ELA cannot reliably distinguish edits on lossless PNG or WEBP re-encodes.",
        )
        signal = SignalResult(
            name="Error Level Analysis (ELA)",
            category="Compression Forensics",
            status="unavailable",
            score=0.0,
            weight=0.0,
            summary=f"ELA skipped/unavailable for {loaded.original_format} input; applicable to JPEG images only.",
            findings=[
                f"Detected {loaded.original_format} container; JPEG quantization grid analysis is not applicable."
            ],
            limitations=limitations,
            metrics={"applicable": False, "format": loaded.original_format},
        )
        return ELAResult(signal=signal, heatmap_rgb=None)

    used_working_copy = False
    orig_pixels = loaded.original_width * loaded.original_height
    if orig_pixels <= max_orig_pixels:
        with Image.open(io.BytesIO(loaded.original_bytes)) as decoded:
            transposed = ImageOps.exif_transpose(decoded)
            source_img = transposed.convert("RGB") if transposed.mode != "RGB" else transposed.copy()
    else:
        source_img = loaded.working_image
        used_working_copy = True
        max_mp = max_orig_pixels / 1_000_000
        limitations.append(
            f"Image exceeded {max_mp:.0f} MP profile cap; ELA ran on the {loaded.working_width}x{loaded.working_height} working copy rather than raw DCT blocks."
        )

    try:
        resave_buf = io.BytesIO()
        source_img.save(resave_buf, format="JPEG", quality=quality)
        resave_buf.seek(0)
        with Image.open(resave_buf) as resaved_img:
            resaved_rgb = np.asarray(resaved_img.convert("RGB"), dtype=np.int16)
        orig_rgb = np.asarray(source_img, dtype=np.int16)
    finally:
        if not used_working_copy:
            source_img.close()

    diff_rgb = np.abs(orig_rgb - resaved_rgb).astype(np.float32)
    diff_gray = diff_rgb.mean(axis=2)

    mean_error = float(diff_gray.mean())
    p99_error = float(np.percentile(diff_gray, 99.0))
    scale_factor = float(np.clip(220.0 / max(p99_error, 10.0), 6.0, 22.0))

    # Build RGB heatmap resized to match the UI working copy dimensions.
    amplified = np.clip(diff_gray * scale_factor, 0.0, 255.0).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(amplified, cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    if (heatmap_rgb.shape[1], heatmap_rgb.shape[0]) != (loaded.working_width, loaded.working_height):
        heatmap_rgb = cv2.resize(
            heatmap_rgb,
            (loaded.working_width, loaded.working_height),
            interpolation=cv2.INTER_AREA,
        )

    # Evaluate spatial grid variance of mean error levels.
    grid_rows = np.array_split(diff_gray, grid_size, axis=0)
    cell_means = np.array(
        [
            [float(cell.mean()) for cell in np.array_split(row_strip, grid_size, axis=1)]
            for row_strip in grid_rows
        ],
        dtype=np.float32,
    )

    grid_mean = float(cell_means.mean())
    grid_std = float(cell_means.std())
    grid_median = float(np.median(cell_means))
    grid_max = float(cell_means.max())
    grid_cv = grid_std / max(grid_mean, 0.25)
    max_to_median = grid_max / max(grid_median, 0.35)

    # Calibrated scoring: isolated high-residual regions raise suspicion only when clearly uneven.
    cv_component = np.clip((grid_cv - 0.30) / 0.75, 0.0, 1.0)
    spike_component = np.clip((max_to_median - 1.8) / 3.5, 0.0, 1.0)
    score = float(np.clip(0.55 * cv_component + 0.45 * spike_component, 0.0, 1.0))

    if score >= 0.62:
        status = "anomaly"
        summary = f"Marked spatial compression inconsistency across the {grid_size}x{grid_size} ELA grid."
    elif score >= 0.32:
        status = "caution"
        summary = "Moderate localized ELA residual variation; inspect bright regions against scene edges."
    else:
        status = "normal"
        summary = "Compression error levels are relatively uniform across the image grid."

    findings = [
        f"Re-saved JPEG at quality {quality} (amplification {scale_factor:.1f}x); global mean residual is {mean_error:.2f}.",
        f"{grid_size}x{grid_size} grid dispersion: CV={grid_cv:.2f}, max/median cell ratio={max_to_median:.2f} (max cell={grid_max:.2f}, median={grid_median:.2f}).",
    ]
    if status != "normal":
        findings.append(
            "Localized grid cells exhibit elevated error residuals relative to the image median, which can occur around spliced patches or heavily edited areas."
        )

    signal = SignalResult(
        name="Error Level Analysis (ELA)",
        category="Compression Forensics",
        status=status,
        score=round(score, 3),
        weight=0.30,
        summary=summary,
        findings=findings,
        limitations=limitations,
        metrics={
            "applicable": True,
            "grid_size": f"{grid_size}x{grid_size}",
            "resave_quality": quality,
            "scale_factor": round(scale_factor, 2),
            "mean_residual": round(mean_error, 3),
            "grid_std": round(grid_std, 3),
            "grid_cv": round(grid_cv, 3),
            "max_to_median_ratio": round(max_to_median, 3),
            "used_working_copy": used_working_copy,
        },
    )
    return ELAResult(signal=signal, heatmap_rgb=heatmap_rgb, scale_factor=scale_factor)
