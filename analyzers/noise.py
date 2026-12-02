"""Block-level Laplacian variance analyzer for noise floor and smoothing anomalies."""

from __future__ import annotations

import cv2
import numpy as np

from core.loader import LoadedImage
from core.models import SignalResult
from core.runtime import RuntimeProfile


def analyze_noise(
    loaded: LoadedImage,
    grid_size: int | None = None,
    profile: RuntimeProfile | None = None,
) -> SignalResult:
    """Compute OpenCV Laplacian variance across a profile-scaled grid to spot smoothing or noise shifts."""
    effective_grid = grid_size if grid_size is not None else (profile.grid_size if profile is not None else 8)
    total_blocks = effective_grid * effective_grid
    limitations: list[str] = [
        "Shallow depth-of-field bokeh, clear skies, studio backdrops, and smooth walls naturally produce low Laplacian variance.",
        "Heavy JPEG compression and denoising filters can flatten local noise floors across authentic photographs.",
    ]

    gray = cv2.cvtColor(loaded.working_rgb, cv2.COLOR_RGB2GRAY)

    row_strips = np.array_split(gray, effective_grid, axis=0)
    cell_vars = np.zeros((effective_grid, effective_grid), dtype=np.float64)
    for r, strip in enumerate(row_strips):
        col_cells = np.array_split(strip, effective_grid, axis=1)
        for c, cell in enumerate(col_cells):
            cell_vars[r, c] = float(cv2.Laplacian(cell, cv2.CV_64F).var())

    flat_vars = cell_vars.ravel()
    median_var = float(np.median(flat_vars))
    mean_var = float(np.mean(flat_vars))
    std_var = float(np.std(flat_vars))
    min_var = float(np.min(flat_vars))
    max_var = float(np.max(flat_vars))

    # Measure log-scale dispersion so bright textured scenes aren't overly penalized.
    log_vars = np.log1p(flat_vars)
    log_std = float(np.std(log_vars))
    p90 = float(np.percentile(flat_vars, 90))
    p25 = float(np.percentile(flat_vars, 25))
    p90_to_p25 = p90 / max(p25, 2.0)

    near_zero_blocks = int(np.sum(flat_vars < 5.0))
    near_zero_ratio = near_zero_blocks / float(flat_vars.size)

    # Uniformly flat/synthetic images have tiny max_var; only flag when mixed low/high texture exists.
    if max_var < 12.0:
        score = 0.25
        status = "caution"
        summary = f"Image has a uniformly very low Laplacian variance across all {total_blocks} blocks."
        findings = [
            f"All {effective_grid}x{effective_grid} blocks exhibit minimal high-frequency detail (max variance={max_var:.2f}, median={median_var:.2f}).",
            "Uniformly low variance can indicate heavy denoising, synthetic rendering, or a simple graphic.",
        ]
    else:
        log_component = np.clip((log_std - 0.85) / 1.35, 0.0, 1.0)
        ratio_component = np.clip((np.log1p(p90_to_p25) - 2.1) / 2.6, 0.0, 1.0)
        # Penalize isolated ultra-smooth patches embedded inside an otherwise textured image.
        pocket_bonus = 0.15 if (0.04 <= near_zero_ratio <= 0.45 and median_var > 25.0) else 0.0
        score = float(np.clip(0.55 * log_component + 0.45 * ratio_component + pocket_bonus, 0.0, 1.0))

        if score >= 0.64:
            status = "anomaly"
            summary = f"Sharp noise-floor divergence across {effective_grid}x{effective_grid} blocks (possible inpainting, smoothing, or splicing)."
        elif score >= 0.34:
            status = "caution"
            summary = "Moderate block-to-block Laplacian variance spread; verify against depth-of-field or flat surfaces."
        else:
            status = "normal"
            summary = "Block-level Laplacian noise variance falls within a consistent range."

        findings = [
            f"{effective_grid}x{effective_grid} Laplacian variance: median={median_var:.2f}, mean={mean_var:.2f}, range=[{min_var:.2f}, {max_var:.2f}].",
            f"Log-variance std={log_std:.2f}, P90/P25 ratio={p90_to_p25:.2f}, near-zero blocks (<5.0)={near_zero_blocks}/{total_blocks}.",
        ]
        if pocket_bonus > 0:
            findings.append(
                f"Detected {near_zero_blocks} localized ultra-smooth block(s) inside an otherwise textured scene (median={median_var:.1f})."
            )

    return SignalResult(
        name="Local Noise & Laplacian Variance",
        category="Pixel & Texture Statistics",
        status=status,
        score=round(score, 3),
        weight=0.22,
        summary=summary,
        findings=findings,
        limitations=limitations,
        metrics={
            "grid_size": f"{effective_grid}x{effective_grid}",
            "total_blocks": total_blocks,
            "median_variance": round(median_var, 3),
            "mean_variance": round(mean_var, 3),
            "std_variance": round(std_var, 3),
            "min_variance": round(min_var, 3),
            "max_variance": round(max_var, 3),
            "log_std": round(log_std, 3),
            "p90_to_p25_ratio": round(p90_to_p25, 3),
            "near_zero_blocks": near_zero_blocks,
        },
    )
