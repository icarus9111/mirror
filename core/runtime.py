"""Hardware inspection and adaptive runtime profile selection for MIRROR."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import psutil

RuntimeTier = Literal["ECO", "BALANCED", "ULTRA"]
ProfileSource = Literal["auto", "manual"]

TIER_THRESHOLDS_GB = {
    "eco_max": 6.0,
    "balanced_max": 14.0,
}

PROFILE_PRESETS: dict[RuntimeTier, dict[str, int]] = {
    "ECO": {
        "max_working_dim": 1600,
        "orb_features": 800,
        "grid_size": 8,
        "ela_max_pixels": 12_000_000,
    },
    "BALANCED": {
        "max_working_dim": 2400,
        "orb_features": 1500,
        "grid_size": 12,
        "ela_max_pixels": 20_000_000,
    },
    "ULTRA": {
        "max_working_dim": 3200,
        "orb_features": 2500,
        "grid_size": 16,
        "ela_max_pixels": 36_000_000,
    },
}

UI_OVERRIDE_LABELS: dict[str, str | None] = {
    "Auto-Detect Hardware": None,
    "Eco": "ECO",
    "Balanced": "BALANCED",
    "Ultra": "ULTRA",
}


@dataclass(frozen=True, slots=True)
class RuntimeProfile:
    """Hardware-calibrated resource limits for image loading and forensic analyzers."""

    tier: RuntimeTier
    max_working_dim: int
    orb_features: int
    grid_size: int
    ela_max_pixels: int
    total_ram_gb: float
    cpu_count: int
    source: ProfileSource = "auto"

    @property
    def label(self) -> str:
        origin = "Auto" if self.source == "auto" else "Manual"
        return f"{self.tier} ({origin})"


def get_profile_for_tier(
    tier: RuntimeTier,
    *,
    total_ram_gb: float = 0.0,
    cpu_count: int = 1,
    source: ProfileSource = "manual",
) -> RuntimeProfile:
    """Build a RuntimeProfile from a named preset tier."""
    preset = PROFILE_PRESETS[tier]
    return RuntimeProfile(
        tier=tier,
        max_working_dim=preset["max_working_dim"],
        orb_features=preset["orb_features"],
        grid_size=preset["grid_size"],
        ela_max_pixels=preset["ela_max_pixels"],
        total_ram_gb=round(total_ram_gb, 2),
        cpu_count=max(1, int(cpu_count)),
        source=source,
    )


def detect_runtime_profile(
    override: str | None = None,
    *,
    total_ram_bytes: int | None = None,
    cpu_count: int | None = None,
) -> RuntimeProfile:
    """Inspect host RAM/CPU and return an ECO, BALANCED, or ULTRA RuntimeProfile."""
    raw_ram = int(total_ram_bytes) if total_ram_bytes is not None else int(psutil.virtual_memory().total)
    total_ram_gb = raw_ram / float(1024**3)
    detected_cpus = int(cpu_count) if cpu_count is not None else (os.cpu_count() or 1)

    normalized = (override or "").strip()
    mapped = UI_OVERRIDE_LABELS.get(normalized, normalized.upper() if normalized else None)
    if mapped in PROFILE_PRESETS:
        return get_profile_for_tier(
            mapped,  # type: ignore[arg-type]
            total_ram_gb=total_ram_gb,
            cpu_count=detected_cpus,
            source="manual",
        )

    if total_ram_gb < TIER_THRESHOLDS_GB["eco_max"]:
        tier: RuntimeTier = "ECO"
    elif total_ram_gb < TIER_THRESHOLDS_GB["balanced_max"]:
        tier = "BALANCED"
    else:
        tier = "ULTRA"

    return get_profile_for_tier(
        tier,
        total_ram_gb=total_ram_gb,
        cpu_count=detected_cpus,
        source="auto",
    )
