"""Multi-signal forensic orchestration and calibrated evidence aggregation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from analyzers.cloning import analyze_cloning
from analyzers.ela import analyze_ela
from analyzers.hashing import analyze_hashing
from analyzers.metadata import analyze_metadata
from analyzers.noise import analyze_noise
from core.loader import LoadedImage
from core.models import (
    EvidenceLevel,
    ForensicReport,
    ImageMetadataSummary,
    RuntimeSummary,
    SignalResult,
)
from core.runtime import RuntimeProfile, detect_runtime_profile
from database.history import HistoryStore


@dataclass(slots=True)
class ForensicArtifacts:
    """Visual artifacts produced during analysis for UI inspection."""

    working_rgb: np.ndarray
    ela_heatmap_rgb: np.ndarray | None
    cloning_overlay_rgb: np.ndarray | None


def calibrate_assessment(signals: list[SignalResult]) -> tuple[EvidenceLevel, float, int]:
    """Compute a calibrated multi-signal inconsistency index without single-indicator overclaiming."""
    active = [s for s in signals if s.status != "unavailable" and s.weight > 0.0]
    if not active:
        return "Low Anomaly Indicators", 0.0, 0

    total_weight = sum(s.weight for s in active)
    weighted_score = sum(s.score * s.weight for s in active) / total_weight
    composite_index = round(float(np.clip(weighted_score * 100.0, 0.0, 100.0)), 1)

    anomaly_count = sum(1 for s in active if s.status == "anomaly")
    caution_count = sum(1 for s in active if s.status == "caution")
    corroborating_signals = anomaly_count + caution_count

    # Require multi-signal corroboration before reporting elevated manipulation signals.
    if composite_index >= 55.0 and corroborating_signals >= 2 and anomaly_count >= 1:
        level: EvidenceLevel = "Elevated Manipulation Signals"
    elif composite_index >= 30.0 or anomaly_count >= 1 or caution_count >= 2:
        level = "Moderate Inconsistencies Detected"
    else:
        level = "Low Anomaly Indicators"

    return level, composite_index, len(active)


def _build_caveats(
    loaded: LoadedImage,
    signals: list[SignalResult],
    profile: RuntimeProfile,
) -> list[str]:
    caveats: list[str] = [
        "MIRROR measures statistical and structural image heuristics; it never declares an image '100% Fake' or 'Authentic'.",
        "Independent signals can disagree: re-saving, cropping, social-media compression, or HDR/computational photography can mimic or obscure edit traces.",
    ]

    if loaded.downsampled:
        caveats.append(
            f"Working copy was downsampled from {loaded.original_width}x{loaded.original_height} to "
            f"{loaded.working_width}x{loaded.working_height} (<={loaded.max_working_dim}px under {profile.tier} profile) to preserve memory stability."
        )

    for sig in signals:
        if sig.status == "unavailable":
            caveats.append(f"{sig.name} was unavailable for this file format ({loaded.original_format}).")
        elif sig.name == "Metadata & Provenance Headers" and sig.metrics.get("metadata_stripped"):
            caveats.append(
                "Missing EXIF metadata is treated as a weak contextual note only, because messaging apps and web exports routinely strip headers."
            )

    return caveats


class ForensicEngine:
    """Runs all 5 independent analyzers and persists perceptual history to SQLite."""

    def __init__(
        self,
        history_store: HistoryStore | None = None,
        profile: RuntimeProfile | None = None,
    ) -> None:
        self.history_store = history_store or HistoryStore()
        self.profile = profile

    def analyze(
        self,
        loaded: LoadedImage,
        *,
        profile: RuntimeProfile | None = None,
        save_to_history: bool = True,
    ) -> tuple[ForensicReport, ForensicArtifacts]:
        """Execute all forensic analyzers and assemble a calibrated ForensicReport."""
        active_profile = profile or self.profile or detect_runtime_profile()

        meta_signal, meta_extract = analyze_metadata(loaded)
        ela_result = analyze_ela(loaded, profile=active_profile)
        noise_signal = analyze_noise(loaded, profile=active_profile)
        cloning_result = analyze_cloning(loaded, profile=active_profile)
        hashing_result = analyze_hashing(loaded, self.history_store)

        signals = [
            meta_signal,
            ela_result.signal,
            noise_signal,
            cloning_result.signal,
            hashing_result.signal,
        ]

        evidence_level, composite_index, active_count = calibrate_assessment(signals)
        caveats = _build_caveats(loaded, signals, active_profile)
        analyzed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        image_summary = ImageMetadataSummary(
            filename=loaded.filename,
            format=loaded.original_format,
            mime_type=loaded.mime_type,
            file_size_bytes=loaded.file_size_bytes,
            sha256=loaded.sha256,
            original_width=loaded.original_width,
            original_height=loaded.original_height,
            working_width=loaded.working_width,
            working_height=loaded.working_height,
            downsampled=loaded.downsampled,
            camera_make=meta_extract.camera_make,
            camera_model=meta_extract.camera_model,
            software=meta_extract.software,
            captured_at=meta_extract.captured_at,
            exif_tag_count=meta_extract.exif_tag_count,
            metadata_stripped=meta_extract.metadata_stripped,
        )

        runtime_summary = RuntimeSummary(
            tier=active_profile.tier,
            max_working_dim=active_profile.max_working_dim,
            orb_features=active_profile.orb_features,
            grid_size=active_profile.grid_size,
            total_ram_gb=active_profile.total_ram_gb,
            cpu_count=active_profile.cpu_count,
            source=active_profile.source,
        )

        report = ForensicReport(
            report_id=uuid.uuid4().hex[:12],
            analyzed_at=analyzed_at,
            image=image_summary,
            runtime=runtime_summary,
            evidence_level=evidence_level,
            composite_index=composite_index,
            active_signal_count=active_count,
            signals=signals,
            caveats=caveats,
            duplicate_matches=hashing_result.duplicate_matches,
            hashes=hashing_result.hashes,
        )

        if save_to_history:
            self.history_store.save_record(
                sha256=loaded.sha256,
                phash=hashing_result.hashes["phash"],
                dhash=hashing_result.hashes["dhash"],
                ahash=hashing_result.hashes["ahash"],
                filename=loaded.filename,
                image_format=loaded.original_format,
                file_size_bytes=loaded.file_size_bytes,
                evidence_level=evidence_level,
                composite_index=composite_index,
                analyzed_at=analyzed_at,
            )

        artifacts = ForensicArtifacts(
            working_rgb=loaded.working_rgb,
            ela_heatmap_rgb=ela_result.heatmap_rgb,
            cloning_overlay_rgb=cloning_result.overlay_rgb,
        )
        return report, artifacts
