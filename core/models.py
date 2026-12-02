"""Pydantic data models for MIRROR forensic analysis reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SignalStatus = Literal["normal", "caution", "anomaly", "unavailable"]
EvidenceLevel = Literal[
    "Low Anomaly Indicators",
    "Moderate Inconsistencies Detected",
    "Elevated Manipulation Signals",
]
MatchType = Literal["exact_sha256", "perceptual_near_duplicate"]


class SignalResult(BaseModel):
    """Structured outcome from a single independent forensic analyzer."""

    name: str
    category: str
    status: SignalStatus
    score: float = Field(ge=0.0, le=1.0, description="Calibrated signal anomaly strength (0-1).")
    weight: float = Field(ge=0.0, le=1.0, description="Contribution weight when active.")
    summary: str
    findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class ImageMetadataSummary(BaseModel):
    """Basic file, dimension, and parsed header summary of the inspected image."""

    filename: str
    format: str
    mime_type: str
    file_size_bytes: int
    sha256: str
    original_width: int
    original_height: int
    working_width: int
    working_height: int
    downsampled: bool
    camera_make: str | None = None
    camera_model: str | None = None
    software: str | None = None
    captured_at: str | None = None
    exif_tag_count: int = 0
    metadata_stripped: bool = False


class DuplicateMatch(BaseModel):
    """Perceptual or exact hash match found in the local SQLite history."""

    record_id: int
    filename: str
    sha256: str
    analyzed_at: str
    evidence_level: str
    match_type: MatchType
    phash_distance: int
    dhash_distance: int
    ahash_distance: int
    min_distance: int


class RuntimeSummary(BaseModel):
    """Hardware profile parameters applied during analysis."""

    tier: Literal["ECO", "BALANCED", "ULTRA"]
    max_working_dim: int
    orb_features: int
    grid_size: int
    total_ram_gb: float
    cpu_count: int
    source: Literal["auto", "manual"]


class ForensicReport(BaseModel):
    """Aggregated multi-signal forensic assessment with explicit caveats."""

    report_id: str
    analyzed_at: str
    image: ImageMetadataSummary
    runtime: RuntimeSummary | None = None
    evidence_level: EvidenceLevel
    composite_index: float = Field(
        ge=0.0,
        le=100.0,
        description="Weighted multi-signal inconsistency index (0-100), not a probability of fakeness.",
    )
    active_signal_count: int
    signals: list[SignalResult] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    duplicate_matches: list[DuplicateMatch] = Field(default_factory=list)
    hashes: dict[str, str] = Field(default_factory=dict)
