"""EXIF, PNG chunk, and XMP metadata forensics analyzer."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from PIL import ExifTags, Image

from core.loader import LoadedImage
from core.models import SignalResult

AI_SIGNATURES: tuple[str, ...] = (
    "stable diffusion",
    "automatic1111",
    "comfyui",
    "midjourney",
    "dall-e",
    "dall·e",
    "adobe firefly",
    "firefly",
    "imagen",
    "novelai",
    "invokeai",
    "leonardo.ai",
    "ideogram",
    "flux",
    "trainedalgorithmicmedia",
    "digitalcapture",
)

EDITING_SIGNATURES: tuple[str, ...] = (
    "photoshop",
    "lightroom",
    "gimp",
    "snapseed",
    "picsart",
    "canva",
    "pixelmator",
    "affinity photo",
    "capture one",
    "darktable",
    "rawtherapee",
    "paint.net",
    "krita",
    "pillow",
    "lavf",
    "ffmpeg",
)

EXIF_IFD_CODE = 0x8769


@dataclass(slots=True)
class MetadataExtract:
    """Normalized metadata fields extracted for both reporting and signal scoring."""

    camera_make: str | None
    camera_model: str | None
    software: str | None
    captured_at: str | None
    exif_tag_count: int
    metadata_stripped: bool


def _clean_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip("\x00 ").strip()
    return str(value).strip("\x00 ").strip()


def _parse_exif_datetime(raw: str | None) -> datetime | None:
    if not raw:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(raw[:19], fmt)
        except ValueError:
            continue
    return None


def _extract_xmp_snippet(raw_bytes: bytes) -> str:
    # Scan only bounded header/XMP blocks to stay fast and low-RAM.
    head = raw_bytes[:512_000]
    match = re.search(rb"<x:xmpmeta.*?</x:xmpmeta>", head, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(0).decode("utf-8", errors="replace")
    return ""


def analyze_metadata(loaded: LoadedImage) -> tuple[SignalResult, MetadataExtract]:
    """Inspect EXIF, PNG text chunks, and XMP headers for provenance clues and stripping."""
    findings: list[str] = []
    limitations: list[str] = [
        "Social media platforms (WhatsApp, Instagram, X, Facebook) and screenshot tools routinely strip EXIF metadata from authentic photos.",
        "Metadata fields can be edited, forged, or removed with trivial command-line tools; absence or presence of tags alone never proves authenticity or manipulation.",
    ]

    tags: dict[str, str] = {}
    text_chunks: dict[str, str] = {}

    with Image.open(io.BytesIO(loaded.original_bytes)) as img:
        exif = img.getexif()
        for tag_id, value in exif.items():
            tag_name = str(ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}"))
            tags[tag_name] = _clean_text(value)

        try:
            exif_ifd = exif.get_ifd(EXIF_IFD_CODE)
            for tag_id, value in exif_ifd.items():
                tag_name = str(ExifTags.TAGS.get(tag_id, f"ExifTag_{tag_id}"))
                tags[tag_name] = _clean_text(value)
        except Exception:
            pass

        for key, value in img.info.items():
            if key in ("icc_profile", "exif"):
                continue
            cleaned = _clean_text(value)
            if cleaned:
                text_chunks[str(key)] = cleaned[:1000]

    xmp_text = _extract_xmp_snippet(loaded.original_bytes)

    camera_make = tags.get("Make") or None
    camera_model = tags.get("Model") or None
    software = tags.get("Software") or tags.get("ProcessingSoftware") or text_chunks.get("Software") or None
    captured_at = tags.get("DateTimeOriginal") or tags.get("DateTimeDigitized") or tags.get("DateTime") or None
    modify_date = tags.get("DateTime") or None

    exif_tag_count = len(tags)
    metadata_stripped = exif_tag_count == 0 and not xmp_text

    # Combine searchable metadata text for signature matching.
    corpus_parts = [
        software or "",
        tags.get("ImageDescription", ""),
        tags.get("Artist", ""),
        " ".join(f"{k}: {v}" for k, v in text_chunks.items()),
        xmp_text,
    ]
    corpus_lower = " ".join(corpus_parts).lower()

    matched_ai = [sig for sig in AI_SIGNATURES if sig in corpus_lower]
    matched_editors = [sig for sig in EDITING_SIGNATURES if sig in corpus_lower]

    # Check PNG Stable Diffusion / ComfyUI prompt keys directly.
    ai_chunk_keys = {"parameters", "prompt", "workflow", "sd-metadata"}
    found_ai_keys = sorted(k for k in text_chunks if k.lower() in ai_chunk_keys)

    score = 0.05
    status = "normal"

    if matched_ai or found_ai_keys:
        score = 0.85
        status = "anomaly"
        if found_ai_keys:
            findings.append(
                f"Embedded generative-AI parameter chunks detected ({', '.join(found_ai_keys)})."
            )
        if matched_ai:
            findings.append(
                f"Generative-AI software signature(s) found in metadata: {', '.join(sorted(set(matched_ai)))}."
            )
    elif matched_editors:
        score = 0.45
        status = "caution"
        findings.append(
            f"Image editing or re-encoding software signature detected: {', '.join(sorted(set(matched_editors)))}."
        )

    # Timestamp consistency check (modification earlier than capture, or capture vs modify delta).
    dt_orig = _parse_exif_datetime(tags.get("DateTimeOriginal"))
    dt_mod = _parse_exif_datetime(modify_date)
    if dt_orig and dt_mod and dt_mod < dt_orig:
        score = max(score, 0.55)
        if status == "normal":
            status = "caution"
        findings.append(
            f"ModifyDate ({modify_date}) precedes DateTimeOriginal ({tags.get('DateTimeOriginal')})."
        )

    if metadata_stripped:
        score = max(score, 0.25)
        if status == "normal":
            status = "caution"
        findings.append(
            f"No EXIF or XMP metadata blocks present in this {loaded.original_format} file (likely stripped or synthesized without EXIF)."
        )
    else:
        camera_desc = " ".join(part for part in (camera_make, camera_model) if part) or "Not specified"
        findings.append(f"Extracted {exif_tag_count} EXIF tag(s); camera device: {camera_desc}.")
        if software and not matched_ai and not matched_editors:
            findings.append(f"Software tag recorded: {software}.")
        if captured_at:
            findings.append(f"Capture timestamp recorded: {captured_at}.")

    if status == "normal":
        summary = "Consistent camera/container metadata with no generative or editing signatures."
    elif status == "caution" and metadata_stripped and not matched_editors:
        summary = "Metadata absent or stripped; inconclusive on its own due to common re-sharing behavior."
    elif status == "caution":
        summary = "Post-processing software or timestamp nuance detected in metadata."
    else:
        summary = "Explicit generative-AI metadata markers detected in file headers."

    extract = MetadataExtract(
        camera_make=camera_make,
        camera_model=camera_model,
        software=software,
        captured_at=captured_at,
        exif_tag_count=exif_tag_count,
        metadata_stripped=metadata_stripped,
    )

    result = SignalResult(
        name="Metadata & Provenance Headers",
        category="Container & EXIF",
        status=status,
        score=round(score, 3),
        weight=0.20,
        summary=summary,
        findings=findings,
        limitations=limitations,
        metrics={
            "exif_tag_count": exif_tag_count,
            "metadata_stripped": metadata_stripped,
            "camera_make": camera_make,
            "camera_model": camera_model,
            "software": software,
            "captured_at": captured_at,
            "ai_signatures": sorted(set(matched_ai)),
            "editor_signatures": sorted(set(matched_editors)),
            "text_chunk_keys": sorted(text_chunks.keys()),
        },
    )
    return result, extract
