"""Perceptual hashing (pHash, dHash, aHash) and SQLite near-duplicate lookup."""

from __future__ import annotations

from dataclasses import dataclass

import imagehash

from core.loader import LoadedImage
from core.models import DuplicateMatch, SignalResult
from database.history import HistoryStore

NEAR_DUPLICATE_THRESHOLD = 10


@dataclass(slots=True)
class HashingResult:
    """Computed perceptual hashes, matched history entries, and signal summary."""

    signal: SignalResult
    hashes: dict[str, str]
    duplicate_matches: list[DuplicateMatch]


def compute_hashes(loaded: LoadedImage) -> dict[str, str]:
    """Compute hex pHash, dHash, and aHash for the working RGB image."""
    img = loaded.working_image
    return {
        "phash": str(imagehash.phash(img)),
        "dhash": str(imagehash.dhash(img)),
        "ahash": str(imagehash.average_hash(img)),
    }


def analyze_hashing(
    loaded: LoadedImage,
    history_store: HistoryStore,
    threshold: int = NEAR_DUPLICATE_THRESHOLD,
) -> HashingResult:
    """Compute perceptual hashes and compare Hamming distance against SQLite history."""
    limitations: list[str] = [
        "Perceptual hashes match against images previously analyzed in this local MIRROR database, not external web archives.",
        "Near-duplicate matches indicate visual similarity (re-saves, crops, or re-uploads), not whether the original or variant is authentic.",
    ]

    hashes = compute_hashes(loaded)
    cur_p = imagehash.hex_to_hash(hashes["phash"])
    cur_d = imagehash.hex_to_hash(hashes["dhash"])
    cur_a = imagehash.hex_to_hash(hashes["ahash"])

    prior_records = history_store.get_all_records()
    matches: list[DuplicateMatch] = []

    for rec in prior_records:
        try:
            p_dist = int(cur_p - imagehash.hex_to_hash(rec.phash))
            d_dist = int(cur_d - imagehash.hex_to_hash(rec.dhash))
            a_dist = int(cur_a - imagehash.hex_to_hash(rec.ahash))
        except Exception:
            continue

        min_dist = min(p_dist, d_dist, a_dist)
        is_exact_sha = rec.sha256 == loaded.sha256
        if is_exact_sha or min_dist <= threshold:
            matches.append(
                DuplicateMatch(
                    record_id=rec.id,
                    filename=rec.filename,
                    sha256=rec.sha256,
                    analyzed_at=rec.analyzed_at,
                    evidence_level=rec.evidence_level,
                    match_type="exact_sha256" if is_exact_sha else "perceptual_near_duplicate",
                    phash_distance=p_dist,
                    dhash_distance=d_dist,
                    ahash_distance=a_dist,
                    min_distance=min_dist,
                )
            )

    matches.sort(key=lambda m: (0 if m.match_type == "exact_sha256" else 1, m.min_distance, -m.record_id))

    exact_count = sum(1 for m in matches if m.match_type == "exact_sha256")
    near_count = sum(1 for m in matches if m.match_type == "perceptual_near_duplicate")

    if near_count > 0:
        closest = min(m.min_distance for m in matches if m.match_type == "perceptual_near_duplicate")
        score = 0.45 if closest <= 4 else 0.30
        status = "caution"
        summary = (
            f"Found {near_count} perceptual near-duplicate(s) with different SHA-256 in local history "
            f"(closest Hamming distance: {closest})."
        )
    elif exact_count > 0:
        score = 0.05
        status = "normal"
        summary = f"Exact SHA-256 match found in local history ({exact_count} prior analysis entry)."
    else:
        score = 0.05
        status = "normal"
        summary = "No exact or perceptual near-duplicates found in local analysis history."

    findings = [
        f"Computed hashes — pHash: {hashes['phash']}, dHash: {hashes['dhash']}, aHash: {hashes['ahash']}.",
        f"Compared against {len(prior_records)} historical record(s) with Hamming threshold <= {threshold}.",
    ]
    if near_count > 0:
        findings.append(
            "Perceptually similar image(s) with differing cryptographic hashes suggest a re-compressed, resized, cropped, or modified variant."
        )
    elif exact_count > 0:
        findings.append("Identical byte-for-byte file was previously analyzed.")

    signal = SignalResult(
        name="Perceptual Hash & History Matching",
        category="Provenance & Deduplication",
        status=status,
        score=round(score, 3),
        weight=0.10,
        summary=summary,
        findings=findings,
        limitations=limitations,
        metrics={
            "phash": hashes["phash"],
            "dhash": hashes["dhash"],
            "ahash": hashes["ahash"],
            "history_records_checked": len(prior_records),
            "exact_matches": exact_count,
            "near_duplicate_matches": near_count,
            "threshold": threshold,
        },
    )
    return HashingResult(signal=signal, hashes=hashes, duplicate_matches=matches)
