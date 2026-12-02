"""ORB keypoint self-matching analyzer for copy-move clone detection."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from core.loader import LoadedImage
from core.models import SignalResult
from core.runtime import RuntimeProfile


@dataclass(slots=True)
class CloningResult:
    """Copy-move analysis result with optional match visualization overlay."""

    signal: SignalResult
    overlay_rgb: np.ndarray | None = None


def analyze_cloning(
    loaded: LoadedImage,
    profile: RuntimeProfile | None = None,
    orb_features: int | None = None,
) -> CloningResult:
    """Detect copy-move cloned patches via ORB keypoint self-matching and shift clustering."""
    max_features = orb_features if orb_features is not None else (profile.orb_features if profile is not None else 800)
    limitations: list[str] = [
        "Repetitive natural or architectural textures (brick walls, window grids, tiles, foliage) can trigger false-positive self-matches.",
        "Smooth, blurred, or heavily rotated/scaled cloned regions may yield too few ORB keypoints to detect.",
    ]

    gray = cv2.cvtColor(loaded.working_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    min_spatial_dist = max(24.0, 0.05 * min(w, h))

    orb = cv2.ORB_create(nfeatures=max_features, fastThreshold=12)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    keypoint_count = len(keypoints) if keypoints is not None else 0

    if descriptors is None or keypoint_count < 10:
        signal = SignalResult(
            name="Copy-Move Clone Detection (ORB)",
            category="Keypoint Geometry",
            status="normal",
            score=0.05,
            weight=0.18,
            summary="Insufficient high-contrast keypoints to identify cloned patches.",
            findings=[
                f"Extracted {keypoint_count} ORB keypoint(s); at least 10 are required for self-match clustering."
            ],
            limitations=limitations,
            metrics={
                "keypoints": keypoint_count,
                "orb_max_features": max_features,
                "distant_matches": 0,
                "largest_shift_cluster": 0,
                "significant_clusters": 0,
            },
        )
        return CloningResult(signal=signal, overlay_rgb=None)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    k = min(6, len(descriptors))
    knn_matches = matcher.knnMatch(descriptors, descriptors, k=k)

    candidate_pairs: list[tuple[int, int, float, tuple[int, int]]] = []
    seen_pairs: set[tuple[int, int]] = set()

    for query_idx, match_list in enumerate(knn_matches):
        x1, y1 = keypoints[query_idx].pt
        for match in match_list:
            train_idx = match.trainIdx
            if train_idx == query_idx or match.distance > 32:
                continue

            pair = (min(query_idx, train_idx), max(query_idx, train_idx))
            if pair in seen_pairs:
                continue

            x2, y2 = keypoints[train_idx].pt
            spatial_dist = math.hypot(x2 - x1, y2 - y1)
            if spatial_dist < min_spatial_dist:
                continue

            seen_pairs.add(pair)
            # Canonicalize shift orientation so A->B and B->A fall into the same bin.
            dx = x2 - x1
            dy = y2 - y1
            if dx < 0 or (dx == 0 and dy < 0):
                dx, dy = -dx, -dy
            shift_bin = (int(round(dx / 16.0)), int(round(dy / 16.0)))
            candidate_pairs.append((pair[0], pair[1], float(match.distance), shift_bin))
            break  # Keep at most one strongest distant match per query keypoint.

    bin_counts = Counter(item[3] for item in candidate_pairs)
    largest_cluster = max(bin_counts.values(), default=0)
    significant_clusters = sum(1 for count in bin_counts.values() if count >= 4)
    total_distant_matches = len(candidate_pairs)

    cluster_score = np.clip((largest_cluster - 2) / 8.0, 0.0, 1.0)
    volume_score = np.clip((total_distant_matches - 4) / 20.0, 0.0, 1.0)
    score = float(np.clip(0.75 * cluster_score + 0.25 * volume_score, 0.0, 1.0))

    if largest_cluster >= 7 or (largest_cluster >= 5 and significant_clusters >= 1):
        status = "anomaly"
        summary = "Coherent cluster of distant identical ORB keypoints detected (consistent with copy-move cloning)."
    elif largest_cluster >= 4 or total_distant_matches >= 12:
        status = "caution"
        summary = "Moderate distant ORB keypoint similarity observed; check for repetitive scene textures."
    else:
        status = "normal"
        summary = "No coherent copy-move keypoint displacement clusters detected."

    findings = [
        f"Evaluated {keypoint_count} ORB keypoints; found {total_distant_matches} distant descriptor match(es) (min separation {min_spatial_dist:.0f}px).",
        f"Largest coherent displacement cluster: {largest_cluster} match pair(s); clusters with >=4 pairs: {significant_clusters}.",
    ]

    overlay_rgb: np.ndarray | None = None
    if largest_cluster >= 4 and candidate_pairs:
        grouped: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for i, j, _dist, sbin in candidate_pairs:
            grouped[sbin].append((i, j))

        overlay_rgb = loaded.working_rgb.copy()
        top_bins = {sbin for sbin, count in bin_counts.most_common(3) if count >= 4}
        for sbin in top_bins:
            for i, j in grouped[sbin]:
                pt1 = (int(round(keypoints[i].pt[0])), int(round(keypoints[i].pt[1])))
                pt2 = (int(round(keypoints[j].pt[0])), int(round(keypoints[j].pt[1])))
                cv2.line(overlay_rgb, pt1, pt2, (56, 189, 248), 2, lineType=cv2.LINE_AA)
                cv2.circle(overlay_rgb, pt1, 4, (248, 113, 113), -1)
                cv2.circle(overlay_rgb, pt2, 4, (248, 113, 113), -1)

    signal = SignalResult(
        name="Copy-Move Clone Detection (ORB)",
        category="Keypoint Geometry",
        status=status,
        score=round(score, 3),
        weight=0.18,
        summary=summary,
        findings=findings,
        limitations=limitations,
        metrics={
            "keypoints": keypoint_count,
            "orb_max_features": max_features,
            "distant_matches": total_distant_matches,
            "largest_shift_cluster": largest_cluster,
            "significant_clusters": significant_clusters,
            "min_spatial_distance_px": round(min_spatial_dist, 1),
        },
    )
    return CloningResult(signal=signal, overlay_rgb=overlay_rgb)
