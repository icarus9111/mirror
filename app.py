"""MIRROR — Adaptive, responsive dark forensic workbench built with Streamlit."""

from __future__ import annotations

import hashlib
import html

import streamlit as st

from core.engine import ForensicArtifacts, ForensicEngine
from core.loader import ImageValidationError, load_image
from core.models import ForensicReport, SignalResult
from core.runtime import RuntimeProfile, UI_OVERRIDE_LABELS, detect_runtime_profile
from database.history import HistoryStore

st.set_page_config(
    page_title="MIRROR — Forensic Image Workbench",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

WORKBENCH_CSS = """
<style>
    html, body, .stApp {
        background-color: #0B0D10;
        color: #E5E7EB;
        overflow-x: hidden;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    img {
        max-width: 100% !important;
        height: auto !important;
    }
    .mirror-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 1rem;
        border-bottom: 1px solid #1F2633;
        padding-bottom: 0.9rem;
        margin-bottom: 1rem;
    }
    .mirror-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        color: #E5E7EB;
        margin: 0;
    }
    .mirror-accent {
        color: #38BDF8;
    }
    .mirror-subtitle {
        font-size: 0.85rem;
        color: #9CA3AF;
        margin-top: 0.25rem;
        line-height: 1.4;
    }
    .tier-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.34rem 0.7rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        border: 1px solid #263142;
        background-color: #141820;
        color: #E5E7EB;
        white-space: nowrap;
    }
    .tier-eco { border-color: rgba(250, 204, 21, 0.45); color: #FACC15; }
    .tier-balanced { border-color: rgba(56, 189, 248, 0.45); color: #38BDF8; }
    .tier-ultra { border-color: rgba(74, 222, 128, 0.45); color: #4ADE80; }
    .summary-banner {
        background-color: #141820;
        border: 1px solid #1F2633;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.4rem 0 1rem 0;
    }
    .summary-header-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        margin-bottom: 0.45rem;
    }
    .summary-title {
        font-size: 1.25rem;
        font-weight: 700;
        line-height: 1.3;
        margin: 0;
    }
    .summary-takeaway-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #38BDF8;
        font-weight: 600;
        margin-bottom: 0.15rem;
    }
    .summary-takeaway {
        font-size: 0.98rem;
        color: #E5E7EB;
        line-height: 1.45;
        margin: 0;
    }
    .kpi-card {
        background-color: #141820;
        border: 1px solid #1F2633;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #9CA3AF;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.1rem;
        font-weight: 600;
        color: #E5E7EB;
        line-height: 1.3;
        word-break: break-word;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #9CA3AF;
        margin-top: 0.25rem;
        word-break: break-word;
    }
    .badge {
        display: inline-block;
        padding: 0.16rem 0.52rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .badge-normal { background: rgba(34, 197, 94, 0.15); color: #4ADE80; border: 1px solid rgba(74, 222, 128, 0.35); }
    .badge-caution { background: rgba(250, 204, 21, 0.14); color: #FACC15; border: 1px solid rgba(250, 204, 21, 0.35); }
    .badge-anomaly { background: rgba(248, 113, 113, 0.16); color: #F87171; border: 1px solid rgba(248, 113, 113, 0.38); }
    .badge-unavailable { background: rgba(148, 163, 184, 0.14); color: #94A3B8; border: 1px solid rgba(148, 163, 184, 0.3); }
    .caveat-box {
        background-color: #141820;
        border-left: 3px solid #38BDF8;
        border-top: 1px solid #1F2633;
        border-right: 1px solid #1F2633;
        border-bottom: 1px solid #1F2633;
        border-radius: 6px;
        padding: 0.85rem 1.05rem;
        margin: 1rem 0 1.25rem 0;
        font-size: 0.87rem;
        color: #D1D5DB;
    }
    .panel-empty {
        background-color: #141820;
        border: 1px dashed #2A3344;
        border-radius: 8px;
        padding: 2rem 1.2rem;
        text-align: center;
        color: #9CA3AF;
        font-size: 0.9rem;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 0.85rem !important;
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
            padding-bottom: 2rem !important;
        }
        .mirror-header {
            flex-direction: column;
            align-items: flex-start;
            gap: 0.5rem;
            padding-bottom: 0.75rem;
            margin-bottom: 0.8rem;
        }
        .mirror-title {
            font-size: 1.4rem;
            letter-spacing: 0.12em;
        }
        .mirror-subtitle {
            font-size: 0.78rem;
        }
        .summary-banner {
            padding: 0.85rem 0.95rem;
        }
        .summary-title {
            font-size: 1.08rem;
        }
        .summary-takeaway {
            font-size: 0.9rem;
        }
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 0.65rem !important;
        }
        [data-testid="column"] {
            width: 100% !important;
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
        .kpi-card {
            padding: 0.75rem 0.85rem;
        }
        .kpi-value {
            font-size: 1rem;
        }
        .caveat-box {
            font-size: 0.82rem;
            padding: 0.75rem 0.85rem;
        }
        [data-testid="stDataFrame"] {
            max-width: 100%;
            overflow-x: auto;
        }
    }
</style>
"""


def _status_badge(status: str) -> str:
    safe = html.escape(status.upper())
    css_cls = f"badge-{status}" if status in {"normal", "caution", "anomaly", "unavailable"} else "badge-unavailable"
    return f'<span class="badge {css_cls}">{safe}</span>'


def _tier_badge_html(tier: str, source: str, extra: str = "") -> str:
    tier_cls = f"tier-{tier.lower()}" if tier in {"ECO", "BALANCED", "ULTRA"} else "tier-balanced"
    origin = "Auto" if source == "auto" else "Manual"
    suffix = f" · {html.escape(extra)}" if extra else ""
    return (
        f'<span class="tier-badge {tier_cls}">'
        f'HARDWARE TIER: {html.escape(tier)} ({origin}){suffix}'
        f"</span>"
    )


def _level_color(level: str) -> str:
    if level == "Elevated Manipulation Signals":
        return "#F87171"
    if level == "Moderate Inconsistencies Detected":
        return "#FACC15"
    return "#4ADE80"


def _risk_band_and_takeaway(composite_index: float) -> tuple[str, str, str]:
    """Return (band_label, accent_color, plain_english_takeaway) for a composite index."""
    if composite_index < 38.0:
        return (
            "Low",
            "#4ADE80",
            "Looks clean — no strong signs of cutting, pasting, or cloning were found.",
        )
    if composite_index < 55.0:
        return (
            "Moderate",
            "#FACC15",
            "Mixed signals — minor edits, social media compression, or missing camera info detected.",
        )
    return (
        "Elevated",
        "#F87171",
        "High edit signals — multiple checks spotted unusual patterns; inspect carefully.",
    )


def _render_summary_banner(report: ForensicReport, profile: RuntimeProfile) -> None:
    level_color = _level_color(report.evidence_level)
    _band, _band_color, takeaway = _risk_band_and_takeaway(report.composite_index)
    tier = report.runtime.tier if report.runtime else profile.tier
    source = report.runtime.source if report.runtime else profile.source
    badge = _tier_badge_html(tier, source)

    st.markdown(
        f"""
        <div class="summary-banner" style="border-left-color: {level_color};">
            <div class="summary-header-row">
                <div class="summary-title" style="color: {level_color};">{html.escape(report.evidence_level)}</div>
                <div>{badge}</div>
            </div>
            <div class="summary-takeaway-label">Plain Takeaway</div>
            <p class="summary-takeaway">{html.escape(takeaway)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_strip(report: ForensicReport) -> None:
    cols = st.columns(4)
    risk_band, risk_color, _takeaway = _risk_band_and_takeaway(report.composite_index)

    with cols[0]:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Manipulation Risk Score</div>
                <div class="kpi-value" style="color: {risk_color};">{report.composite_index:.1f} / 100 · {risk_band}</div>
                <div class="kpi-sub">Combined multi-check score</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Forensic Checks Run</div>
                <div class="kpi-value">{report.active_signal_count} / {len(report.signals)}</div>
                <div class="kpi-sub">Independent signal checks</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cols[2]:
        img = report.image
        dim_note = "Resized safely for fast analysis" if img.downsampled else "Full resolution analyzed"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Image Details</div>
                <div class="kpi-value">{html.escape(img.format)} · {img.original_width}×{img.original_height}</div>
                <div class="kpi-sub">{html.escape(dim_note)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cols[3]:
        exact = sum(1 for m in report.duplicate_matches if m.match_type == "exact_sha256")
        near = sum(1 for m in report.duplicate_matches if m.match_type == "perceptual_near_duplicate")
        if exact == 0 and near == 0:
            match_value = "First time seen"
            match_sub = "No prior copies in local history"
        else:
            match_value = f"{exact} exact / {near} similar found"
            match_sub = "Matched against prior local scans"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Scan History Match</div>
                <div class="kpi-value">{html.escape(match_value)}</div>
                <div class="kpi-sub">{html.escape(match_sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_technical_telemetry_expander(report: ForensicReport, profile: RuntimeProfile) -> None:
    rt = report.runtime
    tier = rt.tier if rt else profile.tier
    source = rt.source if rt else profile.source
    max_dim = rt.max_working_dim if rt else profile.max_working_dim
    grid = rt.grid_size if rt else profile.grid_size
    orb = rt.orb_features if rt else profile.orb_features
    ram = rt.total_ram_gb if rt else profile.total_ram_gb
    cpus = rt.cpu_count if rt else profile.cpu_count
    img = report.image

    with st.expander("Technical Telemetry & Hardware Profile", expanded=False):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Hardware Execution Profile**")
            st.markdown(
                f"- **Tier:** `{tier}` (`{'Auto-detected' if source == 'auto' else 'Manual override'}`)\n"
                f"- **Host Capacity:** `{ram:.2f} GB RAM` · `{cpus} CPU core(s)`\n"
                f"- **Scan Limits:** `{max_dim}px` max dimension · `{grid}×{grid}` grid · `{orb}` ORB keypoints"
            )
            st.markdown("**Image & Container Telemetry**")
            st.markdown(
                f"- **Original Dimensions:** `{img.original_width}×{img.original_height}` (`{img.file_size_bytes:,} bytes`)\n"
                f"- **Working Copy:** `{img.working_width}×{img.working_height}` (`downsampled={img.downsampled}`)\n"
                f"- **EXIF Tags:** `{img.exif_tag_count}` (`stripped={img.metadata_stripped}`)"
            )
        with col_b:
            st.markdown("**Cryptographic & Perceptual Hashes**")
            st.code(
                f"SHA-256: {img.sha256}\n"
                f"pHash:   {report.hashes.get('phash', 'n/a')}\n"
                f"dHash:   {report.hashes.get('dhash', 'n/a')}\n"
                f"aHash:   {report.hashes.get('ahash', 'n/a')}",
                language="text",
            )


def _render_signal_card(sig: SignalResult) -> None:
    icon_map = {
        "normal": "🟢",
        "caution": "🟡",
        "anomaly": "🔴",
        "unavailable": "⚪",
    }
    icon = icon_map.get(sig.status, "⚪")
    expanded = sig.status in ("caution", "anomaly")
    header = f"{icon} {sig.name} — {sig.summary}"

    with st.expander(header, expanded=expanded):
        top_left, top_right = st.columns([3, 1])
        with top_left:
            st.markdown(
                f"{_status_badge(sig.status)} &nbsp; **Category:** `{sig.category}` &nbsp; "
                f"**Weight:** `{sig.weight:.2f}`",
                unsafe_allow_html=True,
            )
        with top_right:
            st.metric("Signal Score", f"{sig.score:.2f} / 1.00")

        if sig.findings:
            st.markdown("**Observed Findings**")
            for item in sig.findings:
                st.markdown(f"- {item}")

        if sig.limitations:
            st.markdown("**Known Limitations & False-Positive Context**")
            for lim in sig.limitations:
                st.markdown(f"- {lim}")

        if sig.metrics:
            with st.container():
                st.caption("Extracted Telemetry")
                st.json(sig.metrics, expanded=False)


def _get_or_run_analysis(
    file_bytes: bytes,
    filename: str,
    history_store: HistoryStore,
    profile: RuntimeProfile,
) -> tuple[ForensicReport, ForensicArtifacts]:
    cache_key = f"{hashlib.sha256(file_bytes).hexdigest()}:{filename}:{profile.tier}:{profile.source}"
    cached = st.session_state.get("mirror_last_analysis")
    if cached and cached.get("key") == cache_key:
        return cached["report"], cached["artifacts"]

    loaded = load_image(file_bytes, filename=filename, profile=profile)
    engine = ForensicEngine(history_store=history_store, profile=profile)
    report, artifacts = engine.analyze(loaded, profile=profile, save_to_history=True)
    st.session_state["mirror_last_analysis"] = {
        "key": cache_key,
        "report": report,
        "artifacts": artifacts,
    }
    return report, artifacts


def main() -> None:
    st.markdown(WORKBENCH_CSS, unsafe_allow_html=True)

    # Top hardware profile selector (collapsed sidebar stays closed on mobile)
    header_left, header_right = st.columns([2.2, 1.0])
    with header_right:
        selected_mode = st.selectbox(
            "Hardware Profile",
            options=list(UI_OVERRIDE_LABELS.keys()),
            index=0,
            help="Auto-Detect adapts working resolution, grid density, and ORB features to host RAM/CPU.",
        )

    profile = detect_runtime_profile(override=selected_mode)

    with header_left:
        st.markdown(
            f"""
            <div class="mirror-header" style="border-bottom: none; margin-bottom: 0.25rem; padding-bottom: 0.25rem;">
                <div>
                    <h1 class="mirror-title">M<span class="mirror-accent">I</span>RROR</h1>
                    <div class="mirror-subtitle">
                        Adaptive Multi-Signal Image Authenticity Workbench · CPU-Only · Non-Biometric
                    </div>
                </div>
                <div>{_tier_badge_html(profile.tier, profile.source)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    history_store = HistoryStore()

    uploaded = st.file_uploader(
        "Inspect an image file",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
        help="Upload a JPEG, PNG, or WEBP image (max 25 MB) to inspect for editing traces.",
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        try:
            with st.spinner(f"Running 5 independent forensic checks ({profile.tier} mode)..."):
                report, artifacts = _get_or_run_analysis(
                    raw_bytes, uploaded.name, history_store, profile
                )
        except ImageValidationError as exc:
            st.error(f"Validation failed: {exc}")
            return
        except Exception as exc:
            st.error(f"Unexpected analysis error: {exc}")
            return

        _render_summary_banner(report, profile)
        _render_kpi_strip(report)
        _render_technical_telemetry_expander(report, profile)

        st.markdown(
            "<div class='caveat-box'><strong>Forensic Integrity &amp; Limitations:</strong><br>"
            + "<br>".join(f"• {html.escape(c)}" for c in report.caveats)
            + "</div>",
            unsafe_allow_html=True,
        )

        # Side-by-side Original vs ELA Heatmap viewer (stacks vertically on <=768px)
        st.subheader("Visual Forensic Comparison")
        view_left, view_right = st.columns(2)

        with view_left:
            show_clone_overlay = False
            if artifacts.cloning_overlay_rgb is not None:
                show_clone_overlay = st.checkbox(
                    "Overlay detected ORB copy-move match vectors",
                    value=True,
                )
            display_left = (
                artifacts.cloning_overlay_rgb
                if (show_clone_overlay and artifacts.cloning_overlay_rgb is not None)
                else artifacts.working_rgb
            )
            caption_left = (
                f"Working Copy ({report.image.working_width}×{report.image.working_height})"
                + (" + ORB Vectors" if show_clone_overlay else "")
            )
            st.image(display_left, caption=caption_left, use_container_width=True)

        with view_right:
            if artifacts.ela_heatmap_rgb is not None:
                ela_sig = next((s for s in report.signals if "ELA" in s.name), None)
                scale_txt = (
                    f" ({ela_sig.metrics.get('scale_factor', '')}x amplified)"
                    if ela_sig
                    else ""
                )
                st.image(
                    artifacts.ela_heatmap_rgb,
                    caption=f"JPEG Error Level Analysis Heatmap (Q90){scale_txt}",
                    use_container_width=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="panel-empty">
                        <strong>ELA Heatmap Unavailable for {html.escape(report.image.format)}</strong><br><br>
                        Single-pass Error Level Analysis relies on lossy JPEG 8×8 DCT quantization differentials
                        and cannot be reliably applied to {html.escape(report.image.format)} containers.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Signal-by-signal expandable cards
        st.subheader("Signal-by-Signal Forensic Breakdown")
        for sig in report.signals:
            _render_signal_card(sig)

        # Export JSON report
        dl_col, _ = st.columns([1, 3])
        with dl_col:
            st.download_button(
                label="Export Forensic Report (JSON)",
                data=report.model_dump_json(indent=2),
                file_name=f"mirror_report_{report.report_id}.json",
                mime="application/json",
            )

        # Duplicate match section for current image
        if report.duplicate_matches:
            st.subheader("Matched Variants in Local History")
            dup_rows = [
                {
                    "Type": "Exact SHA-256" if m.match_type == "exact_sha256" else "Near-Duplicate",
                    "Filename": m.filename,
                    "Min Hamming": m.min_distance,
                    "pHash / dHash / aHash": f"{m.phash_distance} / {m.dhash_distance} / {m.ahash_distance}",
                    "Prior Assessment": m.evidence_level,
                    "SHA-256": f"{m.sha256[:12]}…",
                    "Analyzed At": m.analyzed_at,
                }
                for m in report.duplicate_matches
            ]
            st.dataframe(dup_rows, use_container_width=True, hide_index=True)

    else:
        st.markdown(
            """
            <div class="panel-empty">
                Drop a <strong>JPEG</strong>, <strong>PNG</strong>, or <strong>WEBP</strong> image above to start a quick authenticity check.<br>
                MIRROR inspects camera metadata, compression patterns, surface noise, cloned patches, and prior scan history locally on your device.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # SQLite analysis history table
    st.subheader("Local SQLite Analysis History")
    hist_records = history_store.get_recent_records(limit=25)
    if hist_records:
        table_rows = [
            {
                "ID": r.id,
                "Filename": r.filename,
                "Format": r.image_format,
                "Assessment": r.evidence_level,
                "Index": round(r.composite_index, 1),
                "pHash": r.phash,
                "SHA-256": f"{r.sha256[:12]}…",
                "Analyzed At": r.analyzed_at,
            }
            for r in hist_records
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)
        if st.button("Clear Local History", type="secondary"):
            history_store.clear()
            st.session_state.pop("mirror_last_analysis", None)
            st.rerun()
    else:
        st.caption("No historical analyses recorded yet in data/mirror.db.")


if __name__ == "__main__":
    main()
