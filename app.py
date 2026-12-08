"""Gradio Web Application for ASL Recognition System.

Provides four interactive tabs built with Gradio Blocks:
1. Image Recognition
2. Real-time Webcam (browser streaming + temporal smoothing + Dwell Time)
3. Sentence Builder (per-user session state)
4. About Project
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

from inference import (
    ASLPredictor,
    BONES,
    DEFAULT_MODEL_PATH,
    InferenceResult,
    MediaPipeInitError,
    ModelLoadError,
    get_predictor,
)
from sentence_builder import SentenceBuilder, SentenceUpdateResult

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
EXAMPLES_DIR = ASSETS_DIR / "examples"

CUSTOM_CSS = """
:root {
    --asl-font-sans: "Inter", ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --asl-font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;

    /* Surfaces & Text (Light Mode — WCAG AA verified) */
    --asl-bg-page: #f1f5f9;
    --asl-bg-card: #ffffff;
    --asl-bg-surface: #f8fafc;
    --asl-bg-subtle: #e2e8f0;
    --asl-border: #cbd5e1;
    --asl-border-strong: #94a3b8;
    --asl-text-primary: #0f172a;
    --asl-text-secondary: #334155;
    --asl-text-muted: #475569;

    /* Brand & Header */
    --asl-accent-cyan: #0369a1;
    --asl-accent-indigo: #4338ca;
    --asl-accent-solid: #0369a1;
    --asl-accent-solid-hover: #075985;
    --asl-on-accent: #ffffff;
    --asl-header-bg: linear-gradient(135deg, #f0f9ff 0%, #eef2ff 100%);
    --asl-header-border: #bae6fd;
    --asl-progress-track: #e2e8f0;
    --asl-progress-fill: linear-gradient(90deg, #0284c7, #4f46e5);

    /* Camera Stage (always dark optical frame for crisp video/skeleton contrast) */
    --asl-stage-bg: #0f172a;
    --asl-stage-border: #1e293b;
    --asl-stage-text: #f1f5f9;
    --asl-stage-muted: #cbd5e1;
    --asl-btn-neutral-bg: #e2e8f0;
    --asl-btn-neutral-fg: #0f172a;

    /* Semantic Status Colors */
    --asl-ok-bg: #dcfce7;
    --asl-ok-fg: #166534;
    --asl-ok-border: #86efac;
    --asl-info-bg: #e0f2fe;
    --asl-info-fg: #075985;
    --asl-info-border: #7dd3fc;
    --asl-warn-bg: #fef3c7;
    --asl-warn-fg: #92400e;
    --asl-warn-border: #fcd34d;
    --asl-err-bg: #fee2e2;
    --asl-err-fg: #991b1b;
    --asl-err-border: #fca5a5;
    --asl-idle-bg: #f1f5f9;
    --asl-idle-fg: #334155;
    --asl-idle-border: #cbd5e1;

    /* Scale: Radii, Shadows, Spacing, Type */
    --asl-radius-sm: 8px;
    --asl-radius-md: 12px;
    --asl-radius-lg: 16px;
    --asl-shadow-sm: 0 1px 3px 0 rgba(15, 23, 42, 0.08);
    --asl-shadow-md: 0 6px 18px -4px rgba(15, 23, 42, 0.10);
    --asl-space-1: 4px;
    --asl-space-2: 8px;
    --asl-space-3: 12px;
    --asl-space-4: 16px;
    --asl-space-5: 22px;
    --asl-text-xs: 0.8rem;
    --asl-text-sm: 0.875rem;
    --asl-text-base: 0.96rem;
    --asl-text-lg: 1.15rem;
    --asl-text-xl: 1.65rem;
    --asl-text-sign: 3.1rem;
}

:root.dark,
:root .dark,
body.dark {
    --asl-bg-page: #0b1120;
    --asl-bg-card: #0f172a;
    --asl-bg-surface: #1e293b;
    --asl-bg-subtle: #334155;
    --asl-border: #334155;
    --asl-border-strong: #475569;
    --asl-text-primary: #f8fafc;
    --asl-text-secondary: #cbd5e1;
    --asl-text-muted: #94a3b8;

    --asl-accent-cyan: #38bdf8;
    --asl-accent-indigo: #818cf8;
    --asl-accent-solid: #0284c7;
    --asl-accent-solid-hover: #0369a1;
    --asl-on-accent: #ffffff;
    --asl-header-bg: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    --asl-header-border: rgba(56, 189, 248, 0.28);
    --asl-progress-track: #1e293b;
    --asl-progress-fill: linear-gradient(90deg, #38bdf8, #818cf8);

    --asl-stage-bg: #020617;
    --asl-stage-border: #1e293b;
    --asl-stage-text: #f8fafc;
    --asl-stage-muted: #cbd5e1;
    --asl-btn-neutral-bg: #334155;
    --asl-btn-neutral-fg: #f1f5f9;

    --asl-ok-bg: rgba(16, 185, 129, 0.18);
    --asl-ok-fg: #6ee7b7;
    --asl-ok-border: rgba(52, 211, 153, 0.42);
    --asl-info-bg: rgba(56, 189, 248, 0.18);
    --asl-info-fg: #7dd3fc;
    --asl-info-border: rgba(56, 189, 248, 0.42);
    --asl-warn-bg: rgba(245, 158, 11, 0.18);
    --asl-warn-fg: #fcd34d;
    --asl-warn-border: rgba(251, 191, 36, 0.42);
    --asl-err-bg: rgba(239, 68, 68, 0.18);
    --asl-err-fg: #fca5a5;
    --asl-err-border: rgba(248, 113, 113, 0.42);
    --asl-idle-bg: rgba(148, 163, 184, 0.16);
    --asl-idle-fg: #cbd5e1;
    --asl-idle-border: rgba(148, 163, 184, 0.35);

    --asl-shadow-sm: 0 1px 3px 0 rgba(0, 0, 0, 0.35);
    --asl-shadow-md: 0 8px 24px -4px rgba(0, 0, 0, 0.45);
}

.gradio-container {
    font-family: var(--asl-font-sans) !important;
}

.asl-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--asl-space-4);
    padding: var(--asl-space-4) var(--asl-space-5);
    border-radius: var(--asl-radius-lg);
    background: var(--asl-header-bg);
    color: var(--asl-text-primary);
    border: 1px solid var(--asl-header-border);
    box-shadow: var(--asl-shadow-sm);
    margin-bottom: var(--asl-space-4);
    transition: background-color 180ms ease, border-color 180ms ease, color 180ms ease;
}
.asl-header-brand {
    display: flex;
    align-items: center;
    gap: var(--asl-space-4);
    min-width: 0;
}
.asl-header img {
    width: 60px;
    height: 60px;
    border-radius: var(--asl-radius-md);
    flex-shrink: 0;
    box-shadow: var(--asl-shadow-sm);
}
.asl-header h1 {
    margin: 0 0 var(--asl-space-1) 0;
    font-size: var(--asl-text-xl);
    font-weight: 700;
    line-height: 1.2;
    color: var(--asl-text-primary);
}
.asl-header p {
    margin: 0;
    font-size: var(--asl-text-base);
    color: var(--asl-text-secondary);
}
.asl-header strong {
    color: var(--asl-text-primary);
    font-weight: 600;
}
.asl-theme-toggle {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 8px 14px;
    min-height: 40px;
    border-radius: 999px;
    border: 1px solid var(--asl-border);
    background: var(--asl-bg-card);
    color: var(--asl-text-primary);
    font-family: var(--asl-font-sans);
    font-size: var(--asl-text-sm);
    font-weight: 600;
    cursor: pointer;
    flex-shrink: 0;
    box-shadow: var(--asl-shadow-sm);
    transition: background-color 160ms ease, border-color 160ms ease, color 160ms ease, transform 160ms ease;
}
.asl-theme-toggle:hover {
    background: var(--asl-bg-surface);
    border-color: var(--asl-accent-cyan);
}
.asl-theme-toggle:focus-visible {
    outline: 2px solid var(--asl-accent-cyan);
    outline-offset: 2px;
}
.asl-theme-toggle svg {
    width: 16px;
    height: 16px;
    flex-shrink: 0;
}
.asl-status-card {
    padding: var(--asl-space-4);
    border-radius: var(--asl-radius-md);
    border: 1px solid var(--asl-border);
    background: var(--asl-bg-card);
    color: var(--asl-text-primary);
    box-shadow: var(--asl-shadow-sm);
    transition: background-color 180ms ease, border-color 180ms ease, color 180ms ease;
}
.asl-status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: var(--asl-text-xs);
    font-weight: 600;
    margin-bottom: var(--asl-space-2);
}
.asl-badge-ok {
    background: var(--asl-ok-bg);
    color: var(--asl-ok-fg);
    border: 1px solid var(--asl-ok-border);
}
.asl-badge-info {
    background: var(--asl-info-bg);
    color: var(--asl-info-fg);
    border: 1px solid var(--asl-info-border);
}
.asl-badge-warn {
    background: var(--asl-warn-bg);
    color: var(--asl-warn-fg);
    border: 1px solid var(--asl-warn-border);
}
.asl-badge-err {
    background: var(--asl-err-bg);
    color: var(--asl-err-fg);
    border: 1px solid var(--asl-err-border);
}
.asl-badge-idle {
    background: var(--asl-idle-bg);
    color: var(--asl-idle-fg);
    border: 1px solid var(--asl-idle-border);
}
.asl-pred-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: var(--asl-space-3);
    flex-wrap: wrap;
}
.asl-pred-sign {
    font-size: var(--asl-text-sign);
    font-weight: 800;
    line-height: 1.05;
    letter-spacing: 0.02em;
    color: var(--asl-accent-cyan);
}
.asl-pred-meta {
    font-size: var(--asl-text-sm);
    color: var(--asl-text-secondary);
}
.asl-pred-meta strong {
    color: var(--asl-text-primary);
}
.asl-progress-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: var(--asl-progress-track);
    overflow: hidden;
    margin-top: var(--asl-space-3);
}
.asl-progress-fill {
    height: 100%;
    background: var(--asl-progress-fill);
    transition: width 0.08s linear;
}
.asl-hero-sign-wrap {
    display: flex;
    align-items: center;
    gap: var(--asl-space-4);
    margin-top: var(--asl-space-1);
}
.asl-hero-box {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 86px;
    min-height: 86px;
    padding: 6px 16px;
    border-radius: var(--asl-radius-md);
    background: var(--asl-bg-surface);
    border: 1px solid var(--asl-border);
}
.asl-btn-row {
    display: flex !important;
    align-items: stretch !important;
    flex-wrap: nowrap !important;
    gap: var(--asl-space-2) !important;
}
.asl-btn-row > button,
.asl-btn-row > div {
    min-width: 0 !important;
    flex: 1 1 0 !important;
}
.asl-btn-row > button {
    height: auto !important;
    min-height: 42px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    line-height: 1.25;
}
.gradio-container button:not(.reset-button):not(.icon-button):not(.label-wrap):not([role="tab"]) {
    min-height: 42px;
    transition: background-color 160ms ease, border-color 160ms ease, color 160ms ease, transform 150ms ease;
}
.gradio-container button.reset-button,
.gradio-container .tab-like-container button {
    min-height: 0 !important;
    height: 100% !important;
    padding: 0 8px !important;
    line-height: 1 !important;
}
.gradio-container .head > label {
    min-width: 0;
}
.gradio-container button:focus-visible {
    outline: 2px solid var(--asl-accent-cyan);
    outline-offset: 2px;
}
.asl-ref-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(145px, 1fr));
    gap: var(--asl-space-2);
    padding: var(--asl-space-1) 0;
}
.asl-ref-card {
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 10px 12px;
    border-radius: var(--asl-radius-sm);
    border: 1px solid var(--asl-border);
    background: var(--asl-bg-surface);
    color: var(--asl-text-primary);
    transition: border-color 160ms ease, background-color 160ms ease;
}
.asl-ref-card:hover {
    border-color: var(--asl-accent-cyan);
    background: var(--asl-bg-card);
}
.asl-ref-card-special {
    border-color: var(--asl-info-border);
    background: var(--asl-info-bg);
}
.asl-ref-key {
    font-size: var(--asl-text-lg);
    font-weight: 800;
    color: var(--asl-accent-cyan);
    line-height: 1.1;
}
.asl-ref-cue {
    font-size: var(--asl-text-xs);
    color: var(--asl-text-secondary);
    line-height: 1.35;
}
.gradio-container .gr-accordion {
    overflow-x: hidden !important;
}
.gradio-container .gr-accordion > button.label-wrap {
    box-sizing: border-box !important;
    max-width: 100% !important;
    padding-right: 4px;
    overflow: hidden;
}
.gradio-container .gr-accordion > button.label-wrap .icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    transform-origin: center;
}
@media (max-width: 768px) {
    .asl-header {
        flex-wrap: wrap;
        padding: var(--asl-space-3) var(--asl-space-4);
    }
    .asl-header h1 {
        font-size: 1.35rem;
    }
    .asl-btn-row {
        flex-wrap: wrap !important;
    }
    .asl-btn-row > button,
    .asl-btn-row > div {
        flex: 1 1 calc(50% - 8px) !important;
        min-height: 44px;
    }
    .gradio-container button:not(.reset-button):not(.icon-button):not(.label-wrap):not([role="tab"]) {
        min-height: 44px;
    }
}
@media (prefers-reduced-motion: reduce) {
    .asl-header,
    .asl-theme-toggle,
    .asl-status-card,
    .asl-progress-fill,
    .asl-ref-card,
    .gradio-container button {
        transition: none !important;
    }
}
"""


def build_asl_theme() -> gr.themes.Soft:
    """Create the Gradio 6 Soft theme synchronized with our Light and Dark tokens."""
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.sky,
        secondary_hue=gr.themes.colors.indigo,
        neutral_hue=gr.themes.colors.slate,
        font=[
            "Inter",
            "ui-sans-serif",
            "system-ui",
            "-apple-system",
            "sans-serif",
        ],
        font_mono=["ui-monospace", "SFMono-Regular", "Consolas", "monospace"],
    ).set(
        body_background_fill="#f1f5f9",
        body_background_fill_dark="#0b1120",
        body_text_color="#0f172a",
        body_text_color_dark="#f8fafc",
        body_text_color_subdued="#475569",
        body_text_color_subdued_dark="#94a3b8",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#0f172a",
        background_fill_secondary="#f8fafc",
        background_fill_secondary_dark="#1e293b",
        border_color_primary="#cbd5e1",
        border_color_primary_dark="#334155",
        border_color_accent="#0369a1",
        border_color_accent_dark="#38bdf8",
        color_accent="#0369a1",
        color_accent_soft="#e0f2fe",
        color_accent_soft_dark="rgba(56, 189, 248, 0.16)",
        block_background_fill="#ffffff",
        block_background_fill_dark="#0f172a",
        block_border_color="#cbd5e1",
        block_border_color_dark="#334155",
        block_border_width="1px",
        block_border_width_dark="1px",
        block_radius="12px",
        block_label_background_fill="#e0f2fe",
        block_label_background_fill_dark="#1e293b",
        block_label_text_color="#075985",
        block_label_text_color_dark="#7dd3fc",
        block_title_background_fill="#e0f2fe",
        block_title_background_fill_dark="#1e293b",
        block_title_text_color="#075985",
        block_title_text_color_dark="#7dd3fc",
        input_background_fill="#f8fafc",
        input_background_fill_dark="#1e293b",
        input_border_color="#cbd5e1",
        input_border_color_dark="#334155",
        input_border_width="1px",
        input_border_width_dark="1px",
        slider_color="#0369a1",
        slider_color_dark="#38bdf8",
        button_primary_background_fill="#0369a1",
        button_primary_background_fill_dark="#0284c7",
        button_primary_background_fill_hover="#075985",
        button_primary_background_fill_hover_dark="#0369a1",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_dark="#1e293b",
        button_secondary_background_fill_hover="#f1f5f9",
        button_secondary_background_fill_hover_dark="#334155",
        button_secondary_border_color="#cbd5e1",
        button_secondary_border_color_dark="#475569",
        button_secondary_text_color="#0f172a",
        button_secondary_text_color_dark="#f8fafc",
        shadow_drop="0 1px 3px 0 rgb(15 23 42 / 0.08)",
        shadow_drop_lg="0 6px 18px -4px rgb(15 23 42 / 0.10)",
    )


WEBCAM_JS_HTML_TEMPLATE = """
<div class="asl-cam-box">
  <div class="asl-cam-toolbar">
    <div class="asl-cam-actions">
      <button type="button" class="asl-cam-btn asl-cam-btn-start" id="asl-start-btn">Bật Webcam</button>
      <button type="button" class="asl-cam-btn asl-cam-btn-stop" id="asl-stop-btn" disabled>Tắt Webcam</button>
    </div>
    <div class="asl-cam-telemetry">
      <span class="asl-cam-pill asl-pill-idle" id="asl-cam-pill">Chưa bật camera</span>
      <span class="asl-cam-metrics" id="asl-cam-metrics">0 FPS &bull; Điểm mốc: --</span>
    </div>
  </div>
  <div class="asl-cam-stage">
    <video id="asl-cam-video" class="asl-cam-video asl-mirrored" autoplay playsinline muted></video>
    <canvas id="asl-cam-canvas" class="asl-cam-canvas asl-mirrored"></canvas>
    <div class="asl-cam-placeholder" id="asl-cam-placeholder">
      <p>Nhấn <strong>Bật Webcam</strong> để chạy MediaPipe Hands (21 điểm mốc) trực tiếp trên trình duyệt kèm khung xương Canvas.</p>
    </div>
  </div>
</div>
"""

WEBCAM_JS_CSS_TEMPLATE = """
.asl-cam-box {
    border-radius: var(--asl-radius-md);
    border: 1px solid var(--asl-border);
    background: var(--asl-bg-card);
    padding: var(--asl-space-3);
    color: var(--asl-text-primary);
    box-shadow: var(--asl-shadow-sm);
    transition: background-color 180ms ease, border-color 180ms ease, color 180ms ease;
}
.asl-cam-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: var(--asl-space-2);
    margin-bottom: var(--asl-space-3);
}
.asl-cam-actions {
    display: flex;
    gap: var(--asl-space-2);
}
.asl-cam-btn {
    padding: 8px 14px;
    min-height: 40px;
    border-radius: var(--asl-radius-sm);
    border: 1px solid transparent;
    font-size: var(--asl-text-sm);
    font-weight: 600;
    cursor: pointer;
    transition: background-color 160ms ease, border-color 160ms ease, opacity 160ms ease;
}
.asl-cam-btn:focus-visible {
    outline: 2px solid var(--asl-accent-cyan);
    outline-offset: 2px;
}
.asl-cam-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
}
.asl-cam-btn-start {
    background: var(--asl-accent-solid);
    color: var(--asl-on-accent);
}
.asl-cam-btn-start:not(:disabled):hover {
    background: var(--asl-accent-solid-hover);
}
.asl-cam-btn-stop {
    background: var(--asl-btn-neutral-bg);
    color: var(--asl-btn-neutral-fg);
    border-color: var(--asl-border);
}
.asl-cam-telemetry {
    display: flex;
    align-items: center;
    gap: var(--asl-space-2);
    font-size: var(--asl-text-xs);
    flex-wrap: wrap;
}
.asl-cam-pill {
    padding: 4px 10px;
    border-radius: 999px;
    font-weight: 600;
}
.asl-pill-idle {
    background: var(--asl-idle-bg);
    color: var(--asl-idle-fg);
    border: 1px solid var(--asl-idle-border);
}
.asl-pill-live {
    background: var(--asl-ok-bg);
    color: var(--asl-ok-fg);
    border: 1px solid var(--asl-ok-border);
}
.asl-pill-err {
    background: var(--asl-err-bg);
    color: var(--asl-err-fg);
    border: 1px solid var(--asl-err-border);
}
.asl-cam-metrics {
    color: var(--asl-text-secondary);
    font-variant-numeric: tabular-nums;
}
.asl-cam-stage {
    position: relative;
    width: 100%;
    height: 456px;
    background: var(--asl-stage-bg);
    border-radius: var(--asl-radius-sm);
    overflow: hidden;
    border: 1px solid var(--asl-stage-border);
}
@media (max-width: 768px) {
    .asl-cam-stage {
        height: 290px;
    }
}
.asl-cam-video,
.asl-cam-canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
}
.asl-cam-canvas {
    pointer-events: none;
}
.asl-mirrored {
    transform: scaleX(-1);
}
.asl-cam-placeholder {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: var(--asl-space-5);
    color: var(--asl-stage-muted);
    font-size: var(--asl-text-sm);
    line-height: 1.5;
}
.asl-cam-placeholder p {
    margin: 0;
    max-width: 340px;
    color: var(--asl-stage-muted);
}
.asl-cam-placeholder strong {
    color: var(--asl-stage-text);
    font-weight: 700;
}
@media (prefers-reduced-motion: reduce) {
    .asl-cam-box,
    .asl-cam-btn {
        transition: none !important;
    }
}
"""

WEBCAM_JS_ON_LOAD = """
const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20]
];
const TASKS_ESM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
const TASKS_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const HAND_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const startBtn = element.querySelector("#asl-start-btn");
const stopBtn = element.querySelector("#asl-stop-btn");
const pill = element.querySelector("#asl-cam-pill");
const metrics = element.querySelector("#asl-cam-metrics");
const video = element.querySelector("#asl-cam-video");
const canvas = element.querySelector("#asl-cam-canvas");
const placeholder = element.querySelector("#asl-cam-placeholder");
const ctx = canvas.getContext("2d");

let handLandmarker = null;
let activeDelegate = "GPU";
let mediaStream = null;
let rafId = null;
let running = false;
let lastVideoTime = -1;
let lastEmitTime = 0;
let sentEmptyAfterLoss = false;
let fpsFrames = 0;
let fpsWindowStart = performance.now();
let currentFps = 0;

function setPill(text, mode) {
  pill.textContent = text;
  pill.className = "asl-cam-pill " + mode;
}

function drawSkeleton(landmarks) {
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!landmarks || landmarks.length !== 21) return;

  ctx.strokeStyle = "#6366f1";
  ctx.lineWidth = Math.max(2, w / 220);
  ctx.lineCap = "round";
  for (let i = 0; i < BONES.length; i++) {
    const p = landmarks[BONES[i][0]];
    const c = landmarks[BONES[i][1]];
    ctx.beginPath();
    ctx.moveTo(p.x * w, p.y * h);
    ctx.lineTo(c.x * w, c.y * h);
    ctx.stroke();
  }

  const radius = Math.max(3, w / 140);
  for (let i = 0; i < landmarks.length; i++) {
    const lm = landmarks[i];
    ctx.beginPath();
    ctx.arc(lm.x * w, lm.y * h, radius, 0, Math.PI * 2);
    ctx.fillStyle = "#38bdf8";
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#0f172a";
    ctx.stroke();
  }
}

async function ensureLandmarker() {
  if (handLandmarker) return handLandmarker;
  setPill("Đang tải MediaPipe JS...", "asl-pill-idle");
  const visionPkg = await import(TASKS_ESM);
  const { FilesetResolver, HandLandmarker } = visionPkg;
  const vision = await FilesetResolver.forVisionTasks(TASKS_WASM);
  try {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: HAND_MODEL, delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: 1,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5
    });
    activeDelegate = "GPU";
    setPill("Đang chạy (GPU)", "asl-pill-live");
  } catch (_gpuErr) {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: HAND_MODEL, delegate: "CPU" },
      runningMode: "VIDEO",
      numHands: 1,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5
    });
    activeDelegate = "CPU";
    setPill("Đang chạy (CPU)", "asl-pill-live");
  }
  return handLandmarker;
}

function loop() {
  if (!running) return;
  if (video.readyState >= 2 && video.videoWidth > 0 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    const nowMs = performance.now();
    const res = handLandmarker.detectForVideo(video, nowMs);
    const hasHand = Boolean(res && res.landmarks && res.landmarks.length > 0);
    const pts = hasHand ? res.landmarks[0] : null;
    drawSkeleton(pts);

    fpsFrames += 1;
    const elapsedFps = nowMs - fpsWindowStart;
    if (elapsedFps >= 500) {
      currentFps = Math.round((fpsFrames * 1000) / elapsedFps);
      fpsFrames = 0;
      fpsWindowStart = nowMs;
    }
    metrics.textContent = `${currentFps} FPS • Điểm mốc: ${hasHand ? "21/21" : "Không thấy"}`;

    if (nowMs - lastEmitTime >= 33) {
      if (hasHand) {
        lastEmitTime = nowMs;
        sentEmptyAfterLoss = false;
        const flat = new Array(63);
        for (let i = 0; i < 21; i++) {
          const lm = pts[i];
          flat[i * 3] = Math.round(lm.x * 100000) / 100000;
          flat[i * 3 + 1] = Math.round(lm.y * 100000) / 100000;
          flat[i * 3 + 2] = Math.round(lm.z * 100000) / 100000;
        }
        trigger('landmarks', { landmarks: flat, active: true });
      } else if (!sentEmptyAfterLoss) {
        lastEmitTime = nowMs;
        sentEmptyAfterLoss = true;
        trigger('landmarks', { landmarks: null, active: true });
      }
    }
  }
  rafId = window.requestAnimationFrame(loop);
}

async function startCamera() {
  if (running) return;
  startBtn.disabled = true;
  try {
    await ensureLandmarker();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Trình duyệt không hỗ trợ API webcam (getUserMedia).");
    }
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false
    });
    video.srcObject = mediaStream;
    await video.play();
    placeholder.style.display = "none";
    running = true;
    stopBtn.disabled = false;
    lastVideoTime = -1;
    lastEmitTime = 0;
    sentEmptyAfterLoss = false;
    fpsFrames = 0;
    fpsWindowStart = performance.now();
    if (!pill.textContent.startsWith("Đang chạy")) {
      setPill(`Đang chạy (${activeDelegate})`, "asl-pill-live");
    }
    rafId = window.requestAnimationFrame(loop);
  } catch (err) {
    setPill("Lỗi Webcam / MediaPipe", "asl-pill-err");
    metrics.textContent = err && err.message ? err.message : String(err);
    startBtn.disabled = false;
    stopBtn.disabled = true;
  }
}

function stopCamera() {
  running = false;
  if (rafId !== null) {
    window.cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  placeholder.style.display = "flex";
  startBtn.disabled = false;
  stopBtn.disabled = true;
  setPill("Chưa bật camera", "asl-pill-idle");
  metrics.textContent = "0 FPS • Điểm mốc: --";
  trigger('landmarks', { landmarks: null, active: false });
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);
window.addEventListener("beforeunload", stopCamera);
"""


def create_session_builder() -> SentenceBuilder:
    """Factory creating an isolated SentenceBuilder per browser session."""
    return SentenceBuilder()


def create_session_ui_state() -> dict[str, Any]:
    """Factory creating per-session UI snapshot cache for throttled timer updates."""
    return {
        "seq": 0,
        "rendered_seq": 0,
        "snapshot": None,
        "last_empty_probs": False,
        "rendered_fields": {},
    }


def _ensure_builder(builder: SentenceBuilder | None) -> SentenceBuilder:
    return builder if isinstance(builder, SentenceBuilder) else SentenceBuilder()


def _ensure_ui_state(ui_state: dict[str, Any] | None) -> dict[str, Any]:
    return ui_state if isinstance(ui_state, dict) else create_session_ui_state()


HEADER_THEME_JS = """
const btn = element.querySelector("#asl-theme-toggle");
const iconSlot = element.querySelector("#asl-theme-icon");
const labelSlot = element.querySelector("#asl-theme-label");
const STORAGE_KEY = "asl-theme-mode";

const SUN_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>';
const MOON_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

function readSavedTheme() {
  try {
    return window.localStorage.getItem(STORAGE_KEY);
  } catch (_err) {
    return null;
  }
}

function saveTheme(mode) {
  try {
    window.localStorage.setItem(STORAGE_KEY, mode);
  } catch (_err) {
    // Ignore storage quota or private-browsing errors
  }
}

function resolveInitialDark() {
  const saved = readSavedTheme();
  if (saved === "dark") return true;
  if (saved === "light") return false;
  const queryTheme = new URLSearchParams(window.location.search).get("__theme");
  if (queryTheme === "dark") return true;
  if (queryTheme === "light") return false;
  return Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
}

function applyTheme(isDark) {
  document.body.classList.toggle("dark", isDark);
  if (btn) {
    btn.setAttribute("aria-pressed", isDark ? "true" : "false");
    btn.setAttribute("title", isDark ? "Chuyển sang chế độ Sáng" : "Chuyển sang chế độ Tối");
  }
  if (iconSlot) {
    iconSlot.innerHTML = isDark ? SUN_SVG : MOON_SVG;
  }
  if (labelSlot) {
    labelSlot.textContent = isDark ? "Sáng" : "Tối";
  }
}

applyTheme(resolveInitialDark());

if (btn) {
  btn.addEventListener("click", () => {
    const nextDark = !document.body.classList.contains("dark");
    applyTheme(nextDark);
    saveTheme(nextDark ? "dark" : "light");
  });
}

if (window.matchMedia) {
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener("change", (event) => {
    if (readSavedTheme() === null) {
      applyTheme(event.matches);
    }
  });
}
"""


def _build_header_html() -> str:
    logo_tag = ""
    if LOGO_PATH.is_file():
        encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        logo_tag = f'<img src="data:image/png;base64,{encoded}" alt="Logo ASL" />'
    return (
        '<div class="asl-header">'
        '<div class="asl-header-brand">'
        f"{logo_tag}"
        "<div>"
        "<h1>Hệ thống nhận diện ASL</h1>"
        "<p>Nhận diện ký hiệu chữ cái ASL qua webcam hoặc ảnh tải lên và ghép thành câu theo thời gian thực.</p>"
        "</div>"
        "</div>"
        '<button type="button" id="asl-theme-toggle" class="asl-theme-toggle" aria-label="Chuyển chế độ Sáng/Tối" aria-pressed="false">'
        '<span id="asl-theme-icon"></span>'
        '<span id="asl-theme-label">Tối</span>'
        "</button>"
        "</div>"
    )


_ICON_CAMERA_OFF = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M16 16v1a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h2"/>'
    '<path d="m1 1 22 22"/><path d="M23 7l-7 5 7 5V7z"/></svg>'
)
_ICON_HAND_WARN = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>'
    '<line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
)
_ICON_RECOGNIZING = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="3"/></svg>'
)
_ICON_CONFIRMED = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M20 6 9 17l-5-5"/></svg>'
)
_ICON_ERROR = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6M9 9l6 6"/></svg>'
)

ASL_REFERENCE_ITEMS: tuple[tuple[str, str, bool], ...] = (
    ("A", "Nắm tay lại, ngón cái dựng dọc bên hông", False),
    ("B", "4 ngón duỗi thẳng lên, ngón cái gập vào trong", False),
    ("C", "Các ngón khum cong tạo hình chữ C", False),
    ("D", "Ngón trỏ dựng thẳng, ngón cái chạm ngón giữa", False),
    ("E", "Các ngón co lại đặt lên ngón cái", False),
    ("F", "Ngón cái và trỏ tạo vòng tròn, 3 ngón còn lại dựng lên", False),
    ("G", "Ngón trỏ và ngón cái chỉ ngang sang bên", False),
    ("H", "Ngón trỏ và ngón giữa duỗi chỉ ngang sang bên", False),
    ("I", "Ngón út dựng thẳng, các ngón khác nắm lại", False),
    ("J", "Ngón út duỗi ra, vẽ nhẹ đường cong chữ J", False),
    ("K", "Ngón trỏ và giữa xòe chữ V, ngón cái chèn giữa", False),
    ("L", "Ngón trỏ dựng lên và ngón cái mở ngang thành chữ L", False),
    ("M", "3 ngón (trỏ, giữa, áp út) gập phủ lên ngón cái", False),
    ("N", "2 ngón (trỏ, giữa) gập phủ lên ngón cái", False),
    ("O", "Các đầu ngón tay chụm chạm ngón cái thành chữ O", False),
    ("P", "Dáng chữ K nhưng chúc bàn tay xuống dưới", False),
    ("Q", "Dáng chữ G nhưng chúc bàn tay xuống dưới", False),
    ("R", "Ngón trỏ và ngón giữa bắt chéo dựng thẳng", False),
    ("S", "Nắm chặt tay, ngón cái vắt ngang phía trước", False),
    ("T", "Nắm tay, kẹp đầu ngón cái dưới ngón trỏ", False),
    ("U", "Ngón trỏ và ngón giữa duỗi thẳng khép sát nhau", False),
    ("V", "Ngón trỏ và ngón giữa xòe rộng tạo chữ V", False),
    ("W", "3 ngón trỏ, giữa, áp út xòe thẳng lên trên", False),
    ("X", "Ngón trỏ cong hình móc câu, các ngón khác nắm", False),
    ("Y", "Mở ngón cái và ngón út ra ngoài, 3 ngón giữa gập", False),
    ("Z", "Ngón trỏ chỉ thẳng ra, các ngón khác nắm lại", False),
    ("space", "Mở rộng bàn tay nghiêng lên trái (thêm dấu cách)", True),
    ("del", "Các ngón chúc xuống trái (xóa ký tự cuối)", True),
)


def _build_asl_reference_html() -> str:
    cards = []
    for sign, cue, is_special in ASL_REFERENCE_ITEMS:
        cls = "asl-ref-card asl-ref-card-special" if is_special else "asl-ref-card"
        cards.append(
            f'<div class="{cls}">'
            f'<div class="asl-ref-key">{html.escape(sign)}</div>'
            f'<div class="asl-ref-cue">{html.escape(cue)}</div>'
            "</div>"
        )
    return f'<div class="asl-ref-grid">{"".join(cards)}</div>'


def _localize_message(message: str | None) -> str:
    """Translate internal English status/action strings to Vietnamese for UI display."""
    if not message:
        return ""
    text = str(message).strip()
    exact = {
        "Added space": "Đã thêm dấu cách",
        "Delete ignored (sentence is empty)": "Bỏ qua xóa (câu đang trống)",
        "Deleted last character": "Đã xóa ký tự cuối",
        "No hand detected — waiting for sign...": "Chưa thấy bàn tay — hãy đưa tay vào khung hình...",
        "Stabilizing prediction...": "Đang ổn định nhận diện...",
        "Invalid or empty image input.": "Dữ liệu ảnh đầu vào không hợp lệ hoặc trống.",
        "No hand detected in frame.": "Không phát hiện bàn tay trong khung hình.",
        "Hand detected": "Đã thấy bàn tay",
    }
    if text in exact:
        return exact[text]
    if text.startswith("Added '") and text.endswith("'"):
        return f"Đã thêm {text[6:]}"
    if text.startswith("Confirmed: "):
        inner = _localize_message(text[len("Confirmed: "):])
        return f"Đã ghi nhận: {inner}"
    if text.startswith("Hold '") and "' steady (" in text and text.endswith(")"):
        sign_end = text.index("' steady (")
        sign_val = text[len("Hold '"):sign_end]
        pct_val = text[sign_end + len("' steady ("):-1]
        return f"Giữ ổn định dấu '{sign_val}' ({pct_val})"
    if text.startswith("Locked '") and "' to prevent repeat" in text:
        sign_end = text.index("' to prevent repeat")
        sign_val = text[len("Locked '"):sign_end]
        return f"Đã khóa '{sign_val}' để tránh lặp — đổi dấu khác hoặc hạ tay xuống."
    if text.startswith("Invalid landmark payload: "):
        detail = text[len("Invalid landmark payload: "):]
        return f"Dữ liệu điểm mốc không hợp lệ: {detail}"
    return text


def _format_confidence(confidence: float | None, supports_proba: bool) -> str:
    if not supports_proba or confidence is None:
        return "Không khả dụng (mô hình không hỗ trợ predict_proba)"
    return f"{confidence:.2%}"


def _render_image_status_html(result: InferenceResult, supports_proba: bool) -> str:
    if not result.is_valid_input:
        return (
            '<div class="asl-status-card">'
            f'<span class="asl-status-badge asl-badge-err">{_ICON_ERROR} Ảnh không hợp lệ</span>'
            '<div class="asl-hero-sign-wrap">'
            '<div class="asl-hero-box"><span class="asl-pred-sign">&times;</span></div>'
            f'<div class="asl-pred-meta">{html.escape(_localize_message(result.status_message))}</div>'
            "</div>"
            "</div>"
        )

    if not result.hand_detected:
        return (
            '<div class="asl-status-card">'
            f'<span class="asl-status-badge asl-badge-warn">{_ICON_HAND_WARN} Không thấy bàn tay</span>'
            '<div class="asl-hero-sign-wrap">'
            '<div class="asl-hero-box"><span class="asl-pred-sign">?</span></div>'
            '<div class="asl-pred-meta">Không phát hiện được bàn tay. '
            "Hãy đảm bảo chỉ có một bàn tay rõ nét, đủ sáng và nằm trong khung hình.</div>"
            "</div>"
            "</div>"
        )

    label_text = html.escape(result.predicted_label or "-")
    conf_text = html.escape(_format_confidence(result.confidence, supports_proba))
    return (
        '<div class="asl-status-card">'
        f'<span class="asl-status-badge asl-badge-ok">{_ICON_CONFIRMED} Đã thấy bàn tay</span>'
        '<div class="asl-hero-sign-wrap">'
        f'<div class="asl-hero-box"><span class="asl-pred-sign">{label_text}</span></div>'
        f'<div class="asl-pred-meta">Độ tin cậy: <strong>{conf_text}</strong><br/>'
        f"Độ trễ: {result.latency_ms:.1f} ms</div>"
        "</div>"
        "</div>"
    )


def _render_webcam_status_html(
    is_valid_input: bool,
    hand_detected: bool,
    predicted_label: str | None,
    confidence: float | None,
    update: SentenceUpdateResult,
    supports_proba: bool,
    camera_active: bool = True,
) -> str:
    if not camera_active or not is_valid_input:
        return (
            '<div class="asl-status-card">'
            f'<span class="asl-status-badge asl-badge-idle">{_ICON_CAMERA_OFF} Chưa bật camera</span>'
            '<div class="asl-hero-sign-wrap">'
            '<div class="asl-hero-box"><span class="asl-pred-sign">&ndash;</span></div>'
            '<div class="asl-pred-meta">Nhấn <strong>Bật Webcam</strong> ở khung bên trái để bắt đầu nhận diện ASL theo thời gian thực.</div>'
            "</div>"
            '<div class="asl-progress-track"><div class="asl-progress-fill" style="width:0%"></div></div>'
            "</div>"
        )

    if not hand_detected:
        return (
            '<div class="asl-status-card">'
            f'<span class="asl-status-badge asl-badge-warn">{_ICON_HAND_WARN} Không thấy bàn tay</span>'
            '<div class="asl-hero-sign-wrap">'
            '<div class="asl-hero-box"><span class="asl-pred-sign">?</span></div>'
            f'<div class="asl-pred-meta">{html.escape(_localize_message(update.status_message))}</div>'
            "</div>"
            '<div class="asl-progress-track"><div class="asl-progress-fill" style="width:0%"></div></div>'
            "</div>"
        )

    raw_text = html.escape(predicted_label or "-")
    stable_text = html.escape(update.smoothed_label or "Đang ổn định...")
    conf_text = html.escape(_format_confidence(confidence, supports_proba))
    pct = max(0, min(100, int(round(update.dwell_progress * 100))))

    is_confirmed = update.committed_action is not None or pct >= 100
    badge_cls = "asl-badge-ok" if is_confirmed else "asl-badge-info"
    badge_icon = _ICON_CONFIRMED if is_confirmed else _ICON_RECOGNIZING
    badge_label = "Đã ghi nhận ký tự" if is_confirmed else "Đang nhận diện"

    return (
        '<div class="asl-status-card">'
        f'<span class="asl-status-badge {badge_cls}">{badge_icon} {badge_label}</span>'
        '<div class="asl-hero-sign-wrap">'
        f'<div class="asl-hero-box"><span class="asl-pred-sign">{raw_text}</span></div>'
        '<div class="asl-pred-meta">'
        f"Làm mượt: <strong>{stable_text}</strong> &bull; Độ tin cậy: <strong>{conf_text}</strong><br/>"
        f"{html.escape(_localize_message(update.status_message))}"
        "</div>"
        "</div>"
        f'<div class="asl-progress-track"><div class="asl-progress-fill" style="width:{pct}%"></div></div>'
        "</div>"
    )


def _discover_example_images() -> list[list[str]]:
    if not EXAMPLES_DIR.is_dir():
        return []
    supported = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    paths = sorted(
        p for p in EXAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in supported
    )
    return [[str(p)] for p in paths]


def create_demo(predictor: ASLPredictor | None = None) -> gr.Blocks:
    """Build and wire the Gradio Blocks application."""
    startup_error: str | None = None
    if predictor is None:
        try:
            predictor = get_predictor(DEFAULT_MODEL_PATH)
        except (ModelLoadError, MediaPipeInitError, Exception) as exc:
            startup_error = str(exc)

    with gr.Blocks(title="ASL Recognition System", analytics_enabled=False) as demo:
        gr.HTML(
            _build_header_html(),
            js_on_load=HEADER_THEME_JS,
            elem_id="asl-header-bar",
        )

        if startup_error is not None or predictor is None:
            gr.Markdown(
                f"### Lỗi khởi động\n"
                f"Không thể khởi tạo mô hình ASL hoặc MediaPipe Hands:\n\n"
                f"```\n{startup_error or 'Lỗi không xác định'}\n```"
            )
            return demo

        session_builder = gr.State(create_session_builder)
        session_ui_state = gr.State(create_session_ui_state)
        ui_timer = gr.Timer(value=0.4)

        with gr.Tabs():
            # -----------------------------------------------------------------
            # TAB 1: IMAGE RECOGNITION
            # -----------------------------------------------------------------
            with gr.Tab("Nhận diện ảnh"):
                example_items = _discover_example_images()
                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(
                            sources=["upload", "clipboard"],
                            type="numpy",
                            label="Ảnh đầu vào",
                            height=340,
                        )
                        image_flip = gr.Checkbox(
                            value=False,
                            label="Lật / Soi gương ngang",
                            info="Bật nếu ảnh tải lên bị ngược chiều so với góc nhìn selfie.",
                        )
                        with gr.Row(elem_classes=["asl-btn-row"]):
                            recognize_btn = gr.Button("Nhận diện", variant="primary")
                            clear_img_btn = gr.Button("Xóa ảnh")

                        if example_items:
                            gr.Examples(
                                examples=example_items,
                                inputs=[image_input],
                                label="Ảnh ASL mẫu",
                                cache_examples=False,
                            )

                    with gr.Column(scale=1):
                        image_output = gr.Image(
                            type="numpy",
                            label="Khung xương bàn tay (21 điểm mốc)",
                            height=340,
                            interactive=False,
                        )
                        image_status = gr.HTML(
                            '<div class="asl-status-card">'
                            f'<span class="asl-status-badge asl-badge-idle">{_ICON_CAMERA_OFF} Sẵn sàng</span>'
                            '<div class="asl-hero-sign-wrap">'
                            '<div class="asl-hero-box"><span class="asl-pred-sign">&ndash;</span></div>'
                            '<div class="asl-pred-meta">Tải lên ảnh bàn tay ASL hoặc chọn một ảnh mẫu ở bên trái để nhận diện.</div>'
                            "</div>"
                            "</div>"
                        )
                        image_probs = gr.Label(
                            num_top_classes=5,
                            label="Độ tin cậy & Top dự đoán",
                        )

            # -----------------------------------------------------------------
            # TAB 2: REAL-TIME WEBCAM
            # -----------------------------------------------------------------
            with gr.Tab("Webcam trực tiếp"):
                with gr.Row():
                    with gr.Column(scale=1):
                        webcam_widget = gr.HTML(
                            value="",
                            html_template=WEBCAM_JS_HTML_TEMPLATE,
                            css_template=WEBCAM_JS_CSS_TEMPLATE,
                            js_on_load=WEBCAM_JS_ON_LOAD,
                            elem_id="asl-browser-webcam",
                        )

                    with gr.Column(scale=1):
                        webcam_status = gr.HTML(
                            '<div class="asl-status-card">'
                            f'<span class="asl-status-badge asl-badge-idle">{_ICON_CAMERA_OFF} Chưa bật camera</span>'
                            '<div class="asl-hero-sign-wrap">'
                            '<div class="asl-hero-box"><span class="asl-pred-sign">&ndash;</span></div>'
                            '<div class="asl-pred-meta">Nhấn <strong>Bật Webcam</strong> ở khung bên trái để bắt đầu nhận diện ASL theo thời gian thực.</div>'
                            "</div>"
                            '<div class="asl-progress-track"><div class="asl-progress-fill" style="width:0%"></div></div>'
                            "</div>"
                        )
                        webcam_probs = gr.Label(
                            num_top_classes=5,
                            label="Độ tin cậy trực tiếp",
                        )
                        webcam_sentence = gr.Textbox(
                            label="Câu đang ghép trực tiếp",
                            placeholder="Các ký hiệu đã xác nhận từ webcam sẽ hiện ở đây...",
                            interactive=False,
                            lines=2,
                        )
                        webcam_dwell_note = gr.Textbox(
                            label="Trạng thái bộ lọc ổn định",
                            value="Chưa bật camera — nhấn Bật Webcam để bắt đầu",
                            interactive=False,
                            lines=1,
                        )
                        with gr.Row(elem_classes=["asl-btn-row"]):
                            wc_space_btn = gr.Button("Dấu cách")
                            wc_del_btn = gr.Button("Xóa ký tự")
                            wc_clear_btn = gr.Button("Xóa câu")
                            wc_reset_btn = gr.Button("Đặt lại")

                with gr.Accordion("Cài đặt luồng & độ ổn định", open=False):
                    with gr.Row():
                        dwell_slider = gr.Slider(
                            minimum=0.3,
                            maximum=3.0,
                            value=1.2,
                            step=0.1,
                            label="Thời gian giữ dấu (giây)",
                            info="Thời gian giữ ổn định một ký hiệu trước khi tự động thêm vào câu.",
                        )
                        conf_slider = gr.Slider(
                            minimum=0.10,
                            maximum=0.95,
                            value=0.45,
                            step=0.05,
                            label="Ngưỡng độ tin cậy",
                            info="Bỏ qua các khung hình có độ tin cậy thấp hơn ngưỡng này.",
                        )
                    with gr.Row():
                        window_slider = gr.Slider(
                            minimum=1,
                            maximum=11,
                            value=5,
                            step=2,
                            label="Cửa sổ làm mượt (khung hình)",
                            info="Số khung hình liên tiếp dùng để bỏ phiếu ổn định dự đoán.",
                        )
                        webcam_flip = gr.Checkbox(
                            value=False,
                            label="Lật ngang bổ sung",
                            info="Camera trình duyệt mặc định dùng góc nhìn selfie; chỉ bật nếu hình bị ngược.",
                        )

                with gr.Accordion("Bảng hướng dẫn ký hiệu ASL (A–Z, Dấu cách, Xóa)", open=False):
                    gr.HTML(_build_asl_reference_html())

        # =====================================================================
        # EVENT HANDLERS
        # =====================================================================
        sentence_sync_outputs = [
            webcam_sentence,
            webcam_dwell_note,
            session_builder,
        ]

        def on_predict_image(
            image: np.ndarray | None,
            flip: bool,
        ) -> tuple[np.ndarray | None, str, dict[str, float]]:
            if image is None:
                empty_html = (
                    '<div class="asl-status-card">'
                    f'<span class="asl-status-badge asl-badge-warn">{_ICON_HAND_WARN} Chưa có ảnh</span>'
                    '<div class="asl-hero-sign-wrap">'
                    '<div class="asl-hero-box"><span class="asl-pred-sign">!</span></div>'
                    '<div class="asl-pred-meta">Hãy tải lên hoặc chọn một ảnh ở bên trái để nhận diện ký hiệu.</div>'
                    "</div>"
                    "</div>"
                )
                return None, empty_html, {}

            result = predictor.predict_image(image, flip_horizontal=bool(flip))
            status_html = _render_image_status_html(result, predictor.supports_proba)
            probs = result.top_probabilities if (result.hand_detected and predictor.supports_proba) else {}
            return result.annotated_image, status_html, probs

        def on_clear_image() -> tuple[None, None, str, dict[str, float]]:
            ready_html = (
                '<div class="asl-status-card">'
                f'<span class="asl-status-badge asl-badge-idle">{_ICON_CAMERA_OFF} Sẵn sàng</span>'
                '<div class="asl-hero-sign-wrap">'
                '<div class="asl-hero-box"><span class="asl-pred-sign">&ndash;</span></div>'
                '<div class="asl-pred-meta">Tải lên ảnh bàn tay ASL hoặc chọn một ảnh mẫu ở bên trái để nhận diện.</div>'
                "</div>"
                "</div>"
            )
            return None, None, ready_html, {}

        def on_manual_space(
            builder: SentenceBuilder | None,
        ) -> tuple[str, str, SentenceBuilder]:
            state = _ensure_builder(builder)
            state.add_space()
            return state.text, "Đã thêm dấu cách", state

        def on_manual_delete(
            builder: SentenceBuilder | None,
        ) -> tuple[str, str, SentenceBuilder]:
            state = _ensure_builder(builder)
            action = state.apply_token("del")
            return state.text, _localize_message(action) or "Bỏ qua xóa", state

        def on_manual_clear(
            builder: SentenceBuilder | None,
        ) -> tuple[str, str, SentenceBuilder]:
            state = _ensure_builder(builder)
            state.clear()
            return state.text, "Đã xóa toàn bộ câu", state

        def on_reset_stabilizer(
            builder: SentenceBuilder | None,
        ) -> tuple[str, SentenceBuilder]:
            state = _ensure_builder(builder)
            state.reset_tracking()
            return "Đã đặt lại bộ lọc — sẵn sàng cho ký hiệu tiếp theo", state

        def on_webcam_landmarks(
            dwell_time: float,
            conf_threshold: float,
            window_size: int,
            flip: bool,
            builder: SentenceBuilder | None,
            ui_state: dict[str, Any] | None,
            evt: gr.EventData,
        ) -> tuple[Any, Any]:
            state = _ensure_builder(builder)
            cache = _ensure_ui_state(ui_state)
            state.configure(
                dwell_time=float(dwell_time),
                confidence_threshold=float(conf_threshold),
                window_size=int(window_size),
            )

            raw_evt = getattr(evt, "_data", None)
            landmarks = (
                raw_evt.get("landmarks") if isinstance(raw_evt, dict) else raw_evt
            )
            cam_active = (
                bool(raw_evt.get("active", True)) if isinstance(raw_evt, dict) else True
            )

            # Raw browser <video> is unmirrored; apply mirror_x=True by default to match
            # cv2.flip(frame, 1) from webcam_model_bone.py unless Extra Horizontal Flip is toggled.
            result = predictor.predict_landmarks(
                landmarks=landmarks,
                mirror_x=not bool(flip),
            )
            update = state.process_prediction(
                label=result.predicted_label if result.hand_detected else None,
                confidence=result.confidence,
            )
            cache["seq"] = int(cache.get("seq", 0)) + 1
            cache["snapshot"] = (
                cache["seq"],
                result.is_valid_input,
                result.hand_detected,
                result.predicted_label,
                result.confidence,
                update,
                cam_active,
            )

            if result.hand_detected and predictor.supports_proba:
                probs_out: Any = result.top_probabilities
                cache["last_empty_probs"] = False
            elif cache.get("last_empty_probs"):
                probs_out = gr.skip()
            else:
                probs_out = {}
                cache["last_empty_probs"] = True

            sentence_out: Any = (
                update.text if update.committed_action is not None else gr.skip()
            )
            return probs_out, sentence_out

        def on_ui_timer_tick(
            ui_state: dict[str, Any] | None,
        ) -> tuple[Any, Any]:
            cache = _ensure_ui_state(ui_state)
            snap = cache.get("snapshot")
            if snap is None or snap[0] == cache.get("rendered_seq"):
                return gr.skip(), gr.skip()

            seq, is_valid, hand_detected, pred_label, conf, update, cam_active = snap
            cache["rendered_seq"] = seq

            dwell_text = (
                "Chưa bật camera — nhấn Bật Webcam để bắt đầu"
                if not cam_active
                else _localize_message(update.status_message)
            )
            new_fields = {
                "status": _render_webcam_status_html(
                    is_valid,
                    hand_detected,
                    pred_label,
                    conf,
                    update,
                    predictor.supports_proba,
                    camera_active=cam_active,
                ),
                "dwell": dwell_text,
            }
            prev = cache.setdefault("rendered_fields", {})
            outputs: list[Any] = []
            for key in ("status", "dwell"):
                val = new_fields[key]
                if prev.get(key) == val:
                    outputs.append(gr.skip())
                else:
                    prev[key] = val
                    outputs.append(val)
            return tuple(outputs)  # type: ignore[return-value]

        def on_session_unload(request: gr.Request) -> None:
            session_id = getattr(request, "session_hash", None) if request else None
            if session_id:
                predictor.release_session(session_id)

        # Wire Image Recognition events
        recognize_btn.click(
            fn=on_predict_image,
            inputs=[image_input, image_flip],
            outputs=[image_output, image_status, image_probs],
        )
        image_input.change(
            fn=on_predict_image,
            inputs=[image_input, image_flip],
            outputs=[image_output, image_status, image_probs],
        )
        image_flip.change(
            fn=on_predict_image,
            inputs=[image_input, image_flip],
            outputs=[image_output, image_status, image_probs],
        )
        clear_img_btn.click(
            fn=on_clear_image,
            inputs=[],
            outputs=[image_input, image_output, image_status, image_probs],
        )

        # Wire webcam sentence buttons
        wc_space_btn.click(
            fn=on_manual_space,
            inputs=[session_builder],
            outputs=sentence_sync_outputs,
        )
        wc_del_btn.click(
            fn=on_manual_delete,
            inputs=[session_builder],
            outputs=sentence_sync_outputs,
        )
        wc_clear_btn.click(
            fn=on_manual_clear,
            inputs=[session_builder],
            outputs=sentence_sync_outputs,
        )
        wc_reset_btn.click(
            fn=on_reset_stabilizer,
            inputs=[session_builder],
            outputs=[webcam_dwell_note, session_builder],
        )

        # Wire browser MediaPipe JS landmarks event (direct queue=False HTTP endpoint)
        webcam_widget.landmarks(
            fn=on_webcam_landmarks,
            inputs=[
                dwell_slider,
                conf_slider,
                window_slider,
                webcam_flip,
                session_builder,
                session_ui_state,
            ],
            outputs=[
                webcam_probs,
                webcam_sentence,
            ],
            api_name="on_webcam_landmarks",
            queue=False,
            trigger_mode="always_last",
            show_progress="hidden",
        )

        # Throttled UI sync for status HTML and stabilizer note
        ui_timer.tick(
            fn=on_ui_timer_tick,
            inputs=[session_ui_state],
            outputs=[
                webcam_status,
                webcam_dwell_note,
            ],
            show_progress="hidden",
        )

        # Release per-session MediaPipe tracking detector when browser tab disconnects
        demo.unload(on_session_unload)

    return demo


def main() -> None:
    """Launch the Gradio web application."""
    app = create_demo()
    app.launch(
        theme=build_asl_theme(),
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
