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
    flex-wrap: nowrap !important;
    gap: var(--asl-space-2) !important;
}
.asl-btn-row > button,
.asl-btn-row > div {
    min-width: 0 !important;
    flex: 1 1 0 !important;
}
.gradio-container button {
    min-height: 42px;
    transition: background-color 160ms ease, border-color 160ms ease, color 160ms ease, transform 150ms ease;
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
    .gradio-container button {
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
      <button type="button" class="asl-cam-btn asl-cam-btn-start" id="asl-start-btn">Start Webcam</button>
      <button type="button" class="asl-cam-btn asl-cam-btn-stop" id="asl-stop-btn" disabled>Stop Webcam</button>
    </div>
    <div class="asl-cam-telemetry">
      <span class="asl-cam-pill asl-pill-idle" id="asl-cam-pill">Camera Off</span>
      <span class="asl-cam-metrics" id="asl-cam-metrics">0 FPS &bull; Landmarks: --</span>
    </div>
  </div>
  <div class="asl-cam-stage">
    <video id="asl-cam-video" class="asl-cam-video asl-mirrored" autoplay playsinline muted></video>
    <canvas id="asl-cam-canvas" class="asl-cam-canvas asl-mirrored"></canvas>
    <div class="asl-cam-placeholder" id="asl-cam-placeholder">
      <p>Click <strong>Start Webcam</strong> to run MediaPipe Hands (21 landmarks) in your browser with live Canvas skeleton overlay.</p>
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
    height: 340px;
    background: var(--asl-stage-bg);
    border-radius: var(--asl-radius-sm);
    overflow: hidden;
    border: 1px solid var(--asl-stage-border);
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
  setPill("Loading MediaPipe JS...", "asl-pill-idle");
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
    setPill("Live (GPU)", "asl-pill-live");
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
    setPill("Live (CPU)", "asl-pill-live");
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
    metrics.textContent = `${currentFps} FPS • Landmarks: ${hasHand ? "21/21" : "None"}`;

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
      throw new Error("Browser webcam API (getUserMedia) unavailable.");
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
    if (!pill.textContent.startsWith("Live")) {
      setPill(`Live (${activeDelegate})`, "asl-pill-live");
    }
    rafId = window.requestAnimationFrame(loop);
  } catch (err) {
    setPill("Webcam/MediaPipe Error", "asl-pill-err");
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
  setPill("Camera Off", "asl-pill-idle");
  metrics.textContent = "0 FPS • Landmarks: --";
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
    btn.setAttribute("title", isDark ? "Switch to Light Mode" : "Switch to Dark Mode");
  }
  if (iconSlot) {
    iconSlot.innerHTML = isDark ? SUN_SVG : MOON_SVG;
  }
  if (labelSlot) {
    labelSlot.textContent = isDark ? "Light" : "Dark";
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
        logo_tag = f'<img src="data:image/png;base64,{encoded}" alt="ASL Logo" />'
    return (
        '<div class="asl-header">'
        '<div class="asl-header-brand">'
        f"{logo_tag}"
        "<div>"
        "<h1>ASL Recognition System</h1>"
        "<p>Recognize ASL alphabet hand signs via webcam or image upload and build sentences in real time.</p>"
        "</div>"
        "</div>"
        '<button type="button" id="asl-theme-toggle" class="asl-theme-toggle" aria-label="Toggle Light/Dark theme" aria-pressed="false">'
        '<span id="asl-theme-icon"></span>'
        '<span id="asl-theme-label">Dark</span>'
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
    ("A", "Closed fist, thumb upright on side", False),
    ("B", "4 fingers straight up, thumb tucked", False),
    ("C", "All fingers curved in a C arc", False),
    ("D", "Index up, thumb & middle touch", False),
    ("E", "Fingers curled down onto thumb", False),
    ("F", "Thumb & index circle, 3 fingers up", False),
    ("G", "Index & thumb point sideways", False),
    ("H", "Index & middle point sideways", False),
    ("I", "Pinky straight up, fist closed", False),
    ("J", "Pinky extended, curved J pose", False),
    ("K", "Index & middle V, thumb between", False),
    ("L", "Index up + thumb out in L shape", False),
    ("M", "3 fingers draped over thumb", False),
    ("N", "2 fingers draped over thumb", False),
    ("O", "All fingertips meet thumb in O", False),
    ("P", "K pose tilted downward", False),
    ("Q", "G pose tilted downward", False),
    ("R", "Index & middle crossed upright", False),
    ("S", "Closed fist, thumb across front", False),
    ("T", "Fist with thumb under index", False),
    ("U", "Index & middle straight together", False),
    ("V", "Index & middle spread in V", False),
    ("W", "Index, middle & ring spread up", False),
    ("X", "Index hooked, other fingers closed", False),
    ("Y", "Thumb & pinky extended out", False),
    ("Z", "Index pointing out, others closed", False),
    ("space", "Open palm angled up-left (adds space)", True),
    ("del", "Fingers angled down-left (deletes char)", True),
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


def _format_confidence(confidence: float | None, supports_proba: bool) -> str:
    if not supports_proba or confidence is None:
        return "N/A (model does not expose predict_proba)"
    return f"{confidence:.2%}"


def _render_image_status_html(result: InferenceResult, supports_proba: bool) -> str:
    if not result.is_valid_input:
        return (
            '<div class="asl-status-card">'
            f'<span class="asl-status-badge asl-badge-err">{_ICON_ERROR} Invalid Input</span>'
            f'<div class="asl-pred-meta">{html.escape(result.status_message)}</div>'
            "</div>"
        )

    if not result.hand_detected:
        return (
            '<div class="asl-status-card">'
            f'<span class="asl-status-badge asl-badge-warn">{_ICON_HAND_WARN} No Hand Detected</span>'
            '<div class="asl-pred-meta">No hand landmarks were detected. '
            "Ensure a single hand is clearly visible, well-lit, and inside the frame.</div>"
            "</div>"
        )

    label_text = html.escape(result.predicted_label or "-")
    conf_text = html.escape(_format_confidence(result.confidence, supports_proba))
    return (
        '<div class="asl-status-card">'
        f'<span class="asl-status-badge asl-badge-ok">{_ICON_CONFIRMED} Hand Detected</span>'
        '<div class="asl-hero-sign-wrap">'
        f'<div class="asl-hero-box"><span class="asl-pred-sign">{label_text}</span></div>'
        f'<div class="asl-pred-meta">Confidence: <strong>{conf_text}</strong><br/>'
        f"Latency: {result.latency_ms:.1f} ms</div>"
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
            f'<span class="asl-status-badge asl-badge-idle">{_ICON_CAMERA_OFF} Camera Off</span>'
            '<div class="asl-hero-sign-wrap">'
            '<div class="asl-hero-box"><span class="asl-pred-sign">&ndash;</span></div>'
            '<div class="asl-pred-meta">Click <strong>Start Webcam</strong> on the left to begin real-time ASL recognition.</div>'
            "</div>"
            '<div class="asl-progress-track"><div class="asl-progress-fill" style="width:0%"></div></div>'
            "</div>"
        )

    if not hand_detected:
        return (
            '<div class="asl-status-card">'
            f'<span class="asl-status-badge asl-badge-warn">{_ICON_HAND_WARN} No Hand Detected</span>'
            '<div class="asl-hero-sign-wrap">'
            '<div class="asl-hero-box"><span class="asl-pred-sign">?</span></div>'
            f'<div class="asl-pred-meta">{html.escape(update.status_message)}</div>'
            "</div>"
            '<div class="asl-progress-track"><div class="asl-progress-fill" style="width:0%"></div></div>'
            "</div>"
        )

    raw_text = html.escape(predicted_label or "-")
    stable_text = html.escape(update.smoothed_label or "Stabilizing...")
    conf_text = html.escape(_format_confidence(confidence, supports_proba))
    pct = max(0, min(100, int(round(update.dwell_progress * 100))))

    is_confirmed = update.committed_action is not None or pct >= 100
    badge_cls = "asl-badge-ok" if is_confirmed else "asl-badge-info"
    badge_icon = _ICON_CONFIRMED if is_confirmed else _ICON_RECOGNIZING
    badge_label = "Sign Confirmed" if is_confirmed else "Recognizing"

    return (
        '<div class="asl-status-card">'
        f'<span class="asl-status-badge {badge_cls}">{badge_icon} {badge_label}</span>'
        '<div class="asl-hero-sign-wrap">'
        f'<div class="asl-hero-box"><span class="asl-pred-sign">{raw_text}</span></div>'
        '<div class="asl-pred-meta">'
        f"Smoothed: <strong>{stable_text}</strong> &bull; Confidence: <strong>{conf_text}</strong><br/>"
        f"{html.escape(update.status_message)}"
        "</div>"
        "</div>"
        f'<div class="asl-progress-track"><div class="asl-progress-fill" style="width:{pct}%"></div></div>'
        "</div>"
    )


def _format_char_count(text: str) -> str:
    return f"Characters: **{len(text)}**"


def _discover_example_images() -> list[list[str]]:
    if not EXAMPLES_DIR.is_dir():
        return []
    supported = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    paths = sorted(
        p for p in EXAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in supported
    )
    return [[str(p)] for p in paths]


def _build_about_markdown(predictor: ASLPredictor) -> str:
    summary = predictor.get_model_summary()
    steps_md = " → ".join(f"`{name}` (`{cls}`)" for name, cls in summary["pipeline_steps"])
    classes_md = ", ".join(f"`{cls}`" for cls in summary["display_classes"])
    bone_rows = "\n".join(
        f"| {idx} | `({p}, {c})` | `landmarks[{c}] - landmarks[{p}]` |"
        for idx, (p, c) in enumerate(BONES)
    )

    return f"""
### Project Overview
**ASL Recognition System** recognizes American Sign Language (ASL) fingerspelling signs from uploaded images and live browser webcam streams, and composes recognized characters into a text buffer.

### System Pipeline
1. **Hand Landmark Extraction:** MediaPipe Hands detects up to 1 hand and extracts **21 3D landmarks** `(x, y, z)`.
2. **60D Bone Vector Representation:** Computes `landmarks[child] - landmarks[parent]` across **20 anatomical bone pairs** (`20 × 3 = 60` features) without extra geometric normalization.
3. **Classification (`Pipeline`):** Pre-trained Scikit-learn pipeline ({steps_md}) standardizes the 60D vector and classifies with an RBF-kernel Support Vector Machine.
4. **No-Hand / Nothing Handling:** When MediaPipe detects no hand, inference stops immediately and returns a *No hand detected* state instead of feeding a zero-padded vector to the SVM.
5. **Temporal Filtering & Dwell Time:** Webcam streaming uses majority-vote frame smoothing, a confidence threshold, a configurable Dwell Time lock, and anti-repeat protection so steady signs are added cleanly once.

### Loaded Model Inspection
- **Model File:** `{summary['model_path']}`
- **Feature Dimension:** `{summary['feature_dim']}D` (`{summary['num_bones']}` bones × 3 axes)
- **Total Trained Classes:** `{summary['num_classes']}`
- **Class Labels (`0..{summary['num_classes'] - 1}`):** {classes_md}
- **Supports `predict_proba()`:** `{summary['supports_predict_proba']}`
- **Contains `'Nothing'` Class in Model:** `{summary['has_nothing_class']}`

> **Note on Label Mapping:** `Best_SVM_RBF_5_bone.pkl` stores integer class indices `0..27`. By inspecting the model's support vector geometry and testing canonical hand poses, indices `0..25` map to `A..Z`, `26` maps to `del`, and `27` maps to `space`. You can override this mapping at any time by placing a `models/class_mapping.json` file.

### Exact 20 Bone Connections (`BONES`)
| Index | `(parent, child)` | Bone Vector Formula |
| :---: | :---: | :--- |
{bone_rows}
"""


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
                f"### Startup Error\n"
                f"Failed to initialize the ASL model or MediaPipe Hands:\n\n"
                f"```\n{startup_error or 'Unknown error'}\n```"
            )
            return demo

        session_builder = gr.State(create_session_builder)
        session_ui_state = gr.State(create_session_ui_state)
        last_image_label = gr.State(None)
        ui_timer = gr.Timer(value=0.4)

        # Shared sentence synchronization outputs (updated together per session)
        def _sync_sentence_outputs(
            builder: SentenceBuilder,
            action_text: str,
        ) -> tuple[str, str, str, str, str, SentenceBuilder]:
            text = builder.text
            return (
                text,
                text,
                text,
                _format_char_count(text),
                action_text,
                builder,
            )

        with gr.Tabs():
            # -----------------------------------------------------------------
            # TAB 1: IMAGE RECOGNITION
            # -----------------------------------------------------------------
            with gr.Tab("Image Recognition"):
                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(
                            sources=["upload", "clipboard"],
                            type="numpy",
                            label="Input Image",
                            height=360,
                        )
                        image_flip = gr.Checkbox(
                            value=False,
                            label="Mirror / Flip Horizontally",
                            info="Enable if your uploaded image needs horizontal mirroring to match selfie-view orientation.",
                        )
                        with gr.Row():
                            recognize_btn = gr.Button("Recognize Sign", variant="primary")
                            clear_img_btn = gr.Button("Clear Image")

                    with gr.Column(scale=1):
                        image_output = gr.Image(
                            type="numpy",
                            label="Skeleton Visualization (21 Landmarks)",
                            height=360,
                            interactive=False,
                        )
                        image_status = gr.HTML(
                            '<div class="asl-status-card">'
                            f'<span class="asl-status-badge asl-badge-idle">{_ICON_CAMERA_OFF} Ready</span>'
                            '<div class="asl-pred-meta">Upload an ASL hand image or select an example below.</div>'
                            "</div>"
                        )
                        image_probs = gr.Label(
                            num_top_classes=5,
                            label="Confidence & Top Predictions",
                        )

                with gr.Row(elem_classes=["asl-btn-row"]):
                    add_img_sign_btn = gr.Button(
                        "Add Predicted Sign to Sentence", variant="secondary"
                    )
                    img_space_btn = gr.Button("Space")
                    img_del_btn = gr.Button("Delete")
                    img_clear_sent_btn = gr.Button("Clear Sentence")

                img_sentence_preview = gr.Textbox(
                    label="Current Session Sentence",
                    placeholder="Recognized signs added to your sentence appear here...",
                    lines=2,
                    interactive=False,
                )

                example_items = _discover_example_images()
                if example_items:
                    gr.Examples(
                        examples=example_items,
                        inputs=[image_input],
                        label="Sample ASL Images",
                        cache_examples=False,
                    )

            # -----------------------------------------------------------------
            # TAB 2: REAL-TIME WEBCAM
            # -----------------------------------------------------------------
            with gr.Tab("Real-time Webcam"):
                with gr.Row():
                    with gr.Column(scale=6):
                        webcam_widget = gr.HTML(
                            value="",
                            html_template=WEBCAM_JS_HTML_TEMPLATE,
                            css_template=WEBCAM_JS_CSS_TEMPLATE,
                            js_on_load=WEBCAM_JS_ON_LOAD,
                            elem_id="asl-browser-webcam",
                        )

                    with gr.Column(scale=5):
                        webcam_status = gr.HTML(
                            '<div class="asl-status-card">'
                            f'<span class="asl-status-badge asl-badge-idle">{_ICON_CAMERA_OFF} Camera Off</span>'
                            '<div class="asl-hero-sign-wrap">'
                            '<div class="asl-hero-box"><span class="asl-pred-sign">&ndash;</span></div>'
                            '<div class="asl-pred-meta">Click <strong>Start Webcam</strong> on the left to begin real-time ASL recognition.</div>'
                            "</div>"
                            '<div class="asl-progress-track"><div class="asl-progress-fill" style="width:0%"></div></div>'
                            "</div>"
                        )
                        webcam_probs = gr.Label(
                            num_top_classes=5,
                            label="Live Confidence",
                        )
                        webcam_sentence = gr.Textbox(
                            label="Live Session Sentence",
                            placeholder="Confirmed signs from webcam appear here...",
                            interactive=False,
                            lines=2,
                        )
                        webcam_dwell_note = gr.Textbox(
                            label="Stabilizer Status",
                            value="Camera off — click Start Webcam to begin",
                            interactive=False,
                            lines=1,
                        )
                        with gr.Row(elem_classes=["asl-btn-row"]):
                            wc_space_btn = gr.Button("Space")
                            wc_del_btn = gr.Button("Delete")
                            wc_clear_btn = gr.Button("Clear")
                            wc_reset_btn = gr.Button("Reset")

                with gr.Accordion("Streaming & Stabilization Settings", open=False):
                    with gr.Row():
                        dwell_slider = gr.Slider(
                            minimum=0.3,
                            maximum=3.0,
                            value=1.2,
                            step=0.1,
                            label="Dwell Time (seconds)",
                            info="Duration a smoothed sign must remain steady to be added.",
                        )
                        conf_slider = gr.Slider(
                            minimum=0.10,
                            maximum=0.95,
                            value=0.45,
                            step=0.05,
                            label="Confidence Threshold",
                            info="Frames below this confidence are filtered out.",
                        )
                    with gr.Row():
                        window_slider = gr.Slider(
                            minimum=1,
                            maximum=11,
                            value=5,
                            step=2,
                            label="Temporal Smoothing Window (frames)",
                        )
                        webcam_flip = gr.Checkbox(
                            value=False,
                            label="Extra Horizontal Flip",
                            info="Browser camera uses selfie orientation by default; enable only if your camera feed appears inverted.",
                        )

                with gr.Accordion("ASL Sign Reference Guide (A–Z, Space, Delete)", open=False):
                    gr.HTML(_build_asl_reference_html())

            # -----------------------------------------------------------------
            # TAB 3: SENTENCE BUILDER
            # -----------------------------------------------------------------
            with gr.Tab("Sentence Builder"):
                gr.Markdown(
                    "### Session Sentence Builder\n"
                    "- **Letters (`A–Z`)**: append the recognized letter.\n"
                    "- **`space`**: append a whitespace character.\n"
                    "- **`del`**: remove the last character.\n"
                    "- **`Clear`**: reset the entire sentence buffer.\n\n"
                    "*Each browser session maintains its own independent state.*"
                )
                sb_sentence_display = gr.Textbox(
                    label="Current Sentence",
                    placeholder="Build your sentence from Image Recognition, Real-time Webcam, or manual controls...",
                    lines=4,
                    interactive=False,
                )
                with gr.Row():
                    sb_char_count = gr.Markdown("Characters: **0**")
                    sb_action_log = gr.Textbox(
                        label="Last Action",
                        value="Ready",
                        interactive=False,
                        lines=1,
                    )
                with gr.Row(elem_classes=["asl-btn-row"]):
                    sb_space_btn = gr.Button("Space", variant="secondary")
                    sb_del_btn = gr.Button("Delete", variant="secondary")
                    sb_clear_btn = gr.Button("Clear", variant="stop")

                with gr.Row():
                    sb_token_dropdown = gr.Dropdown(
                        choices=predictor.display_classes,
                        value=predictor.display_classes[0] if predictor.display_classes else "A",
                        label="Apply Sign Token Manually",
                    )
                    sb_apply_btn = gr.Button("Apply Token", variant="primary")

            # -----------------------------------------------------------------
            # TAB 4: ABOUT PROJECT
            # -----------------------------------------------------------------
            with gr.Tab("About Project"):
                gr.Markdown(_build_about_markdown(predictor))

        # =====================================================================
        # EVENT HANDLERS
        # =====================================================================
        sentence_sync_outputs = [
            img_sentence_preview,
            webcam_sentence,
            sb_sentence_display,
            sb_char_count,
            sb_action_log,
            session_builder,
        ]

        def on_predict_image(
            image: np.ndarray | None,
            flip: bool,
        ) -> tuple[np.ndarray | None, str, dict[str, float], str | None]:
            if image is None:
                empty_html = (
                    '<div class="asl-status-card">'
                    f'<span class="asl-status-badge asl-badge-warn">{_ICON_HAND_WARN} No Image</span>'
                    '<div class="asl-pred-meta">Upload or select an image to recognize a sign.</div>'
                    "</div>"
                )
                return None, empty_html, {}, None

            result = predictor.predict_image(image, flip_horizontal=bool(flip))
            status_html = _render_image_status_html(result, predictor.supports_proba)
            probs = result.top_probabilities if (result.hand_detected and predictor.supports_proba) else {}
            pred_token = result.predicted_label if result.hand_detected else None
            return result.annotated_image, status_html, probs, pred_token

        def on_clear_image() -> tuple[None, None, str, dict[str, float], None]:
            ready_html = (
                '<div class="asl-status-card">'
                f'<span class="asl-status-badge asl-badge-idle">{_ICON_CAMERA_OFF} Ready</span>'
                '<div class="asl-pred-meta">Upload an ASL hand image or select an example below.</div>'
                "</div>"
            )
            return None, None, ready_html, {}, None

        def on_add_predicted_sign(
            token: str | None,
            builder: SentenceBuilder | None,
        ) -> tuple[str, str, str, str, str, SentenceBuilder]:
            state = _ensure_builder(builder)
            if not token:
                return _sync_sentence_outputs(state, "No detected sign to add")
            action = state.apply_token(token)
            return _sync_sentence_outputs(state, action or "No change")

        def on_manual_space(
            builder: SentenceBuilder | None,
        ) -> tuple[str, str, str, str, str, SentenceBuilder]:
            state = _ensure_builder(builder)
            state.add_space()
            return _sync_sentence_outputs(state, "Added space")

        def on_manual_delete(
            builder: SentenceBuilder | None,
        ) -> tuple[str, str, str, str, str, SentenceBuilder]:
            state = _ensure_builder(builder)
            action = state.apply_token("del")
            return _sync_sentence_outputs(state, action or "Delete ignored")

        def on_manual_clear(
            builder: SentenceBuilder | None,
        ) -> tuple[str, str, str, str, str, SentenceBuilder]:
            state = _ensure_builder(builder)
            state.clear()
            return _sync_sentence_outputs(state, "Cleared sentence")

        def on_apply_dropdown_token(
            token: str | None,
            builder: SentenceBuilder | None,
        ) -> tuple[str, str, str, str, str, SentenceBuilder]:
            state = _ensure_builder(builder)
            if not token:
                return _sync_sentence_outputs(state, "No token selected")
            action = state.apply_token(token)
            return _sync_sentence_outputs(state, action or "No change")

        def on_reset_stabilizer(
            builder: SentenceBuilder | None,
        ) -> tuple[str, str, SentenceBuilder]:
            state = _ensure_builder(builder)
            state.reset_tracking()
            return "Stabilizer reset — ready for next sign", "Reset stabilizer", state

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
            builder: SentenceBuilder | None,
            ui_state: dict[str, Any] | None,
        ) -> tuple[Any, Any, Any, Any, Any, Any]:
            cache = _ensure_ui_state(ui_state)
            snap = cache.get("snapshot")
            if snap is None or snap[0] == cache.get("rendered_seq"):
                return (
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                )

            seq, is_valid, hand_detected, pred_label, conf, update, cam_active = snap
            cache["rendered_seq"] = seq
            state = _ensure_builder(builder)
            current_text = state.text

            dwell_text = (
                "Camera off — click Start Webcam to begin"
                if not cam_active
                else update.status_message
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
                "img_sent": current_text,
                "sb_sent": current_text,
                "char_cnt": _format_char_count(current_text),
                "action": update.committed_action or dwell_text,
            }
            prev = cache.setdefault("rendered_fields", {})
            outputs: list[Any] = []
            for key in ("status", "dwell", "img_sent", "sb_sent", "char_cnt", "action"):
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
            outputs=[image_output, image_status, image_probs, last_image_label],
        )
        image_input.change(
            fn=on_predict_image,
            inputs=[image_input, image_flip],
            outputs=[image_output, image_status, image_probs, last_image_label],
        )
        image_flip.change(
            fn=on_predict_image,
            inputs=[image_input, image_flip],
            outputs=[image_output, image_status, image_probs, last_image_label],
        )
        clear_img_btn.click(
            fn=on_clear_image,
            inputs=[],
            outputs=[image_input, image_output, image_status, image_probs, last_image_label],
        )
        add_img_sign_btn.click(
            fn=on_add_predicted_sign,
            inputs=[last_image_label, session_builder],
            outputs=sentence_sync_outputs,
        )

        # Wire sentence buttons across all tabs
        for btn in (img_space_btn, wc_space_btn, sb_space_btn):
            btn.click(
                fn=on_manual_space,
                inputs=[session_builder],
                outputs=sentence_sync_outputs,
            )
        for btn in (img_del_btn, wc_del_btn, sb_del_btn):
            btn.click(
                fn=on_manual_delete,
                inputs=[session_builder],
                outputs=sentence_sync_outputs,
            )
        for btn in (img_clear_sent_btn, wc_clear_btn, sb_clear_btn):
            btn.click(
                fn=on_manual_clear,
                inputs=[session_builder],
                outputs=sentence_sync_outputs,
            )

        sb_apply_btn.click(
            fn=on_apply_dropdown_token,
            inputs=[sb_token_dropdown, session_builder],
            outputs=sentence_sync_outputs,
        )
        wc_reset_btn.click(
            fn=on_reset_stabilizer,
            inputs=[session_builder],
            outputs=[webcam_dwell_note, sb_action_log, session_builder],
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

        # Throttled UI sync for status HTML, stabilizer note, and cross-tab textboxes
        ui_timer.tick(
            fn=on_ui_timer_tick,
            inputs=[session_builder, session_ui_state],
            outputs=[
                webcam_status,
                webcam_dwell_note,
                img_sentence_preview,
                sb_sentence_display,
                sb_char_count,
                sb_action_log,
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
