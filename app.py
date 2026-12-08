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
.asl-header {
    display: flex;
    align-items: center;
    gap: 18px;
    padding: 18px 22px;
    border-radius: 14px;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    border: 1px solid rgba(56, 189, 248, 0.25);
    margin-bottom: 14px;
}
.asl-header img {
    width: 68px;
    height: 68px;
    border-radius: 12px;
    flex-shrink: 0;
}
.asl-header h1 {
    margin: 0 0 4px 0;
    font-size: 1.75rem;
    font-weight: 700;
    color: #f8fafc;
}
.asl-header p {
    margin: 0;
    font-size: 0.96rem;
    color: #cbd5e1;
}
.asl-status-card {
    padding: 14px 16px;
    border-radius: 12px;
    border: 1px solid #334155;
    background: #0f172a;
    color: #f1f5f9;
}
.asl-status-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 8px;
}
.asl-badge-ok {
    background: rgba(16, 185, 129, 0.18);
    color: #34d399;
    border: 1px solid rgba(52, 211, 153, 0.4);
}
.asl-badge-warn {
    background: rgba(245, 158, 11, 0.18);
    color: #fbbf24;
    border: 1px solid rgba(251, 191, 36, 0.4);
}
.asl-badge-err {
    background: rgba(239, 68, 68, 0.18);
    color: #f87171;
    border: 1px solid rgba(248, 113, 113, 0.4);
}
.asl-pred-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
}
.asl-pred-sign {
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    color: #38bdf8;
}
.asl-pred-meta {
    font-size: 0.95rem;
    color: #cbd5e1;
}
.asl-progress-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: #1e293b;
    overflow: hidden;
    margin-top: 10px;
}
.asl-progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #38bdf8, #6366f1);
    transition: width 0.08s linear;
}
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


def _build_header_html() -> str:
    logo_tag = ""
    if LOGO_PATH.is_file():
        encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        logo_tag = f'<img src="data:image/png;base64,{encoded}" alt="ASL Logo" />'
    return (
        '<div class="asl-header">'
        f"{logo_tag}"
        "<div>"
        "<h1>ASL Recognition System</h1>"
        "<p>American Sign Language Alphabet Recognition &amp; Sentence Builder "
        "powered by <strong>MediaPipe Hands (21 Landmarks)</strong> &rarr; "
        "<strong>60D Bone Vectors</strong> &rarr; <strong>SVM-RBF</strong></p>"
        "</div>"
        "</div>"
    )


def _format_confidence(confidence: float | None, supports_proba: bool) -> str:
    if not supports_proba or confidence is None:
        return "N/A (model does not expose predict_proba)"
    return f"{confidence:.2%}"


def _render_image_status_html(result: InferenceResult, supports_proba: bool) -> str:
    if not result.is_valid_input:
        return (
            '<div class="asl-status-card">'
            '<span class="asl-status-badge asl-badge-err">Invalid Input</span>'
            f'<div class="asl-pred-meta">{html.escape(result.status_message)}</div>'
            "</div>"
        )

    if not result.hand_detected:
        return (
            '<div class="asl-status-card">'
            '<span class="asl-status-badge asl-badge-warn">No Hand Detected</span>'
            '<div class="asl-pred-meta">No hand landmarks were detected. '
            "Ensure a single hand is clearly visible, well-lit, and inside the frame.</div>"
            "</div>"
        )

    label_text = html.escape(result.predicted_label or "-")
    conf_text = html.escape(_format_confidence(result.confidence, supports_proba))
    return (
        '<div class="asl-status-card">'
        '<span class="asl-status-badge asl-badge-ok">Hand Detected</span>'
        '<div class="asl-pred-row">'
        f'<div class="asl-pred-sign">{label_text}</div>'
        f'<div class="asl-pred-meta">Confidence: <strong>{conf_text}</strong> '
        f"&bull; Latency: {result.latency_ms:.1f} ms</div>"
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
) -> str:
    if not is_valid_input:
        return (
            '<div class="asl-status-card">'
            '<span class="asl-status-badge asl-badge-warn">Waiting for Webcam</span>'
            '<div class="asl-pred-meta">Start the browser webcam stream to begin recognition.</div>'
            "</div>"
        )

    if not hand_detected:
        return (
            '<div class="asl-status-card">'
            '<span class="asl-status-badge asl-badge-warn">No Hand Detected</span>'
            f'<div class="asl-pred-meta">{html.escape(update.status_message)}</div>'
            '<div class="asl-progress-track"><div class="asl-progress-fill" style="width:0%"></div></div>'
            "</div>"
        )

    raw_text = html.escape(predicted_label or "-")
    stable_text = html.escape(update.smoothed_label or "Stabilizing...")
    conf_text = html.escape(_format_confidence(confidence, supports_proba))
    pct = max(0, min(100, int(round(update.dwell_progress * 100))))

    return (
        '<div class="asl-status-card">'
        '<span class="asl-status-badge asl-badge-ok">Hand Detected</span>'
        '<div class="asl-pred-row">'
        f'<div class="asl-pred-sign">{raw_text}</div>'
        f'<div class="asl-pred-meta">Smoothed: <strong>{stable_text}</strong> '
        f"&bull; Confidence: <strong>{conf_text}</strong></div>"
        "</div>"
        f'<div class="asl-pred-meta" style="margin-top:6px;">{html.escape(update.status_message)}</div>'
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
3. **Classification (`Pipeline`):** Pre-trained Scikit-learn pipeline (`{steps_md}`) standardizes the 60D vector and classifies with an RBF-kernel Support Vector Machine.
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
        gr.HTML(_build_header_html())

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
                            '<span class="asl-status-badge asl-badge-warn">Ready</span>'
                            '<div class="asl-pred-meta">Upload an ASL hand image or select an example below.</div>'
                            "</div>"
                        )
                        image_probs = gr.Label(
                            num_top_classes=5,
                            label="Confidence & Top Predictions",
                        )

                with gr.Row():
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
                gr.Markdown(
                    "Stream video directly from your **browser webcam**. "
                    "Hold a sign steady until the **Dwell Time** bar fills to append it safely without duplicates."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        webcam_input = gr.Image(
                            sources=["webcam"],
                            streaming=True,
                            type="numpy",
                            webcam_options=gr.WebcamOptions(
                                mirror=True,
                                constraints={
                                    "video": {
                                        "width": {"ideal": 320},
                                        "height": {"ideal": 240},
                                    }
                                },
                            ),
                            label="Browser Webcam Input",
                            height=380,
                        )
                        with gr.Accordion("Streaming & Stabilization Settings", open=True):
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
                                info="Gradio browser webcam already mirrors by default; enable only if your camera feed appears inverted.",
                            )

                    with gr.Column(scale=1):
                        webcam_status = gr.HTML(
                            '<div class="asl-status-card">'
                            '<span class="asl-status-badge asl-badge-warn">Waiting for Webcam</span>'
                            '<div class="asl-pred-meta">Click the camera icon on the left panel to start streaming.</div>'
                            "</div>"
                        )
                        webcam_probs = gr.Label(
                            num_top_classes=5,
                            label="Live Confidence",
                        )
                        webcam_dwell_note = gr.Textbox(
                            label="Stabilizer Status",
                            value="Waiting for webcam stream...",
                            interactive=False,
                            lines=1,
                        )
                        webcam_sentence = gr.Textbox(
                            label="Live Session Sentence",
                            placeholder="Confirmed signs from webcam appear here...",
                            interactive=False,
                            lines=2,
                        )
                        with gr.Row():
                            wc_space_btn = gr.Button("Space")
                            wc_del_btn = gr.Button("Delete")
                            wc_clear_btn = gr.Button("Clear")
                            wc_reset_btn = gr.Button("Reset Stabilizer")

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
                with gr.Row():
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
                    '<span class="asl-status-badge asl-badge-warn">No Image</span>'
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
                '<span class="asl-status-badge asl-badge-warn">Ready</span>'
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

        def on_webcam_frame(
            frame: np.ndarray | None,
            dwell_time: float,
            conf_threshold: float,
            window_size: int,
            flip: bool,
            builder: SentenceBuilder | None,
            ui_state: dict[str, Any] | None,
            request: gr.Request,
        ) -> tuple[Any, Any]:
            state = _ensure_builder(builder)
            cache = _ensure_ui_state(ui_state)
            state.configure(
                dwell_time=float(dwell_time),
                confidence_threshold=float(conf_threshold),
                window_size=int(window_size),
            )

            if frame is None:
                cache["seq"] = int(cache.get("seq", 0)) + 1
                cache["snapshot"] = (
                    cache["seq"],
                    False,
                    False,
                    None,
                    None,
                    SentenceUpdateResult(
                        text=state.text,
                        raw_label=None,
                        smoothed_label=None,
                        dwell_progress=0.0,
                        committed_label=None,
                        committed_action=None,
                        status_message="Waiting for webcam stream...",
                    ),
                )
                if cache.get("last_empty_probs"):
                    return gr.skip(), gr.skip()
                cache["last_empty_probs"] = True
                return {}, gr.skip()

            session_id = getattr(request, "session_hash", None) if request else None
            result = predictor.predict_webcam_frame(
                frame,
                flip_horizontal=bool(flip),
                session_id=session_id,
                draw_skeleton=False,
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

            seq, is_valid, hand_detected, pred_label, conf, update = snap
            cache["rendered_seq"] = seq
            state = _ensure_builder(builder)
            current_text = state.text

            new_fields = {
                "status": _render_webcam_status_html(
                    is_valid,
                    hand_detected,
                    pred_label,
                    conf,
                    update,
                    predictor.supports_proba,
                ),
                "dwell": update.status_message,
                "img_sent": current_text,
                "sb_sent": current_text,
                "char_cnt": _format_char_count(current_text),
                "action": update.committed_action or update.status_message,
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

        # Wire browser webcam streaming (lightweight outputs + queue anti-buildup)
        webcam_input.stream(
            fn=on_webcam_frame,
            inputs=[
                webcam_input,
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
            stream_every=0.05,
            time_limit=300,
            trigger_mode="once",
            concurrency_limit=None,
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
        theme=gr.themes.Soft(primary_hue="sky", secondary_hue="indigo"),
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
