"""Benchmark script for ASL Real-time Webcam pipeline (Stage 0 baseline & Stage 1+).

Measures:
(a) Direct `ASLPredictor.predict_webcam_frame` latency and FPS capacity.
(b) End-to-end Gradio `.stream` latency, FPS, payload size, and 2-minute drift
    over the real Gradio HTTP/SSE queue (`/gradio_api/queue/join` + `/queue/data`),
    plus a queue-pressure test for `trigger_mode` / stale-frame accumulation.
(c) Classification equivalence between `predict()` and `argmax(predict_proba())`,
    and accuracy/confidence impact across input resolutions (1920x1440, 640x480, 320x240).
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
from io import BytesIO
import json
from pathlib import Path
import platform
import socket
import statistics
import sys
import threading
import time
import uuid
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_demo
from inference import ASLPredictor, DEFAULT_MODEL_PATH, extract_landmarks_array


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_webcam_frame(sample_path: Path, width: int, height: int) -> np.ndarray:
    """Create a realistic webcam frame (RGB) by letterbox-padding a sample hand photo."""
    bgr = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Missing sample image: {sample_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(width / w, height / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((height, width, 3), 210, dtype=np.uint8)
    y0 = (height - new_h) // 2
    x0 = (width - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _encode_data_url_jpeg(rgb_frame: np.ndarray, quality: int = 85) -> str:
    pil = Image.fromarray(rgb_frame)
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@dataclass
class MicroBenchResult:
    resolution: str
    frames: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float
    max_fps: float
    detected_count: int
    last_label: str | None
    last_confidence: float | None


def benchmark_direct_inference(
    predictor: ASLPredictor,
    sample_path: Path,
    resolutions: list[tuple[int, int]],
    frames: int = 100,
    warmup: int = 10,
) -> list[MicroBenchResult]:
    results: list[MicroBenchResult] = []
    for width, height in resolutions:
        frame = _make_webcam_frame(sample_path, width, height)
        for _ in range(warmup):
            predictor.predict_webcam_frame(frame, flip_horizontal=False)

        latencies: list[float] = []
        detected = 0
        last_label = None
        last_conf = None
        for _ in range(frames):
            t0 = time.perf_counter()
            res = predictor.predict_webcam_frame(frame, flip_horizontal=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt_ms)
            if res.hand_detected:
                detected += 1
                last_label = res.predicted_label
                last_conf = res.confidence

        mean_ms = statistics.mean(latencies)
        results.append(
            MicroBenchResult(
                resolution=f"{width}x{height}",
                frames=frames,
                mean_ms=mean_ms,
                p50_ms=_percentile(latencies, 50),
                p95_ms=_percentile(latencies, 95),
                max_ms=max(latencies),
                max_fps=1000.0 / mean_ms if mean_ms > 0 else 0.0,
                detected_count=detected,
                last_label=last_label,
                last_confidence=last_conf,
            )
        )
    return results


def check_accuracy_and_argmax(predictor: ASLPredictor) -> dict[str, Any]:
    """Verify resize accuracy on sample images and predict() vs argmax(predict_proba())."""
    samples = [
        ("B", ROOT_DIR / "assets" / "examples" / "sample_B.jpg"),
        ("L", ROOT_DIR / "assets" / "examples" / "sample_L.jpg"),
    ]
    resize_checks = []
    for expected, path in samples:
        for w, h in ((1920, 1440), (640, 480), (320, 240)):
            frame = _make_webcam_frame(path, w, h)
            res = predictor.predict_webcam_frame(frame, flip_horizontal=False)
            resize_checks.append(
                {
                    "expected": expected,
                    "resolution": f"{w}x{h}",
                    "hand_detected": res.hand_detected,
                    "predicted": res.predicted_label,
                    "confidence": round(res.confidence, 4) if res.confidence is not None else None,
                    "correct": res.predicted_label == expected,
                }
            )

    # Check predict() vs argmax(predict_proba()) across support vectors and synthetic samples
    clf = predictor.pipeline.named_steps["clf"]
    scaler = predictor.pipeline.named_steps["scaler"]
    raw_sv = scaler.inverse_transform(clf.support_vectors_)
    rng = np.random.default_rng(42)
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names*",
            category=UserWarning,
        )
        sv_preds = predictor.pipeline.predict(raw_sv)
        sv_probs = predictor.pipeline.predict_proba(raw_sv)
        sv_argmax = predictor.pipeline.classes_[np.argmax(sv_probs, axis=1)]
        sv_mismatches = int(np.sum(sv_preds != sv_argmax))

        near_sv = raw_sv + rng.normal(0.0, 0.01, size=raw_sv.shape)
        near_preds = predictor.pipeline.predict(near_sv)
        near_probs = predictor.pipeline.predict_proba(near_sv)
        near_argmax = predictor.pipeline.classes_[np.argmax(near_probs, axis=1)]
        near_mismatches = int(np.sum(near_preds != near_argmax))

        ood = rng.normal(0.0, 0.15, size=(500, 60))
        ood_preds = predictor.pipeline.predict(ood)
        ood_probs = predictor.pipeline.predict_proba(ood)
        ood_argmax = predictor.pipeline.classes_[np.argmax(ood_probs, axis=1)]
        ood_mismatches = int(np.sum(ood_preds != ood_argmax))

    total_tested = int(len(raw_sv) + len(near_sv) + len(ood))
    mismatches = sv_mismatches + near_mismatches + ood_mismatches

    return {
        "resize_checks": resize_checks,
        "argmax_total_tested": total_tested,
        "argmax_sv_mismatches": sv_mismatches,
        "argmax_near_sv_mismatches": near_mismatches,
        "argmax_ood_mismatches": ood_mismatches,
        "argmax_mismatches": mismatches,
        "argmax_equivalent": mismatches == 0,
    }


def _inspect_realtime_dependency(base_url: str) -> dict[str, Any]:
    resp = httpx.get(f"{base_url}/config", timeout=15.0)
    resp.raise_for_status()
    cfg = resp.json()

    comp_by_id = {c["id"]: c for c in cfg["components"]}

    # Stage 2: look for `on_webcam_landmarks` (`queue=False` / `/gradio_api/run/on_webcam_landmarks`)
    for dep in cfg["dependencies"]:
        if dep.get("api_name") == "on_webcam_landmarks":
            input_comps = [comp_by_id[cid] for cid in dep["inputs"]]
            return {
                "mode": "landmarks",
                "fn_index": dep["id"],
                "api_name": dep["api_name"],
                "trigger_id": dep["targets"][0][0],
                "trigger_mode": dep.get("trigger_mode"),
                "queue": dep.get("queue"),
                "stream_every": 1.0 / 30.0,
                "concurrency_limit": dep.get("concurrency_limit"),
                "input_count": len(dep["inputs"]),
                "output_count": len(dep["outputs"]),
                "input_components": input_comps,
            }

    # Stage 0 / 1 fallback: look for `.stream`
    stream_dep = None
    for dep in cfg["dependencies"]:
        for target in dep.get("targets", []):
            if len(target) >= 2 and target[1] == "stream":
                stream_dep = dep
                break
        if stream_dep is not None:
            break

    if stream_dep is None:
        raise RuntimeError("No realtime webcam dependency found in Gradio /config")

    input_comps = [comp_by_id[cid] for cid in stream_dep["inputs"]]
    return {
        "mode": "stream",
        "fn_index": stream_dep["id"],
        "trigger_id": stream_dep["targets"][0][0],
        "trigger_mode": stream_dep.get("trigger_mode"),
        "queue": stream_dep.get("queue", True),
        "stream_every": float(stream_dep.get("stream_every", 0.5)),
        "concurrency_limit": stream_dep.get("concurrency_limit"),
        "input_count": len(stream_dep["inputs"]),
        "output_count": len(stream_dep["outputs"]),
        "input_components": input_comps,
    }


def _build_stream_data(
    input_comps: list[dict[str, Any]],
    image_data_url: str,
) -> list[Any]:
    data: list[Any] = []
    for comp in input_comps:
        ctype = comp.get("type")
        props = comp.get("props", {})
        if ctype == "image":
            data.append(
                {
                    "url": image_data_url,
                    "meta": {"_type": "gradio.FileData"},
                }
            )
        elif ctype == "state":
            data.append(None)
        else:
            data.append(props.get("value"))
    return data


def benchmark_direct_landmarks(
    predictor: ASLPredictor,
    sample_path: Path,
    frames: int = 200,
    warmup: int = 10,
) -> MicroBenchResult:
    """Measure direct Stage 2 `predict_landmarks` latency from 63 coordinates."""
    img_res = predictor.predict_image(sample_path)
    if not img_res.hand_detected:
        raise RuntimeError(f"Could not detect hand in {sample_path}")
    # Extract raw 63 floats via MediaPipe once, then benchmark pure landmark->SVM inference
    rgb = cv2.cvtColor(cv2.imread(str(sample_path)), cv2.COLOR_BGR2RGB)
    r_mp = predictor._static_hands.process(rgb)
    flat63 = extract_landmarks_array(r_mp.multi_hand_landmarks[0]).ravel().tolist()

    for _ in range(warmup):
        predictor.predict_landmarks(flat63, mirror_x=False)

    latencies: list[float] = []
    last_label = None
    last_conf = None
    for _ in range(frames):
        t0 = time.perf_counter()
        res = predictor.predict_landmarks(flat63, mirror_x=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        last_label = res.predicted_label
        last_conf = res.confidence

    mean_ms = statistics.mean(latencies)
    return MicroBenchResult(
        resolution="63-float-landmarks",
        frames=frames,
        mean_ms=mean_ms,
        p50_ms=_percentile(latencies, 50),
        p95_ms=_percentile(latencies, 95),
        max_ms=max(latencies),
        max_fps=1000.0 / mean_ms if mean_ms > 0 else 0.0,
        detected_count=frames,
        last_label=last_label,
        last_confidence=last_conf,
    )


def run_gradio_landmarks_benchmark(
    base_url: str,
    info: dict[str, Any],
    predictor: ASLPredictor,
    sample_path: Path,
    duration_s: float,
    stress_s: float,
) -> dict[str, Any]:
    """Benchmark Stage 2 `/gradio_api/run/on_webcam_landmarks` (`queue=False`, 63 floats)."""
    rgb = cv2.cvtColor(cv2.imread(str(sample_path)), cv2.COLOR_BGR2RGB)
    r_mp = predictor._static_hands.process(rgb)
    pts = extract_landmarks_array(r_mp.multi_hand_landmarks[0])
    # Simulate raw unmirrored browser landmarks so mirror_x=True flips to selfie orientation
    pts_raw = pts.copy()
    pts_raw[:, 0] = 1.0 - pts_raw[:, 0]
    flat63 = [round(float(v), 5) for v in pts_raw.ravel().tolist()]

    payload_data = _build_stream_data(info["input_components"], "")
    request_body = {
        "data": payload_data,
        "event_data": {"landmarks": flat63},
        "fn_index": info["fn_index"],
        "trigger_id": info["trigger_id"],
    }
    req_bytes = len(json.dumps(request_body).encode("utf-8"))
    endpoint = f"{base_url}/gradio_api/run/{info['api_name']}"

    def _run_session(session_duration_s: float, cadence_s: float) -> dict[str, Any]:
        session_hash = uuid.uuid4().hex[:11]
        body = {**request_body, "session_hash": session_hash}
        records: list[dict[str, Any]] = []
        errors = 0
        t0 = time.perf_counter()
        step = 0
        with httpx.Client(timeout=15.0) as client:
            # Warmup 1 call to initialize session state
            client.post(endpoint, json=body).raise_for_status()
            t0 = time.perf_counter()
            while True:
                now = time.perf_counter()
                if now - t0 >= session_duration_s:
                    break
                target_t = t0 + step * cadence_s
                if now < target_t:
                    time.sleep(min(0.002, target_t - now))
                    continue
                step += 1
                t_send = time.perf_counter()
                try:
                    resp = client.post(endpoint, json=body)
                    resp.raise_for_status()
                    t_recv = time.perf_counter()
                    records.append(
                        {
                            "t_send": t_send,
                            "t_recv": t_recv,
                            "latency_ms": (t_recv - t_send) * 1000.0,
                            "payload_bytes": len(resp.content),
                        }
                    )
                except Exception:
                    errors += 1

        total_elapsed = time.perf_counter() - t0
        lats = [r["latency_ms"] for r in records]
        sizes = [r["payload_bytes"] for r in records]
        window = min(20.0, max(1.0, session_duration_s / 3.0))
        early = [r["latency_ms"] for r in records if (r["t_recv"] - t0) <= window]
        late = [r["latency_ms"] for r in records if (r["t_recv"] - t0) >= max(0.0, total_elapsed - window)]
        return {
            "duration_s": round(total_elapsed, 2),
            "cadence_s": round(cadence_s, 4),
            "submitted": len(records) + errors,
            "completed": len(records),
            "errors": errors,
            "fps": round(len(records) / total_elapsed, 2) if total_elapsed > 0 else 0.0,
            "mean_ms": round(statistics.mean(lats), 2) if lats else 0.0,
            "p50_ms": round(_percentile(lats, 50), 2) if lats else 0.0,
            "p95_ms": round(_percentile(lats, 95), 2) if lats else 0.0,
            "max_ms": round(max(lats), 2) if lats else 0.0,
            "early_mean_ms": round(statistics.mean(early), 2) if early else 0.0,
            "late_mean_ms": round(statistics.mean(late), 2) if late else 0.0,
            "early_p95_ms": round(_percentile(early, 95), 2) if early else 0.0,
            "late_p95_ms": round(_percentile(late, 95), 2) if late else 0.0,
            "avg_response_bytes": round(statistics.mean(sizes), 1) if sizes else 0.0,
        }

    paced_run = _run_session(session_duration_s=duration_s, cadence_s=1.0 / 30.0)
    stress_run = (
        _run_session(session_duration_s=stress_s, cadence_s=1.0 / 30.0)
        if stress_s > 0
        else {}
    )
    return {
        "stream_config": {
            "mode": "client_mediapipe_landmarks",
            "fn_index": info["fn_index"],
            "api_name": info["api_name"],
            "trigger_mode": info["trigger_mode"],
            "queue": info["queue"],
            "stream_every": round(1.0 / 30.0, 4),
            "input_count": info["input_count"],
            "output_count": info["output_count"],
            "request_payload_bytes": req_bytes,
        },
        "paced_run": paced_run,
        "stress_30hz_run": stress_run,
    }


def run_gradio_stream_benchmark(
    base_url: str,
    sample_path: Path,
    frame_width: int,
    frame_height: int,
    duration_s: float,
    stress_s: float,
) -> dict[str, Any]:
    """Benchmark Gradio 6.33 `.stream()` protocol:
    1) POST /gradio_api/queue/join -> starts streaming event_id
    2) GET /gradio_api/queue/data?session_hash=... -> receives `process_streaming`
    3) POST /gradio_api/stream/{event_id} -> pushes each subsequent frame
    4) POST /gradio_api/stream/{event_id}/close -> closes stream cleanly
    If output includes an image file path (webcam_output in baseline), also measures
    fetching that output image to reflect full browser render latency.
    """
    info = _inspect_realtime_dependency(base_url)
    frame_rgb = _make_webcam_frame(sample_path, frame_width, frame_height)
    data_url = _encode_data_url_jpeg(frame_rgb)
    payload_data = _build_stream_data(info["input_components"], data_url)
    stream_every = info["stream_every"]
    trigger_mode = info["trigger_mode"]

    def _run_stream_session(
        session_duration_s: float,
        paced_wait_pending: bool,
        cadence_s: float,
    ) -> dict[str, Any]:
        session_hash = uuid.uuid4().hex[:11]
        lock = threading.Lock()
        pending_t_send: list[float] = []
        records: list[dict[str, Any]] = []
        stop_event = threading.Event()
        first_ready = threading.Event()
        frame_done = threading.Event()
        event_id_box: list[str] = []

        def _sse_worker() -> None:
            sse_url = f"{base_url}/gradio_api/queue/data?session_hash={session_hash}"
            with httpx.Client(timeout=None) as sse_client:
                with sse_client.stream("GET", sse_url) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if stop_event.is_set():
                            break
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw:
                            continue
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue

                        mtype = msg.get("msg")
                        if mtype in ("process_streaming", "process_completed"):
                            sse_t = time.perf_counter()
                            fetch_bytes = 0
                            # If output contains an image FileData with path/url, fetch it like browser <img>
                            out_data = msg.get("output", {}).get("data", [])
                            if out_data and isinstance(out_data[0], dict):
                                img_url = out_data[0].get("url")
                                img_path = out_data[0].get("path")
                                fetch_target = None
                                if img_url:
                                    fetch_target = img_url if img_url.startswith("http") else f"{base_url}{img_url}"
                                elif img_path:
                                    fetch_target = f"{base_url}/gradio_api/file={img_path}"
                                if fetch_target:
                                    try:
                                        fr = sse_client.get(fetch_target, timeout=5.0)
                                        fetch_bytes = len(fr.content)
                                    except Exception:
                                        pass
                            recv_t = time.perf_counter()
                            with lock:
                                send_t = pending_t_send.pop(0) if pending_t_send else None
                            if send_t is not None:
                                records.append(
                                    {
                                        "t_send": send_t,
                                        "t_recv": recv_t,
                                        "sse_latency_ms": (sse_t - send_t) * 1000.0,
                                        "latency_ms": (recv_t - send_t) * 1000.0,
                                        "payload_bytes": len(raw.encode("utf-8")) + fetch_bytes,
                                        "success": bool(msg.get("success", True)),
                                    }
                                )
                            first_ready.set()
                            frame_done.set()
                        elif mtype == "close_stream":
                            break

        with httpx.Client(timeout=30.0) as client:
            t0 = time.perf_counter()
            with lock:
                pending_t_send.append(t0)
            jr = client.post(
                f"{base_url}/gradio_api/queue/join",
                json={
                    "data": payload_data,
                    "event_data": None,
                    "fn_index": info["fn_index"],
                    "trigger_id": info["trigger_id"],
                    "session_hash": session_hash,
                },
            )
            jr.raise_for_status()
            event_id = jr.json()["event_id"]
            event_id_box.append(event_id)

            sse_thread = threading.Thread(target=_sse_worker, daemon=True)
            sse_thread.start()
            first_ready.wait(timeout=15.0)

            submitted = 1
            skipped = 0
            errors = 0
            t_start = time.perf_counter()
            step = 1
            while True:
                now = time.perf_counter()
                if now - t_start >= session_duration_s:
                    break
                target_t = t_start + step * cadence_s
                if now < target_t:
                    time.sleep(min(0.005, target_t - now))
                    continue
                step += 1

                if paced_wait_pending and not frame_done.is_set():
                    skipped += 1
                    continue

                frame_done.clear()
                t_send = time.perf_counter()
                with lock:
                    if not paced_wait_pending and len(pending_t_send) >= 2:
                        # Gradio /stream/{event_id} overwrites event.data while a previous
                        # iteration is running; replace the queued slot with the newest frame.
                        pending_t_send[-1] = t_send
                    else:
                        pending_t_send.append(t_send)
                try:
                    sr = client.post(
                        f"{base_url}/gradio_api/stream/{event_id}",
                        json={
                            "data": payload_data,
                            "event_data": None,
                            "fn_index": info["fn_index"],
                            "trigger_id": info["trigger_id"],
                            "session_hash": session_hash,
                        },
                    )
                    sr.raise_for_status()
                    submitted += 1
                except Exception:
                    errors += 1
                    with lock:
                        if t_send in pending_t_send:
                            pending_t_send.remove(t_send)

            frame_done.wait(timeout=3.0)
            total_elapsed = time.perf_counter() - t0
            stop_event.set()
            try:
                client.post(f"{base_url}/gradio_api/stream/{event_id}/close", timeout=5.0)
            except Exception:
                pass
            sse_thread.join(timeout=3.0)

        latencies = [r["latency_ms"] for r in records]
        sse_latencies = [r["sse_latency_ms"] for r in records]
        payload_sizes = [r["payload_bytes"] for r in records]
        window = min(20.0, max(1.0, session_duration_s / 3.0))
        early = [r["latency_ms"] for r in records if (r["t_recv"] - t0) <= window]
        late = [r["latency_ms"] for r in records if (r["t_recv"] - t0) >= max(0.0, total_elapsed - window)]

        return {
            "duration_s": round(total_elapsed, 2),
            "cadence_s": cadence_s,
            "submitted": submitted,
            "skipped_while_pending": skipped,
            "completed": len(records),
            "errors": errors,
            "fps": round(len(records) / total_elapsed, 2) if total_elapsed > 0 else 0.0,
            "sse_mean_ms": round(statistics.mean(sse_latencies), 2) if sse_latencies else 0.0,
            "mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p50_ms": round(_percentile(latencies, 50), 2) if latencies else 0.0,
            "p95_ms": round(_percentile(latencies, 95), 2) if latencies else 0.0,
            "max_ms": round(max(latencies), 2) if latencies else 0.0,
            "early_mean_ms": round(statistics.mean(early), 2) if early else 0.0,
            "late_mean_ms": round(statistics.mean(late), 2) if late else 0.0,
            "early_p95_ms": round(_percentile(early, 95), 2) if early else 0.0,
            "late_p95_ms": round(_percentile(late, 95), 2) if late else 0.0,
            "avg_response_bytes": round(statistics.mean(payload_sizes), 1) if payload_sizes else 0.0,
        }

    paced_run = _run_stream_session(
        session_duration_s=duration_s,
        paced_wait_pending=True,
        cadence_s=stream_every,
    )
    stress_run: dict[str, Any] = {}
    if stress_s > 0:
        stress_run = _run_stream_session(
            session_duration_s=stress_s,
            paced_wait_pending=False,
            cadence_s=0.05,
        )

    return {
        "stream_config": {
            "fn_index": info["fn_index"],
            "trigger_mode": trigger_mode,
            "stream_every": stream_every,
            "concurrency_limit": info["concurrency_limit"],
            "input_count": info["input_count"],
            "output_count": info["output_count"],
            "request_frame_resolution": f"{frame_width}x{frame_height}",
            "request_data_url_bytes": len(data_url.encode("ascii")),
        },
        "paced_run": paced_run,
        "stress_20hz_run": stress_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ASL Real-time Webcam pipeline")
    parser.add_argument("--stage", default="baseline", help="Label for benchmark run")
    parser.add_argument("--duration", type=float, default=120.0, help="Continuous stream duration in seconds")
    parser.add_argument("--stress-seconds", type=float, default=10.0, help="20 Hz burst test duration")
    parser.add_argument("--frame-width", type=int, default=640)
    parser.add_argument("--frame-height", type=int, default=480)
    parser.add_argument("--micro-frames", type=int, default=80)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    sample_b = ROOT_DIR / "assets" / "examples" / "sample_B.jpg"
    predictor = ASLPredictor(model_path=DEFAULT_MODEL_PATH)
    port = _pick_free_port()
    demo = create_demo()
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        prevent_thread_lock=True,
        quiet=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        info = _inspect_realtime_dependency(base_url)
        micro = benchmark_direct_inference(
            predictor,
            sample_b,
            resolutions=[(640, 480), (320, 240)],
            frames=args.micro_frames,
        )
        if info["mode"] == "landmarks":
            micro.append(benchmark_direct_landmarks(predictor, sample_b, frames=max(args.micro_frames, 100)))
        accuracy = check_accuracy_and_argmax(predictor)

        if info["mode"] == "landmarks":
            stream_report = run_gradio_landmarks_benchmark(
                base_url=base_url,
                info=info,
                predictor=predictor,
                sample_path=sample_b,
                duration_s=args.duration,
                stress_s=args.stress_seconds,
            )
        else:
            stream_report = run_gradio_stream_benchmark(
                base_url=base_url,
                sample_path=sample_b,
                frame_width=args.frame_width,
                frame_height=args.frame_height,
                duration_s=args.duration,
                stress_s=args.stress_seconds,
            )
    finally:
        demo.close()
        predictor.close()

    report = {
        "stage": args.stage,
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
        },
        "micro_predict_webcam_frame": [asdict(m) for m in micro],
        "accuracy_and_argmax": accuracy,
        "gradio_stream": stream_report,
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
