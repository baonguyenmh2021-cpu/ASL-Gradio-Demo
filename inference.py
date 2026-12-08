"""ASL inference pipeline using MediaPipe Hands, 60D Bone Vectors, and SVM-RBF.

This module loads the pre-trained scikit-learn Pipeline once and provides
stateless image and webcam frame inference without modifying the trained
feature extraction geometry from ``webcam_model_bone.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence
import warnings

import cv2
import joblib
import mediapipe as mp
import numpy as np

# Project-relative paths (no machine-specific absolute paths)
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "Best_SVM_RBF_5_bone.pkl"
DEFAULT_MAPPING_PATH = BASE_DIR / "models" / "class_mapping.json"

# Exact 20 bone connections matching training and webcam_model_bone.py
BONES: tuple[tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
)

EXPECTED_NUM_LANDMARKS = 21
EXPECTED_FEATURE_DIM = len(BONES) * 3  # 20 * 3 = 60
WEBCAM_MAX_WIDTH = 320
WEBCAM_MAX_HEIGHT = 240
DEFAULT_SESSION_TTL_SECONDS = 1800.0
DEFAULT_MAX_SESSIONS = 128

# Default 28-class mapping matching integer classes_ 0..27 in Best_SVM_RBF_5_bone.pkl:
# 0..25 -> 'A'..'Z', 26 -> 'del', 27 -> 'space'
DEFAULT_CLASS_MAPPING: dict[int, str] = {
    **{idx: chr(ord("A") + idx) for idx in range(26)},
    26: "del",
    27: "space",
}


class ModelLoadError(RuntimeError):
    """Raised when the trained SVM-RBF pipeline cannot be loaded or validated."""


class MediaPipeInitError(RuntimeError):
    """Raised when MediaPipe Hands fails to initialize."""


@dataclass(slots=True)
class InferenceResult:
    """Structured output returned by ASL inference on a single image or frame."""

    hand_detected: bool
    predicted_label: str | None = None
    raw_class: int | str | None = None
    confidence: float | None = None
    top_probabilities: dict[str, float] = field(default_factory=dict)
    annotated_image: np.ndarray | None = None
    bone_vector: np.ndarray | None = None
    status_message: str = ""
    latency_ms: float = 0.0
    is_valid_input: bool = True


@dataclass(slots=True)
class _SessionDetectorEntry:
    """Holds one MediaPipe tracking Hands instance and lock per user session."""

    hands: Any
    lock: threading.Lock
    last_used: float


def resize_keep_aspect(
    rgb: np.ndarray,
    max_width: int = WEBCAM_MAX_WIDTH,
    max_height: int = WEBCAM_MAX_HEIGHT,
) -> np.ndarray:
    """Downscale an RGB frame to fit within (max_width, max_height) preserving aspect ratio."""
    h, w = rgb.shape[:2]
    if w <= max_width and h <= max_height:
        return rgb
    scale = min(max_width / w, max_height / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def load_class_mapping(
    mapping_path: Path | str | None = None,
    model_classes: Sequence[Any] | None = None,
) -> dict[Any, str]:
    """Load class index-to-label mapping or derive it safely from model classes.

    Args:
        mapping_path: Optional JSON file mapping raw class values to display labels.
        model_classes: Optional sequence of raw ``classes_`` from the loaded model.

    Returns:
        Dictionary mapping raw model class values to readable string labels.
    """
    if mapping_path is not None:
        path = Path(mapping_path)
        if path.is_file():
            raw_data = json.loads(path.read_text(encoding="utf-8"))
            parsed: dict[Any, str] = {}
            for key, value in raw_data.items():
                parsed_key: Any = int(key) if str(key).lstrip("-").isdigit() else key
                parsed[parsed_key] = str(value)
            return parsed

    if model_classes is not None and len(model_classes) > 0:
        # If the model already stores string class labels, preserve them directly.
        if all(isinstance(cls, str) for cls in model_classes):
            return {cls: cls for cls in model_classes}

        # Numeric classes (e.g. 0..27): map known indices via DEFAULT_CLASS_MAPPING.
        mapping: dict[Any, str] = {}
        for cls in model_classes:
            key = int(cls) if isinstance(cls, (int, np.integer)) else cls
            mapping[key] = DEFAULT_CLASS_MAPPING.get(key, str(key))
        return mapping

    return dict(DEFAULT_CLASS_MAPPING)


def extract_landmarks_array(hand_landmarks: Any) -> np.ndarray:
    """Convert MediaPipe hand landmarks into a (21, 3) float64 array.

    Args:
        hand_landmarks: MediaPipe ``NormalizedLandmarkList`` or an array-like
            with shape ``(21, 3)``.

    Returns:
        NumPy array of shape ``(21, 3)`` containing ``(x, y, z)`` coordinates.

    Raises:
        ValueError: If landmark count or coordinate shape does not match (21, 3).
    """
    if isinstance(hand_landmarks, np.ndarray):
        arr = np.asarray(hand_landmarks, dtype=np.float64)
        if arr.shape != (EXPECTED_NUM_LANDMARKS, 3):
            raise ValueError(
                f"Expected landmarks shape {(EXPECTED_NUM_LANDMARKS, 3)}, got {arr.shape}."
            )
        return arr

    landmark_seq = getattr(hand_landmarks, "landmark", hand_landmarks)
    landmarks = np.zeros((EXPECTED_NUM_LANDMARKS, 3), dtype=np.float64)
    count = 0
    for idx, lm in enumerate(landmark_seq):
        if idx >= EXPECTED_NUM_LANDMARKS:
            raise ValueError(
                f"Expected {EXPECTED_NUM_LANDMARKS} hand landmarks, got more than {EXPECTED_NUM_LANDMARKS}."
            )
        landmarks[idx] = [float(lm.x), float(lm.y), float(lm.z)]
        count += 1

    if count != EXPECTED_NUM_LANDMARKS:
        raise ValueError(
            f"Expected {EXPECTED_NUM_LANDMARKS} hand landmarks, got {count}."
        )
    return landmarks


def compute_bone_features(landmarks: np.ndarray) -> np.ndarray:
    """Compute the exact 60D Bone Vector feature array from 21 hand landmarks.

    For each ``(parent, child)`` pair in ``BONES``, computes
    ``landmarks[child] - landmarks[parent]`` and concatenates ``(x, y, z)``
    in the exact order used during training and ``webcam_model_bone.py``.

    Args:
        landmarks: Array-like of shape ``(21, 3)``.

    Returns:
        NumPy array of shape ``(1, 60)`` ready for pipeline prediction.

    Raises:
        ValueError: If ``landmarks`` does not have shape ``(21, 3)`` or
            contains non-finite values.
    """
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.shape != (EXPECTED_NUM_LANDMARKS, 3):
        raise ValueError(
            f"Expected landmarks shape {(EXPECTED_NUM_LANDMARKS, 3)}, got {pts.shape}."
        )
    if not np.all(np.isfinite(pts)):
        raise ValueError("Landmarks contain NaN or infinite values.")

    bone_features: list[float] = []
    for parent, child in BONES:
        bone_vector = pts[child] - pts[parent]
        bone_features.extend(bone_vector.tolist())

    if len(bone_features) != EXPECTED_FEATURE_DIM:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_DIM} bone features, got {len(bone_features)}."
        )

    return np.array(bone_features, dtype=np.float64).reshape(1, 60)


def validate_and_prepare_rgb_image(image: Any) -> np.ndarray | None:
    """Validate an incoming image and normalize it to an RGB uint8 NumPy array.

    Supports ``np.ndarray``, PIL Image-like objects (via ``np.asarray``), or
    file paths (``str`` / ``Path``). Returns ``None`` for invalid or empty inputs.
    """
    if image is None:
        return None

    if isinstance(image, (str, Path)):
        img_path = Path(image)
        if not img_path.is_file():
            return None
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    arr = np.asarray(image)
    if arr.size == 0:
        return None

    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif channels == 4:
            arr = arr[:, :, :3]
        elif channels != 3:
            return None
    else:
        return None

    if arr.shape[0] < 2 or arr.shape[1] < 2:
        return None

    if np.issubdtype(arr.dtype, np.floating):
        if np.nanmax(arr) <= 1.0 and np.nanmin(arr) >= 0.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0)
        else:
            arr = np.clip(arr, 0.0, 255.0)
        arr = arr.astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(arr)


class ASLPredictor:
    """Loads the SVM-RBF pipeline once and runs MediaPipe + Bone Vector inference."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        mapping_path: Path | str | None = DEFAULT_MAPPING_PATH,
        class_mapping: Mapping[Any, str] | None = None,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        init_mediapipe: bool = True,
        session_ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
    ) -> None:
        self.model_path = Path(model_path)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self._session_ttl_seconds = float(session_ttl_seconds)
        self._max_sessions = int(max_sessions)

        self.pipeline = self._load_pipeline(self.model_path)
        self.raw_classes = list(getattr(self.pipeline, "classes_", []))
        self.supports_proba = callable(getattr(self.pipeline, "predict_proba", None))

        if class_mapping is not None:
            self.class_mapping = dict(class_mapping)
        else:
            self.class_mapping = load_class_mapping(
                mapping_path=mapping_path,
                model_classes=self.raw_classes,
            )

        self.display_classes: list[str] = [
            self.map_label(cls) for cls in self.raw_classes
        ]
        self.has_nothing_class: bool = any(
            label.strip().lower() == "nothing" for label in self.display_classes
        )

        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._image_lock = threading.Lock()
        self._webcam_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self._static_hands: Any = None
        self._webcam_hands: Any = None
        self._session_detectors: dict[str, _SessionDetectorEntry] = {}

        if init_mediapipe:
            self._init_mediapipe_detectors()

    @staticmethod
    def _load_pipeline(model_path: Path) -> Any:
        if not model_path.is_file():
            raise ModelLoadError(
                f"Model file not found at '{model_path}'. "
                "Ensure models/Best_SVM_RBF_5_bone.pkl exists."
            )
        try:
            pipeline = joblib.load(model_path)
        except Exception as exc:  # pragma: no cover - defensive boundary
            raise ModelLoadError(
                f"Failed to load SVM pipeline from '{model_path}': {exc}"
            ) from exc

        if not hasattr(pipeline, "predict"):
            raise ModelLoadError(
                f"Loaded object from '{model_path}' does not expose a predict() method."
            )
        return pipeline

    def _create_tracking_hands(self) -> Any:
        try:
            return self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
        except Exception as exc:  # pragma: no cover - defensive boundary
            raise MediaPipeInitError(
                f"Failed to initialize MediaPipe Hands tracking detector: {exc}"
            ) from exc

    def _init_mediapipe_detectors(self) -> None:
        try:
            self._static_hands = self._mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=self.min_detection_confidence,
            )
            # Tracking mode for single-caller / non-session webcam fallback.
            self._webcam_hands = self._create_tracking_hands()
        except MediaPipeInitError:
            raise
        except Exception as exc:  # pragma: no cover - defensive boundary
            raise MediaPipeInitError(
                f"Failed to initialize MediaPipe Hands: {exc}"
            ) from exc

    def _get_session_detector(self, session_id: str) -> tuple[Any, threading.Lock]:
        """Return or create a dedicated tracking Hands instance for a session."""
        now = time.monotonic()
        evicted: list[_SessionDetectorEntry] = []
        with self._session_lock:
            expired_keys = [
                sid
                for sid, entry in self._session_detectors.items()
                if sid != session_id and (now - entry.last_used) > self._session_ttl_seconds
            ]
            for sid in expired_keys:
                evicted.append(self._session_detectors.pop(sid))

            entry = self._session_detectors.get(session_id)
            if entry is None:
                while len(self._session_detectors) >= self._max_sessions:
                    oldest_sid = min(
                        self._session_detectors,
                        key=lambda sid: self._session_detectors[sid].last_used,
                    )
                    evicted.append(self._session_detectors.pop(oldest_sid))
                entry = _SessionDetectorEntry(
                    hands=self._create_tracking_hands(),
                    lock=threading.Lock(),
                    last_used=now,
                )
                self._session_detectors[session_id] = entry
            else:
                entry.last_used = now

        for stale in evicted:
            self._close_entry(stale)
        return entry.hands, entry.lock

    @staticmethod
    def _close_entry(entry: _SessionDetectorEntry) -> None:
        with entry.lock:
            if entry.hands is not None and hasattr(entry.hands, "close"):
                entry.hands.close()
                entry.hands = None

    def release_session(self, session_id: str | None) -> bool:
        """Close and remove the MediaPipe Hands tracking detector for a finished session."""
        if not session_id:
            return False
        with self._session_lock:
            entry = self._session_detectors.pop(session_id, None)
        if entry is None:
            return False
        self._close_entry(entry)
        return True

    def active_session_count(self) -> int:
        """Return number of active per-session MediaPipe tracking detectors."""
        with self._session_lock:
            return len(self._session_detectors)

    def map_label(self, raw_class: Any) -> str:
        """Map a raw model class value to a human-readable ASL label."""
        if isinstance(raw_class, np.integer):
            key: Any = int(raw_class)
        else:
            key = raw_class
        if key in self.class_mapping:
            return self.class_mapping[key]
        return str(key)

    def predict_from_features(
        self,
        feature_vector: np.ndarray,
        top_k: int = 5,
    ) -> tuple[str, Any, float | None, dict[str, float]]:
        """Run SVM-RBF prediction on an already extracted (1, 60) Bone Vector."""
        vec = np.asarray(feature_vector, dtype=np.float64)
        if vec.shape != (1, EXPECTED_FEATURE_DIM):
            raise ValueError(
                f"Expected feature vector shape (1, {EXPECTED_FEATURE_DIM}), got {vec.shape}."
            )

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names*",
                category=UserWarning,
            )
            raw_pred = self.pipeline.predict(vec)[0]
            if isinstance(raw_pred, np.integer):
                raw_pred = int(raw_pred)

            confidence: float | None = None
            top_probs: dict[str, float] = {}
            if self.supports_proba:
                probs = self.pipeline.predict_proba(vec)[0]
                max_idx = int(np.argmax(probs))
                confidence = float(probs[max_idx])

                classes = getattr(self.pipeline, "classes_", list(range(len(probs))))
                paired = [
                    (self.map_label(cls), float(prob))
                    for cls, prob in zip(classes, probs)
                ]
                paired.sort(key=lambda item: item[1], reverse=True)
                top_probs = {label: prob for label, prob in paired[:top_k]}

        predicted_label = self.map_label(raw_pred)
        return predicted_label, raw_pred, confidence, top_probs

    def _draw_hand_skeleton(self, rgb_image: np.ndarray, hand_landmarks: Any) -> np.ndarray:
        """Draw the 21 MediaPipe hand landmarks and connections on an RGB copy."""
        annotated = rgb_image.copy()
        landmark_style = self._mp_draw.DrawingSpec(
            color=(56, 189, 248), thickness=2, circle_radius=3
        )
        connection_style = self._mp_draw.DrawingSpec(
            color=(99, 102, 241), thickness=2, circle_radius=2
        )
        self._mp_draw.draw_landmarks(
            annotated,
            hand_landmarks,
            self._mp_hands.HAND_CONNECTIONS,
            landmark_style,
            connection_style,
        )
        return annotated

    def _run_frame_inference(
        self,
        image: Any,
        detector: Any,
        lock: threading.Lock,
        flip_horizontal: bool = False,
        top_k: int = 5,
        draw_skeleton: bool = True,
        max_size: tuple[int, int] | None = None,
    ) -> InferenceResult:
        start = time.perf_counter()
        rgb = validate_and_prepare_rgb_image(image)
        if rgb is None:
            return InferenceResult(
                hand_detected=False,
                predicted_label=None,
                status_message="Invalid or empty image input.",
                is_valid_input=False,
            )

        if max_size is not None:
            rgb = resize_keep_aspect(rgb, max_width=max_size[0], max_height=max_size[1])

        if flip_horizontal:
            rgb = cv2.flip(rgb, 1)

        if detector is None:
            self._init_mediapipe_detectors()
            detector = self._static_hands

        with lock:
            results = detector.process(rgb)

        if not results or not results.multi_hand_landmarks:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            # Never feed a zero-padded 60D vector to SVM when no hand is detected.
            return InferenceResult(
                hand_detected=False,
                predicted_label=None,
                raw_class=None,
                confidence=None,
                top_probabilities={},
                annotated_image=rgb if draw_skeleton else None,
                bone_vector=None,
                status_message="No hand detected in frame.",
                latency_ms=elapsed_ms,
                is_valid_input=True,
            )

        hand_landmarks = results.multi_hand_landmarks[0]
        landmarks = extract_landmarks_array(hand_landmarks)
        bone_vector = compute_bone_features(landmarks)
        predicted_label, raw_pred, confidence, top_probs = self.predict_from_features(
            bone_vector,
            top_k=top_k,
        )
        annotated = (
            self._draw_hand_skeleton(rgb, hand_landmarks) if draw_skeleton else None
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return InferenceResult(
            hand_detected=True,
            predicted_label=predicted_label,
            raw_class=raw_pred,
            confidence=confidence,
            top_probabilities=top_probs,
            annotated_image=annotated,
            bone_vector=bone_vector,
            status_message="Hand detected",
            latency_ms=elapsed_ms,
            is_valid_input=True,
        )

    def predict_image(
        self,
        image: Any,
        flip_horizontal: bool = False,
        top_k: int = 5,
    ) -> InferenceResult:
        """Run ASL sign prediction on a static uploaded image."""
        return self._run_frame_inference(
            image=image,
            detector=self._static_hands,
            lock=self._image_lock,
            flip_horizontal=flip_horizontal,
            top_k=top_k,
            draw_skeleton=True,
            max_size=None,
        )

    def predict_webcam_frame(
        self,
        frame: Any,
        flip_horizontal: bool = False,
        top_k: int = 5,
        session_id: str | None = None,
        draw_skeleton: bool = False,
        resize_to: tuple[int, int] | None = (WEBCAM_MAX_WIDTH, WEBCAM_MAX_HEIGHT),
    ) -> InferenceResult:
        """Run ASL sign prediction on a single browser webcam frame."""
        if session_id:
            detector, lock = self._get_session_detector(session_id)
        else:
            if self._webcam_hands is None:
                self._init_mediapipe_detectors()
            detector, lock = self._webcam_hands, self._webcam_lock

        return self._run_frame_inference(
            image=frame,
            detector=detector,
            lock=lock,
            flip_horizontal=flip_horizontal,
            top_k=top_k,
            draw_skeleton=draw_skeleton,
            max_size=resize_to,
        )

    def predict_landmarks(
        self,
        landmarks: Sequence[float] | np.ndarray | None,
        mirror_x: bool = False,
        top_k: int = 5,
    ) -> InferenceResult:
        """Run 60D Bone Vector + SVM-RBF inference directly from 21 (x, y, z) landmarks.

        Used when MediaPipe HandLandmarker runs client-side in the browser and sends
        only 63 landmark coordinates instead of full video frames.
        """
        start = time.perf_counter()
        if landmarks is None:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            # Never feed a zero-padded 60D vector to SVM when no hand is detected.
            return InferenceResult(
                hand_detected=False,
                predicted_label=None,
                raw_class=None,
                confidence=None,
                top_probabilities={},
                annotated_image=None,
                bone_vector=None,
                status_message="No hand detected in frame.",
                latency_ms=elapsed_ms,
                is_valid_input=True,
            )

        try:
            arr = np.asarray(landmarks, dtype=np.float64)
            if arr.ndim == 1 and arr.size == EXPECTED_NUM_LANDMARKS * 3:
                arr = arr.reshape(EXPECTED_NUM_LANDMARKS, 3)
            elif arr.shape != (EXPECTED_NUM_LANDMARKS, 3):
                raise ValueError(
                    f"Expected 63 floats or shape (21, 3), got {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError("Landmarks contain NaN or infinite values.")
        except (TypeError, ValueError) as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return InferenceResult(
                hand_detected=False,
                predicted_label=None,
                status_message=f"Invalid landmark payload: {exc}",
                latency_ms=elapsed_ms,
                is_valid_input=False,
            )

        if mirror_x:
            arr = arr.copy()
            arr[:, 0] = 1.0 - arr[:, 0]

        bone_vector = compute_bone_features(arr)
        predicted_label, raw_pred, confidence, top_probs = self.predict_from_features(
            bone_vector,
            top_k=top_k,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return InferenceResult(
            hand_detected=True,
            predicted_label=predicted_label,
            raw_class=raw_pred,
            confidence=confidence,
            top_probabilities=top_probs,
            annotated_image=None,
            bone_vector=bone_vector,
            status_message="Hand detected",
            latency_ms=elapsed_ms,
            is_valid_input=True,
        )

    def get_model_summary(self) -> dict[str, Any]:
        """Return model metadata for inspection and UI documentation."""
        steps = []
        if hasattr(self.pipeline, "steps"):
            steps = [(name, type(est).__name__) for name, est in self.pipeline.steps]
        return {
            "model_path": str(self.model_path.relative_to(BASE_DIR))
            if self.model_path.is_relative_to(BASE_DIR)
            else self.model_path.name,
            "pipeline_steps": steps,
            "num_classes": len(self.raw_classes),
            "raw_classes": self.raw_classes,
            "display_classes": self.display_classes,
            "supports_predict_proba": self.supports_proba,
            "has_nothing_class": self.has_nothing_class,
            "feature_dim": EXPECTED_FEATURE_DIM,
            "num_bones": len(BONES),
        }

    def close(self) -> None:
        """Release MediaPipe graph resources across global and session detectors."""
        for attr in ("_static_hands", "_webcam_hands"):
            detector = getattr(self, attr, None)
            if detector is not None and hasattr(detector, "close"):
                detector.close()
                setattr(self, attr, None)
        with self._session_lock:
            entries = list(self._session_detectors.values())
            self._session_detectors.clear()
        for entry in entries:
            self._close_entry(entry)


_PREDICTOR_LOCK = threading.Lock()
_DEFAULT_PREDICTOR: ASLPredictor | None = None


def get_predictor(model_path: Path | str = DEFAULT_MODEL_PATH) -> ASLPredictor:
    """Return a lazily initialized singleton ASLPredictor loaded once at startup."""
    global _DEFAULT_PREDICTOR
    with _PREDICTOR_LOCK:
        if _DEFAULT_PREDICTOR is None:
            _DEFAULT_PREDICTOR = ASLPredictor(model_path=model_path)
        return _DEFAULT_PREDICTOR
