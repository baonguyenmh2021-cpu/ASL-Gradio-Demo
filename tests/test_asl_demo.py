"""Automated tests for ASL Recognition System (inference, sentence builder, UI)."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import WEBCAM_JS_HTML_TEMPLATE, WEBCAM_JS_ON_LOAD, create_demo, create_session_builder
from inference import (
    BONES,
    DEFAULT_MODEL_PATH,
    EXPECTED_FEATURE_DIM,
    ASLPredictor,
    ModelLoadError,
    compute_bone_features,
    extract_landmarks_array,
    resize_keep_aspect,
    validate_and_prepare_rgb_image,
)
from sentence_builder import SentenceBuilder

EXPECTED_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


@pytest.fixture(scope="module")
def predictor() -> ASLPredictor:
    """Load the shared ASLPredictor once for the test module."""
    instance = ASLPredictor(model_path=DEFAULT_MODEL_PATH)
    yield instance
    instance.close()


def test_bones_definition_matches_reference() -> None:
    assert list(BONES) == EXPECTED_BONES
    assert len(BONES) == 20


def test_bone_vector_shape_order_and_values() -> None:
    # Distinct coordinates per landmark so any index/axis swap is caught immediately
    landmarks = np.array(
        [[i * 0.01 + 0.001, i * 0.02 + 0.002, -i * 0.005] for i in range(21)],
        dtype=np.float64,
    )
    features = compute_bone_features(landmarks)

    assert features.shape == (1, EXPECTED_FEATURE_DIM)
    assert features.shape == (1, 60)

    expected = []
    for parent, child in EXPECTED_BONES:
        diff = landmarks[child] - landmarks[parent]
        expected.extend([diff[0], diff[1], diff[2]])

    np.testing.assert_allclose(features.ravel(), np.array(expected), atol=1e-12)


def test_extract_landmarks_array_from_mediapipe_like_objects() -> None:
    lm_objs = [SimpleNamespace(x=i * 0.01, y=i * 0.02, z=-i * 0.003) for i in range(21)]
    lm_list = SimpleNamespace(landmark=lm_objs)

    arr = extract_landmarks_array(lm_list)
    assert arr.shape == (21, 3)
    np.testing.assert_allclose(arr[5], [0.05, 0.10, -0.015])


def test_extract_landmarks_rejects_wrong_count() -> None:
    with pytest.raises(ValueError):
        extract_landmarks_array(np.zeros((20, 3)))
    with pytest.raises(ValueError):
        compute_bone_features(np.zeros((20, 3)))


def test_model_loading_and_metadata(predictor: ASLPredictor) -> None:
    summary = predictor.get_model_summary()
    assert summary["feature_dim"] == 60
    assert summary["num_bones"] == 20
    assert summary["num_classes"] == 28
    assert summary["supports_predict_proba"] is True
    assert summary["has_nothing_class"] is False
    assert [name for name, _ in summary["pipeline_steps"]] == ["scaler", "clf"]


def test_missing_model_raises_model_load_error(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError):
        ASLPredictor(model_path=tmp_path / "missing_model.pkl", init_mediapipe=False)


def test_prediction_with_valid_feature_vector(predictor: ASLPredictor) -> None:
    # Construct a canonical synthetic 'B'-like pose: wrist at bottom, 4 fingers straight up, thumb tucked
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[0] = [0.50, 0.80, 0.00]
    pts[1:5] = [[0.56, 0.72, -0.02], [0.55, 0.65, -0.03], [0.52, 0.60, -0.04], [0.49, 0.58, -0.04]]
    pts[5:9] = [[0.45, 0.58, -0.01], [0.45, 0.48, -0.02], [0.45, 0.40, -0.03], [0.45, 0.33, -0.03]]
    pts[9:13] = [[0.50, 0.57, -0.01], [0.50, 0.46, -0.02], [0.50, 0.38, -0.03], [0.50, 0.30, -0.03]]
    pts[13:17] = [[0.54, 0.59, -0.01], [0.54, 0.49, -0.02], [0.54, 0.41, -0.03], [0.54, 0.34, -0.03]]
    pts[17:21] = [[0.58, 0.62, -0.01], [0.58, 0.53, -0.02], [0.58, 0.46, -0.03], [0.58, 0.40, -0.03]]

    vec = compute_bone_features(pts)
    label, raw_cls, conf, top_probs = predictor.predict_from_features(vec)

    assert label in predictor.display_classes
    assert isinstance(raw_cls, (int, str))
    assert conf is not None and 0.0 <= conf <= 1.0
    assert len(top_probs) == 5
    assert abs(sum(top_probs.values()) - 1.0) <= 1.0


def test_predict_sample_images_end_to_end(predictor: ASLPredictor) -> None:
    examples_dir = Path(__file__).resolve().parent.parent / "assets" / "examples"
    sample_b = examples_dir / "sample_B.jpg"
    sample_l = examples_dir / "sample_L.jpg"
    assert sample_b.is_file() and sample_l.is_file()

    res_b = predictor.predict_image(sample_b)
    assert res_b.hand_detected is True
    assert res_b.predicted_label == "B"
    assert res_b.confidence is not None and res_b.confidence > 0.8
    assert res_b.bone_vector is not None and res_b.bone_vector.shape == (1, 60)
    assert res_b.annotated_image is not None

    res_l = predictor.predict_image(sample_l)
    assert res_l.hand_detected is True
    assert res_l.predicted_label == "L"
    assert res_l.confidence is not None and res_l.confidence > 0.8


def test_no_hand_detected_does_not_predict_or_use_zero_vector(
    predictor: ASLPredictor,
) -> None:
    blank = np.full((240, 240, 3), 240, dtype=np.uint8)
    result = predictor.predict_image(blank)

    assert result.is_valid_input is True
    assert result.hand_detected is False
    assert result.predicted_label is None
    assert result.raw_class is None
    assert result.confidence is None
    assert result.top_probabilities == {}
    assert result.bone_vector is None
    assert "No hand detected" in result.status_message


def test_invalid_images_handled_gracefully(predictor: ASLPredictor) -> None:
    assert validate_and_prepare_rgb_image(None) is None
    assert validate_and_prepare_rgb_image(np.array([])) is None
    assert validate_and_prepare_rgb_image(np.zeros((10, 10, 5), dtype=np.uint8)) is None

    res_none = predictor.predict_image(None)
    assert res_none.is_valid_input is False
    assert res_none.hand_detected is False
    assert res_none.predicted_label is None


def test_sentence_builder_letters_space_delete_clear() -> None:
    sb = SentenceBuilder()

    sb.apply_token("H")
    sb.apply_token("I")
    assert sb.text == "HI"

    sb.apply_token("space")
    assert sb.text == "HI "

    sb.apply_token("A")
    assert sb.text == "HI A"

    sb.apply_token("del")
    assert sb.text == "HI "

    sb.delete_last()
    assert sb.text == "HI"

    sb.add_space()
    assert sb.text == "HI "

    # Nothing token must not modify text
    sb.apply_token("nothing")
    assert sb.text == "HI "

    sb.clear()
    assert sb.text == ""

    # Delete on empty string is safe no-op
    sb.delete_last()
    assert sb.text == ""


def test_sentence_builder_dwell_time_and_anti_repeat() -> None:
    sb = SentenceBuilder(dwell_time=1.0, release_time=0.4, window_size=3, min_votes=2, confidence_threshold=0.5)

    # First frame: not enough votes yet
    u1 = sb.process_prediction("A", 0.90, timestamp=0.0)
    assert u1.smoothed_label is None
    assert sb.text == ""

    # Second frame: smoothed='A', dwell timer starts at t=0.1
    u2 = sb.process_prediction("A", 0.90, timestamp=0.1)
    assert u2.smoothed_label == "A"
    assert u2.committed_label is None
    assert sb.text == ""

    # Single-frame outlier with low confidence is ignored
    u_noise = sb.process_prediction("Z", 0.20, timestamp=0.5)
    assert sb.text == ""

    # Holding 'A' at t=0.6 (elapsed=0.5 < 1.0): not committed yet
    u3 = sb.process_prediction("A", 0.90, timestamp=0.6)
    assert u3.smoothed_label == "A"
    assert sb.text == ""

    # Holding 'A' past dwell_time (t=1.2, elapsed=1.1 >= 1.0): committed ONCE
    u4 = sb.process_prediction("A", 0.92, timestamp=1.2)
    assert u4.committed_label == "A"
    assert sb.text == "A"

    # Continuing to hold 'A' while streaming must NOT repeat 'AAAA'
    for t in (1.4, 1.8, 2.5, 3.5):
        u_hold = sb.process_prediction("A", 0.95, timestamp=t)
        assert u_hold.committed_label is None
    assert sb.text == "A"

    # Switching to 'B' resets lock and commits 'B' after dwell_time
    sb.process_prediction("B", 0.90, timestamp=4.0)
    sb.process_prediction("B", 0.90, timestamp=4.1)  # smoothed='B', candidate_since=4.1
    u_b = sb.process_prediction("B", 0.90, timestamp=5.2)
    assert u_b.committed_label == "B"
    assert sb.text == "AB"

    # Releasing hand for >= release_time allows repeating 'B' (e.g., double letters)
    for t in (5.3, 5.4, 5.5, 6.0):
        sb.process_prediction(None, None, timestamp=t)
    sb.process_prediction("B", 0.90, timestamp=6.1)
    sb.process_prediction("B", 0.90, timestamp=6.2)
    u_b2 = sb.process_prediction("B", 0.90, timestamp=7.3)
    assert u_b2.committed_label == "B"
    assert sb.text == "ABB"


def test_session_builders_are_isolated() -> None:
    s1 = create_session_builder()
    s2 = create_session_builder()
    assert s1 is not s2
    s1.apply_token("A")
    assert s1.text == "A"
    assert s2.text == ""


def test_resize_keep_aspect_preserves_ratio_and_bounds() -> None:
    img_4_3 = np.zeros((480, 640, 3), dtype=np.uint8)
    r1 = resize_keep_aspect(img_4_3, max_width=320, max_height=240)
    assert r1.shape == (240, 320, 3)

    img_16_9 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    r2 = resize_keep_aspect(img_16_9, max_width=320, max_height=240)
    assert r2.shape == (180, 320, 3)

    small = np.zeros((150, 200, 3), dtype=np.uint8)
    r3 = resize_keep_aspect(small, max_width=320, max_height=240)
    assert r3 is small


def test_per_session_tracking_detector_isolation_and_cleanup() -> None:
    local_pred = ASLPredictor(model_path=DEFAULT_MODEL_PATH)
    try:
        sample_b = Path(__file__).resolve().parent.parent / "assets" / "examples" / "sample_B.jpg"
        assert local_pred.active_session_count() == 0

        res1 = local_pred.predict_webcam_frame(sample_b, session_id="sess-1", draw_skeleton=False)
        res2 = local_pred.predict_webcam_frame(sample_b, session_id="sess-2", draw_skeleton=False)

        assert res1.hand_detected is True and res1.predicted_label == "B"
        assert res2.hand_detected is True and res2.predicted_label == "B"
        assert res1.annotated_image is None
        assert local_pred.active_session_count() == 2

        d1, lock1 = local_pred._get_session_detector("sess-1")
        d2, lock2 = local_pred._get_session_detector("sess-2")
        assert d1 is not d2
        assert lock1 is not lock2

        assert local_pred.release_session("sess-1") is True
        assert local_pred.release_session("sess-1") is False
        assert local_pred.active_session_count() == 1

        assert local_pred.release_session("sess-2") is True
        assert local_pred.active_session_count() == 0
    finally:
        local_pred.close()


def test_argmax_equivalence_check_on_support_vectors(predictor: ASLPredictor) -> None:
    import warnings

    scaler = predictor.pipeline.named_steps["scaler"]
    clf = predictor.pipeline.named_steps["clf"]
    raw_sv = scaler.inverse_transform(clf.support_vectors_)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        preds = predictor.pipeline.predict(raw_sv)
        probs = predictor.pipeline.predict_proba(raw_sv)
    argmax_preds = predictor.pipeline.classes_[np.argmax(probs, axis=1)]
    mismatches = int(np.sum(preds != argmax_preds))
    # Platt scaling in SVC(probability=True) can disagree with decision_function argmax,
    # confirming why predict() must be retained for exact label fidelity.
    assert mismatches > 0


def test_predict_landmarks_valid_none_invalid_and_mirror(predictor: ASLPredictor) -> None:
    # 1. None landmarks -> no hand detected, never passes zero vector to SVM
    res_none = predictor.predict_landmarks(None)
    assert res_none.is_valid_input is True
    assert res_none.hand_detected is False
    assert res_none.predicted_label is None
    assert res_none.bone_vector is None

    # 2. Invalid shape / non-finite values handled safely
    res_short = predictor.predict_landmarks([0.1, 0.2, 0.3])
    assert res_short.is_valid_input is False
    assert res_short.hand_detected is False

    res_nan = predictor.predict_landmarks([float("nan")] * 63)
    assert res_nan.is_valid_input is False
    assert res_nan.hand_detected is False

    # 3. Valid 63 floats + mirror_x equivalence
    import cv2

    sample_l = Path(__file__).resolve().parent.parent / "assets" / "examples" / "sample_L.jpg"
    rgb = cv2.cvtColor(cv2.imread(str(sample_l)), cv2.COLOR_BGR2RGB)
    r_mp = predictor._static_hands.process(rgb)
    pts = extract_landmarks_array(r_mp.multi_hand_landmarks[0])

    res_direct = predictor.predict_landmarks(pts.ravel().tolist(), mirror_x=False)
    assert res_direct.hand_detected is True
    assert res_direct.predicted_label == "L"
    assert res_direct.confidence is not None and res_direct.confidence > 0.85

    pts_raw = pts.copy()
    pts_raw[:, 0] = 1.0 - pts_raw[:, 0]
    res_mirrored = predictor.predict_landmarks(pts_raw.ravel().tolist(), mirror_x=True)
    assert res_mirrored.hand_detected is True
    assert res_mirrored.predicted_label == "L"
    np.testing.assert_allclose(res_mirrored.bone_vector, res_direct.bone_vector, atol=1e-12)


def test_gradio_blocks_app_constructs_cleanly(predictor: ASLPredictor) -> None:
    demo = create_demo(predictor=predictor)
    assert demo is not None
    assert demo.title == "ASL Recognition System"
    assert "asl-cam-canvas" in WEBCAM_JS_HTML_TEMPLATE
    assert "BONES" in WEBCAM_JS_ON_LOAD
    assert "'landmarks'" in WEBCAM_JS_ON_LOAD

    cfg = demo.get_config_file()
    lm_deps = [
        dep for dep in cfg["dependencies"]
        if dep.get("api_name") == "on_webcam_landmarks"
    ]
    unload_deps = [
        dep for dep in cfg["dependencies"]
        if any(len(t) >= 2 and t[1] == "unload" for t in dep.get("targets", []))
    ]
    assert len(lm_deps) == 1
    lm_dep = lm_deps[0]
    assert lm_dep["trigger_mode"] == "always_last"
    assert demo.fns[lm_dep["id"]].queue is False
    assert len(lm_dep["outputs"]) == 2
    assert len(unload_deps) == 1
