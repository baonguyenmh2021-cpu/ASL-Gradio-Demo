"""Extract raw 3D hand landmarks (63 features) from ASL images.

Processes all valid images across 28 classes (A-Z, del, space), skipping the
``nothing`` class and applying no per-class sample cap or wrist normalization,
then exports the dataset to ``data/processed/asl_data_final.csv``.
"""

from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

import cv2
import mediapipe as mp
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw" / "asl_alphabet_train"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CSV_FILENAME = "asl_data_final.csv"

SKIP_LABELS = {"nothing"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

_WORKER_HANDS = None


def _close_worker() -> None:
    global _WORKER_HANDS
    if _WORKER_HANDS is not None:
        _WORKER_HANDS.close()
        _WORKER_HANDS = None


def _resolve_raw_dir(raw_dir: Path) -> Path:
    nested = raw_dir / raw_dir.name
    if nested.is_dir() and not any(
        d.is_dir() and d.name == "A" for d in raw_dir.iterdir()
    ):
        return nested
    return raw_dir


def _init_worker(min_detection_confidence: float) -> None:
    global _WORKER_HANDS
    # Keep OpenCV single-threaded inside each worker to avoid thread oversubscription.
    cv2.setNumThreads(1)
    mp_hands = mp.solutions.hands
    _WORKER_HANDS = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=min_detection_confidence,
    )
    atexit.register(_close_worker)


def _extract_label_records(
    args: tuple[str, list[str]],
) -> tuple[str, int, list[list[float | str]]]:
    label, img_paths = args
    global _WORKER_HANDS
    hands = _WORKER_HANDS
    rows: list[list[float | str]] = []

    for img_path in img_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue

        results = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not results.multi_hand_landmarks:
            continue

        for hand_landmarks in results.multi_hand_landmarks:
            landmarks: list[float | str] = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            landmarks.append(label)
            rows.append(landmarks)

    return label, len(img_paths), rows


def collect_landmarks(
    raw_dir: Path = RAW_DATA_DIR,
    output_csv: Path = PROCESSED_DIR / CSV_FILENAME,
    min_detection_confidence: float = 0.3,
    workers: int | None = None,
) -> Path:
    resolved_raw = _resolve_raw_dir(raw_dir)
    if not resolved_raw.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục ảnh gốc: {resolved_raw}"
        )

    labels = sorted(
        d.name
        for d in resolved_raw.iterdir()
        if d.is_dir() and d.name.lower() not in SKIP_LABELS
    )
    if not labels:
        raise RuntimeError(
            f"Thư mục {resolved_raw} không có lớp ảnh hợp lệ nào (ngoài {SKIP_LABELS})."
        )

    label_tasks: list[tuple[str, list[str]]] = []
    total_images = 0
    for label in labels:
        label_dir = resolved_raw / label
        img_paths = sorted(
            str(p)
            for p in label_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        label_tasks.append((label, img_paths))
        total_images += len(img_paths)

    cpu_total = os.cpu_count() or 4
    num_workers = workers if workers is not None else min(max(1, cpu_total - 1), 10)
    num_workers = max(1, min(num_workers, len(label_tasks)))

    print(
        f"Bắt đầu trích xuất toàn bộ {len(labels)} lớp ({total_images:,} ảnh, bỏ qua {sorted(SKIP_LABELS)}) "
        f"với {num_workers} worker...",
        flush=True,
    )
    t0 = time.perf_counter()

    all_rows: list[list[float | str]] = []
    if num_workers == 1:
        _init_worker(min_detection_confidence)
        try:
            for task in label_tasks:
                label, seen, rows = _extract_label_records(task)
                all_rows.extend(rows)
                print(
                    f"[OK] Lớp {label:>5}: thu được {len(rows):>4}/{seen} mẫu.",
                    flush=True,
                )
        finally:
            if _WORKER_HANDS is not None:
                _WORKER_HANDS.close()
    else:
        # Chunk tasks per label in alphabetical order so CSV row order stays deterministic.
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(min_detection_confidence,),
        ) as executor:
            for label, seen, rows in executor.map(_extract_label_records, label_tasks):
                all_rows.extend(rows)
                print(
                    f"[OK] Lớp {label:>5}: thu được {len(rows):>4}/{seen} mẫu.",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [f"c{i}" for i in range(63)] + ["label"]
    df = pd.DataFrame(all_rows, columns=cols)
    df.to_csv(output_csv, index=False)

    print(
        f"\nHoàn tất sau {elapsed:.1f}s! Đã lưu {len(df):,} mẫu sạch (63 đặc trưng + label) vào: {output_csv}",
        flush=True,
    )
    return output_csv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract 63 raw MediaPipe hand landmarks from ASL images."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / CSV_FILENAME)
    parser.add_argument("--min-confidence", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    collect_landmarks(
        raw_dir=args.raw_dir,
        output_csv=args.out,
        min_detection_confidence=args.min_confidence,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
