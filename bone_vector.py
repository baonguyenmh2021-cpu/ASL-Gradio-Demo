"""Extract 60D Bone Vector features (b0..b59) from 21 raw 3D hand landmarks.

Reads raw hand landmarks (columns ``c0..c62`` + ``label``), computes the 20
anatomical bone vectors ``landmarks[child] - landmarks[parent]`` matching
``inference.BONES``, and saves the flattened 60D dataset + ``label``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_CSV = BASE_DIR / "data" / "processed" / "feature_1_raw.csv"
DEFAULT_OUTPUT_CSV = BASE_DIR / "data" / "processed" / "feature_bone.csv"

BONES: list[tuple[int, int]] = [
    # Thumb
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    # Index
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    # Middle
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    # Ring
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    # Pinky
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def build_bone_vectors(
    input_csv: Path = DEFAULT_INPUT_CSV,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
) -> Path:
    """Convert raw 63D landmarks CSV into 60D Bone Vector CSV."""
    df = pd.read_csv(input_csv)

    feature_cols = [f"c{i}" for i in range(63)]
    X = df[feature_cols].values
    y = df["label"].values

    # Reshape (N, 63) -> (N, 21, 3)
    landmarks = X.reshape(-1, 21, 3)
    print("Landmarks shape:", landmarks.shape)
    print("Number of bones:", len(BONES))

    bone_features = []
    for parent, child in BONES:
        parent_point = landmarks[:, parent, :]  # (N, 3)
        child_point = landmarks[:, child, :]    # (N, 3)
        bone_vector = child_point - parent_point
        bone_features.append(bone_vector)

    bone_features_arr = np.stack(bone_features, axis=1)  # (N, 20, 3)
    print("Bone feature shape:", bone_features_arr.shape)

    X_bone = bone_features_arr.reshape(len(landmarks), 60)
    print("Flatten shape:", X_bone.shape)

    bone_df = pd.DataFrame(X_bone, columns=[f"b{i}" for i in range(60)])
    bone_df["label"] = y

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    bone_df.to_csv(output_csv, index=False)

    print("=" * 50)
    print("Hoàn thành Feature: Bone Vector (60D)")
    print(f"Đã lưu file: {output_csv}")
    print("=" * 50)

    if len(bone_features_arr) > 0:
        print("\nBone Vector của sample đầu tiên:")
        print(bone_features_arr[0])
        print("\nShape của 1 sample:", bone_features_arr[0].shape)
        print("\n60 Feature đầu tiên:")
        print(X_bone[0])

    return output_csv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute 60D Bone Vector features from 63D MediaPipe landmark CSV."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    args = parser.parse_args()

    build_bone_vectors(input_csv=args.input, output_csv=args.output)


if __name__ == "__main__":
    main()
