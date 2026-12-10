"""Balance raw 63D ASL landmarks dataset and plot before/after class distribution.

Reads ``data/processed/asl_data_final.csv``, undersamples every class down to
a balanced target count (defaulting to the smallest class size, 1,255), saves
the balanced dataset to ``data/processed/feature_1_raw.csv``, and exports a
side-by-side comparison figure showing class counts before and after balancing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DEFAULT_INPUT_CSV = PROCESSED_DIR / "asl_data_final.csv"
DEFAULT_OUTPUT_CSV = PROCESSED_DIR / "feature_1_raw.csv"
DEFAULT_PLOT_PATH = PROCESSED_DIR / "balance_before_after.png"


def _plot_balance_comparison(
    before_counts: pd.Series,
    after_counts: pd.Series,
    target_per_class: int,
    plot_path: Path,
) -> None:
    """Render a paper-style viridis bar chart comparing before and after balancing."""
    labels = before_counts.index.tolist()
    x_pos = np.arange(len(labels))
    before_vals = before_counts.to_list()
    after_vals = [int(after_counts.get(lbl, 0)) for lbl in labels]
    colors = matplotlib.colormaps["viridis"](np.linspace(0.0, 1.0, len(labels)))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    axes[0].bar(x_pos, before_vals, color=colors, width=0.78)
    axes[0].axhline(
        target_per_class,
        color="#b91c1c",
        linestyle="--",
        linewidth=1.3,
        label=f"Target Count ({target_per_class})",
    )
    axes[0].set_title("Before Balancing (Original Dataset)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Class (Character)", fontsize=10)
    axes[0].set_ylabel("Number of Samples", fontsize=10)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, max(before_vals) * 1.08)
    axes[0].set_axisbelow(True)
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].legend(loc="upper left", frameon=True)

    axes[1].bar(x_pos, after_vals, color=colors, width=0.78)
    axes[1].set_title("After Balancing (Resampled Dataset)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Class (Character)", fontsize=10)
    axes[1].set_ylabel("Number of Samples", fontsize=10)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, target_per_class * 1.14)
    axes[1].set_axisbelow(True)
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)

    fig.suptitle(
        "Dataset Distribution Evaluation (Before and After Balancing)",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=250)
    plt.close(fig)


def balance_dataset(
    input_csv: Path = DEFAULT_INPUT_CSV,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    plot_path: Path = DEFAULT_PLOT_PATH,
    target_samples: int | None = None,
    exclude_label: str = "nothing",
    method: str = "random",
    random_state: int = 42,
) -> Path:
    """Balance classes to ``target_samples`` (or min class count) and plot comparison."""
    if not input_csv.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu đầu vào: {input_csv}")

    df = pd.read_csv(input_csv)
    if exclude_label:
        df = df[df["label"] != exclude_label].reset_index(drop=True)

    before_counts = df["label"].value_counts().sort_index()
    if before_counts.empty:
        raise RuntimeError(f"Tệp {input_csv} không có mẫu hợp lệ sau khi lọc.")

    target = int(before_counts.min()) if target_samples is None else int(target_samples)
    if target < 1:
        raise ValueError("target_samples phải >= 1.")

    balanced_parts: list[pd.DataFrame] = []
    for label in before_counts.index:
        group = df[df["label"] == label]
        if len(group) <= target:
            balanced_parts.append(group)
        elif method == "head":
            balanced_parts.append(group.iloc[:target])
        else:
            balanced_parts.append(group.sample(n=target, random_state=random_state))

    balanced_df = pd.concat(balanced_parts, ignore_index=True)
    after_counts = balanced_df["label"].value_counts().sort_index()

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    balanced_df.to_csv(output_csv, index=False)
    _plot_balance_comparison(before_counts, after_counts, target, plot_path)

    print(
        f"Đã cân bằng {len(df):,} -> {len(balanced_df):,} mẫu "
        f"({len(after_counts)} lớp, ngưỡng {target:,} mẫu/lớp).",
        flush=True,
    )
    print(f"CSV đã lưu: {output_csv}", flush=True)
    print(f"Biểu đồ trước/sau đã lưu: {plot_path}", flush=True)
    return output_csv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Balance ASL dataset by class and plot before/after distribution."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--plot", type=Path, default=DEFAULT_PLOT_PATH)
    parser.add_argument("--target", type=int, default=None)
    parser.add_argument("--exclude-label", type=str, default="nothing")
    parser.add_argument("--method", choices=["random", "head"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    balance_dataset(
        input_csv=args.input,
        output_csv=args.output,
        plot_path=args.plot,
        target_samples=args.target,
        exclude_label=args.exclude_label,
        method=args.method,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
