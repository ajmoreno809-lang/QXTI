from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot a merged HHG convergence summary using a single common reference."
    )
    parser.add_argument(
        "summary_csv",
        type=Path,
        help="Path to the merged convergence summary CSV.",
    )
    parser.add_argument(
        "--reference-label",
        type=str,
        default=None,
        help="Reference row label to use for a single baseline. If omitted, the most frequent reference label is used.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("summary_pc1_combined_plot_fixed.png"),
        help="Output path for the corrected plot image.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary_path = args.summary_csv
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary CSV not found: {summary_path}")

    df = pd.read_csv(summary_path)
    ref_labels = df["reference_label"].astype(str)
    unique_refs = ref_labels.unique().tolist()
    if args.reference_label is None:
        ref_counts = ref_labels.value_counts()
        reference_label = ref_counts.idxmax()
    else:
        reference_label = args.reference_label
    if reference_label not in unique_refs:
        raise ValueError(
            f"Requested reference label '{reference_label}' not present in summary CSV; available: {unique_refs}"
        )

    filtered = df[df["reference_label"] == reference_label].copy()
    if len(filtered) != len(df):
        print(
            f"Warning: summary CSV contains multiple reference baselines {unique_refs}."
            f" Only rows with reference_label={reference_label} will be plotted."
        )

    filtered["dt"] = filtered["dt"].astype(float)
    filtered["nk"] = filtered["nk"].astype(int)
    filtered["relative_error"] = filtered["relative_error"].astype(float)

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for dt, group in filtered.groupby("dt"):
        group = group.sort_values("nk")
        ax.plot(group["nk"], group["relative_error"], marker="o", label=f"dt={dt:g}")

    ax.set_yscale("log")
    ax.set_xlabel("Nk")
    ax.set_ylabel("relative_error")
    ax.set_title(
        f"HHG convergence using common reference {reference_label}"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title="dt")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(f"Wrote corrected plot: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
