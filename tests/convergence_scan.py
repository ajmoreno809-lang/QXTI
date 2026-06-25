from __future__ import annotations

import argparse
import configparser
import csv
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qxti.core import QXTIConfig
from qxti.data import load_dataset_npz


@dataclass(slots=True)
class RunSpec:
    label: str
    nk: int
    dt: float
    config_path: Path
    output_dir: Path
    dataset_path: Path


@dataclass(slots=True)
class RunMetric:
    label: str
    nk: int
    dt: float
    values: np.ndarray
    elapsed_seconds: float | None = None


def _parse_csv_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _parse_csv_floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _format_dt(dt: float) -> str:
    return f"{dt:g}".replace(".", "p").replace("-", "m")


def _read_parser(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    parser.optionxform = str
    if not parser.read(path):
        raise FileNotFoundError(f"Could not read input config: {path}")
    return parser


def _write_parser(path: Path, parser: configparser.ConfigParser) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        parser.write(handle)


def _detect_workflow(config_path: Path) -> str:
    config = QXTIConfig.from_file(config_path)
    return "susceptibility" if config.xtp.susceptibility_enabled else "hhg"


def _base_output_dir(config_path: Path, workflow: str, output_root: Path | None) -> Path:
    if output_root is not None:
        return output_root
    stem = config_path.stem.replace("inputParams.", "").replace("inputParams", "default")
    return Path("outputs") / "convergence" / stem / workflow


def _default_global_summary_paths(config_path: Path, workflow: str) -> tuple[Path | None, Path | None]:
    normalized = str(config_path).replace("\\", "/")
    if workflow == "hhg" and "graphene_bilayer" in normalized:
        summary = Path("convergence_points/graphene_bilayer/hhg/summary_pc1.csv")
        plot = summary.with_name(f"{summary.stem}_plot.png")
        return summary, plot
    return None, None


def _set_common_grid(parser: configparser.ConfigParser, *, nk: int, dt: float) -> None:
    if "kgrid" not in parser:
        parser["kgrid"] = {}
    dimension = int(parser["kgrid"].get("dimension", "2"))
    parser["kgrid"]["k_points"] = "[" + ", ".join(str(nk) for _ in range(dimension)) + "]"
    parser["kgrid"].setdefault("shifted", "true")

    if "timegrid" not in parser:
        parser["timegrid"] = {}
    parser["timegrid"]["dt"] = f"{dt:.16g}"


def _force_lightweight_hhg_outputs(parser: configparser.ConfigParser) -> None:
    if "cmd" not in parser:
        parser["cmd"] = {}
    parser["cmd"]["enabled"] = "true"
    parser["cmd"]["keep_rho_orders"] = "false"
    parser["cmd"]["save_population_dataset"] = "false"
    parser["cmd"]["save_coherence_dataset"] = "false"
    parser["cmd"]["save_xtp_dataset"] = "true"
    parser["cmd"]["save_frequency_domain"] = "false"


def _build_run_specs(
    *,
    input_config: Path,
    workflow: str,
    nk_values: Iterable[int],
    dt_values: Iterable[float],
    output_root: Path,
) -> list[RunSpec]:
    specs: list[RunSpec] = []
    base_parser = _read_parser(input_config)
    config_dir = output_root / "configs"

    for nk in nk_values:
        for dt in dt_values:
            label = f"Nk{nk}_dt{_format_dt(dt)}"
            run_output = output_root / "runs" / label
            parser = _read_parser(input_config)
            _set_common_grid(parser, nk=nk, dt=dt)
            if workflow == "susceptibility":
                if "xtp" not in parser:
                    parser["xtp"] = {}
                parser["xtp"]["susceptibility_enabled"] = "true"
                parser["xtp"]["susceptibility_output_dir"] = str(run_output)
                dataset_path = run_output / "data" / "xtp_susceptibility.npz"
            else:
                _force_lightweight_hhg_outputs(parser)
                parser["cmd"]["output_dir"] = str(run_output)
                dataset_path = run_output / "data" / "current_spectrum.npz"

            # Preserve the original workflow switch for HHG inputs even if the
            # template has an [xtp] section for BZ masking.
            if workflow == "hhg" and "xtp" in parser:
                parser["xtp"]["susceptibility_enabled"] = "false"

            config_path = config_dir / f"{label}.cfg"
            _write_parser(config_path, parser)
            specs.append(
                RunSpec(
                    label=label,
                    nk=int(nk),
                    dt=float(dt),
                    config_path=config_path,
                    output_dir=run_output,
                    dataset_path=dataset_path,
                )
            )

    # Read once so invalid input fails before a long run starts.
    del base_parser
    return specs


def _run_specs(specs: list[RunSpec], *, python: str, force: bool) -> dict[str, float]:
    elapsed: dict[str, float] = {}
    for index, spec in enumerate(specs, start=1):
        if spec.dataset_path.exists() and not force:
            print(f"[convergence] {index}/{len(specs)} {spec.label}: dataset exists, skipping.")
            continue
        print(f"[convergence] {index}/{len(specs)} running {spec.label}")
        start = time.perf_counter()
        subprocess.run(
            [python, str(PROJECT_ROOT / "main.py"), str(spec.config_path)],
            cwd=PROJECT_ROOT,
            check=True,
        )
        elapsed[spec.label] = time.perf_counter() - start
    return elapsed


def _load_hhg_metric(spec: RunSpec, *, harmonics: tuple[int, ...]) -> RunMetric:
    data = load_dataset_npz(spec.dataset_path)
    omega_axis = np.asarray(data["omega_axis"], dtype=float)
    current = np.asarray(
        data.get("current_total_magnitude", np.linalg.norm(np.asarray(data["current_spectrum"]), axis=1)),
        dtype=float,
    )
    config = QXTIConfig.from_file(spec.config_path)
    fundamental = float(config.laser.omega)
    values = []
    positive = omega_axis >= 0.0
    omega_positive = omega_axis[positive]
    current_positive = current[positive]
    for harmonic in harmonics:
        target = harmonic * fundamental
        idx = int(np.argmin(np.abs(omega_positive - target)))
        values.append(float(current_positive[idx]))
    return RunMetric(spec.label, spec.nk, spec.dt, np.asarray(values, dtype=float))


def _load_susceptibility_metric(
    spec: RunSpec,
    *,
    tensor_kind: str,
    orders: tuple[int, ...] | None,
) -> RunMetric:
    data = load_dataset_npz(spec.dataset_path)
    saved_orders = tuple(int(order) for order in data.get("orders", ()))
    selected_orders = saved_orders if orders is None else tuple(order for order in saved_orders if order in orders)
    pieces = []
    for order in selected_orders:
        key = f"{tensor_kind}_order_{order}_tensor"
        if key not in data:
            continue
        tensor = np.asarray(data[key], dtype=np.complex128)
        finite = np.isfinite(tensor.real) & np.isfinite(tensor.imag)
        pieces.append(tensor[finite])
    if not pieces:
        raise ValueError(f"No {tensor_kind} susceptibility tensors found in {spec.dataset_path}")
    values = np.concatenate([np.ravel(piece) for piece in pieces]).astype(np.complex128)
    return RunMetric(spec.label, spec.nk, spec.dt, values)


def _relative_error(values: np.ndarray, reference: np.ndarray) -> float:
    if values.shape != reference.shape:
        raise ValueError(f"Metric shapes differ: {values.shape} vs {reference.shape}")
    denom = float(np.linalg.norm(reference.ravel()))
    if denom == 0.0:
        denom = 1.0
    return float(np.linalg.norm((values - reference).ravel()) / denom)


def _summarize(
    specs: list[RunSpec],
    *,
    workflow: str,
    harmonics: tuple[int, ...],
    tensor_kind: str,
    orders: tuple[int, ...] | None,
    elapsed: dict[str, float],
) -> list[dict[str, object]]:
    metrics: list[RunMetric] = []
    for spec in specs:
        if not spec.dataset_path.exists():
            raise FileNotFoundError(f"Missing dataset for {spec.label}: {spec.dataset_path}")
        metric = (
            _load_susceptibility_metric(spec, tensor_kind=tensor_kind, orders=orders)
            if workflow == "susceptibility"
            else _load_hhg_metric(spec, harmonics=harmonics)
        )
        metric.elapsed_seconds = elapsed.get(spec.label)
        metrics.append(metric)

    reference = max(metrics, key=lambda item: (item.nk, -item.dt))
    rows: list[dict[str, object]] = []
    for metric in metrics:
        rows.append(
            {
                "label": metric.label,
                "nk": metric.nk,
                "dt": metric.dt,
                "relative_error": _relative_error(metric.values, reference.values),
                "metric_norm": float(np.linalg.norm(metric.values.ravel())),
                "reference_label": reference.label,
                "elapsed_seconds": "" if metric.elapsed_seconds is None else f"{metric.elapsed_seconds:.6g}",
            }
        )
    rows.sort(key=lambda row: (float(row["dt"]), int(row["nk"])))
    return rows


def _write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_summary(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    return rows


def _merge_summary_rows(path: Path, new_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    if path.exists():
        existing_rows = _load_summary(path)
        merged = {row["label"]: row for row in existing_rows}
    else:
        merged = {}

    for row in new_rows:
        merged[row["label"]] = row

    merged_rows = sorted(
        merged.values(),
        key=lambda row: (float(row["dt"]), int(row["nk"])),
    )
    _write_summary(path, merged_rows)
    return merged_rows


def _parse_reference_label(label: str) -> tuple[int, float] | None:
    try:
        prefix, dt_part = label.split("_dt", 1)
        nk = int(prefix.lstrip("Nk"))
        dt = float(dt_part.replace("p", "."))
        return nk, dt
    except Exception:
        return None


def _plot_global_summary(
    rows: list[dict[str, object]],
    output_path: Path,
    *,
    reference_label: str | None,
    tolerance: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if not rows:
        raise ValueError("No rows available to plot for the global summary.")

    reference_labels = sorted({row["reference_label"] for row in rows})
    use_all_rows = reference_label is None
    if reference_label is None:
        if len(reference_labels) > 1:
            reference_label = None
        else:
            reference_label = reference_labels[0]

    if reference_label is not None:
        filtered = [row for row in rows if row["reference_label"] == reference_label]
        if not filtered:
            raise ValueError(
                f"Reference label '{reference_label}' not found in merged summary."
            )
        title_ref = reference_label
    else:
        filtered = rows
        title_ref = ", ".join(reference_labels)

    filtered.sort(key=lambda row: (float(row["dt"]), int(row["nk"])))
    dt_values = sorted({float(row["dt"]) for row in filtered})
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for dt in dt_values:
        subset = [row for row in filtered if float(row["dt"]) == dt]
        ax.plot(
            [int(row["nk"]) for row in subset],
            [float(row["relative_error"]) for row in subset],
            marker="o",
            label=f"dt={dt:g}",
        )

    ax.set_yscale("log")
    ax.set_xlabel("Nk per axis")
    ax.set_ylabel("relative error vs reference")
    ax.set_title(f"Global HHG convergence ({title_ref})")
    ax.grid(True, which="both", alpha=0.3)
    ax.axhline(tolerance, color="tab:red", linestyle="--", linewidth=1.0, label=f"tol={tolerance:g}")
    ax.legend(title="dt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_summary(path: Path, rows: list[dict[str, object]], *, tolerance: float) -> list[Path]:
    import matplotlib.pyplot as plt

    paths: list[Path] = []
    path.mkdir(parents=True, exist_ok=True)

    dt_values = sorted({float(row["dt"]) for row in rows})
    for dt in dt_values:
        subset = [row for row in rows if float(row["dt"]) == dt]
        subset.sort(key=lambda row: int(row["nk"]))
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        ax.plot(
            [int(row["nk"]) for row in subset],
            [float(row["relative_error"]) for row in subset],
            marker="o",
        )
        ax.axhline(tolerance, color="tab:red", linestyle="--", linewidth=1.0, label=f"tol={tolerance:g}")
        ax.set_yscale("log")
        ax.set_xlabel("Nk per axis")
        ax.set_ylabel("relative error vs finest run")
        ax.set_title(f"k-grid convergence at dt={dt:g}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        out = path / f"kgrid_dt{_format_dt(dt)}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=180)
        plt.close(fig)
        paths.append(out)

    nk_values = sorted({int(row["nk"]) for row in rows})
    for nk in nk_values:
        subset = [row for row in rows if int(row["nk"]) == nk]
        subset.sort(key=lambda row: float(row["dt"]), reverse=True)
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        ax.plot(
            [float(row["dt"]) for row in subset],
            [float(row["relative_error"]) for row in subset],
            marker="o",
        )
        ax.axhline(tolerance, color="tab:red", linestyle="--", linewidth=1.0, label=f"tol={tolerance:g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("dt")
        ax.set_ylabel("relative error vs finest run")
        ax.set_title(f"time-grid convergence at Nk={nk}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        out = path / f"timegrid_Nk{nk}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=180)
        plt.close(fig)
        paths.append(out)

    return paths


def _resolve_orders(raw: str) -> tuple[int, ...] | None:
    key = raw.strip().lower()
    if key in {"", "all", "none"}:
        return None
    return tuple(_parse_csv_ints(raw))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run and plot k-grid/time-grid convergence scans for one QXTI inputParams file."
    )
    parser.add_argument("input", type=Path, help="Base inputParams config.")
    parser.add_argument("--nk", default="21,31,41,61", help="Comma-separated Nk values per axis.")
    parser.add_argument("--dt", default="1.0,0.5,0.25", help="Comma-separated dt values.")
    parser.add_argument("--workflow", choices=("auto", "hhg", "susceptibility"), default="auto")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--run", action="store_true", help="Run missing simulations before plotting.")
    parser.add_argument("--force", action="store_true", help="Re-run even when a dataset already exists.")
    parser.add_argument("--python", default=sys.executable, help="Python executable used to launch main.py.")
    parser.add_argument("--harmonics", default="1,2,3,4,5,6,7,8,9", help="HHG harmonic orders used as metrics.")
    parser.add_argument("--tensor-kind", choices=("chi", "sigma"), default="chi")
    parser.add_argument("--orders", default="all", help="Susceptibility orders to compare, or all.")
    parser.add_argument("--tolerance", type=float, default=1.0e-2, help="Reference line for acceptable error.")
    parser.add_argument(
        "--merge-summary",
        type=Path,
        default=None,
        help="Merge the generated summary rows into an existing global summary CSV.",
    )
    parser.add_argument(
        "--global-summary-plot",
        type=Path,
        default=None,
        help="Write a single global plot from the merged summary CSV.",
    )
    parser.add_argument(
        "--plot-reference-label",
        type=str,
        default=None,
        help="Reference label to use when plotting a merged global summary.",
    )
    parser.add_argument("--no-global-summary", action="store_true", help="Skip automatic merge/plot for the default global summary file.")
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_config = args.input.resolve()
    workflow = _detect_workflow(input_config) if args.workflow == "auto" else args.workflow
    output_root = _base_output_dir(input_config, workflow, args.output_root).resolve()

    specs = _build_run_specs(
        input_config=input_config,
        workflow=workflow,
        nk_values=_parse_csv_ints(args.nk),
        dt_values=_parse_csv_floats(args.dt),
        output_root=output_root,
    )

    elapsed: dict[str, float] = {}
    if args.run:
        elapsed = _run_specs(specs, python=args.python, force=bool(args.force))
    else:
        print("[convergence] --run not set; analyzing existing datasets only.")

    rows = _summarize(
        specs,
        workflow=workflow,
        harmonics=tuple(_parse_csv_ints(args.harmonics)),
        tensor_kind=str(args.tensor_kind),
        orders=_resolve_orders(str(args.orders)),
        elapsed=elapsed,
    )
    summary_path = output_root / "summary.csv"
    _write_summary(summary_path, rows)
    print(f"[convergence] wrote {summary_path}")

    if not args.no_plots:
        plot_paths = _plot_summary(output_root / "plots", rows, tolerance=float(args.tolerance))
        for path in plot_paths:
            print(f"[convergence] wrote {path}")

    merge_summary_path = args.merge_summary
    global_plot_path = args.global_summary_plot
    default_summary_path, default_plot_path = _default_global_summary_paths(input_config, workflow)
    if merge_summary_path is None and not args.no_global_summary:
        merge_summary_path = default_summary_path
        global_plot_path = global_plot_path or default_plot_path

    if merge_summary_path is not None:
        merged_rows = _merge_summary_rows(merge_summary_path, rows)
        if global_plot_path is None:
            global_plot_path = merge_summary_path.with_name(f"{merge_summary_path.stem}_plot.png")
        _plot_global_summary(
            merged_rows,
            global_plot_path,
            reference_label=args.plot_reference_label,
            tolerance=float(args.tolerance),
        )
        print(f"[convergence] merged global summary into {merge_summary_path}")
        print(f"[convergence] wrote {global_plot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
