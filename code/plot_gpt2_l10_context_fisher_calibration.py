"""Plot the completed GPT-2 L10 Fisher-scalar development result."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


ARMS = (
    "zero",
    "cyclic_head_scalar",
    "unscaled",
    "residual_l2_head_scalar",
    "global_scalar",
    "per_head_scalar",
    "per_case_nonnegative_oracle",
)
LABELS = {
    "zero": "Zero / ablation",
    "cyclic_head_scalar": "Cyclic wrong-head scale",
    "unscaled": "Unscaled program",
    "residual_l2_head_scalar": "Residual-L2 head scale",
    "global_scalar": "Global Fisher scale",
    "per_head_scalar": "Per-head Fisher scale",
    "per_case_nonnegative_oracle": "Per-case target oracle",
}
COLORS = {
    "zero": "#9ca3af",
    "cyclic_head_scalar": "#d97706",
    "unscaled": "#6b7280",
    "residual_l2_head_scalar": "#8b5cf6",
    "global_scalar": "#0f766e",
    "per_head_scalar": "#1d4ed8",
    "per_case_nonnegative_oracle": "#be185d",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    return rows


def _bootstrap(values: np.ndarray, indices: np.ndarray) -> dict[str, float | list[float]]:
    means = values[indices].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "two_sided_95pct_ci": [
            float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)),
        ],
        "one_sided_95pct_lower": float(np.quantile(means, 0.05)),
    }


def _style() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "font.size": 10,
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def run(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    summary_path = input_dir / "summary.json"
    manifest_path = input_dir / "manifest.json"
    fit_path = input_dir / "fit_block_metrics.csv"
    selection_path = input_dir / "selection_block_metrics.csv"
    calibration_path = input_dir / "calibration_audit.csv"
    summary = _read_json(summary_path)
    manifest = _read_json(manifest_path)
    if (
        summary.get("scientific_endpoint") != "SELECTION_PROXY_COMPLETE"
        or summary.get("validity_passed") is not True
        or manifest.get("complete") is not True
        or manifest.get("analysis_fingerprint") != summary.get("analysis_fingerprint")
    ):
        raise RuntimeError("input is not the completed valid Fisher-calibration result")
    for name in ("summary.json", "fit_block_metrics.csv", "selection_block_metrics.csv", "calibration_audit.csv"):
        expected = manifest.get("outputs_sha256", {}).get(name)
        if expected is None or _sha256(input_dir / name) != expected:
            raise RuntimeError(f"manifest hash failed: {name}")

    fit_rows = _read_csv(fit_path)
    selection_rows = _read_csv(selection_path)
    calibration_rows = _read_csv(calibration_path)
    if len(fit_rows) != 512 or len(selection_rows) != 64:
        raise RuntimeError("block inventory changed")
    seed = int(summary["bootstrap"]["seed"])
    draws = int(summary["bootstrap"]["draws"])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(selection_rows), size=(draws, len(selection_rows)), endpoint=False)
    selection_metrics: dict[str, dict[str, float | list[float]]] = {}
    fit_means: dict[str, float] = {}
    for arm in ARMS:
        selection_values = np.asarray(
            [float(row[f"{arm}_recovery"]) for row in selection_rows], dtype=np.float64
        )
        fit_values = np.asarray(
            [float(row[f"{arm}_recovery"]) for row in fit_rows], dtype=np.float64
        )
        selection_metrics[arm] = _bootstrap(selection_values, indices)
        fit_means[arm] = float(fit_values.mean())
        if abs(selection_metrics[arm]["mean"] - summary["selection_recovery"][arm]) > 1e-12:
            raise RuntimeError(f"selection aggregate mismatch: {arm}")
        if abs(fit_means[arm] - summary["fit_recovery"][arm]) > 1e-12:
            raise RuntimeError(f"fit aggregate mismatch: {arm}")
    primary = summary["primary_acceptance"]
    observed_primary = selection_metrics["per_head_scalar"]
    expected_primary = primary["primary_absolute_recovery"]
    if max(
        abs(float(observed_primary[key]) - float(expected_primary[key]))
        for key in ("mean", "median", "one_sided_95pct_lower")
    ) > 1e-12 or max(
        abs(float(left) - float(right))
        for left, right in zip(
            observed_primary["two_sided_95pct_ci"],
            expected_primary["two_sided_95pct_ci"],
            strict=True,
        )
    ) > 1e-12:
        raise RuntimeError("primary bootstrap replay mismatch")

    _style()
    output_dir.mkdir(parents=True, exist_ok=True)
    pct = FuncFormatter(lambda value, _: f"{value:.0f}%")

    # Selection-arm recovery and shared-draw bootstrap intervals.
    fig, ax = plt.subplots(figsize=(8.3, 5.3))
    y = np.arange(len(ARMS))
    means = np.asarray([float(selection_metrics[arm]["mean"]) * 100 for arm in ARMS])
    lows = np.asarray(
        [float(selection_metrics[arm]["two_sided_95pct_ci"][0]) * 100 for arm in ARMS]
    )
    highs = np.asarray(
        [float(selection_metrics[arm]["two_sided_95pct_ci"][1]) * 100 for arm in ARMS]
    )
    for index, arm in enumerate(ARMS):
        ax.errorbar(
            means[index],
            y[index],
            xerr=[[means[index] - lows[index]], [highs[index] - means[index]]],
            fmt="o",
            color=COLORS[arm],
            ecolor=COLORS[arm],
            capsize=3,
            markersize=7 if arm == "per_head_scalar" else 6,
            linewidth=2 if arm == "per_head_scalar" else 1.5,
            zorder=3,
        )
    ax.axvline(0, color="#374151", linewidth=1, alpha=0.65)
    ax.set_yticks(y, [LABELS[arm] for arm in ARMS])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(pct)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.set_xlabel("Selection mean direct-query Fisher recovery (95% block-bootstrap CI)")
    ax.set_title("Scalar calibration improves the GPT-2 L10 program proxy")
    ax.text(
        0.99,
        0.98,
        "64 selection blocks · 20,000 shared bootstrap draws",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="#4b5563",
        fontsize=9,
    )
    fig.tight_layout()
    arm_path = output_dir / "selection_arm_fisher_recovery.png"
    _save(fig, arm_path)

    # Fisher-optimal and residual-L2-optimal head scales.
    head_rows = [row for row in calibration_rows if row["scope"] == "head"]
    fisher = {
        int(row["head"]): (float(row["scale"]), row["clipped"] == "True")
        for row in head_rows
        if row["geometry"] == "fisher"
    }
    residual = {
        int(row["head"]): float(row["scale"])
        for row in head_rows
        if row["geometry"] == "residual_l2"
    }
    if set(fisher) != set(range(12)) or set(residual) != set(range(12)):
        raise RuntimeError("per-head calibration inventory changed")
    global_rows = {
        row["geometry"]: float(row["scale"])
        for row in calibration_rows
        if row["scope"] == "global"
    }
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    heads = np.arange(12)
    width = 0.37
    fisher_values = np.asarray([fisher[head][0] for head in heads])
    residual_values = np.asarray([residual[head] for head in heads])
    ax.bar(heads - width / 2, fisher_values, width, color="#1d4ed8", label="Fisher-optimal")
    ax.bar(heads + width / 2, residual_values, width, color="#8b5cf6", label="Residual-L2-optimal")
    ax.axhline(1.0, color="#374151", linestyle="--", linewidth=1.2, label="Unscaled = 1")
    ax.axhline(global_rows["fisher"], color="#0f766e", linestyle=":", linewidth=1.6, label=f"Global Fisher = {global_rows['fisher']:.3f}")
    for head in heads:
        if fisher[int(head)][1]:
            ax.text(head - width / 2, fisher_values[head] + 0.05, "clip", ha="center", va="bottom", fontsize=8, color="#1d4ed8")
    ax.set_xticks(heads, [f"H{head}" for head in heads])
    ax.set_ylabel("Frozen scalar")
    ax.set_ylim(0, max(2.2, float(max(fisher_values.max(), residual_values.max())) + 0.2))
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("Fisher and residual geometry prefer different head scales")
    fig.tight_layout()
    scales_path = output_dir / "per_head_fisher_vs_residual_scales.png"
    _save(fig, scales_path)

    # Paired per-block gain for the primary arm over the unscaled program.
    gains = np.asarray(
        [float(row["per_head_gain_over_unscaled"]) for row in selection_rows],
        dtype=np.float64,
    )
    order = np.argsort(gains)
    sorted_gains = gains[order] * 100
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    colors = np.where(sorted_gains > 0, "#2563eb", "#dc2626")
    ax.scatter(np.arange(1, len(gains) + 1), sorted_gains, c=colors, s=26, alpha=0.88, edgecolors="none")
    paired_summary = primary["primary_paired_gain_over_unscaled"]
    mean_gain = float(paired_summary["mean"]) * 100
    ax.axhline(0, color="#374151", linewidth=1)
    ax.axhline(mean_gain, color="#1d4ed8", linestyle="--", linewidth=1.7, label=f"Mean = {mean_gain:.2f} pp")
    ax.set_xlabel("Selection blocks, ordered by paired gain")
    ax.set_ylabel("Fisher recovery gain (percentage points)")
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_title("Primary calibration improves 49 of 64 selection blocks")
    ax.legend(frameon=False, loc="upper left")
    ax.text(
        0.99,
        0.04,
        f"one-sided 95% lower bound on mean: {float(paired_summary['one_sided_95pct_lower']) * 100:.2f} pp",
        transform=ax.transAxes,
        ha="right",
        color="#4b5563",
        fontsize=9,
    )
    fig.tight_layout()
    paired_path = output_dir / "paired_block_fisher_gain.png"
    _save(fig, paired_path)

    # Development generalization from scalar-fitting blocks to selection blocks.
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    y = np.arange(len(ARMS))
    for index, arm in enumerate(ARMS):
        fit_value = fit_means[arm] * 100
        selection_value = float(selection_metrics[arm]["mean"]) * 100
        ax.plot([fit_value, selection_value], [index, index], color="#d1d5db", linewidth=2, zorder=1)
        ax.scatter(fit_value, index, marker="s", color="#6b7280", s=42, zorder=2)
        ax.scatter(selection_value, index, marker="o", color=COLORS[arm], s=48, zorder=3)
    ax.axvline(0, color="#374151", linewidth=1, alpha=0.65)
    ax.set_yticks(y, [LABELS[arm] for arm in ARMS])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(pct)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.set_xlabel("Equal-block mean direct-query Fisher recovery")
    ax.set_title("Fit-to-selection behavior is stable or improves")
    ax.scatter([], [], marker="s", color="#6b7280", label="Fit (512 blocks)")
    ax.scatter([], [], marker="o", color="#1d4ed8", label="Selection (64 blocks)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    generalization_path = output_dir / "fit_vs_selection_fisher_recovery.png"
    _save(fig, generalization_path)

    outputs = (arm_path, scales_path, paired_path, generalization_path)
    result = {
        "schema_version": 1,
        "analysis_fingerprint": summary["analysis_fingerprint"],
        "source_sha256": {
            "summary.json": _sha256(summary_path),
            "manifest.json": _sha256(manifest_path),
            "fit_block_metrics.csv": _sha256(fit_path),
            "selection_block_metrics.csv": _sha256(selection_path),
            "calibration_audit.csv": _sha256(calibration_path),
        },
        "bootstrap": {
            "draws": draws,
            "seed": seed,
            "shared_selection_index_matrix": True,
        },
        "fit_mean_fisher_recovery": fit_means,
        "selection_fisher_recovery": selection_metrics,
        "plot_sha256": {path.name: _sha256(path) for path in outputs},
        "aggregate_replay_passed": True,
        "primary_bootstrap_replay_passed": True,
    }
    manifest_output = output_dir / "plot_manifest.json"
    manifest_output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.input_dir, args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
