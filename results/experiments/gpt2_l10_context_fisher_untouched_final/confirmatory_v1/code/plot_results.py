"""Reproduce the compact untouched-final Fisher-calibration figures.

The script reads only archived JSON results.  It verifies their manifest hashes,
replays the block bootstrap values used in the plotted intervals, writes four
PNG figures, and records source/output hashes in ``figures/plot_manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = (
    ("direct_fisher_recovery", "Direct Fisher"),
    ("direct_kl_recovery", "Direct KL"),
    ("suffix_fisher_recovery", "Suffix Fisher"),
)
ARMS = ("context_program", "unscaled_program")
ARM_LABELS = {
    "context_program": "Fisher-calibrated",
    "unscaled_program": "Unscaled",
}
ARM_COLORS = {
    "context_program": "#1768AC",
    "unscaled_program": "#6B7280",
}
SPLIT_LABELS = {
    "finite_selection": "Finite selection",
    "untouched_final": "Untouched final",
}
SPLIT_COLORS = {
    "finite_selection": "#D97706",
    "untouched_final": "#1768AC",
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
        raise RuntimeError(f"expected a JSON object: {path}")
    return value


def _assert_close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
        raise RuntimeError(f"{label} mismatch: {actual!r} != {expected!r}")


def _verify_manifest_files(
    root: Path,
    manifest: dict[str, Any],
    names: tuple[str, ...],
) -> None:
    expected_outputs = manifest.get("outputs_sha256", {})
    for name in names:
        expected = expected_outputs.get(name)
        observed = _sha256(root / name)
        if expected != observed:
            raise RuntimeError(
                f"manifest hash failed for {root / name}: {observed} != {expected}"
            )


def _bootstrap_replay(
    stored: dict[str, Any],
    indices: np.ndarray,
    label: str,
) -> None:
    values = np.asarray(stored.get("block_values", ()), dtype=np.float64)
    if values.shape != (64,) or not np.isfinite(values).all():
        raise RuntimeError(f"{label} must contain 64 finite block values")
    draws = values[indices].mean(axis=1)
    _assert_close(float(values.mean()), float(stored["estimate"]), f"{label} mean")
    _assert_close(
        float(np.quantile(draws, 0.05)),
        float(stored["one_sided_lower_95"]),
        f"{label} one-sided lower bound",
    )
    for index, quantile in enumerate((0.025, 0.975)):
        _assert_close(
            float(np.quantile(draws, quantile)),
            float(stored["two_sided_ci_95"][index]),
            f"{label} two-sided CI endpoint {index}",
        )


def _verify_result(
    root: Path,
    *,
    expected_endpoint: str,
    expected_blocks_key: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest = _read_json(root / "manifest.json")
    summary = _read_json(root / "summary.json")
    aggregate = _read_json(root / "aggregate.json")
    _verify_manifest_files(root, manifest, ("summary.json", "aggregate.json"))
    if (
        manifest.get("complete") is not True
        or manifest.get("scientific_endpoint") != expected_endpoint
        or summary.get("validity_passed") is not True
        or summary.get("scientific_endpoint") != expected_endpoint
        or manifest.get("analysis_fingerprint")
        != summary.get("analysis_fingerprint")
        or summary.get("counts", {}).get(expected_blocks_key) != 64
    ):
        raise RuntimeError(f"result is not the expected completed artifact: {root}")
    if set(aggregate.get("aggregates", {})) != set(ARMS):
        raise RuntimeError(f"program inventory changed: {root}")
    if set(aggregate.get("paired_contrasts", {})) != {"unscaled_program"}:
        raise RuntimeError(f"paired-comparator inventory changed: {root}")

    bootstrap = summary.get("bootstrap", {})
    draws = int(bootstrap.get("draws", -1))
    seed = int(bootstrap.get("seed", -1))
    if draws != 20_000 or seed < 0:
        raise RuntimeError(f"bootstrap specification changed: {root}")
    indices = np.random.default_rng(seed).integers(
        0, 64, size=(draws, 64), endpoint=False
    )
    for metric, _ in METRICS:
        calibrated = aggregate["aggregates"]["context_program"][metric]
        unscaled = aggregate["aggregates"]["unscaled_program"][metric]
        paired = aggregate["paired_contrasts"]["unscaled_program"][metric]
        _bootstrap_replay(calibrated, indices, f"{root.name} calibrated {metric}")
        _bootstrap_replay(unscaled, indices, f"{root.name} unscaled {metric}")
        _bootstrap_replay(paired, indices, f"{root.name} paired {metric}")
        expected_pair = np.asarray(
            calibrated["block_values"], dtype=np.float64
        ) - np.asarray(unscaled["block_values"], dtype=np.float64)
        if not np.allclose(
            expected_pair,
            np.asarray(paired["block_values"], dtype=np.float64),
            rtol=0.0,
            atol=1e-15,
        ):
            raise RuntimeError(f"paired contrast changed: {root.name}/{metric}")
    return manifest, summary, aggregate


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
    fig.savefig(
        path,
        facecolor="white",
        metadata={"Software": f"matplotlib {matplotlib.__version__}"},
    )
    plt.close(fig)


def _interval(stored: dict[str, Any]) -> tuple[float, float, float]:
    estimate = 100.0 * float(stored["estimate"])
    low, high = (100.0 * float(value) for value in stored["two_sided_ci_95"])
    return estimate, low, high


def _plot_absolute_recovery(aggregate: dict[str, Any], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.13, top=0.81)
    x = np.arange(len(METRICS), dtype=np.float64)
    offsets = {"context_program": -0.16, "unscaled_program": 0.16}
    for arm in ARMS:
        estimates: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for metric, _ in METRICS:
            estimate, low, high = _interval(aggregate["aggregates"][arm][metric])
            estimates.append(estimate)
            lows.append(estimate - low)
            highs.append(high - estimate)
        positions = x + offsets[arm]
        ax.errorbar(
            positions,
            estimates,
            yerr=np.asarray([lows, highs]),
            fmt="o",
            markersize=8,
            capsize=5,
            elinewidth=2,
            color=ARM_COLORS[arm],
            label=ARM_LABELS[arm],
            zorder=3,
        )
        for position, estimate in zip(positions, estimates, strict=True):
            ax.annotate(
                f"{estimate:.2f}%",
                (position, estimate),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color=ARM_COLORS[arm],
                fontsize=9,
            )
    ax.axhline(0.0, color="#111827", linewidth=1, alpha=0.65)
    ax.set_xticks(x, [label for _, label in METRICS])
    ax.set_ylabel("Absolute recovery (%)")
    fig.suptitle(
        "Untouched-final absolute recovery",
        y=0.97,
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.905,
        "Point estimates with two-sided 95% block-bootstrap intervals; 64 blocks",
        ha="center",
        color="#4B5563",
        fontsize=9.5,
    )
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.8, alpha=0.7)
    ax.legend(frameon=False, loc="upper right")
    _save(fig, output)


def _gate_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    acceptance = summary["primary_acceptance"]
    absolute = acceptance["absolute_calibrated"]
    paired = acceptance["paired_calibrated_minus_unscaled"]
    rows = [
        {
            "label": "Absolute direct Fisher",
            "value": float(absolute["direct_fisher"]["one_sided_lower_95"]),
            "threshold": 0.0,
        },
        {
            "label": "Absolute direct KL",
            "value": float(absolute["direct_kl"]["one_sided_lower_95"]),
            "threshold": 0.0,
        },
        {
            "label": "Absolute suffix Fisher",
            "value": float(absolute["suffix_fisher"]["one_sided_lower_95"]),
            "threshold": 0.0,
        },
        {
            "label": "Paired direct Fisher",
            "value": float(paired["direct_fisher"]["one_sided_lower_95"]),
            "threshold": 0.0,
        },
        {
            "label": "Paired direct KL",
            "value": float(paired["direct_kl"]["one_sided_lower_95"]),
            "threshold": 0.0,
        },
        {
            "label": "Paired suffix Fisher",
            "value": float(paired["suffix_fisher"]["one_sided_lower_95"]),
            "threshold": -0.01,
        },
    ]
    if acceptance.get("passed") is not True or not all(
        row["value"] > row["threshold"] for row in rows
    ):
        raise RuntimeError("terminal-gate replay did not pass")
    return rows


def _plot_gates(summary: dict[str, Any], output: Path) -> None:
    rows = _gate_rows(summary)
    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    fig.subplots_adjust(left=0.25, right=0.96, bottom=0.20, top=0.81)
    y = np.arange(len(rows))[::-1]
    values = 100.0 * np.asarray([row["value"] for row in rows])
    thresholds = 100.0 * np.asarray([row["threshold"] for row in rows])
    for position, value, threshold in zip(y, values, thresholds, strict=True):
        ax.hlines(position, threshold, value, color="#9CA3AF", linewidth=3, zorder=1)
    ax.scatter(
        thresholds,
        y,
        marker="|",
        s=300,
        linewidths=3,
        color="#DC2626",
        label="Strict threshold",
        zorder=3,
    )
    ax.scatter(
        values,
        y,
        s=75,
        color="#15803D",
        label="Observed one-sided 95% lower bound",
        zorder=4,
    )
    for position, value, threshold in zip(y, values, thresholds, strict=True):
        ax.annotate(
            f"{value:+.2f}%  (gate > {threshold:+.2f}%)",
            (value, position),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color="#14532D",
        )
    ax.axvline(0.0, color="#111827", linewidth=1, alpha=0.55)
    ax.set_xlim(-1.15, 3.0)
    ax.set_yticks(y, [row["label"] for row in rows])
    ax.set_xlabel("Recovery or paired-gain lower bound (%)")
    fig.suptitle(
        "All six untouched-final terminal gates passed",
        y=0.97,
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.905,
        "Green dots must lie strictly to the right of their red threshold ticks",
        ha="center",
        color="#4B5563",
        fontsize=9.5,
    )
    ax.grid(axis="x", color="#D1D5DB", linewidth=0.8, alpha=0.7)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
    )
    _save(fig, output)


def _plot_split_comparison(
    finite: dict[str, Any],
    final: dict[str, Any],
    output: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.5))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.20, top=0.82, wspace=0.20)
    x = np.arange(len(METRICS), dtype=np.float64)
    offsets = {"finite_selection": -0.15, "untouched_final": 0.15}
    sources = {"finite_selection": finite, "untouched_final": final}
    panels = (
        (axes[0], "aggregates", "Calibrated absolute recovery", "Recovery (%)"),
        (axes[1], "paired_contrasts", "Calibrated minus unscaled", "Paired gain (pp)"),
    )
    for axis, section, title, ylabel in panels:
        for split, source in sources.items():
            estimates: list[float] = []
            lows: list[float] = []
            highs: list[float] = []
            for metric, _ in METRICS:
                stored = (
                    source[section]["context_program"][metric]
                    if section == "aggregates"
                    else source[section]["unscaled_program"][metric]
                )
                estimate, low, high = _interval(stored)
                estimates.append(estimate)
                lows.append(estimate - low)
                highs.append(high - estimate)
            axis.errorbar(
                x + offsets[split],
                estimates,
                yerr=np.asarray([lows, highs]),
                fmt="o",
                markersize=7,
                capsize=4,
                elinewidth=1.8,
                color=SPLIT_COLORS[split],
                label=SPLIT_LABELS[split],
            )
        axis.axhline(0.0, color="#111827", linewidth=1, alpha=0.6)
        axis.set_xticks(x, [label.replace(" ", "\n") for _, label in METRICS])
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", color="#D1D5DB", linewidth=0.8, alpha=0.7)
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle(
        "Finite-selection evidence versus untouched-final confirmation",
        y=0.97,
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.055,
        "Two independent 64-block partitions; two-sided 95% block-bootstrap intervals. "
        "No cross-partition significance test is implied.",
        ha="center",
        color="#4B5563",
        fontsize=9.5,
    )
    _save(fig, output)


def _plot_blockwise_pairs(aggregate: dict[str, Any], output: Path) -> None:
    arrays = [
        100.0
        * np.asarray(
            aggregate["paired_contrasts"]["unscaled_program"][metric][
                "block_values"
            ],
            dtype=np.float64,
        )
        for metric, _ in METRICS
    ]
    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.13, top=0.81)
    positions = np.arange(1, len(arrays) + 1)
    violins = ax.violinplot(
        arrays,
        positions=positions,
        widths=0.75,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body in violins["bodies"]:
        body.set_facecolor("#93C5FD")
        body.set_edgecolor("#1768AC")
        body.set_alpha(0.45)
    boxes = ax.boxplot(
        arrays,
        positions=positions,
        widths=0.22,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#B45309", "linewidth": 2},
        boxprops={"facecolor": "white", "edgecolor": "#1F2937"},
        whiskerprops={"color": "#1F2937"},
        capprops={"color": "#1F2937"},
    )
    del boxes
    rng = np.random.default_rng(2_026_081_417)
    for position, values in zip(positions, arrays, strict=True):
        jitter = rng.normal(0.0, 0.045, size=len(values))
        ax.scatter(
            position + jitter,
            values,
            s=17,
            alpha=0.55,
            color="#1D4ED8",
            edgecolors="none",
            zorder=3,
        )
        mean = float(values.mean())
        positive = int(np.count_nonzero(values > 0.0))
        ax.scatter(position, mean, marker="D", s=54, color="#15803D", zorder=5)
        ax.annotate(
            f"mean {mean:+.2f} pp\n{positive}/64 positive",
            (position, max(values)),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#14532D",
        )
    ax.axhline(0.0, color="#111827", linewidth=1.2, linestyle="--", alpha=0.75)
    all_values = np.concatenate(arrays)
    ax.set_ylim(float(all_values.min()) - 2.5, float(all_values.max()) + 6.0)
    ax.set_xticks(positions, [label for _, label in METRICS])
    ax.set_ylabel("Blockwise calibrated-minus-unscaled gain (pp)")
    fig.suptitle(
        "Paired gains are positive on most, but not all, final blocks",
        y=0.97,
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.905,
        "Each dot is one untouched-final block; diamonds show block means",
        ha="center",
        color="#4B5563",
        fontsize=9.5,
    )
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.8, alpha=0.7)
    _save(fig, output)


def _metric_manifest(aggregate: dict[str, Any]) -> dict[str, Any]:
    return {
        metric: {
            "calibrated_absolute": {
                key: aggregate["aggregates"]["context_program"][metric][key]
                for key in ("estimate", "one_sided_lower_95", "two_sided_ci_95")
            },
            "unscaled_absolute": {
                key: aggregate["aggregates"]["unscaled_program"][metric][key]
                for key in ("estimate", "one_sided_lower_95", "two_sided_ci_95")
            },
            "paired_calibrated_minus_unscaled": {
                key: aggregate["paired_contrasts"]["unscaled_program"][metric][key]
                for key in (
                    "estimate",
                    "one_sided_lower_95",
                    "two_sided_ci_95",
                    "positive_blocks",
                )
            },
        }
        for metric, _ in METRICS
    }


def run(result_dir: Path) -> dict[str, Any]:
    result_dir = result_dir.resolve()
    comparison_dir = result_dir / "comparison" / "finite_selection"
    figures_dir = result_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    final_manifest, final_summary, final_aggregate = _verify_result(
        result_dir,
        expected_endpoint="UNTOUCHED_FINAL_CONFIRMATORY_PASS",
        expected_blocks_key="independent_untouched_final_blocks",
    )
    finite_manifest, finite_summary, finite_aggregate = _verify_result(
        comparison_dir,
        expected_endpoint="FINITE_SELECTION_METHOD_PASS",
        expected_blocks_key="independent_selection_blocks",
    )
    checks = final_summary.get("primary_acceptance", {}).get("checks", {})
    if len(checks) != 6 or not all(value is True for value in checks.values()):
        raise RuntimeError("the exact six terminal gates were not all recorded as passed")

    outputs = {
        "01_absolute_recovery.png": _plot_absolute_recovery,
        "02_terminal_gates.png": _plot_gates,
        "03_finite_vs_final.png": _plot_split_comparison,
        "04_blockwise_paired_gains.png": _plot_blockwise_pairs,
    }
    outputs["01_absolute_recovery.png"](
        final_aggregate, figures_dir / "01_absolute_recovery.png"
    )
    outputs["02_terminal_gates.png"](
        final_summary, figures_dir / "02_terminal_gates.png"
    )
    outputs["03_finite_vs_final.png"](
        finite_aggregate,
        final_aggregate,
        figures_dir / "03_finite_vs_final.png",
    )
    outputs["04_blockwise_paired_gains.png"](
        final_aggregate, figures_dir / "04_blockwise_paired_gains.png"
    )

    source_paths = {
        "manifest.json": result_dir / "manifest.json",
        "summary.json": result_dir / "summary.json",
        "aggregate.json": result_dir / "aggregate.json",
        "comparison/finite_selection/manifest.json": comparison_dir / "manifest.json",
        "comparison/finite_selection/summary.json": comparison_dir / "summary.json",
        "comparison/finite_selection/aggregate.json": comparison_dir / "aggregate.json",
    }
    script_path = Path(__file__).resolve()
    plot_manifest = {
        "schema_version": 1,
        "analysis_name": "gpt2-l10-context-fisher-untouched-final-plots-v1",
        "scientific_endpoint": final_summary["scientific_endpoint"],
        "bootstrap_replay_passed": True,
        "terminal_gate_replay_passed": True,
        "source_analysis_fingerprints": {
            "untouched_final": final_manifest["analysis_fingerprint"],
            "finite_selection": finite_manifest["analysis_fingerprint"],
        },
        "source_sha256": {
            name: _sha256(path) for name, path in source_paths.items()
        },
        "script_sha256": _sha256(script_path),
        "output_sha256": {
            name: _sha256(figures_dir / name) for name in outputs
        },
        "replay_command": "python code/plot_results.py --result-dir .",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "plots": {
            "01_absolute_recovery.png": "Untouched-final calibrated and unscaled absolute recovery with two-sided 95% block-bootstrap intervals.",
            "02_terminal_gates.png": "Observed one-sided 95% lower bounds and the six strict terminal thresholds.",
            "03_finite_vs_final.png": "Finite-selection and untouched-final absolute recoveries and paired gains; descriptive across independent partitions.",
            "04_blockwise_paired_gains.png": "Untouched-final blockwise calibrated-minus-unscaled paired-gain distributions.",
        },
        "untouched_final_metrics": _metric_manifest(final_aggregate),
        "finite_selection_metrics": _metric_manifest(finite_aggregate),
        "claim_boundary": final_summary["claim_boundary"],
    }
    manifest_path = figures_dir / "plot_manifest.json"
    manifest_path.write_text(
        json.dumps(plot_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return plot_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    args = parser.parse_args()
    result = run(args.result_dir)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
