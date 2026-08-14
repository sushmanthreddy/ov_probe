"""Plot the frozen GPT-2 layer-10 edge-support/sign result.

This script only visualizes the completed confirmatory artifact. It performs
no model calls, fitting, coefficient selection, or new inferential analysis.

Usage:
    python code/plot_gpt2_l10_edge_pareto.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_DIR = (
    ROOT
    / "results"
    / "experiments"
    / "gpt2_l10_edge_support_sign_pareto"
)
DEFAULT_INPUT_DIR = DEFAULT_EXPERIMENT_DIR / "fresh_evaluation"
SEALED_ARTIFACT_MANIFEST_SHA256 = (
    "81ee86a7915ed9bb0d12e936f3ce930bdfe4c57dd480ef8f5e12e0602c511434"
)
COLORS = {
    "candidate": "#176B87",
    "probability_reference": "#E09F3E",
    "dla_weighted_beta2": "#7A5195",
    "wrong_head_sign_control": "#9A9A9A",
    "whole_head_beta0": "#5B8E7D",
    "pass": "#2A9D6F",
    "zero": "#4F4F4F",
}
LABELS = {
    "candidate": "Frozen edge program",
    "probability_reference": "Probability reference",
    "dla_weighted_beta2": "DLA-weighted beta=2",
    "wrong_head_sign_control": "Wrong-head signs",
    "whole_head_beta0": "Whole head, beta=0",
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


def _save_pair(figure: Any, stem: Path) -> list[Path]:
    paths: list[Path] = []
    for suffix in ("png", "svg"):
        path = stem.with_suffix(f".{suffix}")
        metadata = {"Software": "Matplotlib"} if suffix == "png" else {"Date": None}
        figure.savefig(path, dpi=220, bbox_inches="tight", metadata=metadata)
        if suffix == "svg":
            text = path.read_text(encoding="utf-8")
            path.write_text(
                "\n".join(line.rstrip() for line in text.splitlines()) + "\n",
                encoding="utf-8",
            )
        paths.append(path)
    return paths


def _style() -> None:
    matplotlib.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAF8",
            "svg.hashsalt": "gpt2-l10-edge-pareto-v1",
        }
    )


def _gate_panel(
    axis: Any,
    result: dict[str, Any],
    *,
    title: str,
    unit: str,
    lower_threshold: float,
    point_threshold: float | None = None,
) -> None:
    scale = 100.0
    estimate = scale * float(result["estimate"])
    lower, upper = (scale * float(value) for value in result["two_sided_ci_95"])
    one_sided = scale * float(result["one_sided_lower_95"])
    lower_threshold *= scale
    if point_threshold is not None:
        point_threshold *= scale
    values = [lower, upper, one_sided, lower_threshold, estimate]
    if point_threshold is not None:
        values.append(point_threshold)
    padding = max(1.5, 0.16 * (max(values) - min(values)))
    passing_start = (
        point_threshold if point_threshold is not None else lower_threshold
    )
    axis.axvspan(passing_start, max(values) + padding, color="#DDEFE6", alpha=0.8)
    axis.axvline(lower_threshold, color=COLORS["pass"], linestyle="--", linewidth=1.4)
    axis.axvline(0.0, color=COLORS["zero"], linewidth=0.8, alpha=0.55)
    if point_threshold is not None and point_threshold != lower_threshold:
        axis.axvline(point_threshold, color="#2878B5", linestyle=":", linewidth=1.4)
    axis.errorbar(
        estimate,
        0.0,
        xerr=[[estimate - lower], [upper - estimate]],
        fmt="o",
        color=COLORS["candidate"],
        capsize=5,
        markersize=8,
        linewidth=2.2,
        zorder=3,
    )
    axis.scatter(
        [one_sided],
        [0.0],
        marker="<",
        s=70,
        color=COLORS["pass"],
        zorder=4,
        label="one-sided 95% lower",
    )
    axis.set_xlim(min(values) - padding, max(values) + padding)
    axis.set_ylim(-0.7, 0.7)
    axis.set_yticks([])
    axis.set_xlabel(unit)
    axis.set_title(title, loc="left", fontweight="bold")
    axis.text(
        0.01,
        0.93,
        f"estimate {estimate:.2f}; 95% CI [{lower:.2f}, {upper:.2f}]\n"
        f"one-sided lower {one_sided:.2f}",
        transform=axis.transAxes,
        va="top",
        fontsize=9,
    )


def _primary_gates(summary: dict[str, Any], output_dir: Path) -> list[Path]:
    primary = summary["primary_acceptance"]
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    _gate_panel(
        axes[0, 0],
        primary["support_candidate_minus_probability"],
        title="1. Support non-inferiority",
        unit="candidate minus probability (percentage points)",
        lower_threshold=-0.02,
    )
    _gate_panel(
        axes[0, 1],
        primary["candidate_sign_correctness"],
        title="2. Direction correctness",
        unit="Fisher-weighted sign correctness (%)",
        lower_threshold=0.80,
        point_threshold=0.85,
    )
    _gate_panel(
        axes[1, 0],
        primary["net_signed_candidate_minus_probability"],
        title="3. Useful signed-capture gain",
        unit="candidate minus probability (percentage points)",
        lower_threshold=0.0,
        point_threshold=0.03,
    )
    _gate_panel(
        axes[1, 1],
        primary["candidate_minus_wrong_head_sign"],
        title="4. Adjacent-head direction control",
        unit="correct-head minus wrong-head sign (percentage points)",
        lower_threshold=0.0,
    )
    figure.suptitle(
        "GPT-2 layer 10: all four preregistered gates pass on 32 fresh blocks",
        fontsize=15,
        fontweight="bold",
    )
    figure.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color=COLORS["candidate"],
                label="point estimate + two-sided 95% CI",
            ),
            Line2D(
                [0],
                [0],
                marker="<",
                linestyle="none",
                color=COLORS["pass"],
                label="one-sided 95% lower bound",
            ),
            Line2D(
                [0],
                [0],
                linestyle="--",
                color=COLORS["pass"],
                label="lower-bound gate",
            ),
            Line2D(
                [0],
                [0],
                linestyle=":",
                color="#2878B5",
                label="point-estimate gate (when required)",
            ),
            Patch(
                facecolor="#DDEFE6",
                edgecolor="none",
                label="point-estimate passing side",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    figure.subplots_adjust(
        left=0.06,
        right=0.99,
        top=0.87,
        bottom=0.20,
        hspace=0.42,
        wspace=0.06,
    )
    paths = _save_pair(figure, output_dir / "gpt2_l10_edge_pareto_primary_gates")
    plt.close(figure)
    return paths


def _program_tradeoff(summary: dict[str, Any], output_dir: Path) -> list[Path]:
    programs = summary["program_aggregates"]
    names = (
        "probability_reference",
        "candidate",
        "dla_weighted_beta2",
        "wrong_head_sign_control",
        "whole_head_beta0",
    )
    figure, axis = plt.subplots(figsize=(8.6, 6.4), constrained_layout=True)
    for name in names:
        support = programs[name]["top20_fisher_capture"]
        signed = programs[name]["net_signed_capture"]
        x = 100.0 * float(support["estimate"])
        y = 100.0 * float(signed["estimate"])
        x_lower, x_upper = (
            100.0 * float(value) for value in support["two_sided_ci_95"]
        )
        y_lower, y_upper = (
            100.0 * float(value) for value in signed["two_sided_ci_95"]
        )
        marker = "X" if name == "candidate" else "o"
        size = 150 if name == "candidate" else 95
        axis.errorbar(
            x,
            y,
            xerr=[[x - x_lower], [x_upper - x]],
            yerr=[[y - y_lower], [y_upper - y]],
            fmt=marker,
            markersize=np.sqrt(size),
            color=COLORS[name],
            markeredgecolor="white",
            markeredgewidth=0.9,
            capsize=3,
            linewidth=1.2,
            alpha=0.55 if name == "whole_head_beta0" else 1.0,
            zorder=3,
        )
        offsets = {
            "candidate": (9, -14),
            "probability_reference": (-120, 8),
            "dla_weighted_beta2": (8, 5),
            "wrong_head_sign_control": (-118, 5),
            "whole_head_beta0": (8, 4),
        }
        axis.annotate(
            LABELS[name],
            (x, y),
            xytext=offsets[name],
            textcoords="offset points",
            fontsize=9,
        )
    probability = programs["probability_reference"]
    candidate = programs["candidate"]
    axis.annotate(
        "",
        xy=(
            100.0 * float(candidate["top20_fisher_capture"]["estimate"]),
            100.0
            * float(candidate["net_signed_capture"]["estimate"]),
        ),
        xytext=(
            100.0 * float(probability["top20_fisher_capture"]["estimate"]) - 0.2,
            100.0
            * float(probability["net_signed_capture"]["estimate"])
            + 0.3,
        ),
        arrowprops={"arrowstyle": "->", "color": COLORS["candidate"], "lw": 1.5},
    )
    axis.axhline(0.0, color=COLORS["zero"], linewidth=0.9, alpha=0.65)
    axis.set_xlabel("Top-20 Fisher-energy capture (%)")
    axis.set_ylabel("Net signed capture (%)")
    axis.set_title(
        "Support–signed-effect Pareto map on fresh GPT-2 layer-10 edges",
        loc="left",
        fontweight="bold",
    )
    axis.text(
        0.01,
        0.02,
        "Wrong-head control keeps the candidate support fixed.\n"
        "Bars are marginal two-sided intervals; primary contrasts are paired.\n"
        "Beta=2 and whole-head comparisons are descriptive.",
        transform=axis.transAxes,
        fontsize=8.5,
        color="#555555",
    )
    paths = _save_pair(figure, output_dir / "gpt2_l10_edge_pareto_tradeoff")
    plt.close(figure)
    return paths


def _block_consistency(summary: dict[str, Any], output_dir: Path) -> list[Path]:
    primary = summary["primary_acceptance"]
    panels = (
        (
            "Support delta",
            primary["support_candidate_minus_probability"],
            "percentage points",
        ),
        (
            "Net signed-capture delta",
            primary["net_signed_candidate_minus_probability"],
            "percentage points",
        ),
        (
            "Correct-head sign lift",
            primary["candidate_minus_wrong_head_sign"],
            "percentage points",
        ),
    )
    figure, axes = plt.subplots(1, 3, figsize=(13.4, 4.4), constrained_layout=True)
    for axis, (title, result, unit) in zip(axes, panels, strict=True):
        blocks = list(result["block_values"])
        values = 100.0 * np.asarray(
            [result["block_values"][block] for block in blocks], dtype=np.float64
        )
        axis.scatter(
            np.arange(1, len(blocks) + 1),
            values,
            s=28,
            color=COLORS["candidate"],
            alpha=0.85,
        )
        axis.axhline(0.0, color=COLORS["zero"], linewidth=0.9)
        axis.axhline(
            100.0 * float(result["estimate"]),
            color="#A23B72",
            linewidth=2.0,
            label="aggregate block mean",
        )
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("fresh block")
        axis.set_ylabel(unit)
        axis.text(
            0.03,
            0.96,
            f"positive: {int(result['positive_blocks'])}/32",
            transform=axis.transAxes,
            va="top",
            fontsize=9,
        )
        axis.legend(loc="lower right", frameon=False, fontsize=8)
    figure.suptitle(
        "Block-level consistency of the preregistered contrasts",
        fontsize=14,
        fontweight="bold",
    )
    figure.text(
        0.5,
        -0.025,
        "Points show descriptive block effects; preregistered gates apply to "
        "aggregate block-bootstrap estimates, not individual blocks.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    paths = _save_pair(figure, output_dir / "gpt2_l10_edge_pareto_blocks")
    plt.close(figure)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    args = parser.parse_args()
    summary_path = args.input_dir / "summary.json"
    manifest_path = args.input_dir / "manifest.json"
    summary = _read_json(summary_path)
    manifest = _read_json(manifest_path)
    if (
        _sha256(manifest_path) != SEALED_ARTIFACT_MANIFEST_SHA256
        or manifest.get("outputs_sha256", {}).get("summary.json")
        != _sha256(summary_path)
        or summary.get("scientific_endpoint") != "L10_EDGE_PARETO_PASS"
        or not summary.get("validity_passed")
        or not summary.get("primary_acceptance", {}).get("passed")
        or manifest.get("scientific_endpoint") != summary["scientific_endpoint"]
    ):
        raise RuntimeError("completed artifact is not the frozen passing endpoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _style()
    outputs = [
        *_primary_gates(summary, args.output_dir),
        *_program_tradeoff(summary, args.output_dir),
        *_block_consistency(summary, args.output_dir),
    ]
    plot_manifest = {
        "analysis_name": summary["analysis_name"],
        "scientific_endpoint": summary["scientific_endpoint"],
        "inputs_sha256": {
            "fresh_evaluation/summary.json": _sha256(summary_path),
            "fresh_evaluation/manifest.json": _sha256(manifest_path),
        },
        "outputs_sha256": {
            path.name: _sha256(path) for path in sorted(outputs)
        },
        "note": "Visualization only; no model calls, fitting, or new inference.",
    }
    manifest_output = args.output_dir / "plot_manifest.json"
    manifest_output.write_text(
        json.dumps(plot_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(plot_manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
