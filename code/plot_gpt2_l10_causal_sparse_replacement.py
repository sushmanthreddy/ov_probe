"""Plot the GPT-2 layer-10 causal sparse-basis experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "candidate": "#2563EB",
    "probability_reference": "#F59E0B",
    "adjacent_support_control": "#8B5CF6",
    "wrong_sign_control": "#DC2626",
    "development": "#64748B",
    "fresh": "#DC2626",
    "gate": "#111827",
}


def _interval(record: dict[str, object]) -> tuple[float, float, float]:
    estimate = float(record["estimate"])
    lower, upper = (float(value) for value in record["two_sided_ci_95"])
    return estimate, lower, upper


def _error_bars(records: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    triples = [_interval(record) for record in records]
    estimates = np.asarray([row[0] for row in triples])
    errors = np.asarray(
        [[row[0] - row[1] for row in triples], [row[2] - row[0] for row in triples]]
    )
    return estimates, errors


def _label_bars(ax: plt.Axes, bars: object, values: np.ndarray, digits: int = 3) -> None:
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            float(bar.get_width()) + 0.012,
            float(bar.get_y() + bar.get_height() / 2),
            f"{value:.{digits}f}",
            va="center",
            fontsize=9,
        )


def plot_recovery(summary: dict[str, object], output: Path) -> None:
    candidate = summary["aggregates"]["candidate"]
    groups = [
        (
            "Causal fidelity",
            ["Direct Fisher", "Suffix Fisher", "Direct KL", "Suffix KL"],
            [
                candidate["direct_fisher_recovery"],
                candidate["suffix_fisher_recovery"],
                candidate["direct_kl_recovery"],
                candidate["suffix_kl_recovery"],
            ],
            (0.0, 0.75),
        ),
        (
            "Coordinate content",
            ["Support capture", "Sign correctness", "Residual L2 energy"],
            [
                candidate["direct_support_capture"],
                candidate["direct_selected_sign_correctness"],
                candidate["residual_l2_energy_fraction"],
            ],
            (0.0, 1.0),
        ),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, (title, labels, records, limits) in zip(axes, groups, strict=True):
        estimates, errors = _error_bars(records)
        positions = np.arange(len(labels))
        bars = ax.barh(
            positions,
            estimates,
            xerr=errors,
            color=COLORS["candidate"],
            alpha=0.88,
            error_kw={"ecolor": "#0F172A", "capsize": 4, "lw": 1.2},
        )
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlim(*limits)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Fraction recovered / retained")
        ax.grid(axis="x", alpha=0.22)
        _label_bars(ax, bars, estimates)
    figure.suptitle(
        "A 20-token basis preserves ~one third of finite OV-edge effects",
        x=0.06,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.06,
        0.01,
        "Development only · GPT-2 small layer 10 · N=32 blocks · bars show paired-bootstrap 95% CIs",
        fontsize=9,
        color="#475569",
    )
    figure.tight_layout(rect=(0, 0.045, 1, 0.91))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_controls(summary: dict[str, object], output: Path) -> None:
    aggregates = summary["aggregates"]
    paired = summary["paired_contrasts"]
    arm_keys = ["candidate", "probability_reference", "adjacent_support_control"]
    arm_labels = ["Candidate", "Probability support", "Adjacent-head support"]
    arm_records = [aggregates[key]["direct_fisher_recovery"] for key in arm_keys]
    arm_values, arm_errors = _error_bars(arm_records)

    contrast_keys = ["probability_reference", "adjacent_support_control"]
    contrast_labels = ["Candidate − probability", "Candidate − adjacent head"]
    contrast_records = [
        paired[key]["direct_fisher_recovery"] for key in contrast_keys
    ]
    contrast_values, contrast_errors = _error_bars(contrast_records)
    wrong = paired["wrong_sign_control"]["direct_fisher_recovery"]
    wrong_control = aggregates["wrong_sign_control"]["direct_fisher_recovery"]

    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    left, right = axes
    positions = np.arange(len(arm_labels))
    bars = left.barh(
        positions,
        arm_values,
        xerr=arm_errors,
        color=[COLORS[key] for key in arm_keys],
        alpha=0.9,
        error_kw={"ecolor": "#0F172A", "capsize": 4, "lw": 1.2},
    )
    left.set_yticks(positions, arm_labels)
    left.invert_yaxis()
    left.set_xlim(0.0, 0.5)
    left.set_xlabel("Direct Fisher recovery")
    left.set_title("Correct-head support matters", loc="left", fontweight="bold")
    left.grid(axis="x", alpha=0.22)
    _label_bars(left, bars, arm_values)

    positions = np.arange(len(contrast_labels))
    bars = right.barh(
        positions,
        contrast_values,
        xerr=contrast_errors,
        color=[COLORS[key] for key in contrast_keys],
        alpha=0.9,
        error_kw={"ecolor": "#0F172A", "capsize": 4, "lw": 1.2},
    )
    right.set_yticks(positions, contrast_labels)
    right.invert_yaxis()
    right.set_xlim(0.0, 0.085)
    right.axvline(0.02, color=COLORS["gate"], ls="--", lw=1.2, label="Frozen point gate")
    right.set_xlabel("Paired direct-Fisher improvement")
    right.set_title("Both support controls clear the gate", loc="left", fontweight="bold")
    right.grid(axis="x", alpha=0.22)
    right.legend(frameon=False, loc="lower right")
    _label_bars(right, bars, contrast_values, digits=4)
    right.text(
        0.98,
        0.12,
        "Wrong-sign control\n"
        f"recovery = {float(wrong_control['estimate']):.3f}\n"
        f"candidate gain = +{float(wrong['estimate']):.3f}",
        transform=right.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color=COLORS["wrong_sign_control"],
        bbox={"boxstyle": "round,pad=0.4", "fc": "#FEF2F2", "ec": "#FCA5A5"},
    )
    figure.suptitle(
        "The gain is not explained by likely tokens or a neighboring head",
        x=0.06,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.06,
        0.01,
        "Development only · N=32 independent blocks · error bars are paired-bootstrap 95% CIs",
        fontsize=9,
        color="#475569",
    )
    figure.tight_layout(rect=(0, 0.045, 1, 0.91))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_magnitude_controls(summary: dict[str, object], output: Path) -> None:
    aggregates = summary["aggregates"]
    paired = summary["paired_contrasts"]
    arm_keys = ["candidate", "sign_only_control", "wrong_sign_control"]
    arm_labels = [
        "Candidate amplitudes + signs",
        "Correct signs, equal magnitudes",
        "Adjacent-head signs",
    ]
    arm_records = [aggregates[key]["direct_fisher_recovery"] for key in arm_keys]
    arm_values, arm_errors = _error_bars(arm_records)
    contrast_keys = ["sign_only_control", "wrong_sign_control"]
    contrast_labels = ["Candidate − equal magnitude", "Candidate − wrong signs"]
    contrast_records = [
        paired[key]["direct_fisher_recovery"] for key in contrast_keys
    ]
    contrast_values, contrast_errors = _error_bars(contrast_records)

    figure, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    left, right = axes
    positions = np.arange(len(arm_labels))
    bars = left.barh(
        positions,
        arm_values,
        xerr=arm_errors,
        color=[
            COLORS["candidate"],
            "#14B8A6",
            COLORS["wrong_sign_control"],
        ],
        alpha=0.9,
        error_kw={"ecolor": "#0F172A", "capsize": 4, "lw": 1.2},
    )
    left.axvline(0.0, color=COLORS["gate"], lw=1.0)
    left.set_yticks(positions, arm_labels)
    left.invert_yaxis()
    left.set_xlim(-1.0, 0.62)
    left.set_xlabel("Direct Fisher recovery")
    left.set_title("Norm-matched intervention arms", loc="left", fontweight="bold")
    left.grid(axis="x", alpha=0.22)
    for bar, value in zip(bars, arm_values, strict=True):
        left.text(
            value + (0.04 if value >= 0 else -0.04),
            float(bar.get_y() + bar.get_height() / 2),
            f"{value:.3f}",
            ha="left" if value >= 0 else "right",
            va="center",
            fontsize=9,
        )

    positions = np.arange(len(contrast_labels))
    bars = right.barh(
        positions,
        contrast_values,
        xerr=contrast_errors,
        color=["#14B8A6", COLORS["wrong_sign_control"]],
        alpha=0.9,
        error_kw={"ecolor": "#0F172A", "capsize": 4, "lw": 1.2},
    )
    right.set_yticks(positions, contrast_labels)
    right.invert_yaxis()
    right.set_xlim(0.0, 1.35)
    right.set_xlabel("Paired direct-Fisher improvement")
    right.set_title("Both amplitudes and directions matter", loc="left", fontweight="bold")
    right.grid(axis="x", alpha=0.22)
    _label_bars(right, bars, contrast_values)
    figure.suptitle(
        "Matching residual norm does not rescue simplified signed coordinates",
        x=0.055,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.055,
        0.01,
        "Exploratory development run 009 · N=32 reused blocks · all three arms retain residual-L2 fraction 0.1291",
        fontsize=9,
        color="#475569",
    )
    figure.tight_layout(rect=(0, 0.045, 1, 0.91))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_identity(identity_csv: Path, failure: dict[str, object], output: Path) -> None:
    with identity_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fields = [
        (
            "maximum_natural_hidden_absolute_error",
            "Absolute no-op error",
            1e-3,
        ),
        (
            "maximum_natural_hidden_relative_l2_error",
            "Relative-L2 no-op error",
            1e-5,
        ),
        (
            "maximum_realized_shift_absolute_error",
            "Realized patch error",
            1e-5,
        ),
    ]
    fresh = failure["numerical_observation"]
    figure, axes = plt.subplots(1, 3, figsize=(14.2, 4.5))
    for ax, (field, title, gate) in zip(axes, fields, strict=True):
        values = np.asarray([float(row[field]) for row in rows])
        ax.scatter(
            np.arange(1, len(values) + 1),
            values,
            s=19,
            color=COLORS["development"],
            alpha=0.72,
            label="Development query batches",
        )
        fresh_value = float(fresh[field])
        ax.scatter(
            [len(values) + 4],
            [fresh_value],
            marker="X",
            s=95,
            color=COLORS["fresh"],
            label="Fresh-run abort observation",
            zorder=4,
        )
        ax.axhline(gate, color=COLORS["gate"], ls="--", lw=1.2, label="Frozen gate")
        ax.set_yscale("log")
        ax.set_xlim(0, len(values) + 8)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Query batch")
        ax.grid(axis="y", which="both", alpha=0.22)
        ax.text(
            len(values) + 4,
            fresh_value * (1.18 if fresh_value < gate else 0.82),
            f"{fresh_value:.3g}",
            ha="center",
            va="bottom" if fresh_value < gate else "top",
            fontsize=9,
            color=COLORS["fresh"],
        )
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    figure.suptitle(
        "Fresh confirmation stopped on the absolute no-op identity gate",
        x=0.055,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.055,
        0.01,
        "The fresh observation failed only the absolute gate; no scientific aggregate was produced.",
        fontsize=9,
        color="#475569",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.9))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-summary", type=Path, required=True)
    parser.add_argument("--refined-development-summary", type=Path)
    parser.add_argument("--development-identity", type=Path, required=True)
    parser.add_argument("--fresh-failure", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.development_summary.read_text(encoding="utf-8"))
    failure = json.loads(args.fresh_failure.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_recovery(summary, args.output_dir / "causal_development_recovery.png")
    plot_controls(summary, args.output_dir / "causal_control_contrasts.png")
    if args.refined_development_summary is not None:
        refined = json.loads(
            args.refined_development_summary.read_text(encoding="utf-8")
        )
        plot_magnitude_controls(
            refined, args.output_dir / "causal_magnitude_direction_controls.png"
        )
    plot_identity(
        args.development_identity,
        failure,
        args.output_dir / "causal_identity_audit.png",
    )


if __name__ == "__main__":
    main()
