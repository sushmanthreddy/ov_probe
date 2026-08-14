"""Create mentor-facing plots for the sealed GPT-2 causal endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BLUE = "#2563EB"
AMBER = "#F59E0B"
PURPLE = "#8B5CF6"
TEAL = "#0D9488"
RED = "#DC2626"
INK = "#111827"
MUTED = "#64748B"


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _interval(record: dict[str, object]) -> tuple[float, float, float, float]:
    estimate = float(record["estimate"])
    lower, upper = (float(value) for value in record["two_sided_ci_95"])
    one_sided = float(record["one_sided_lower_95"])
    return estimate, lower, upper, one_sided


def _horizontal_intervals(
    ax: plt.Axes,
    records: list[dict[str, object]],
    labels: list[str],
    colors: list[str],
    point_gates: list[float],
    *,
    xlim: tuple[float, float],
) -> None:
    for index, (record, label, color, gate) in enumerate(
        zip(records, labels, colors, point_gates, strict=True)
    ):
        estimate, lower, upper, one_sided = _interval(record)
        ax.errorbar(
            estimate,
            index,
            xerr=[[estimate - lower], [upper - estimate]],
            fmt="o",
            ms=7,
            color=color,
            ecolor=color,
            elinewidth=2,
            capsize=4,
            zorder=3,
        )
        ax.scatter([one_sided], [index], marker="|", s=135, color=INK, zorder=4)
        ax.scatter([gate], [index], marker="D", s=28, color=INK, zorder=4)
        ax.text(upper + 0.015 * (xlim[1] - xlim[0]), index, f"{estimate:.3f}", va="center", fontsize=9)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.axvline(0, color=INK, lw=0.9)
    ax.grid(axis="x", alpha=0.2)


def plot_primary(summary: dict[str, object], output: Path) -> None:
    candidate = summary["aggregates"]["candidate"]
    paired = summary["paired_contrasts"]
    figure, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    _horizontal_intervals(
        axes[0],
        [
            candidate["direct_fisher_recovery"],
            candidate["direct_kl_recovery"],
            candidate["suffix_fisher_recovery"],
        ],
        ["Direct Fisher recovery", "Direct KL recovery", "Suffix Fisher recovery"],
        [BLUE, BLUE, BLUE],
        [0.20, 0.20, 0.10],
        xlim=(0.0, 0.52),
    )
    axes[0].set_title("Absolute causal recovery", loc="left", fontweight="bold")
    axes[0].set_xlabel("Recovered fraction")

    contrast_keys = [
        "probability_reference",
        "adjacent_support_control",
        "sign_only_control",
        "wrong_sign_control",
    ]
    _horizontal_intervals(
        axes[1],
        [paired[key]["direct_fisher_recovery"] for key in contrast_keys],
        [
            "Candidate − probability support",
            "Candidate − adjacent support",
            "Candidate − equal magnitudes",
            "Candidate − adjacent-head signs",
        ],
        [AMBER, PURPLE, TEAL, RED],
        [0.02, 0.02, 0.03, 0.05],
        xlim=(0.0, 1.52),
    )
    axes[1].set_title("Paired control advantages", loc="left", fontweight="bold")
    axes[1].set_xlabel("Direct-Fisher improvement")

    figure.suptitle(
        "Fresh GPT-2 layer-10 causal compression passes all seven gates",
        x=0.055,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.055,
        0.01,
        "N=32 sealed second-generation blocks · bars: two-sided 95% paired-bootstrap CI · black tick: one-sided 95% lower bound · diamond: frozen point gate",
        fontsize=8.7,
        color=MUTED,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.91))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_arms(summary: dict[str, object], output: Path) -> None:
    aggregates = summary["aggregates"]
    arms = [
        "candidate",
        "probability_reference",
        "adjacent_support_control",
        "sign_only_control",
        "wrong_sign_control",
    ]
    labels = [
        "Candidate amplitudes + signs",
        "Probability-selected support",
        "Adjacent-head support",
        "Correct signs, equal magnitudes",
        "Adjacent-head signs",
    ]
    colors = [BLUE, AMBER, PURPLE, TEAL, RED]
    records = [aggregates[arm]["direct_fisher_recovery"] for arm in arms]

    figure, ax = plt.subplots(figsize=(10.8, 5.2))
    for index, (record, color) in enumerate(zip(records, colors, strict=True)):
        estimate, lower, upper, _ = _interval(record)
        ax.errorbar(
            estimate,
            index,
            xerr=[[estimate - lower], [upper - estimate]],
            fmt="o",
            ms=8,
            color=color,
            ecolor=color,
            elinewidth=2.2,
            capsize=4,
        )
        ax.text(upper + 0.035, index, f"{estimate:.3f}", va="center", fontsize=9)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(-1.18, 0.62)
    ax.axvline(0, color=INK, lw=1.0)
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlabel("Direct Fisher recovery (two-sided 95% CI)")
    ax.set_title(
        "The signed amplitude profile, not intervention norm alone, carries the effect",
        loc="left",
        fontsize=14,
        fontweight="bold",
    )
    figure.text(
        0.08,
        0.01,
        "The two bottom controls are residual-L2 norm matched to the candidate; negative recovery is worse than zero ablation.",
        fontsize=9,
        color=MUTED,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.96))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_stability(
    development: dict[str, object], confirmation: dict[str, object], output: Path
) -> None:
    metrics = [
        ("direct_fisher_recovery", "Direct Fisher recovery"),
        ("direct_kl_recovery", "Direct KL recovery"),
        ("suffix_fisher_recovery", "Suffix Fisher recovery"),
        ("residual_l2_energy_fraction", "Residual L2 energy"),
    ]
    figure, ax = plt.subplots(figsize=(10.8, 4.8))
    y = np.arange(len(metrics))
    offsets = [(-0.12, MUTED, "Development"), (0.12, BLUE, "Fresh confirmation")]
    for source, (offset, color, label) in zip(
        [development, confirmation], offsets, strict=True
    ):
        for index, (key, _) in enumerate(metrics):
            record = source["aggregates"]["candidate"][key]
            estimate, lower, upper, _ = _interval(record)
            ax.errorbar(
                estimate,
                index + offset,
                xerr=[[estimate - lower], [upper - estimate]],
                fmt="o",
                ms=7,
                color=color,
                ecolor=color,
                elinewidth=2,
                capsize=3,
                label=label if index == 0 else None,
            )
    ax.set_yticks(y, [label for _, label in metrics])
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.49)
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlabel("Estimate with two-sided 95% block-bootstrap CI")
    ax.set_title(
        "The fresh effect closely tracks the exploratory development estimate",
        loc="left",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(frameon=False, loc="lower right")
    figure.text(
        0.08,
        0.01,
        "Both samples contain 32 independent 64-token blocks; the fresh sample is disjoint and was opened once.",
        fontsize=9,
        color=MUTED,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.96))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--development-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = _load(args.summary)
    development = _load(args.development_summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_primary(summary, args.output_dir / "causal_confirmatory_primary_gates.png")
    plot_arms(summary, args.output_dir / "causal_confirmatory_arm_comparison.png")
    plot_stability(
        development,
        summary,
        args.output_dir / "causal_development_confirmation_stability.png",
    )


if __name__ == "__main__":
    main()
