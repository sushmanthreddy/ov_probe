"""Plot the completed GPT-2 L10 context-program causal development result.

This is a visualization-only consumer.  It does not load GPT-2, call the
synthesized program, alter the block bootstrap, or open the untouched-final
partition.  Every interval shown was computed by the causal runner from the
64 independent ``causal_development`` blocks.

Usage:
    python code/plot_gpt2_l10_context_program_causal.py \
        --result-dir /path/to/completed/causal/result \
        --output-dir /path/to/figs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


SCHEMA_VERSION = 1
ANALYSIS_NAME = "gpt2-l10-context-sparse-program-causal-development-v1"
SCIENTIFIC_ENDPOINT = "CAUSAL_DEVELOPMENT_COMPLETE"
PLOT_ANALYSIS_NAME = "gpt2-l10-context-program-causal-plots-v1"
N_HEADS = 12
EXPECTED_BLOCKS = 64

ARM_ORDER = (
    "context_program",
    "static_baseline",
    "position_baseline",
    "cyclic_wrong_head",
    "exact_amplitude_same_support_oracle",
)
ARM_LABELS = {
    "context_program": "Context program",
    "static_baseline": "Static mean",
    "position_baseline": "Position-only",
    "cyclic_wrong_head": "Cyclic wrong head",
    "exact_amplitude_same_support_oracle": "Exact-amplitude oracle",
}
ARM_COLORS = {
    "context_program": "#2563EB",
    "static_baseline": "#E11D48",
    "position_baseline": "#F59E0B",
    "cyclic_wrong_head": "#64748B",
    "exact_amplitude_same_support_oracle": "#111827",
}
ARM_MARKERS = {
    "context_program": "o",
    "static_baseline": "s",
    "position_baseline": "^",
    "cyclic_wrong_head": "X",
    "exact_amplitude_same_support_oracle": "D",
}

GLOBAL_METRIC_GROUPS = {
    "Residual-space recovery": (
        ("residual_l2_recovery", "Sparse head-edge write"),
    ),
    "Fisher-weighted logit recovery": (
        ("direct_fisher_recovery", "Direct / query position"),
        ("suffix_fisher_recovery", "Suffix / query onward"),
    ),
    "KL recovery relative to ablation": (
        ("direct_kl_recovery", "Direct / query position"),
        ("suffix_kl_recovery", "Suffix / query onward"),
    ),
}

CAUSAL_METRIC_GROUPS = {
    key: value
    for key, value in GLOBAL_METRIC_GROUPS.items()
    if key != "Residual-space recovery"
}

COMPARATOR_ORDER = (
    "static_baseline",
    "position_baseline",
    "cyclic_wrong_head",
    "exact_amplitude_same_support_oracle",
)
SUPPORT_ABBREVIATIONS = {"query": "Q", "source": "S", "mixed": "M"}
SUPPORT_COLORS = {"query": "#7C3AED", "source": "#0F9D76", "mixed": "#2563EB"}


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


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _finite(value: Any, *, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"invalid numeric value for {field}: {value!r}") from error
    if not math.isfinite(result):
        raise RuntimeError(f"non-finite numeric value for {field}: {value!r}")
    return result


def _interval(record: Any, *, field: str) -> tuple[float, float, float] | None:
    if not isinstance(record, dict):
        raise RuntimeError(f"invalid bootstrap record for {field}")
    if record.get("estimate") is None:
        return None
    estimate = _finite(record["estimate"], field=f"{field}.estimate")
    interval = record.get("two_sided_ci_95")
    if interval is None:
        return (estimate, estimate, estimate)
    if not isinstance(interval, list) or len(interval) != 2:
        raise RuntimeError(f"invalid two-sided interval for {field}")
    lower = _finite(interval[0], field=f"{field}.ci_lower")
    upper = _finite(interval[1], field=f"{field}.ci_upper")
    if lower > estimate or estimate > upper:
        raise RuntimeError(f"estimate lies outside interval for {field}")
    return estimate, lower, upper


def _one_sided_lower(record: Any, *, field: str) -> float | None:
    if not isinstance(record, dict) or record.get("one_sided_lower_95") is None:
        return None
    return _finite(record["one_sided_lower_95"], field=f"{field}.lower95")


def _validate_result(
    result_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str]]:
    manifest_path = result_dir / "manifest.json"
    summary_path = result_dir / "summary.json"
    aggregate_path = result_dir / "aggregate.json"
    per_head_path = result_dir / "per_head_summary.json"
    for path in (manifest_path, summary_path, aggregate_path, per_head_path):
        if not path.is_file():
            raise RuntimeError(f"missing completed causal artifact: {path}")

    manifest = _read_json(manifest_path)
    summary = _read_json(summary_path)
    aggregate = _read_json(aggregate_path)
    per_head = _read_json(per_head_path)
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("analysis_name") != ANALYSIS_NAME
        or manifest.get("scientific_endpoint") != SCIENTIFIC_ENDPOINT
        or manifest.get("complete") is not True
        or summary.get("schema_version") != SCHEMA_VERSION
        or summary.get("analysis_name") != ANALYSIS_NAME
        or summary.get("scientific_endpoint") != SCIENTIFIC_ENDPOINT
        or summary.get("validity_passed") is not True
    ):
        raise RuntimeError("result is not the completed causal-development endpoint")

    output_hashes = manifest.get("outputs_sha256")
    if not isinstance(output_hashes, dict):
        raise RuntimeError("success manifest has no output hash inventory")
    observed_hashes: dict[str, str] = {}
    for path in (summary_path, aggregate_path, per_head_path):
        observed = _sha256(path)
        expected = output_hashes.get(path.name)
        if observed != expected:
            raise RuntimeError(f"causal artifact hash changed: {path.name}")
        observed_hashes[path.name] = observed
    observed_hashes[manifest_path.name] = _sha256(manifest_path)

    if (
        summary.get("aggregates") != aggregate.get("aggregates")
        or summary.get("paired_contrasts") != aggregate.get("paired_contrasts")
    ):
        raise RuntimeError("summary and aggregate artifact disagree")
    aggregates = aggregate.get("aggregates")
    paired = aggregate.get("paired_contrasts")
    if (
        not isinstance(aggregates, dict)
        or set(aggregates) != set(ARM_ORDER)
        or not isinstance(paired, dict)
        or set(paired) != set(COMPARATOR_ORDER)
        or set(per_head) != {str(head) for head in range(N_HEADS)}
    ):
        raise RuntimeError("causal arm or head coverage changed")

    counts = summary.get("counts", {})
    if (
        counts.get("independent_blocks") != EXPECTED_BLOCKS
        or counts.get("untouched_final_blocks_used") != 0
        or counts.get("technical_reserve_blocks_used") != 0
    ):
        raise RuntimeError("causal-development sample boundary changed")
    if summary.get("primary_acceptance", {}).get("passed") is not None:
        raise RuntimeError("development-only result unexpectedly declares a final gate")
    return summary, aggregate, per_head, observed_hashes


def _style() -> None:
    matplotlib.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "#FBFBF9",
            "figure.facecolor": "white",
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )


def _save_png(figure: Any, path: Path, *, title: str) -> Path:
    temporary = path.with_suffix(".tmp")
    figure.savefig(
        temporary,
        format="png",
        dpi=220,
        bbox_inches="tight",
        metadata={"Software": "Matplotlib", "Title": title},
    )
    os.replace(temporary, path)
    plt.close(figure)
    return path


def _percent_interval(
    record: Any, *, field: str
) -> tuple[float, float, float] | None:
    interval = _interval(record, field=field)
    if interval is None:
        return None
    return tuple(100.0 * value for value in interval)


def _limits(values: list[float], *, padding_fraction: float = 0.08) -> tuple[float, float]:
    if not values:
        return -5.0, 5.0
    lower = min(0.0, min(values))
    upper = max(0.0, max(values))
    span = max(upper - lower, 5.0)
    padding = padding_fraction * span
    return lower - padding, upper + padding


def _plot_global_recovery(
    *, aggregates: dict[str, Any], output: Path, counts: dict[str, Any]
) -> Path:
    figure, axes = plt.subplots(
        1, len(GLOBAL_METRIC_GROUPS), figsize=(18.2, 5.9)
    )
    for axis, (group_title, metrics) in zip(
        axes, GLOBAL_METRIC_GROUPS.items(), strict=True
    ):
        all_values: list[float] = []
        y = np.arange(len(metrics), dtype=np.float64)
        offsets = np.linspace(-0.28, 0.28, len(ARM_ORDER))
        for arm, offset in zip(ARM_ORDER, offsets, strict=True):
            for metric_index, (metric, _) in enumerate(metrics):
                record = aggregates[arm][metric]
                interval = _percent_interval(record, field=f"{arm}.{metric}")
                if interval is None:
                    continue
                estimate, lower, upper = interval
                all_values.extend((lower, upper))
                axis.errorbar(
                    estimate,
                    y[metric_index] + offset,
                    xerr=[[estimate - lower], [upper - estimate]],
                    fmt=ARM_MARKERS[arm],
                    ms=6.3,
                    color=ARM_COLORS[arm],
                    ecolor=ARM_COLORS[arm],
                    elinewidth=1.55,
                    capsize=3,
                    markeredgecolor="white" if arm != ARM_ORDER[-1] else "#111827",
                    markeredgewidth=0.55,
                    zorder=3,
                )
                if arm == "context_program":
                    lower95 = _one_sided_lower(
                        record, field=f"{arm}.{metric}"
                    )
                    if lower95 is not None:
                        axis.scatter(
                            [100.0 * lower95],
                            [y[metric_index] + offset],
                            marker="|",
                            s=105,
                            color="#111827",
                            linewidths=1.2,
                            zorder=4,
                        )
        axis.axvline(0.0, color="#111827", linewidth=0.95, alpha=0.85)
        axis.grid(axis="x", linewidth=0.75, alpha=0.22)
        axis.set_xlim(*_limits(all_values))
        axis.set_yticks(y, [label for _, label in metrics])
        axis.invert_yaxis()
        axis.set_xlabel("Mean block-level recovery (%; two-sided 95% CI)")
        axis.set_title(group_title, loc="left", fontweight="bold")

    handles = [
        Line2D(
            [0],
            [0],
            marker=ARM_MARKERS[arm],
            color=ARM_COLORS[arm],
            markerfacecolor=ARM_COLORS[arm],
            linestyle="none",
            label=ARM_LABELS[arm],
        )
        for arm in ARM_ORDER
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="|",
            color="#111827",
            linestyle="none",
            markersize=10,
            label="Context one-sided 95% lower bound",
        )
    )
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.895),
        ncol=3,
    )
    figure.suptitle(
        "Frozen context programs are evaluated by causal OV replacement",
        x=0.055,
        y=0.985,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.055,
        0.01,
        f"N={counts['independent_blocks']} independent development blocks · "
        f"{counts['qk_selected_edge_cases']:,} QK-selected edges · negative recovery is worse than ablation · oracle uses exact amplitudes on the same selected support",
        fontsize=8.5,
        color="#64748B",
    )
    figure.tight_layout(rect=(0, 0.055, 1, 0.79))
    return _save_png(
        figure,
        output,
        title="GPT-2 L10 context-program absolute causal recovery",
    )


def _plot_paired_contrasts(
    *, paired: dict[str, Any], output: Path, bootstrap: dict[str, Any]
) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(14.5, 6.4))
    for axis, (group_title, metrics) in zip(
        axes, CAUSAL_METRIC_GROUPS.items(), strict=True
    ):
        all_values: list[float] = []
        y = np.arange(len(COMPARATOR_ORDER), dtype=np.float64)
        offsets = (-0.13, 0.13)
        metric_colors = ("#2563EB", "#0F9D76")
        metric_markers = ("o", "s")
        for metric_index, ((metric, metric_label), offset) in enumerate(
            zip(metrics, offsets, strict=True)
        ):
            for comparator_index, comparator in enumerate(COMPARATOR_ORDER):
                record = paired[comparator][metric]
                if record.get("contrast") != "context_program_minus_comparator":
                    raise RuntimeError(
                        f"unexpected contrast direction for {comparator}.{metric}"
                    )
                interval = _percent_interval(
                    record, field=f"paired.{comparator}.{metric}"
                )
                if interval is None:
                    continue
                estimate, lower, upper = interval
                all_values.extend((lower, upper))
                axis.errorbar(
                    estimate,
                    y[comparator_index] + offset,
                    xerr=[[estimate - lower], [upper - estimate]],
                    fmt=metric_markers[metric_index],
                    ms=6.5,
                    color=metric_colors[metric_index],
                    ecolor=metric_colors[metric_index],
                    elinewidth=1.8,
                    capsize=3.2,
                    markeredgecolor="white",
                    markeredgewidth=0.55,
                    label=metric_label if comparator_index == 0 else None,
                    zorder=3,
                )
                lower95 = _one_sided_lower(
                    record, field=f"paired.{comparator}.{metric}"
                )
                if lower95 is not None:
                    axis.scatter(
                        [100.0 * lower95],
                        [y[comparator_index] + offset],
                        marker="|",
                        s=100,
                        color="#111827",
                        linewidths=1.15,
                        zorder=4,
                    )
        axis.axvline(0.0, color="#111827", linewidth=1.0)
        axis.grid(axis="x", linewidth=0.75, alpha=0.22)
        axis.set_xlim(*_limits(all_values))
        axis.set_yticks(y, [ARM_LABELS[arm] for arm in COMPARATOR_ORDER])
        axis.invert_yaxis()
        axis.set_xlabel("Context program minus comparator (percentage points)")
        axis.set_title(group_title, loc="left", fontweight="bold")
        axis.legend(loc="best")

    figure.suptitle(
        "Positive paired differences favor the context program",
        x=0.055,
        y=0.98,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.055,
        0.01,
        f"Paired block bootstrap: {int(bootstrap['draws']):,} draws · bars are two-sided 95% CIs · black ticks are one-sided 95% lower bounds · the exact-amplitude oracle is diagnostic, not a formal upper bound or a baseline selected for the program to beat",
        fontsize=8.5,
        color="#64748B",
    )
    figure.tight_layout(rect=(0, 0.055, 1, 0.91))
    return _save_png(
        figure,
        output,
        title="GPT-2 L10 context-program paired causal contrasts",
    )


def _plot_per_head(
    *,
    per_head: dict[str, Any],
    support_modes: dict[str, Any],
    output: Path,
    counts: dict[str, Any],
) -> Path:
    figure, axis = plt.subplots(figsize=(14.8, 6.3))
    heads = np.arange(N_HEADS, dtype=np.float64)
    offsets = np.linspace(-0.28, 0.28, len(ARM_ORDER))
    all_values: list[float] = []
    undefined = 0
    for arm, offset in zip(ARM_ORDER, offsets, strict=True):
        for head in range(N_HEADS):
            record = per_head[str(head)][arm]["direct_fisher_recovery"]
            interval = _percent_interval(
                record, field=f"head{head}.{arm}.direct_fisher_recovery"
            )
            if interval is None:
                undefined += 1
                continue
            estimate, lower, upper = interval
            all_values.extend((lower, upper))
            axis.errorbar(
                heads[head] + offset,
                estimate,
                yerr=[[estimate - lower], [upper - estimate]],
                fmt=ARM_MARKERS[arm],
                ms=5.5,
                color=ARM_COLORS[arm],
                ecolor=ARM_COLORS[arm],
                elinewidth=1.25,
                capsize=2.5,
                markeredgecolor="white" if arm != ARM_ORDER[-1] else "#111827",
                markeredgewidth=0.45,
                zorder=3,
            )
    axis.axhline(0.0, color="#111827", linewidth=1.0)
    axis.grid(axis="y", linewidth=0.75, alpha=0.22)
    axis.set_xlim(-0.65, N_HEADS - 0.35)
    axis.set_ylim(*_limits(all_values))
    tick_labels = []
    for head in range(N_HEADS):
        mode = support_modes.get(str(head), support_modes.get(head, ""))
        suffix = SUPPORT_ABBREVIATIONS.get(str(mode), "?")
        tick_labels.append(f"H{head}\n{suffix}")
    axis.set_xticks(heads, tick_labels)
    axis.set_xlabel("Attention head and frozen support selector (Q=query, S=source, M=mixed)")
    axis.set_ylabel("Direct Fisher recovery (%; two-sided 95% CI)")
    axis.set_title(
        "Head-level recovery is heterogeneous",
        loc="left",
        fontsize=14,
        fontweight="bold",
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker=ARM_MARKERS[arm],
            color=ARM_COLORS[arm],
            markerfacecolor=ARM_COLORS[arm],
            linestyle="none",
            label=ARM_LABELS[arm],
        )
        for arm in ARM_ORDER
    ]
    axis.legend(handles=handles, loc="upper center", ncol=3)
    figure.text(
        0.08,
        0.01,
        f"Descriptive per-head intervals resample the same {counts['independent_blocks']} development blocks; they are not multiplicity-corrected and do not constitute head-selection claims"
        + (f" · {undefined} undefined intervals omitted" if undefined else ""),
        fontsize=8.6,
        color="#64748B",
    )
    figure.tight_layout(rect=(0, 0.055, 1, 0.96))
    return _save_png(
        figure,
        output,
        title="GPT-2 L10 context-program per-head causal recovery",
    )


def _plot_residual_vs_fisher(
    *,
    per_head: dict[str, Any],
    support_modes: dict[str, Any],
    output: Path,
    counts: dict[str, Any],
) -> Path:
    figure, axis = plt.subplots(figsize=(10.6, 7.1))
    all_x: list[float] = []
    all_y: list[float] = []
    for head in range(N_HEADS):
        record = per_head[str(head)]["context_program"]
        residual = _percent_interval(
            record["residual_l2_recovery"],
            field=f"head{head}.context_program.residual_l2_recovery",
        )
        fisher = _percent_interval(
            record["direct_fisher_recovery"],
            field=f"head{head}.context_program.direct_fisher_recovery",
        )
        if residual is None or fisher is None:
            continue
        x, x_lower, x_upper = residual
        y, y_lower, y_upper = fisher
        mode = str(support_modes.get(str(head), support_modes.get(head, "")))
        color = SUPPORT_COLORS.get(mode, "#64748B")
        all_x.extend((x_lower, x_upper))
        all_y.extend((y_lower, y_upper))
        axis.errorbar(
            x,
            y,
            xerr=[[x - x_lower], [x_upper - x]],
            yerr=[[y - y_lower], [y_upper - y]],
            fmt="o",
            ms=7.2,
            color=color,
            ecolor=color,
            elinewidth=1.2,
            capsize=2.4,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=3,
        )
        axis.annotate(
            f"H{head}",
            (x, y),
            xytext=(5, 5 if head % 2 == 0 else -11),
            textcoords="offset points",
            fontsize=8.3,
            color="#111827",
        )
    axis.axhline(0.0, color="#111827", linewidth=0.95)
    axis.axvline(0.0, color="#111827", linewidth=0.95)
    axis.grid(linewidth=0.75, alpha=0.22)
    axis.set_xlim(*_limits(all_x, padding_fraction=0.1))
    axis.set_ylim(*_limits(all_y, padding_fraction=0.1))
    axis.set_xlabel("Residual-space recovery (%; two-sided 95% CI)")
    axis.set_ylabel("Direct Fisher recovery (%; two-sided 95% CI)")
    axis.set_title(
        "Residual reconstruction does not guarantee causal fidelity",
        loc="left",
        fontsize=14,
        fontweight="bold",
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=color,
            markerfacecolor=color,
            linestyle="none",
            label=f"{mode.capitalize()} support",
        )
        for mode, color in SUPPORT_COLORS.items()
    ]
    axis.legend(handles=handles, loc="lower left")
    figure.text(
        0.09,
        0.012,
        f"Each point is one frozen layer-10 head across the same {counts['independent_blocks']} development blocks; intervals are descriptive and not multiplicity-corrected",
        fontsize=8.6,
        color="#64748B",
    )
    figure.tight_layout(rect=(0, 0.045, 1, 1))
    return _save_png(
        figure,
        output,
        title="GPT-2 L10 residual versus Fisher recovery by head",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    summary, aggregate, per_head, input_hashes = _validate_result(args.result_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _style()
    figures = [
        _plot_global_recovery(
            aggregates=aggregate["aggregates"],
            output=args.output_dir / "context_program_causal_global_recovery.png",
            counts=summary["counts"],
        ),
        _plot_paired_contrasts(
            paired=aggregate["paired_contrasts"],
            output=args.output_dir / "context_program_causal_paired_contrasts.png",
            bootstrap=summary["bootstrap"],
        ),
        _plot_per_head(
            per_head=per_head,
            support_modes=summary["program"]["support_mode_by_head"],
            output=args.output_dir / "context_program_causal_per_head.png",
            counts=summary["counts"],
        ),
        _plot_residual_vs_fisher(
            per_head=per_head,
            support_modes=summary["program"]["support_mode_by_head"],
            output=args.output_dir / "context_program_residual_vs_fisher.png",
            counts=summary["counts"],
        ),
    ]
    _atomic_json(
        args.output_dir / "plot_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_name": PLOT_ANALYSIS_NAME,
            "source_analysis_name": ANALYSIS_NAME,
            "source_analysis_fingerprint": summary["analysis_fingerprint"],
            "source_scientific_endpoint": SCIENTIFIC_ENDPOINT,
            "input_sha256": input_hashes,
            "plot_source_sha256": _sha256(Path(__file__).resolve()),
            "outputs_sha256": {path.name: _sha256(path) for path in figures},
            "bootstrap": summary["bootstrap"],
            "counts": summary["counts"],
            "claim_boundary": summary["claim_boundary"],
            "untouched_final_blocks_used": 0,
            "primary_acceptance": summary["primary_acceptance"],
        },
    )


if __name__ == "__main__":
    main()
