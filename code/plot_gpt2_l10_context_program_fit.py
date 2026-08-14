"""Plot the GPT-2 layer-10 context-program development fit.

This is a visualization-only consumer of the completed fit artifact.  It does
not load GPT-2, refit a predictor, inspect token text, or perform inferential
analysis.  Negative residual-L2 recoveries are retained: they mean that the
predicted write has more squared error than the zero-write reference.

Usage:
    python code/plot_gpt2_l10_context_program_fit.py \
        --result-dir /path/to/fit/result \
        --output-dir /path/to/figs
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np


SCHEMA_VERSION = 1
ANALYSIS_NAME = "gpt2-l10-context-sparse-program-fit-v2"
SCIENTIFIC_ENDPOINT = "DEVELOPMENT_PROGRAM_SELECTED"
PLOT_ANALYSIS_NAME = "gpt2-l10-context-program-fit-plots-v2"
N_HEADS = 12

SUPPORT_ORDER = ("query", "source", "mixed")
SUPPORT_COLORS = {
    "query": "#2563EB",
    "source": "#0F9D76",
    "mixed": "#8B5CF6",
}
SUPPORT_ABBREVIATIONS = {"query": "Q", "source": "S", "mixed": "M"}
MODEL_ABBREVIATIONS = {"ridge": "R", "tree": "T"}

ARM_ORDER = (
    "exact_support_ceiling",
    "selected_program",
    "static_head_query_rank_mean",
    "position_only_ridge",
    "cyclic_wrong_head",
)
ARM_LABELS = {
    "exact_support_ceiling": "Exact coordinates on selected support",
    "selected_program": "Selected context program",
    "static_head_query_rank_mean": "Static head/query/rank mean",
    "position_only_ridge": "Position-only Ridge",
    "cyclic_wrong_head": "Cyclic wrong-head program",
}
ARM_SHORT_LABELS = {
    "exact_support_ceiling": "Exact-support ceiling",
    "selected_program": "Selected program",
    "static_head_query_rank_mean": "Static mean",
    "position_only_ridge": "Position-only",
    "cyclic_wrong_head": "Wrong head",
}
ARM_COLORS = {
    "exact_support_ceiling": "#111827",
    "selected_program": "#2563EB",
    "static_head_query_rank_mean": "#E11D48",
    "position_only_ridge": "#F59E0B",
    "cyclic_wrong_head": "#64748B",
}
ARM_MARKERS = {
    "exact_support_ceiling": "D",
    "static_head_query_rank_mean": "o",
    "position_only_ridge": "s",
    "cyclic_wrong_head": "X",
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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"expected a non-empty CSV: {path}")
    return rows


def _finite_float(value: Any, *, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"invalid numeric value for {field}: {value!r}") from error
    if not math.isfinite(result):
        raise RuntimeError(f"non-finite numeric value for {field}: {value!r}")
    return result


def _plain_bool(value: Any) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0", ""}:
        return False
    raise RuntimeError(f"invalid Boolean CSV value: {value!r}")


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _style() -> None:
    matplotlib.rcParams.update(
        {
            "font.size": 10,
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
    figure.savefig(
        path,
        dpi=220,
        bbox_inches="tight",
        metadata={"Software": "Matplotlib", "Title": title},
    )
    plt.close(figure)
    return path


def _limits_with_zero(values: list[float], *, minimum_span: float = 5.0) -> tuple[float, float]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return (-1.0, 1.0)
    lower = min(0.0, min(finite))
    upper = max(0.0, max(finite))
    span = max(upper - lower, minimum_span)
    padding = 0.09 * span
    return lower - padding, upper + padding


def _validate_and_index_selections(
    rows: list[dict[str, str]],
) -> dict[int, dict[str, Any]]:
    selected: dict[int, dict[str, Any]] = {}
    for row in rows:
        try:
            head = int(row["head"])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("selected_models.csv has an invalid head") from error
        support = row.get("selected_support", "")
        kind = row.get("selected_model_kind", "")
        if (
            head in selected
            or head not in range(N_HEADS)
            or support not in SUPPORT_ORDER
            or kind not in MODEL_ABBREVIATIONS
        ):
            raise RuntimeError("selected_models.csv changed schema or head coverage")
        selected[head] = {
            "support": support,
            "kind": kind,
            "recovery": _finite_float(
                row.get("selected_mean_block_recovery"),
                field="selected_mean_block_recovery",
            ),
            "ridge_preference_applied": _plain_bool(
                row.get("ridge_preference_applied", "false")
            ),
        }
    if set(selected) != set(range(N_HEADS)):
        raise RuntimeError("selected_models.csv does not contain exactly heads 0--11")
    return selected


def _index_block_recoveries(
    rows: list[dict[str, str]],
) -> dict[tuple[int, str], list[float]]:
    result: dict[tuple[int, str], list[float]] = defaultdict(list)
    for row in rows:
        try:
            head = int(row["head"])
            arm = row["arm"]
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("selection_block_rows.csv changed schema") from error
        if head not in range(N_HEADS):
            raise RuntimeError("selection_block_rows.csv has a head outside 0--11")
        if arm not in ARM_LABELS:
            # A future diagnostic arm should not prevent the frozen arms from
            # being plotted; it is simply outside this figure's legend.
            continue
        result[(head, arm)].append(
            _finite_float(
                row.get("residual_l2_energy_recovery"),
                field="residual_l2_energy_recovery",
            )
        )
    return dict(result)


def _mean_by_head_arm(
    recoveries: dict[tuple[int, str], list[float]],
) -> dict[tuple[int, str], float]:
    return {
        key: float(np.mean(np.asarray(values, dtype=np.float64)))
        for key, values in recoveries.items()
        if values
    }


def _plot_per_head(
    *,
    selected: dict[int, dict[str, Any]],
    block_recoveries: dict[tuple[int, str], list[float]],
    output: Path,
) -> Path:
    means = _mean_by_head_arm(block_recoveries)
    heads = np.arange(N_HEADS)
    selected_values = np.asarray(
        [
            100.0 * means.get((head, "selected_program"), selected[head]["recovery"])
            for head in range(N_HEADS)
        ],
        dtype=np.float64,
    )
    figure, axis = plt.subplots(figsize=(13.6, 6.7))
    bars = axis.bar(
        heads,
        selected_values,
        width=0.66,
        color=[SUPPORT_COLORS[selected[head]["support"]] for head in range(N_HEADS)],
        edgecolor="#FFFFFF",
        linewidth=0.9,
        alpha=0.88,
        zorder=2,
    )
    for head, bar in enumerate(bars):
        if selected[head]["kind"] == "tree":
            bar.set_hatch("///")

    available_comparators: list[str] = []
    all_values = selected_values.tolist()
    for arm in ARM_ORDER:
        if arm == "selected_program":
            continue
        coordinates = [
            (head, 100.0 * means[(head, arm)])
            for head in range(N_HEADS)
            if (head, arm) in means
        ]
        if not coordinates:
            continue
        available_comparators.append(arm)
        x = np.asarray([row[0] for row in coordinates], dtype=np.float64)
        y = np.asarray([row[1] for row in coordinates], dtype=np.float64)
        all_values.extend(y.tolist())
        axis.plot(
            x,
            y,
            color=ARM_COLORS[arm],
            marker=ARM_MARKERS[arm],
            markersize=5.8,
            markeredgecolor="white",
            markeredgewidth=0.55,
            linewidth=1.25,
            alpha=0.92,
            zorder=4,
        )

    axis.axhline(0.0, color="#111827", linewidth=1.05, alpha=0.8, zorder=1)
    axis.grid(axis="y", alpha=0.22, linewidth=0.8, zorder=0)
    axis.set_xlim(-0.65, N_HEADS - 0.35)
    axis.set_ylim(*_limits_with_zero(all_values))
    axis.set_xticks(
        heads,
        [
            f"H{head}\n{SUPPORT_ABBREVIATIONS[selected[head]['support']]}"
            f" · {MODEL_ABBREVIATIONS[selected[head]['kind']]}"
            for head in range(N_HEADS)
        ],
    )
    axis.set_xlabel("Attention head and selected support · model family")
    axis.set_ylabel("Residual-L2 energy recovered (%)")
    axis.set_title(
        "Each head selects its own pre-OV support and coordinate program",
        loc="left",
        fontsize=15,
        fontweight="bold",
        pad=13,
    )

    handles: list[Any] = [
        Patch(
            facecolor=SUPPORT_COLORS[support],
            edgecolor="white",
            label=f"{support.title()} support",
        )
        for support in SUPPORT_ORDER
    ]
    handles.extend(
        [
            Patch(facecolor="#D1D5DB", edgecolor="white", label="Ridge (R)"),
            Patch(
                facecolor="#D1D5DB",
                edgecolor="white",
                hatch="///",
                label="Tree (T)",
            ),
        ]
    )
    handles.extend(
        Line2D(
            [0],
            [0],
            color=ARM_COLORS[arm],
            marker=ARM_MARKERS[arm],
            markeredgecolor="white",
            linewidth=1.25,
            label=ARM_SHORT_LABELS[arm],
        )
        for arm in available_comparators
    )
    axis.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=5,
        fontsize=8.4,
        handlelength=1.7,
        columnspacing=1.2,
    )
    figure.text(
        0.065,
        0.012,
        "Bars are selection-set equal-block means. Q/S/M = query/source/mixed support; "
        "R/T = Ridge/tree. Negative recovery means more squared error than predicting no write.",
        fontsize=8.7,
        color="#475569",
    )
    figure.tight_layout(rect=(0.02, 0.09, 1.0, 1.0))
    return _save_png(
        figure,
        output,
        title="GPT-2 layer-10 context program: per-head development selection",
    )


def _summary_arm_statistics(summary: dict[str, Any]) -> dict[str, dict[str, float]]:
    raw = summary.get("selection_aggregates", {})
    if not isinstance(raw, dict):
        return {}
    result: dict[str, dict[str, float]] = {}
    for arm, record in raw.items():
        if arm not in ARM_LABELS or not isinstance(record, dict):
            continue
        required = {
            "mean": "mean_equal_block_head_recovery",
            "median": "median_block_head_recovery",
            "minimum": "minimum_block_head_recovery",
            "maximum": "maximum_block_head_recovery",
        }
        try:
            result[arm] = {
                name: _finite_float(record[field], field=field)
                for name, field in required.items()
            }
        except KeyError:
            continue
    return result


def _plot_global_arms(
    *,
    summary: dict[str, Any],
    block_recoveries: dict[tuple[int, str], list[float]],
    output: Path,
) -> Path:
    pooled: dict[str, list[float]] = defaultdict(list)
    for (_, arm), values in block_recoveries.items():
        pooled[arm].extend(100.0 * float(value) for value in values)
    summary_statistics = _summary_arm_statistics(summary)
    arms = [
        arm
        for arm in ARM_ORDER
        if pooled.get(arm) or arm in summary_statistics
    ]
    if not arms:
        raise RuntimeError("no recognized arm recoveries are available to plot")

    figure, axis = plt.subplots(figsize=(10.6, 6.2))
    y_positions = np.arange(len(arms), dtype=np.float64)
    means: list[float] = []
    plotted_values: list[float] = []
    used_distributions = False
    for y, arm in zip(y_positions, arms, strict=True):
        values = np.asarray(pooled.get(arm, ()), dtype=np.float64)
        color = ARM_COLORS[arm]
        if values.size:
            used_distributions = True
            q05, q25, median, q75, q95 = np.quantile(
                values, [0.05, 0.25, 0.50, 0.75, 0.95]
            )
            mean = float(values.mean())
            axis.hlines(y, q05, q95, color=color, linewidth=1.7, zorder=2)
            axis.vlines([q05, q95], y - 0.12, y + 0.12, color=color, linewidth=1.2)
            axis.add_patch(
                Rectangle(
                    (q25, y - 0.24),
                    q75 - q25,
                    0.48,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.8,
                    alpha=0.72,
                    zorder=3,
                )
            )
            axis.vlines(
                median,
                y - 0.24,
                y + 0.24,
                color="white",
                linewidth=2.0,
                zorder=4,
            )
            plotted_values.extend([float(q05), float(q95)])
        else:
            aggregate = summary_statistics[arm]
            mean = 100.0 * aggregate["mean"]
            median = 100.0 * aggregate["median"]
            minimum = 100.0 * aggregate["minimum"]
            maximum = 100.0 * aggregate["maximum"]
            axis.hlines(y, minimum, maximum, color=color, linewidth=1.7, zorder=2)
            axis.vlines(median, y - 0.20, y + 0.20, color=color, linewidth=2.0, zorder=3)
            plotted_values.extend([minimum, maximum])
        means.append(mean)
        plotted_values.append(mean)
        axis.scatter(
            [mean],
            [y],
            marker="D",
            s=58,
            color="#111827",
            edgecolor="white",
            linewidth=0.65,
            zorder=5,
        )

    axis.axvline(0.0, color="#111827", linewidth=1.05, alpha=0.8, zorder=1)
    axis.grid(axis="x", alpha=0.22, linewidth=0.8, zorder=0)
    axis.set_xlim(*_limits_with_zero(plotted_values))
    axis.set_yticks(
        y_positions,
        [
            f"{ARM_LABELS[arm]}\nmean {mean:.2f}%"
            for arm, mean in zip(arms, means, strict=True)
        ],
    )
    axis.invert_yaxis()
    axis.set_xlabel("Residual-L2 energy recovered (%)")
    axis.set_title(
        "The program is compared with four reference arms on selected supports",
        loc="left",
        fontsize=15,
        fontweight="bold",
        pad=13,
    )
    if used_distributions:
        legend = [
            Patch(facecolor="#94A3B8", edgecolor="white", label="Interquartile range"),
            Line2D([0], [0], color="#64748B", linewidth=1.7, label="5th--95th percentile"),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor="#111827",
                markeredgecolor="white",
                label="Mean",
            ),
        ]
        axis.legend(handles=legend, loc="lower right", fontsize=8.7)
        arm_counts = {arm: len(pooled[arm]) for arm in arms if pooled.get(arm)}
        unique_counts = sorted(set(arm_counts.values()))
        count_note = (
            f"N={unique_counts[0]} block-head rows per available arm"
            if len(unique_counts) == 1
            else "Block-head row counts: "
            + ", ".join(
                f"{ARM_SHORT_LABELS[arm]}={count}"
                for arm, count in arm_counts.items()
            )
        )
        interval_note = "boxes are IQRs; whiskers are 5th--95th percentiles"
    else:
        count_note = "Only aggregate rows were available"
        interval_note = "lines show the reported minimum--maximum range"
    figure.text(
        0.065,
        0.018,
        f"Development selection only · {count_note} · {interval_note}. "
        "Negative values are intentionally shown.",
        fontsize=8.7,
        color="#475569",
    )
    figure.tight_layout(rect=(0.02, 0.06, 1.0, 1.0))
    return _save_png(
        figure,
        output,
        title="GPT-2 layer-10 context program: global arm recovery",
    )


def _literal_assignment(path: Path, name: str) -> Any:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            if node.value is None:
                break
            return ast.literal_eval(node.value)
    raise RuntimeError(f"generated program has no literal {name} assignment")


def _tree_actual_depth(children_left: list[int], children_right: list[int]) -> int:
    if not children_left or len(children_left) != len(children_right):
        raise RuntimeError("generated tree has invalid child arrays")
    visiting: set[int] = set()

    def visit(node: int) -> int:
        if node < 0 or node >= len(children_left) or node in visiting:
            raise RuntimeError("generated tree has invalid or cyclic child indices")
        left = int(children_left[node])
        right = int(children_right[node])
        if left == right:
            return 0
        visiting.add(node)
        depth = 1 + max(visit(left), visit(right))
        visiting.remove(node)
        return depth

    return visit(0)


def _program_complexities(path: Path) -> dict[int, dict[str, Any]]:
    raw = _literal_assignment(path, "SELECTED_MODELS")
    if not isinstance(raw, dict):
        raise RuntimeError("SELECTED_MODELS is not a literal dictionary")
    result: dict[int, dict[str, Any]] = {}
    for raw_head, specification in raw.items():
        head = int(raw_head)
        if head not in range(N_HEADS) or not isinstance(specification, dict):
            raise RuntimeError("generated program has an invalid head specification")
        model = specification.get("model")
        if not isinstance(model, dict):
            raise RuntimeError("generated program has no literal model specification")
        kind = model.get("kind")
        indices = [int(value) for value in model.get("feature_indices", ())]
        if kind == "ridge":
            coefficients = [float(value) for value in model.get("coef", ())]
            if len(coefficients) != len(indices):
                raise RuntimeError("generated Ridge coefficient schema changed")
            active = {
                index
                for index, coefficient in zip(indices, coefficients, strict=True)
                if abs(coefficient) > 1e-12
            }
            result[head] = {
                "kind": kind,
                "used_features": len(active),
                "detail": f"{len(coefficients)} coef + intercept",
            }
        elif kind == "tree":
            left = [int(value) for value in model.get("children_left", ())]
            right = [int(value) for value in model.get("children_right", ())]
            features = [int(value) for value in model.get("feature", ())]
            if len(left) != len(right) or len(features) != len(left):
                raise RuntimeError("generated tree array schema changed")
            leaves = sum(
                left_value == right_value
                for left_value, right_value in zip(left, right, strict=True)
            )
            used_local = {value for value in features if value >= 0}
            if any(value >= len(indices) for value in used_local):
                raise RuntimeError("generated tree uses an invalid local feature index")
            result[head] = {
                "kind": kind,
                "used_features": len(used_local),
                "detail": f"{leaves} leaves · depth {_tree_actual_depth(left, right)}",
            }
        else:
            raise RuntimeError(f"unknown generated model kind: {kind!r}")
    if set(result) != set(range(N_HEADS)):
        raise RuntimeError("generated program does not specify exactly heads 0--11")
    return result


def _selected_clipping(
    rows: list[dict[str, str]], selected: dict[int, dict[str, Any]]
) -> dict[int, dict[str, float]]:
    indexed: dict[tuple[int, str], dict[str, str]] = {}
    for row in rows:
        try:
            key = (int(row["head"]), row["support"])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("training_clipping.csv changed schema") from error
        if key in indexed:
            raise RuntimeError("training_clipping.csv has a duplicate head/support row")
        indexed[key] = row
    result: dict[int, dict[str, float]] = {}
    for head in range(N_HEADS):
        key = (head, selected[head]["support"])
        if key not in indexed:
            continue
        row = indexed[key]
        lower = _finite_float(row.get("lower_value"), field="lower_value")
        upper = _finite_float(row.get("upper_value"), field="upper_value")
        low_fraction = _finite_float(
            row.get("fraction_clipped_low"), field="fraction_clipped_low"
        )
        high_fraction = _finite_float(
            row.get("fraction_clipped_high"), field="fraction_clipped_high"
        )
        if (
            lower >= upper
            or min(low_fraction, high_fraction) < 0.0
            or max(low_fraction, high_fraction) > 1.0
        ):
            raise RuntimeError("training_clipping.csv has an invalid clipping interval")
        result[head] = {
            "lower": lower,
            "upper": upper,
            "low_fraction": low_fraction,
            "high_fraction": high_fraction,
        }
    return result


def _plot_complexity_and_clipping(
    *,
    selected: dict[int, dict[str, Any]],
    complexities: dict[int, dict[str, Any]],
    clipping: dict[int, dict[str, float]],
    output: Path,
) -> Path | None:
    if not complexities and not clipping:
        return None
    panels = int(bool(complexities)) + int(bool(clipping))
    figure, raw_axes = plt.subplots(
        1,
        panels,
        figsize=(13.8 if panels == 2 else 8.2, 6.8),
        squeeze=False,
    )
    axes = list(raw_axes[0])
    axis_index = 0
    heads = np.arange(N_HEADS)

    if complexities:
        axis = axes[axis_index]
        axis_index += 1
        for head in range(N_HEADS):
            record = complexities[head]
            marker = "o" if record["kind"] == "ridge" else "s"
            axis.scatter(
                [record["used_features"]],
                [head],
                marker=marker,
                s=76,
                color=SUPPORT_COLORS[selected[head]["support"]],
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            axis.annotate(
                record["detail"],
                (record["used_features"], head),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.1,
                color="#334155",
            )
        maximum_features = max(
            int(record["used_features"]) for record in complexities.values()
        )
        axis.set_xlim(-0.6, max(17.0, maximum_features + 6.5))
        axis.set_yticks(heads, [f"H{head}" for head in range(N_HEADS)])
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.22)
        axis.set_xlabel("Distinct input features used")
        axis.set_title(
            "Exported predictor feature usage", loc="left", fontweight="bold"
        )
        handles: list[Any] = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#64748B",
                markeredgecolor="white",
                label="Ridge",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="none",
                markerfacecolor="#64748B",
                markeredgecolor="white",
                label="Tree",
            ),
        ]
        handles.extend(
            Patch(
                facecolor=SUPPORT_COLORS[support],
                edgecolor="white",
                label=f"{support.title()} support",
            )
            for support in SUPPORT_ORDER
        )
        axis.legend(handles=handles, loc="lower right", fontsize=8.1, ncol=2)

    if clipping:
        axis = axes[axis_index]
        interval_values: list[float] = []
        shown_heads = sorted(clipping)
        for head in shown_heads:
            record = clipping[head]
            lower = 100.0 * record["lower"]
            upper = 100.0 * record["upper"]
            interval_values.extend([lower, upper])
            axis.hlines(
                head,
                lower,
                upper,
                color=SUPPORT_COLORS[selected[head]["support"]],
                linewidth=3.2,
                alpha=0.82,
                zorder=2,
            )
            axis.scatter(
                [lower, upper],
                [head, head],
                s=24,
                color=SUPPORT_COLORS[selected[head]["support"]],
                edgecolor="white",
                linewidth=0.55,
                zorder=3,
            )
        axis.axvline(0.0, color="#111827", linewidth=1.0, alpha=0.75)
        axis.grid(axis="x", alpha=0.22)
        axis.set_xlim(*_limits_with_zero(interval_values, minimum_span=0.5))
        axis.set_yticks(
            shown_heads,
            [
                f"H{head} · {100.0 * (clipping[head]['low_fraction'] + clipping[head]['high_fraction']):.2f}%"
                for head in shown_heads
            ],
        )
        axis.invert_yaxis()
        axis.set_xlabel("Signed coordinate clipping bounds (×100)")
        axis.set_ylabel("Head · training rows outside interval")
        axis.set_title(
            "Train-only 0.5--99.5% clipping intervals",
            loc="left",
            fontweight="bold",
        )

    support_counts = Counter(selected[head]["support"] for head in range(N_HEADS))
    model_counts = Counter(selected[head]["kind"] for head in range(N_HEADS))
    preference_count = sum(
        bool(selected[head]["ridge_preference_applied"]) for head in range(N_HEADS)
    )
    figure.suptitle(
        "The synthesized OV readout contains 12 head-specific predictors",
        x=0.055,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.055,
        0.015,
        "Selected families: "
        f"{model_counts.get('ridge', 0)} Ridge, {model_counts.get('tree', 0)} tree · "
        "supports: "
        + ", ".join(f"{support_counts.get(name, 0)} {name}" for name in SUPPORT_ORDER)
        + f" · Ridge-within-tolerance rule applied to {preference_count} heads. "
        "Clipping bounds and rates come only from fit rows.",
        fontsize=8.7,
        color="#475569",
    )
    figure.tight_layout(rect=(0.02, 0.06, 1.0, 0.94), w_pad=2.7)
    return _save_png(
        figure,
        output,
        title="GPT-2 layer-10 context program: complexity and clipping",
    )


def _verify_result_inputs(
    *, result_dir: Path, result_manifest: dict[str, Any], names: list[str]
) -> dict[str, str]:
    expected_hashes = result_manifest.get("outputs_sha256")
    if not isinstance(expected_hashes, dict):
        raise RuntimeError("result manifest has no output hash map")
    observed: dict[str, str] = {}
    for name in names:
        path = result_dir / name
        if not path.is_file():
            raise RuntimeError(f"missing hash-bound fit artifact: {path}")
        digest = _sha256(path)
        expected = expected_hashes.get(name)
        if expected != digest:
            raise RuntimeError(f"result artifact hash mismatch: {name}")
        observed[f"result/{name}"] = digest
    return observed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-dir",
        "--input-dir",
        dest="result_dir",
        type=Path,
        required=True,
        help="Completed gpt2-l10 context-program fit result directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory in which to write PNG figures and plot_manifest.json.",
    )
    args = parser.parse_args()

    summary_path = args.result_dir / "summary.json"
    result_manifest_path = args.result_dir / "manifest.json"
    selected_path = args.result_dir / "selected_models.csv"
    for path in (summary_path, result_manifest_path, selected_path):
        if not path.is_file():
            raise RuntimeError(f"missing required completed fit artifact: {path}")
    summary = _read_json(summary_path)
    result_manifest = _read_json(result_manifest_path)
    if (
        summary.get("schema_version") != SCHEMA_VERSION
        or summary.get("analysis_name") != ANALYSIS_NAME
        or summary.get("scientific_endpoint") != SCIENTIFIC_ENDPOINT
        or result_manifest.get("analysis_name") != ANALYSIS_NAME
        or result_manifest.get("scientific_endpoint") != SCIENTIFIC_ENDPOINT
        or result_manifest.get("analysis_fingerprint")
        != summary.get("analysis_fingerprint")
    ):
        raise RuntimeError("input directory is not a completed context-program fit artifact")

    candidate_names = [
        "summary.json",
        "selected_models.csv",
        "selection_block_rows.csv",
        "training_clipping.csv",
        "synthesized_program.py",
    ]
    input_hashes = _verify_result_inputs(
        result_dir=args.result_dir,
        result_manifest=result_manifest,
        names=candidate_names,
    )
    input_hashes["result/manifest.json"] = _sha256(result_manifest_path)
    if (
        "result/summary.json" not in input_hashes
        or "result/selected_models.csv" not in input_hashes
    ):
        raise RuntimeError("result manifest does not bind the required plotting inputs")

    selected = _validate_and_index_selections(_read_csv(selected_path))
    block_rows_path = args.result_dir / "selection_block_rows.csv"
    block_recoveries = (
        _index_block_recoveries(_read_csv(block_rows_path))
        if block_rows_path.is_file()
        else {}
    )
    clipping_path = args.result_dir / "training_clipping.csv"
    clipping = (
        _selected_clipping(_read_csv(clipping_path), selected)
        if clipping_path.is_file()
        else {}
    )
    program_path = args.result_dir / "synthesized_program.py"
    complexities = _program_complexities(program_path) if program_path.is_file() else {}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _style()
    outputs = [
        _plot_per_head(
            selected=selected,
            block_recoveries=block_recoveries,
            output=args.output_dir / "context_program_per_head.png",
        ),
        _plot_global_arms(
            summary=summary,
            block_recoveries=block_recoveries,
            output=args.output_dir / "context_program_global_arms.png",
        ),
    ]
    complexity_output = _plot_complexity_and_clipping(
        selected=selected,
        complexities=complexities,
        clipping=clipping,
        output=args.output_dir / "context_program_complexity_clipping.png",
    )
    if complexity_output is not None:
        outputs.append(complexity_output)

    source_path = Path(__file__).resolve()
    plot_manifest = {
        "schema_version": SCHEMA_VERSION,
        "plot_analysis_name": PLOT_ANALYSIS_NAME,
        "source_analysis_name": ANALYSIS_NAME,
        "source_scientific_endpoint": SCIENTIFIC_ENDPOINT,
        "source_analysis_fingerprint": summary["analysis_fingerprint"],
        "source_sha256": {
            "code/plot_gpt2_l10_context_program_fit.py": _sha256(source_path)
        },
        "result_inputs_sha256": dict(sorted(input_hashes.items())),
        "outputs_sha256": {
            path.name: _sha256(path) for path in sorted(outputs)
        },
        "plots_written": [path.name for path in outputs],
        "note": (
            "Visualization only: no model calls, refitting, token/sample text, "
            "or new inferential analysis. Negative recoveries are preserved."
        ),
    }
    _atomic_json(args.output_dir / "plot_manifest.json", plot_manifest)
    print(json.dumps(plot_manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
