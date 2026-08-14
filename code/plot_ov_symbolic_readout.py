"""Create the mentor-facing exploratory analysis for the OV readout run.

This is a post-hoc visualization of the immutable synthesis and retrospective
evaluation artifacts.  It does not fit or select a new program.  Every
interval treats the eight prompt blocks, rather than the 1,728 component
cases, as the independent units.

Usage:
    python code/plot_ov_symbolic_readout.py
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_DIR = (
    ROOT / "results" / "experiments" / "gpt2_ov_symbolic_readout"
)
DEFAULT_OUTPUT_DIR = DEFAULT_EXPERIMENT_DIR / "exploratory_failure_analysis"

TIER_A = "tier_a_selected"
PROBABILITY = "probability_only"
DIRECT_DLA = "direct_dla_theory"
STRICT = "tier_b_strict_dictionary"
SCRAMBLED = "scrambled_head_context_control"
PROGRAMS = (TIER_A, PROBABILITY, DIRECT_DLA, STRICT, SCRAMBLED)
LAYERS = (2, 6, 10)

LABELS = {
    "oracle": "Adaptive oracle",
    TIER_A: "Tier A / probability",
    PROBABILITY: "Probability only",
    DIRECT_DLA: "Direct-DLA ranking",
    STRICT: "Static dictionary",
    SCRAMBLED: "Scrambled sign control",
}
COLORS = {
    "oracle": "#6A3D9A",
    TIER_A: "#1F77B4",
    PROBABILITY: "#1F77B4",
    DIRECT_DLA: "#E76F51",
    STRICT: "#7A7A7A",
    SCRAMBLED: "#B8B8B8",
    2: "#4C78A8",
    6: "#F2A541",
    10: "#7A5195",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _save_figure_pair(figure: Any, stem: Path) -> None:
    """Write PNG/SVG pairs and normalize Matplotlib's SVG whitespace."""
    for suffix in ("png", "svg"):
        path = stem.with_suffix(f".{suffix}")
        figure.savefig(path, dpi=220, bbox_inches="tight")
        if suffix == "svg":
            svg = path.read_text(encoding="utf-8")
            path.write_text(
                "\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                encoding="utf-8",
            )


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_to_builtin(item) for item in value.tolist()]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


class BlockAnalysis:
    def __init__(
        self,
        frame: pd.DataFrame,
        blocks: list[str],
        bootstrap_draws: int,
        bootstrap_seed: int,
    ) -> None:
        self.frame = frame
        self.blocks = blocks
        self.bootstrap_draws = bootstrap_draws
        self.bootstrap_seed = bootstrap_seed
        rng = np.random.default_rng(bootstrap_seed)
        self.bootstrap_indices = rng.integers(
            0, len(blocks), size=(bootstrap_draws, len(blocks))
        )

    def values(
        self,
        program: str,
        metric: str,
        **filters: Any,
    ) -> pd.Series:
        subset = self.frame[self.frame["program"] == program]
        for column, value in filters.items():
            subset = subset[subset[column] == value]
        values = (
            subset.groupby("block_id", sort=True)[metric]
            .median()
            .reindex(self.blocks)
        )
        if values.isna().any():
            missing = values[values.isna()].index.tolist()
            raise ValueError(
                f"missing {program}/{metric} block values for {filters}: {missing}"
            )
        return values.astype(float)

    def estimate(self, values: pd.Series | np.ndarray) -> dict[str, Any]:
        array = np.asarray(values, dtype=np.float64)
        draws = array[self.bootstrap_indices].mean(axis=1)
        return {
            "estimate": float(array.mean()),
            "block_bootstrap_ci_95": [
                float(np.quantile(draws, 0.025)),
                float(np.quantile(draws, 0.975)),
            ],
            "block_values": {
                block: float(value) for block, value in zip(self.blocks, array)
            },
            "leave_one_block_out_range": [
                float(
                    min(np.delete(array, index).mean() for index in range(len(array)))
                ),
                float(
                    max(np.delete(array, index).mean() for index in range(len(array)))
                ),
            ],
        }

    def program_estimate(
        self, program: str, metric: str, **filters: Any
    ) -> dict[str, Any]:
        return self.estimate(self.values(program, metric, **filters))

    def paired(
        self,
        program_a: str,
        program_b: str,
        metric: str,
        **filters: Any,
    ) -> dict[str, Any]:
        first = self.values(program_a, metric, **filters)
        second = self.values(program_b, metric, **filters)
        return self.paired_values(first, second)

    def paired_values(
        self, first: pd.Series | np.ndarray, second: pd.Series | np.ndarray
    ) -> dict[str, Any]:
        first_array = np.asarray(first, dtype=np.float64)
        second_array = np.asarray(second, dtype=np.float64)
        delta = first_array - second_array
        result = self.estimate(delta)
        observed = abs(float(delta.mean()))
        sign_flipped = np.asarray(
            [
                float(np.mean(delta * np.asarray(signs, dtype=np.float64)))
                for signs in itertools.product((-1.0, 1.0), repeat=len(delta))
            ]
        )
        result["exact_two_sided_sign_flip_p"] = float(
            np.mean(np.abs(sign_flipped) >= observed - 1e-15)
        )
        result["positive_blocks"] = int(np.sum(delta > 0))
        result["negative_blocks"] = int(np.sum(delta < 0))
        return result


def _validate_inputs(
    frame: pd.DataFrame,
    formulas: pd.DataFrame,
    formula_cases: pd.DataFrame,
) -> None:
    required_columns = {
        "block_id",
        "layer",
        "query_position",
        "head",
        "component_kind",
        "program",
        "top20_fisher_capture",
        "top100_fisher_capture",
        "oracle_top20_fisher_capture",
        "oracle_top100_fisher_capture",
        "oracle_top20_ratio",
        "selected_sign_correct_fisher_fraction",
        "sparse_fisher_cosine",
        "tail_absolute_error",
    }
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"evaluation CSV is missing columns: {sorted(missing)}")
    absent_programs = set(PROGRAMS) - set(frame["program"].unique())
    if absent_programs:
        raise ValueError(f"evaluation CSV is missing programs: {sorted(absent_programs)}")
    if frame.shape[0] != 8_640:
        raise ValueError(f"expected 8,640 evaluation rows, found {frame.shape[0]}")
    if formulas.shape[0] != 35:
        raise ValueError(f"expected 35 formula candidates, found {formulas.shape[0]}")
    if formula_cases.shape[0] != 30_240:
        raise ValueError(
            f"expected 30,240 formula-validation rows, found {formula_cases.shape[0]}"
        )


def _method_estimates(analysis: BlockAnalysis) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    oracle20 = analysis.values(TIER_A, "oracle_top20_fisher_capture")
    oracle100 = analysis.values(TIER_A, "oracle_top100_fisher_capture")
    result["oracle"] = {
        "top20_fisher_capture": analysis.estimate(oracle20),
        "top100_fisher_capture": analysis.estimate(oracle100),
    }
    for program in (TIER_A, PROBABILITY, DIRECT_DLA, STRICT, SCRAMBLED):
        metrics: dict[str, Any] = {
            "top20_fisher_capture": analysis.program_estimate(
                program, "top20_fisher_capture"
            ),
            "top100_fisher_capture": analysis.program_estimate(
                program, "top100_fisher_capture"
            ),
            "oracle_top20_ratio": analysis.program_estimate(
                program, "oracle_top20_ratio"
            ),
        }
        if program != PROBABILITY:
            metrics["selected_sign_correct_fisher_fraction"] = (
                analysis.program_estimate(
                    program, "selected_sign_correct_fisher_fraction"
                )
            )
            for metric in (
                "correct_sign_capture",
                "wrong_sign_capture",
                "net_signed_capture",
            ):
                metrics[metric] = analysis.program_estimate(program, metric)
        if program in (TIER_A, DIRECT_DLA, SCRAMBLED):
            metrics["sparse_fisher_cosine"] = analysis.program_estimate(
                program, "sparse_fisher_cosine"
            )
        result[program] = metrics
    return result


def _strata_table(analysis: BlockAnalysis) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    definitions: list[tuple[str, list[dict[str, Any]]]] = [
        ("overall", [{}]),
        ("layer", [{"layer": value} for value in LAYERS]),
        (
            "query_position",
            [{"query_position": value} for value in (31, 47)],
        ),
        (
            "component_kind",
            [
                {"component_kind": value}
                for value in (
                    "whole_head",
                    "max_attention_edge",
                    "max_edge_norm_edge",
                )
            ],
        ),
        (
            "layer_head",
            [
                {"layer": layer, "head": head}
                for layer in LAYERS
                for head in range(12)
            ],
        ),
    ]
    for stratum_type, filters_list in definitions:
        for filters in filters_list:
            stratum_value = (
                "all"
                if not filters
                else "|".join(f"{key}={value}" for key, value in filters.items())
            )
            for program in (TIER_A, DIRECT_DLA, STRICT, SCRAMBLED):
                record: dict[str, Any] = {
                    "stratum_type": stratum_type,
                    "stratum_value": stratum_value,
                    "program": program,
                    "layer": filters.get("layer"),
                    "query_position": filters.get("query_position"),
                    "head": filters.get("head"),
                    "component_kind": filters.get("component_kind"),
                }
                for metric in (
                    "top20_fisher_capture",
                    "oracle_top20_ratio",
                    "selected_sign_correct_fisher_fraction",
                    "net_signed_capture",
                ):
                    estimate = analysis.program_estimate(program, metric, **filters)
                    record[metric] = estimate["estimate"]
                    record[f"{metric}_ci_low"] = estimate[
                        "block_bootstrap_ci_95"
                    ][0]
                    record[f"{metric}_ci_high"] = estimate[
                        "block_bootstrap_ci_95"
                    ][1]
                records.append(record)
    return pd.DataFrame.from_records(records)


def _layer_summary(
    analysis: BlockAnalysis,
) -> tuple[dict[str, Any], dict[str, Any]]:
    layers: dict[str, Any] = {}
    contrasts: dict[str, Any] = {}
    for layer in LAYERS:
        layer_key = str(layer)
        layers[layer_key] = {
            "oracle_top20_fisher_capture": analysis.estimate(
                analysis.values(TIER_A, "oracle_top20_fisher_capture", layer=layer)
            ),
        }
        for program in (TIER_A, DIRECT_DLA, STRICT, SCRAMBLED):
            layers[layer_key][program] = {
                "top20_fisher_capture": analysis.program_estimate(
                    program, "top20_fisher_capture", layer=layer
                ),
                "selected_sign_correct_fisher_fraction": analysis.program_estimate(
                    program, "selected_sign_correct_fisher_fraction", layer=layer
                ),
                "net_signed_capture": analysis.program_estimate(
                    program, "net_signed_capture", layer=layer
                ),
            }
        contrasts[f"layer_{layer}_direct_dla_minus_probability_top20"] = (
            analysis.paired(
                DIRECT_DLA,
                PROBABILITY,
                "top20_fisher_capture",
                layer=layer,
            )
        )
        contrasts[f"layer_{layer}_tier_a_minus_scrambled_sign"] = analysis.paired(
            TIER_A,
            SCRAMBLED,
            "selected_sign_correct_fisher_fraction",
            layer=layer,
        )
        contrasts[f"layer_{layer}_direct_dla_minus_tier_a_net_signed_capture"] = (
            analysis.paired(
                DIRECT_DLA,
                TIER_A,
                "net_signed_capture",
                layer=layer,
            )
        )

    for comparison_layer in (2, 6):
        layer10 = analysis.values(
            TIER_A, "selected_sign_correct_fisher_fraction", layer=10
        )
        other = analysis.values(
            TIER_A,
            "selected_sign_correct_fisher_fraction",
            layer=comparison_layer,
        )
        contrasts[f"tier_a_sign_layer10_minus_layer{comparison_layer}"] = (
            analysis.paired_values(layer10, other)
        )
    return layers, contrasts


def _build_summary(
    analysis: BlockAnalysis,
    frame: pd.DataFrame,
    method_estimates: dict[str, Any],
    layers: dict[str, Any],
    contrasts: dict[str, Any],
    strata: pd.DataFrame,
    formula_cases: pd.DataFrame,
    input_hashes: dict[str, str],
) -> dict[str, Any]:
    oracle20 = analysis.values(TIER_A, "oracle_top20_fisher_capture")
    tier20 = analysis.values(TIER_A, "top20_fisher_capture")
    tier_sign = analysis.values(TIER_A, "selected_sign_correct_fisher_fraction")
    scramble_sign = analysis.values(
        SCRAMBLED, "selected_sign_correct_fisher_fraction"
    )
    paired = {
        "oracle_minus_tier_a_top20": analysis.paired_values(oracle20, tier20),
        "tier_a_minus_probability_top20": analysis.paired(
            TIER_A, PROBABILITY, "top20_fisher_capture"
        ),
        "direct_dla_minus_probability_top20": analysis.paired(
            DIRECT_DLA, PROBABILITY, "top20_fisher_capture"
        ),
        "tier_a_minus_scrambled_sign": analysis.paired_values(
            tier_sign, scramble_sign
        ),
        "direct_dla_minus_tier_a_net_signed_capture": analysis.paired(
            DIRECT_DLA, TIER_A, "net_signed_capture"
        ),
    }
    paired.update(contrasts)

    head_rows = strata[
        (strata["stratum_type"] == "layer_head")
        & (strata["program"] == TIER_A)
    ].copy()
    support_pass = head_rows["oracle_top20_ratio"] >= 0.88
    sign_pass = head_rows["selected_sign_correct_fisher_fraction"] >= 0.80
    sign_only = head_rows[sign_pass & ~support_pass]

    query_summary: dict[str, Any] = {}
    for query_position in (31, 47):
        query_summary[str(query_position)] = {
            "tier_a_top20_fisher_capture": analysis.program_estimate(
                TIER_A,
                "top20_fisher_capture",
                query_position=query_position,
            ),
            "tier_a_sign_correct_fraction": analysis.program_estimate(
                TIER_A,
                "selected_sign_correct_fisher_fraction",
                query_position=query_position,
            ),
        }

    validation_l10: dict[str, Any] = {}
    for component_kind in (
        "whole_head",
        "max_attention_edge",
        "max_edge_norm_edge",
    ):
        candidate_rows = formula_cases[
            (formula_cases["layer"] == 10)
            & (formula_cases["component_kind"] == component_kind)
            & (formula_cases["gamma"] == 0.0)
        ]
        candidate_scores = (
            candidate_rows.groupby(["block_id", "beta"])["top20_fisher_capture"]
            .median()
            .groupby("beta")
            .mean()
            .sort_index()
        )
        selected_beta = float(candidate_scores.idxmax())
        selected_capture = float(candidate_scores.loc[selected_beta])
        probability_capture = float(candidate_scores.loc[0.0])
        validation_l10[component_kind] = {
            "selected_beta": selected_beta,
            "selected_top20_fisher_capture": selected_capture,
            "beta_zero_top20_fisher_capture": probability_capture,
            "selected_minus_beta_zero": selected_capture - probability_capture,
            "candidate_scores": {
                str(float(beta)): float(value)
                for beta, value in candidate_scores.items()
            },
        }

    return {
        "analysis_name": "gpt2-ov-symbolic-readout-failure-anatomy-v1",
        "schema_version": 1,
        "status": "EXPLORATORY_SUPPORT_SIGN_FAILURE_LOCALIZATION",
        "claim_boundary": (
            "Post-hoc anatomy of eight retrospective held-out GPT-2-small blocks. "
            "It does not select a new program, establish a head-specific result, "
            "or provide fresh-corpus, QK+OV, intervention, or cross-model evidence."
        ),
        "aggregation": {
            "estimand": (
                "median eligible component cases inside each block, then equal "
                "mean over eight independent blocks"
            ),
            "bootstrap_unit": "prompt block",
            "bootstrap_draws": analysis.bootstrap_draws,
            "bootstrap_seed": analysis.bootstrap_seed,
            "exact_sign_flip_assignments": 2 ** len(analysis.blocks),
            "derived_metric": (
                "net_signed_capture is computed per component case as "
                "top20_fisher_capture * (2 * selected_sign_correct_fraction - 1), "
                "then aggregated by the same block-median estimand"
            ),
        },
        "counts": {
            "independent_blocks": len(analysis.blocks),
            "sentences": 32,
            "tokens": 512,
            "component_cases": 1_728,
            "program_case_rows": int(frame.shape[0]),
            "layer_head_cells": int(head_rows.shape[0]),
        },
        "input_sha256": input_hashes,
        "methods": method_estimates,
        "paired_contrasts": paired,
        "layers": layers,
        "queries": query_summary,
        "validation_l10_edge_beta_selection": validation_l10,
        "layer_head_gate_audit": {
            "support_ratio_threshold": 0.88,
            "sign_threshold": 0.80,
            "support_pass_count": int(support_pass.sum()),
            "sign_pass_count": int(sign_pass.sum()),
            "both_pass_count": int((support_pass & sign_pass).sum()),
            "sign_only_cells": [
                {"layer": int(row.layer), "head": int(row.head)}
                for row in sign_only.itertuples()
            ],
            "inference_warning": (
                "The 36 cells are multiplicity-exposed point estimates. With eight "
                "blocks, the minimum two-sided exact sign-flip p-value is 0.0078125, "
                "which cannot clear the first 36-cell Holm threshold."
            ),
        },
        "sensitivity": {
            "tier_a_top20_leave_one_block_out_range": analysis.estimate(tier20)[
                "leave_one_block_out_range"
            ],
            "tier_a_sign_leave_one_block_out_range": analysis.estimate(tier_sign)[
                "leave_one_block_out_range"
            ],
            "test_03": {
                "tier_a_top20": float(tier20.loc["test_03"]),
                "oracle_top20": float(oracle20.loc["test_03"]),
                "tier_a_sign": float(tier_sign.loc["test_03"]),
            },
        },
        "next_experiment": {
            "name": "gpt2-l10-edge-support-sign-pareto-v1",
            "status": "PROPOSED_NOT_RUN",
            "scope": (
                "Freeze validation-selected layer-10 edge-specific beta values, "
                "then evaluate them on genuinely fresh prompt blocks."
            ),
            "program": {
                "max_attention_edge_beta": 0.5,
                "max_edge_norm_edge_beta": 1.0,
                "whole_head_beta": 0.0,
                "gamma": 0.0,
                "sign": "sign(centered_direct_OV_logit)",
            },
            "primary_gates": [
                "support paired-CI lower bound above -0.02 versus probability-only",
                "sign correctness >=0.85 with CI lower bound above 0.80",
                "positive paired net-signed-capture improvement over Tier A",
            ],
        },
    }


def _panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.12,
        1.06,
        label,
        transform=axis.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
    )


def _draw_interval_rows(
    axis: plt.Axes,
    method_estimates: dict[str, Any],
    methods: list[str],
) -> None:
    y_positions = np.arange(len(methods))[::-1]
    for y, method in zip(y_positions, methods):
        for offset, metric, marker, label in (
            (0.10, "top20_fisher_capture", "o", "Top 20"),
            (-0.10, "top100_fisher_capture", "s", "Top 100"),
        ):
            record = method_estimates[method][metric]
            point = 100.0 * record["estimate"]
            low, high = (100.0 * value for value in record["block_bootstrap_ci_95"])
            color = COLORS[method]
            axis.plot([low, high], [y + offset, y + offset], color=color, lw=2)
            axis.scatter(
                point,
                y + offset,
                color=color,
                marker=marker,
                s=52,
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
                label=label if y == y_positions[0] else None,
            )
            if metric == "top20_fisher_capture":
                axis.text(point + 1.2, y + offset, f"{point:.1f}", va="center", fontsize=8)
    axis.axvline(50, color="#444444", ls="--", lw=1, label="50% top-20 gate")
    axis.set_yticks(y_positions, [LABELS[method] for method in methods])
    axis.set_xlim(0, 100)
    axis.set_xlabel("Categorical-Fisher energy captured (%)")
    axis.grid(axis="x", alpha=0.2)
    axis.legend(frameon=False, fontsize=8, loc="lower right")


def _plot_overview(
    formulas: pd.DataFrame,
    analysis: BlockAnalysis,
    method_estimates: dict[str, Any],
    layers: dict[str, Any],
    output_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(14.5, 10.0), constrained_layout=True)
    figure.suptitle(
        "GPT-2 OV symbolic readout: a compact target, but support is not predicted",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.965,
        "Retrospective held-out analysis; n=8 independent prompt blocks. Intervals resample blocks.",
        ha="center",
        fontsize=10,
        color="#555555",
    )

    heat_axis = axes[0, 0]
    beta_values = sorted(formulas["beta"].unique())
    gamma_values = sorted(formulas["gamma"].unique())
    heat = (
        formulas.pivot(
            index="beta",
            columns="gamma",
            values="validation_mean_of_block_median_top20_fisher_capture",
        )
        .reindex(index=beta_values, columns=gamma_values)
        .to_numpy()
    )
    image = heat_axis.imshow(100.0 * heat, cmap="viridis", aspect="auto")
    for row in range(heat.shape[0]):
        for column in range(heat.shape[1]):
            value = 100.0 * heat[row, column]
            color = "white" if value < 30 else "black"
            heat_axis.text(column, row, f"{value:.1f}", ha="center", va="center", color=color, fontsize=7)
    selected_row = beta_values.index(0.0)
    selected_column = gamma_values.index(0.0)
    heat_axis.add_patch(
        Rectangle(
            (selected_column - 0.5, selected_row - 0.5),
            1,
            1,
            fill=False,
            edgecolor="#FFDD57",
            linewidth=3,
        )
    )
    heat_axis.set_xticks(range(len(gamma_values)), [str(value) for value in gamma_values])
    heat_axis.set_yticks(range(len(beta_values)), [str(value) for value in beta_values])
    heat_axis.set_xlabel("Context-relation weight γ")
    heat_axis.set_ylabel("Direct-DLA magnitude weight β")
    heat_axis.set_title("Validation: added DLA/context terms reduce capture")
    colorbar = figure.colorbar(image, ax=heat_axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Top-20 Fisher capture (%)")
    _panel_label(heat_axis, "A")

    capture_axis = axes[0, 1]
    _draw_interval_rows(
        capture_axis,
        method_estimates,
        ["oracle", TIER_A, DIRECT_DLA, STRICT],
    )
    capture_axis.set_title("Test: the frozen program leaves oracle headroom")
    _panel_label(capture_axis, "B")

    capture_layer_axis = axes[1, 0]
    for method, style in (
        ("oracle", "-"),
        (TIER_A, "-"),
        (DIRECT_DLA, "--"),
        (STRICT, ":"),
    ):
        values = []
        for layer in LAYERS:
            if method == "oracle":
                values.append(
                    layers[str(layer)]["oracle_top20_fisher_capture"]["estimate"]
                )
            else:
                values.append(
                    layers[str(layer)][method]["top20_fisher_capture"]["estimate"]
                )
        capture_layer_axis.plot(
            LAYERS,
            100.0 * np.asarray(values),
            style,
            marker="o",
            lw=2,
            color=COLORS[method],
            label=LABELS[method],
        )
    capture_layer_axis.axhline(50, color="#444444", ls="--", lw=1)
    capture_layer_axis.set_xticks(LAYERS)
    capture_layer_axis.set_ylim(0, 70)
    capture_layer_axis.set_xlabel("GPT-2 layer")
    capture_layer_axis.set_ylabel("Top-20 Fisher capture (%)")
    capture_layer_axis.set_title("Support ranking remains the bottleneck")
    capture_layer_axis.grid(alpha=0.2)
    capture_layer_axis.legend(frameon=False, loc="lower left")
    _panel_label(capture_layer_axis, "C")

    sign_axis = axes[1, 1]
    for method, style in (
        (TIER_A, "-"),
        (DIRECT_DLA, "--"),
        (STRICT, ":"),
        (SCRAMBLED, "-."),
    ):
        values = [
            layers[str(layer)][method][
                "selected_sign_correct_fisher_fraction"
            ]["estimate"]
            for layer in LAYERS
        ]
        sign_axis.plot(
            LAYERS,
            100.0 * np.asarray(values),
            style,
            marker="o",
            lw=2,
            color=COLORS[method],
            label=LABELS[method],
        )
    sign_axis.axhline(50, color="#888888", ls=":", lw=1, label="50% reference")
    sign_axis.axhline(80, color="#444444", ls="--", lw=1, label="80% gate")
    sign_axis.set_xticks(LAYERS)
    sign_axis.set_ylim(0, 100)
    sign_axis.set_xlabel("GPT-2 layer")
    sign_axis.set_ylabel("Correct-sign selected Fisher energy (%)")
    sign_axis.set_title("Directional information strengthens late")
    sign_axis.grid(alpha=0.2)
    sign_axis.legend(frameon=False, loc="lower right", ncol=2)
    _panel_label(sign_axis, "D")

    _save_figure_pair(figure, output_dir / "ov_symbolic_readout_overview")
    plt.close(figure)


def _plot_failure_anatomy(
    analysis: BlockAnalysis,
    strata: pd.DataFrame,
    contrasts: dict[str, Any],
    output_dir: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(14.5, 10.0), constrained_layout=True)
    figure.suptitle(
        "Exploratory failure anatomy: support prediction, not sign, is the next target",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.965,
        "Post-hoc localization only; all eight block values remain visible and head cells are not confirmatory.",
        ha="center",
        fontsize=10,
        color="#555555",
    )

    block_axis = axes[0, 0]
    tier = analysis.values(TIER_A, "top20_fisher_capture")
    oracle = analysis.values(TIER_A, "oracle_top20_fisher_capture")
    positions = np.arange(len(analysis.blocks))
    for position, block in enumerate(analysis.blocks):
        block_axis.plot(
            [position, position],
            [100 * tier.loc[block], 100 * oracle.loc[block]],
            color="#C7C7C7",
            lw=1.5,
            zorder=1,
        )
    block_axis.scatter(
        positions,
        100 * tier.to_numpy(),
        color=COLORS[TIER_A],
        s=48,
        label="Tier A / probability",
        zorder=2,
    )
    block_axis.scatter(
        positions,
        100 * oracle.to_numpy(),
        color=COLORS["oracle"],
        marker="D",
        s=42,
        label="Adaptive oracle",
        zorder=2,
    )
    block_axis.set_xticks(positions, [block.replace("test_", "") for block in analysis.blocks])
    block_axis.set_ylim(0, 100)
    block_axis.set_xlabel("Retrospective test block")
    block_axis.set_ylabel("Top-20 Fisher capture (%)")
    block_axis.set_title("Block heterogeneity is large; block 03 is unusually easy")
    block_axis.grid(axis="y", alpha=0.2)
    block_axis.legend(frameon=False, loc="upper left")
    _panel_label(block_axis, "A")

    head_axis = axes[0, 1]
    head_rows = strata[
        (strata["stratum_type"] == "layer_head")
        & (strata["program"] == TIER_A)
    ]
    for layer in LAYERS:
        layer_rows = head_rows[head_rows["layer"] == layer]
        head_axis.scatter(
            100 * layer_rows["oracle_top20_ratio"],
            100 * layer_rows["selected_sign_correct_fisher_fraction"],
            color=COLORS[layer],
            s=48,
            alpha=0.85,
            label=f"Layer {layer}",
        )
        for row in layer_rows.itertuples():
            if row.selected_sign_correct_fisher_fraction >= 0.80:
                head_axis.annotate(
                    f"L{int(row.layer)}H{int(row.head)}",
                    (100 * row.oracle_top20_ratio, 100 * row.selected_sign_correct_fisher_fraction),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=7,
                )
    head_axis.axvline(88, color="#444444", ls="--", lw=1, label="88% support gate")
    head_axis.axhline(80, color="#777777", ls=":", lw=1, label="80% sign gate")
    head_axis.set_xlim(0, 100)
    head_axis.set_ylim(0, 100)
    head_axis.set_xlabel("Tier-A fraction of oracle top-20 capture (%)")
    head_axis.set_ylabel("Correct-sign selected Fisher energy (%)")
    head_axis.set_title("No layer-head cell clears both gates")
    head_axis.grid(alpha=0.2)
    head_axis.legend(frameon=False, loc="lower left", ncol=2)
    _panel_label(head_axis, "B")

    support_axis = axes[1, 0]
    sign_axis = axes[1, 1]
    fixed_offsets = np.linspace(-0.12, 0.12, len(analysis.blocks))
    for layer_index, layer in enumerate(LAYERS):
        support_record = contrasts[
            f"layer_{layer}_direct_dla_minus_probability_top20"
        ]
        support_values = np.asarray(
            list(support_record["block_values"].values()), dtype=float
        )
        support_axis.scatter(
            layer_index + fixed_offsets,
            100 * support_values,
            color=COLORS[layer],
            alpha=0.45,
            s=24,
        )
        support_low, support_high = support_record["block_bootstrap_ci_95"]
        support_axis.errorbar(
            layer_index,
            100 * support_record["estimate"],
            yerr=[
                [100 * (support_record["estimate"] - support_low)],
                [100 * (support_high - support_record["estimate"])],
            ],
            color=COLORS[layer],
            marker="D",
            markersize=7,
            capsize=4,
            lw=2,
            zorder=3,
        )

        sign_record = contrasts[f"layer_{layer}_tier_a_minus_scrambled_sign"]
        sign_values = np.asarray(list(sign_record["block_values"].values()), dtype=float)
        sign_axis.scatter(
            layer_index + fixed_offsets,
            100 * sign_values,
            color=COLORS[layer],
            alpha=0.45,
            s=24,
        )
        sign_low, sign_high = sign_record["block_bootstrap_ci_95"]
        sign_axis.errorbar(
            layer_index,
            100 * sign_record["estimate"],
            yerr=[
                [100 * (sign_record["estimate"] - sign_low)],
                [100 * (sign_high - sign_record["estimate"])],
            ],
            color=COLORS[layer],
            marker="D",
            markersize=7,
            capsize=4,
            lw=2,
            zorder=3,
        )

    support_axis.axhline(0, color="#222222", lw=1)
    support_axis.set_xticks(range(len(LAYERS)), [f"Layer {layer}" for layer in LAYERS])
    support_axis.set_ylabel("Direct-DLA minus probability capture (points)")
    support_axis.set_title("DLA magnitude hurts support in layers 2 and 6")
    support_axis.grid(axis="y", alpha=0.2)
    _panel_label(support_axis, "C")

    sign_axis.axhline(0, color="#222222", lw=1)
    sign_axis.set_xticks(range(len(LAYERS)), [f"Layer {layer}" for layer in LAYERS])
    sign_axis.set_ylabel("Tier-A minus scrambled sign (points)")
    sign_axis.set_title("Real OV signs separate most strongly at layer 10")
    sign_axis.grid(axis="y", alpha=0.2)
    _panel_label(sign_axis, "D")

    _save_figure_pair(figure, output_dir / "ov_symbolic_readout_failure_anatomy")
    plt.close(figure)


def _plot_signed_tradeoff(
    analysis: BlockAnalysis,
    method_estimates: dict[str, Any],
    layers: dict[str, Any],
    contrasts: dict[str, Any],
    output_dir: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))
    figure.subplots_adjust(left=0.14, right=0.98, top=0.78, bottom=0.19, wspace=0.32)
    figure.suptitle(
        "Exploratory signed-effect trade-off: DLA reduces wrong-sign energy",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.90,
        "Net signed capture = top-20 capture × (2 × sign correctness − 1), computed per case; not preregistered.",
        ha="center",
        fontsize=9.5,
        color="#555555",
    )

    overall_axis = axes[0]
    methods = [TIER_A, DIRECT_DLA, STRICT, SCRAMBLED]
    y_positions = np.arange(len(methods))[::-1]
    fixed_offsets = np.linspace(-0.10, 0.10, len(analysis.blocks))
    for y, method in zip(y_positions, methods):
        record = method_estimates[method]["net_signed_capture"]
        block_values = 100.0 * np.asarray(list(record["block_values"].values()))
        overall_axis.scatter(
            block_values,
            y + fixed_offsets,
            color=COLORS[method],
            alpha=0.35,
            s=22,
        )
        low, high = record["block_bootstrap_ci_95"]
        point = record["estimate"]
        overall_axis.plot(
            [100 * low, 100 * high], [y, y], color=COLORS[method], lw=2.2
        )
        overall_axis.scatter(
            100 * point,
            y,
            color=COLORS[method],
            marker="D",
            s=58,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        overall_axis.text(100 * point + 0.8, y, f"{100 * point:.1f}", va="center", fontsize=8)
    overall_axis.axvline(0, color="#222222", lw=1)
    overall_axis.set_yticks(y_positions, [LABELS[method] for method in methods])
    overall_axis.set_xlabel("Net signed top-20 Fisher capture (points)")
    overall_axis.set_title("DLA ranking gains +2.02 points over Tier A")
    overall_axis.grid(axis="x", alpha=0.2)
    _panel_label(overall_axis, "A")

    layer_axis = axes[1]
    for method, style in (
        (TIER_A, "-"),
        (DIRECT_DLA, "--"),
        (STRICT, ":"),
        (SCRAMBLED, "-."),
    ):
        values = [
            layers[str(layer)][method]["net_signed_capture"]["estimate"]
            for layer in LAYERS
        ]
        layer_axis.plot(
            LAYERS,
            100.0 * np.asarray(values),
            style,
            marker="o",
            lw=2,
            color=COLORS[method],
            label=LABELS[method],
        )
    layer_axis.axhline(0, color="#222222", lw=1)
    layer_axis.set_xticks(LAYERS)
    layer_axis.set_xlabel("GPT-2 layer")
    layer_axis.set_ylabel("Net signed top-20 Fisher capture (points)")
    layer_axis.set_title("The exploratory gain is concentrated at layer 10")
    layer_axis.grid(alpha=0.2)
    layer_axis.legend(frameon=False, loc="upper left", ncol=2)
    _panel_label(layer_axis, "B")

    gain = contrasts["direct_dla_minus_tier_a_net_signed_capture"]
    figure.text(
        0.5,
        0.045,
        (
            f"Paired DLA − Tier-A gain: {100 * gain['estimate']:.2f} points "
            f"(95% block bootstrap {100 * gain['block_bootstrap_ci_95'][0]:.2f} to "
            f"{100 * gain['block_bootstrap_ci_95'][1]:.2f}); "
            f"{gain['positive_blocks']}/8 blocks, exact sign-flip p={gain['exact_two_sided_sign_flip_p']:.5f}."
        ),
        ha="center",
        fontsize=9,
        color="#444444",
    )

    _save_figure_pair(figure, output_dir / "ov_symbolic_readout_signed_tradeoff")
    plt.close(figure)


def run(experiment_dir: Path, output_dir: Path, bootstrap_draws: int) -> None:
    synthesis_dir = experiment_dir / "synthesis"
    evaluation_dir = experiment_dir / "retrospective_evaluation"
    formula_path = synthesis_dir / "formula_candidates.csv"
    formula_cases_path = synthesis_dir / "formula_validation_cases.csv"
    evaluation_path = evaluation_dir / "test_case_metrics.csv"
    evaluation_config_path = evaluation_dir / "config.json"
    evaluation_summary_path = evaluation_dir / "summary.json"

    formulas = pd.read_csv(formula_path)
    formula_cases = pd.read_csv(formula_cases_path)
    frame = pd.read_csv(evaluation_path)
    frame["correct_sign_capture"] = (
        frame["top20_fisher_capture"]
        * frame["selected_sign_correct_fisher_fraction"]
    )
    frame["wrong_sign_capture"] = frame["top20_fisher_capture"] * (
        1.0 - frame["selected_sign_correct_fisher_fraction"]
    )
    frame["net_signed_capture"] = frame["top20_fisher_capture"] * (
        2.0 * frame["selected_sign_correct_fisher_fraction"] - 1.0
    )
    evaluation_config = json.loads(evaluation_config_path.read_text(encoding="utf-8"))
    _validate_inputs(frame, formulas, formula_cases)

    blocks = sorted(frame["block_id"].unique().tolist())
    if blocks != evaluation_config["test_blocks"]:
        raise ValueError("evaluation CSV block order does not match config.json")
    bootstrap_seed = int(evaluation_config["bootstrap"]["seed"])
    analysis = BlockAnalysis(frame, blocks, bootstrap_draws, bootstrap_seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    method_estimates = _method_estimates(analysis)
    strata = _strata_table(analysis)
    layers, contrasts = _layer_summary(analysis)
    input_hashes = {
        "synthesis/formula_candidates.csv": _sha256(formula_path),
        "synthesis/formula_validation_cases.csv": _sha256(formula_cases_path),
        "retrospective_evaluation/config.json": _sha256(evaluation_config_path),
        "retrospective_evaluation/summary.json": _sha256(evaluation_summary_path),
        "retrospective_evaluation/test_case_metrics.csv": _sha256(evaluation_path),
        "code/plot_ov_symbolic_readout.py": _sha256(Path(__file__)),
    }
    summary = _build_summary(
        analysis,
        frame,
        method_estimates,
        layers,
        contrasts,
        strata,
        formula_cases,
        input_hashes,
    )

    summary_path = output_dir / "summary.json"
    strata_path = output_dir / "strata.csv"
    _json_dump(summary_path, _to_builtin(summary))
    strata.to_csv(strata_path, index=False, lineterminator="\n")
    _plot_overview(formulas, analysis, method_estimates, layers, output_dir)
    _plot_failure_anatomy(analysis, strata, summary["paired_contrasts"], output_dir)
    _plot_signed_tradeoff(
        analysis,
        method_estimates,
        layers,
        summary["paired_contrasts"],
        output_dir,
    )

    output_names = (
        "summary.json",
        "strata.csv",
        "ov_symbolic_readout_overview.png",
        "ov_symbolic_readout_overview.svg",
        "ov_symbolic_readout_failure_anatomy.png",
        "ov_symbolic_readout_failure_anatomy.svg",
        "ov_symbolic_readout_signed_tradeoff.png",
        "ov_symbolic_readout_signed_tradeoff.svg",
    )
    manifest = {
        "analysis_name": summary["analysis_name"],
        "schema_version": 1,
        "input_sha256": input_hashes,
        "outputs_sha256": {
            name: _sha256(output_dir / name) for name in output_names
        },
    }
    _json_dump(output_dir / "manifest.json", manifest)
    print(json.dumps({
        "status": summary["status"],
        "output_dir": str(output_dir),
        "support_headroom": summary["paired_contrasts"]["oracle_minus_tier_a_top20"]["estimate"],
        "dla_support_delta": summary["paired_contrasts"]["direct_dla_minus_probability_top20"]["estimate"],
        "sign_lift": summary["paired_contrasts"]["tier_a_minus_scrambled_sign"]["estimate"],
        "net_signed_gain": summary["paired_contrasts"]["direct_dla_minus_tier_a_net_signed_capture"]["estimate"],
        "layer_head_gate_audit": summary["layer_head_gate_audit"],
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap-draws", type=int, default=5_000)
    args = parser.parse_args()
    if args.bootstrap_draws <= 0:
        raise ValueError("bootstrap draws must be positive")
    run(args.experiment_dir, args.output_dir, args.bootstrap_draws)


if __name__ == "__main__":
    main()
