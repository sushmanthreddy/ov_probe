"""Block-weighted analysis of the trained local-J mixture experiment.

This command is deliberately read-only with respect to the source metrics.  It
loads ``heldout_metrics.csv`` and ``causal_logit_metrics.csv`` from the
canonical trained-mixture artifact, treats the eight test prompt blocks as the
independent units, and writes an atomic JSON summary plus a SHA-256 manifest.

Absolute results first average equally weighted cases within each block and
then average the eight block means.  Router-control effects are paired at the
case level, reduced to one favorable-direction difference per block, and
inferred from all 2**8 sign flips and a fixed 2,000-draw paired block
bootstrap.  The local-J oracle is reported as a ceiling but is not included in
router-superiority hypothesis families.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable


ANALYSIS_NAME = "gpt2-trained-local-j-mixture-block-analysis-v2"
SOURCE_ARTIFACT_NAME = "gpt2_trained_local_j_mixture_20260811_001"
SUMMARY_NAME = "analysis_summary.json"
MANIFEST_NAME = "analysis_manifest.json"

ROUTER = "context_softmax_router"
ORACLE = "test_local_j_oracle"
CONTROLS = (
    "train_q_average_uniform",
    "nearest_context_expert",
    "wrong_q_train_average",
    "wrong_q_context_router",
    "shuffled_prompt_context_router",
    "raw_identity_j_eq_i",
)
EXPECTED_PREDICTORS = frozenset((ROUTER, ORACLE, *CONTROLS))
EXPECTED_TEST_BLOCKS = 8
EXPECTED_SIGN_FLIPS = 256
BOOTSTRAP_DRAWS = 2_000
BOOTSTRAP_SEED = 20_260_810
CONFIDENCE_LEVEL = 0.95
NORMALIZED_SQUARED_ERROR = "normalized_squared_error"
CONTEXT_CONTROLS = (
    "train_q_average_uniform",
    "wrong_q_context_router",
    "shuffled_prompt_context_router",
)

CASE_FIELDS = (
    "block_id",
    "layer",
    "query_position",
    "head",
    "component_kind",
    "source_position",
    "epsilon",
)

# ``direction`` is used only where an accuracy interpretation is meaningful.
# A favorable paired router effect is direction * (router - control), so it is
# always positive when the router is better.
HELDOUT_METRICS: dict[str, dict[str, str | None]] = {
    "cosine": {
        "direction": "higher_is_better",
        "description": "Cosine between predicted and empirical central residual derivative.",
    },
    "relative_l2_error": {
        "direction": "lower_is_better",
        "description": "Residual prediction L2 error divided by empirical L2 norm.",
    },
    NORMALIZED_SQUARED_ERROR: {
        "direction": "lower_is_better",
        "description": "Squared residual relative L2 error (normalized squared error).",
    },
    "plus_effect_cosine": {
        "direction": "higher_is_better",
        "description": "Cosine for the finite positive intervention effect.",
    },
    "plus_effect_relative_l2_error": {
        "direction": "lower_is_better",
        "description": "Relative L2 error for the finite positive intervention effect.",
    },
    "minus_effect_cosine": {
        "direction": "higher_is_better",
        "description": "Cosine for the finite negative intervention effect.",
    },
    "minus_effect_relative_l2_error": {
        "direction": "lower_is_better",
        "description": "Relative L2 error for the finite negative intervention effect.",
    },
    "prediction_to_empirical_norm_ratio": {
        "direction": None,
        "description": "Prediction/empirical norm ratio; the descriptive target is one.",
    },
}

CAUSAL_METRICS: dict[str, dict[str, str | None]] = {
    "centered_logit_cosine": {
        "direction": "higher_is_better",
        "description": "Cosine of vocabulary-centered predicted and empirical logit scores.",
    },
    "centered_logit_relative_l2_error": {
        "direction": "lower_is_better",
        "description": "Relative L2 error of vocabulary-centered logit scores.",
    },
    NORMALIZED_SQUARED_ERROR: {
        "direction": "lower_is_better",
        "description": "Squared vocabulary-centered relative L2 error (normalized squared error).",
    },
    "promote_top10_overlap": {
        "direction": "higher_is_better",
        "description": "Fractional overlap among ten most promoted tokens.",
    },
    "suppress_top10_overlap": {
        "direction": "higher_is_better",
        "description": "Fractional overlap among ten most suppressed tokens.",
    },
    "signed_top10_overlap": {
        "direction": "higher_is_better",
        "description": "Mean promote/suppress top-ten overlap.",
    },
    "signed_top10_jaccard": {
        "direction": "higher_is_better",
        "description": "Jaccard overlap of the signed top-ten token sets.",
    },
    "reversed_top10_overlap": {
        "direction": "lower_is_better",
        "description": "Overlap after reversing promote and suppress signs.",
    },
    "predicted_signed20_empirical_energy_capture": {
        "direction": "higher_is_better",
        "description": "Empirical centered-logit energy captured by predicted signed top-20 tokens.",
    },
    "predicted_sign_correct_empirical_energy_capture": {
        "direction": "higher_is_better",
        "description": (
            "Empirical centered-logit energy on predicted top/bottom-ten tokens "
            "whose empirical sign agrees with the prediction."
        ),
    },
    "predicted_wrong_sign_empirical_energy_capture": {
        "direction": "lower_is_better",
        "description": (
            "Empirical centered-logit energy on predicted top/bottom-ten tokens "
            "whose empirical sign opposes the prediction."
        ),
    },
    "predicted_signed20_energy_capture_fraction_of_oracle": {
        "direction": "higher_is_better",
        "description": "Signed-top-20 empirical energy capture divided by the empirical oracle set.",
    },
    "predicted_vocabulary_participation_ratio": {
        "direction": None,
        "description": "Descriptive effective support size of predicted vocabulary scores.",
    },
    "predicted_top_20_energy_fraction": {
        "direction": None,
        "description": "Descriptive fraction of predicted score energy in its top 20 magnitudes.",
    },
}

# These predeclared accuracy outcomes receive paired tests.  Plus/minus finite
# effects are retained in absolute summaries but excluded to avoid redundant
# hypothesis multiplication with the central residual derivative.
EFFECT_METRICS = {
    "heldout": (
        "cosine",
        NORMALIZED_SQUARED_ERROR,
    ),
    "causal_logit": (
        "centered_logit_cosine",
        NORMALIZED_SQUARED_ERROR,
        "signed_top10_overlap",
        "signed_top10_jaccard",
        "predicted_sign_correct_empirical_energy_capture",
    ),
}

FAMILY_BASE_NAMES = {
    ("heldout", "cosine"): "heldout_residual_cosine",
    ("heldout", NORMALIZED_SQUARED_ERROR): "heldout_residual_normalized_squared_error",
    ("causal_logit", "centered_logit_cosine"): "causal_centered_logit_cosine",
    (
        "causal_logit",
        NORMALIZED_SQUARED_ERROR,
    ): "causal_centered_logit_normalized_squared_error",
    ("causal_logit", "signed_top10_overlap"): "causal_signed_top10_overlap",
    ("causal_logit", "signed_top10_jaccard"): "causal_signed_top10_jaccard",
    (
        "causal_logit",
        "predicted_sign_correct_empirical_energy_capture",
    ): "causal_sign_correct_empirical_energy_capture",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    payload = json.dumps(
        value,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_csv(path: Path, *, required: Iterable[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing canonical source CSV: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        missing = sorted(set(required) - fields)
        if missing:
            raise RuntimeError(f"{path.name} is missing columns: {missing}")
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"source CSV is empty: {path}")
    return rows


def _finite(row: dict[str, str], metric: str) -> float:
    if metric == NORMALIZED_SQUARED_ERROR:
        source_metric = (
            "centered_logit_relative_l2_error"
            if "centered_logit_relative_l2_error" in row
            else "relative_l2_error"
        )
        value = _finite(row, source_metric)
        return value * value
    try:
        value = float(row[metric])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"invalid {metric!r} for block={row.get('block_id')!r}, "
            f"predictor={row.get('predictor')!r}"
        ) from error
    if not math.isfinite(value):
        raise RuntimeError(
            f"nonfinite {metric!r} for block={row.get('block_id')!r}, "
            f"predictor={row.get('predictor')!r}"
        )
    return value


def _case_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row[field] for field in CASE_FIELDS)


def _validate_rows(
    rows: list[dict[str, str]],
    *,
    source_name: str,
    metrics: dict[str, dict[str, str | None]],
) -> list[str]:
    predictors = {row["predictor"] for row in rows}
    if predictors != EXPECTED_PREDICTORS:
        raise RuntimeError(
            f"{source_name} predictor set changed: "
            f"missing={sorted(EXPECTED_PREDICTORS - predictors)}, "
            f"extra={sorted(predictors - EXPECTED_PREDICTORS)}"
        )
    blocks = sorted({row["block_id"] for row in rows})
    if len(blocks) != EXPECTED_TEST_BLOCKS:
        raise RuntimeError(
            f"{source_name} must contain {EXPECTED_TEST_BLOCKS} test blocks; "
            f"got {blocks}"
        )
    layers = {int(row["layer"]) for row in rows}
    if layers != {2, 6, 10}:
        raise RuntimeError(f"{source_name} layer set changed: {sorted(layers)}")

    keys_by_predictor: dict[str, set[tuple[str, ...]]] = {}
    for predictor in sorted(predictors):
        selected = [row for row in rows if row["predictor"] == predictor]
        keys = [_case_key(row) for row in selected]
        if len(keys) != len(set(keys)):
            raise RuntimeError(f"duplicate cases for {source_name}/{predictor}")
        keys_by_predictor[predictor] = set(keys)
    reference = keys_by_predictor[ROUTER]
    for predictor, keys in keys_by_predictor.items():
        if keys != reference:
            raise RuntimeError(
                f"unpaired cases for {source_name}/{predictor}: "
                f"missing={len(reference - keys)}, extra={len(keys - reference)}"
            )
    for row in rows:
        for metric in metrics:
            _finite(row, metric)
    return blocks


def _strata() -> dict[str, Callable[[dict[str, str]], bool]]:
    return {
        "overall": lambda row: True,
        "layer_2": lambda row: int(row["layer"]) == 2,
        "layer_6": lambda row: int(row["layer"]) == 6,
        "layer_10": lambda row: int(row["layer"]) == 10,
        "query_31": lambda row: int(row["query_position"]) == 31,
        "query_47": lambda row: int(row["query_position"]) == 47,
        "layer_10_query_47": lambda row: (
            int(row["layer"]) == 10 and int(row["query_position"]) == 47
        ),
    }


def _absolute_summary(
    rows: list[dict[str, str]],
    *,
    metric: str,
    blocks: list[str],
) -> dict[str, Any]:
    grouped: dict[str, list[float]] = {block: [] for block in blocks}
    for row in rows:
        grouped[row["block_id"]].append(_finite(row, metric))
    if any(not values for values in grouped.values()):
        empty = [block for block, values in grouped.items() if not values]
        raise RuntimeError(f"metric {metric} has no cases in blocks {empty}")
    block_means = {
        block: statistics.fmean(grouped[block]) for block in blocks
    }
    all_values = [value for block in blocks for value in grouped[block]]
    return {
        "equal_block_mean": statistics.fmean(block_means.values()),
        "case_weighted_mean_for_diagnostic": statistics.fmean(all_values),
        "case_count": len(all_values),
        "case_counts_by_block": {
            block: len(grouped[block]) for block in blocks
        },
        "block_means": block_means,
    }


def _absolute_summaries(
    rows: list[dict[str, str]],
    *,
    blocks: list[str],
    metrics: dict[str, dict[str, str | None]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for stratum_name, predicate in _strata().items():
        stratum_rows = [row for row in rows if predicate(row)]
        result[stratum_name] = {}
        for predictor in sorted(EXPECTED_PREDICTORS):
            selected = [
                row for row in stratum_rows if row["predictor"] == predictor
            ]
            result[stratum_name][predictor] = {
                metric: _absolute_summary(
                    selected,
                    metric=metric,
                    blocks=blocks,
                )
                for metric in metrics
            }
    return result


def _direction_multiplier(direction: str | None) -> float:
    if direction == "higher_is_better":
        return 1.0
    if direction == "lower_is_better":
        return -1.0
    raise ValueError(f"metric has no inferential direction: {direction!r}")


def _quantile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile requires at least one value")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _bootstrap_indices(n_blocks: int) -> list[tuple[int, ...]]:
    generator = random.Random(BOOTSTRAP_SEED)
    return [
        tuple(generator.randrange(n_blocks) for _ in range(n_blocks))
        for _ in range(BOOTSTRAP_DRAWS)
    ]


def _bootstrap_interval(
    block_effects: list[float],
    bootstrap_indices: list[tuple[int, ...]],
) -> tuple[float, float]:
    samples = [
        statistics.fmean(block_effects[index] for index in draw)
        for draw in bootstrap_indices
    ]
    tail = (1.0 - CONFIDENCE_LEVEL) / 2.0
    return _quantile(samples, tail), _quantile(samples, 1.0 - tail)


def _exact_sign_flip(block_effects: list[float]) -> dict[str, Any]:
    n_blocks = len(block_effects)
    if 2**n_blocks != EXPECTED_SIGN_FLIPS:
        raise RuntimeError(
            f"exact sign-flip design requires eight blocks; got {n_blocks}"
        )
    observed = statistics.fmean(block_effects)
    null_values = [
        statistics.fmean(sign * value for sign, value in zip(signs, block_effects))
        for signs in itertools.product((-1.0, 1.0), repeat=n_blocks)
    ]
    tolerance = 1e-15 * max(1.0, abs(observed))
    directional_count = sum(value >= observed - tolerance for value in null_values)
    two_sided_count = sum(
        abs(value) >= abs(observed) - tolerance for value in null_values
    )
    return {
        "permutations": len(null_values),
        "directional_router_better_extreme_count": directional_count,
        "directional_router_better_p": directional_count / len(null_values),
        "two_sided_extreme_count": two_sided_count,
        "two_sided_p": two_sided_count / len(null_values),
    }


def _paired_effect(
    rows: list[dict[str, str]],
    *,
    blocks: list[str],
    metric: str,
    direction: str,
    control: str,
    predicate: Callable[[dict[str, str]], bool],
    bootstrap_indices: list[tuple[int, ...]],
) -> dict[str, Any]:
    selected = [row for row in rows if predicate(row)]
    router_rows = {
        _case_key(row): row for row in selected if row["predictor"] == ROUTER
    }
    control_rows = {
        _case_key(row): row for row in selected if row["predictor"] == control
    }
    if router_rows.keys() != control_rows.keys():
        raise RuntimeError(f"case pairing failed for {metric}: {ROUTER} vs {control}")
    multiplier = _direction_multiplier(direction)
    raw_by_block: dict[str, list[float]] = {block: [] for block in blocks}
    favorable_by_block: dict[str, list[float]] = {block: [] for block in blocks}
    for key in sorted(router_rows):
        router_value = _finite(router_rows[key], metric)
        control_value = _finite(control_rows[key], metric)
        raw = router_value - control_value
        block = router_rows[key]["block_id"]
        raw_by_block[block].append(raw)
        favorable_by_block[block].append(multiplier * raw)
    if any(not values for values in favorable_by_block.values()):
        empty = [block for block, values in favorable_by_block.items() if not values]
        raise RuntimeError(f"paired effect {metric}/{control} lacks blocks {empty}")
    raw_block_means = {
        block: statistics.fmean(raw_by_block[block]) for block in blocks
    }
    favorable_block_means = {
        block: statistics.fmean(favorable_by_block[block]) for block in blocks
    }
    favorable_values = [favorable_block_means[block] for block in blocks]
    ci_low, ci_high = _bootstrap_interval(favorable_values, bootstrap_indices)
    sign_flip = _exact_sign_flip(favorable_values)
    return {
        "router": ROUTER,
        "control": control,
        "metric": metric,
        "metric_direction": direction,
        "effect_definition": (
            "router_minus_control"
            if direction == "higher_is_better"
            else "control_minus_router"
        ),
        "raw_router_minus_control_equal_block_mean": statistics.fmean(
            raw_block_means.values()
        ),
        "favorable_router_effect_equal_block_mean": statistics.fmean(
            favorable_values
        ),
        "paired_case_count": sum(len(values) for values in raw_by_block.values()),
        "paired_case_counts_by_block": {
            block: len(raw_by_block[block]) for block in blocks
        },
        "raw_router_minus_control_block_means": raw_block_means,
        "favorable_router_effect_block_means": favorable_block_means,
        "router_better_blocks": sum(value > 0.0 for value in favorable_values),
        "router_worse_blocks": sum(value < 0.0 for value in favorable_values),
        "tied_blocks": sum(value == 0.0 for value in favorable_values),
        "paired_block_bootstrap_ci_95": [ci_low, ci_high],
        "exact_sign_flip": sign_flip,
    }


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=lambda key: (p_values[key], key))
    adjusted: dict[str, float] = {}
    running = 0.0
    n_hypotheses = len(ordered)
    for rank, key in enumerate(ordered):
        candidate = min(1.0, (n_hypotheses - rank) * p_values[key])
        running = max(running, candidate)
        adjusted[key] = running
    return adjusted


def _paired_effects(
    rows_by_source: dict[str, list[dict[str, str]]],
    *,
    blocks: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    bootstrap_indices = _bootstrap_indices(len(blocks))
    effects: list[dict[str, Any]] = []
    metrics_by_source = {
        "heldout": HELDOUT_METRICS,
        "causal_logit": CAUSAL_METRICS,
    }
    for source_name, effect_metrics in EFFECT_METRICS.items():
        for stratum_name, predicate in _strata().items():
            for metric in effect_metrics:
                direction = metrics_by_source[source_name][metric]["direction"]
                if direction is None:
                    raise RuntimeError(f"effect metric lacks a direction: {metric}")
                family = f"{FAMILY_BASE_NAMES[(source_name, metric)]}__{stratum_name}"
                for control in CONTROLS:
                    effect = _paired_effect(
                        rows_by_source[source_name],
                        blocks=blocks,
                        metric=metric,
                        direction=direction,
                        control=control,
                        predicate=predicate,
                        bootstrap_indices=bootstrap_indices,
                    )
                    effect["source"] = source_name
                    effect["stratum"] = stratum_name
                    effect["family"] = family
                    effect["hypothesis_id"] = f"{family}__router_vs__{control}"
                    effects.append(effect)

    family_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for effect in effects:
        family_members[effect["family"]].append(effect)
    family_summary: dict[str, Any] = {}
    for family, members in sorted(family_members.items()):
        directional = {
            member["hypothesis_id"]: member["exact_sign_flip"][
                "directional_router_better_p"
            ]
            for member in members
        }
        two_sided = {
            member["hypothesis_id"]: member["exact_sign_flip"]["two_sided_p"]
            for member in members
        }
        directional_adjusted = _holm_adjust(directional)
        two_sided_adjusted = _holm_adjust(two_sided)
        for member in members:
            hypothesis = member["hypothesis_id"]
            member["holm_adjusted_directional_router_better_p"] = (
                directional_adjusted[hypothesis]
            )
            member["holm_adjusted_two_sided_p"] = two_sided_adjusted[hypothesis]
        exemplar = members[0]
        family_summary[family] = {
            "family_kind": "per_metric_stratum_all_controls",
            "source": exemplar["source"],
            "stratum": exemplar["stratum"],
            "metric": exemplar["metric"],
            "metric_direction": exemplar["metric_direction"],
            "correction": "Holm step-down, separately for directional and two-sided p-values",
            "hypothesis_count": len(members),
            "hypotheses": sorted(member["hypothesis_id"] for member in members),
        }

    cross_metric_specs = (
        (
            "confirmatory_heldout_overall_context_controls",
            "heldout",
            EFFECT_METRICS["heldout"],
        ),
        (
            "confirmatory_causal_logit_overall_context_controls",
            "causal_logit",
            EFFECT_METRICS["causal_logit"],
        ),
    )
    for family, source_name, metrics in cross_metric_specs:
        members = [
            effect
            for effect in effects
            if effect["source"] == source_name
            and effect["stratum"] == "overall"
            and effect["metric"] in metrics
            and effect["control"] in CONTEXT_CONTROLS
        ]
        expected_count = len(metrics) * len(CONTEXT_CONTROLS)
        if len(members) != expected_count:
            raise RuntimeError(
                f"cross-metric Holm family {family} has {len(members)} "
                f"hypotheses, expected {expected_count}"
            )
        directional = {
            member["hypothesis_id"]: member["exact_sign_flip"][
                "directional_router_better_p"
            ]
            for member in members
        }
        two_sided = {
            member["hypothesis_id"]: member["exact_sign_flip"]["two_sided_p"]
            for member in members
        }
        directional_adjusted = _holm_adjust(directional)
        two_sided_adjusted = _holm_adjust(two_sided)
        for member in members:
            hypothesis = member["hypothesis_id"]
            member.setdefault("cross_metric_holm_adjustments", {})[family] = {
                "directional_router_better_p": directional_adjusted[hypothesis],
                "two_sided_p": two_sided_adjusted[hypothesis],
            }
        family_summary[family] = {
            "family_kind": "confirmatory_overall_context_controls_cross_metric",
            "source": source_name,
            "stratum": "overall",
            "metrics": list(metrics),
            "controls": list(CONTEXT_CONTROLS),
            "correction": (
                "Holm step-down across every metric-by-context-control hypothesis; "
                "directional and two-sided p-values adjusted separately"
            ),
            "hypothesis_count": len(members),
            "hypotheses": sorted(member["hypothesis_id"] for member in members),
            "minimum_adjusted_directional_p": min(directional_adjusted.values()),
            "minimum_adjusted_two_sided_p": min(two_sided_adjusted.values()),
        }
    return effects, family_summary


def _router_diagnostics(
    heldout_rows: list[dict[str, str]], *, blocks: list[str]
) -> dict[str, Any]:
    router_rows = [row for row in heldout_rows if row["predictor"] == ROUTER]
    site_values: dict[tuple[str, int, int], tuple[float, float]] = {}
    for row in router_rows:
        site = (
            row["block_id"],
            int(row["layer"]),
            int(row["query_position"]),
        )
        value = (_finite(row, "router_entropy"), _finite(row, "router_max_weight"))
        previous = site_values.setdefault(site, value)
        if any(abs(left - right) > 1e-12 for left, right in zip(previous, value)):
            raise RuntimeError(f"router diagnostics changed within site {site}")
    expected_sites = EXPECTED_TEST_BLOCKS * 3 * 2
    if len(site_values) != expected_sites:
        raise RuntimeError(
            f"expected {expected_sites} unique router sites; got {len(site_values)}"
        )

    def summarize(layer: int | None) -> dict[str, Any]:
        entropy_by_block: dict[str, list[float]] = {block: [] for block in blocks}
        experts_by_block: dict[str, list[float]] = {block: [] for block in blocks}
        max_weight_by_block: dict[str, list[float]] = {block: [] for block in blocks}
        for (block, site_layer, _query), (entropy, max_weight) in site_values.items():
            if layer is not None and site_layer != layer:
                continue
            entropy_by_block[block].append(entropy)
            experts_by_block[block].append(math.exp(entropy))
            max_weight_by_block[block].append(max_weight)
        if any(not values for values in entropy_by_block.values()):
            raise RuntimeError(f"router diagnostic stratum layer={layer} is incomplete")
        entropy_means = {
            block: statistics.fmean(entropy_by_block[block]) for block in blocks
        }
        expert_means = {
            block: statistics.fmean(experts_by_block[block]) for block in blocks
        }
        max_weight_means = {
            block: statistics.fmean(max_weight_by_block[block]) for block in blocks
        }
        return {
            "site_count": sum(len(values) for values in entropy_by_block.values()),
            "equal_block_mean_entropy_nats": statistics.fmean(entropy_means.values()),
            "equal_block_mean_effective_experts_exp_entropy": statistics.fmean(
                expert_means.values()
            ),
            "equal_block_mean_router_max_weight": statistics.fmean(
                max_weight_means.values()
            ),
            "block_mean_entropy_nats": entropy_means,
            "block_mean_effective_experts_exp_entropy": expert_means,
            "block_mean_router_max_weight": max_weight_means,
        }

    return {
        "source": "heldout_metrics.csv, deduplicated by block/layer/query site",
        "effective_experts_definition": "exp(router_entropy_nats) per site",
        "overall": summarize(None),
        "by_layer": {str(layer): summarize(layer) for layer in (2, 6, 10)},
    }


def run_analysis(*, artifact_dir: Path, output_dir: Path) -> dict[str, Any]:
    heldout_path = artifact_dir / "heldout_metrics.csv"
    causal_path = artifact_dir / "causal_logit_metrics.csv"
    common_required = {*CASE_FIELDS, "predictor"}
    heldout_rows = _read_csv(
        heldout_path,
        required={
            *common_required,
            *(set(HELDOUT_METRICS) - {NORMALIZED_SQUARED_ERROR}),
            "split",
            "router_context_mode",
            "router_temperature",
            "router_entropy",
            "router_max_weight",
        },
    )
    causal_rows = _read_csv(
        causal_path,
        required={
            *common_required,
            *(set(CAUSAL_METRICS) - {NORMALIZED_SQUARED_ERROR}),
        },
    )
    heldout_blocks = _validate_rows(
        heldout_rows,
        source_name="heldout",
        metrics=HELDOUT_METRICS,
    )
    causal_blocks = _validate_rows(
        causal_rows,
        source_name="causal_logit",
        metrics=CAUSAL_METRICS,
    )
    if heldout_blocks != causal_blocks:
        raise RuntimeError(
            f"source CSV block sets differ: {heldout_blocks} vs {causal_blocks}"
        )
    heldout_epsilons = sorted({_finite(row, "epsilon") for row in heldout_rows})
    causal_epsilons = sorted({_finite(row, "epsilon") for row in causal_rows})
    if heldout_epsilons != [0.02, 0.05]:
        raise RuntimeError(f"heldout epsilon set changed: {heldout_epsilons}")
    if causal_epsilons != [0.05]:
        raise RuntimeError(f"causal-logit epsilon set changed: {causal_epsilons}")
    heldout_splits = {row.get("split") for row in heldout_rows}
    if heldout_splits != {"test"}:
        raise RuntimeError(f"heldout split set changed: {sorted(heldout_splits)}")
    router_modes = {row.get("router_context_mode") for row in heldout_rows}
    router_temperatures = {
        _finite(row, "router_temperature") for row in heldout_rows
    }
    if router_modes != {"query_suffix"} or router_temperatures != {1.0}:
        raise RuntimeError(
            "selected router changed: "
            f"modes={sorted(router_modes)}, temperatures={sorted(router_temperatures)}"
        )
    blocks = heldout_blocks
    source_hashes = {
        "heldout_metrics.csv": _sha256(heldout_path),
        "causal_logit_metrics.csv": _sha256(causal_path),
    }
    analysis_source_sha256 = _sha256(Path(__file__))
    analysis_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "analysis_name": ANALYSIS_NAME,
                "analysis_source_sha256": analysis_source_sha256,
                "source_files_sha256": source_hashes,
                "router": ROUTER,
                "controls": CONTROLS,
                "bootstrap_draws": BOOTSTRAP_DRAWS,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "sign_flips": EXPECTED_SIGN_FLIPS,
                "effect_metrics": EFFECT_METRICS,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    absolute = {
        "heldout": _absolute_summaries(
            heldout_rows,
            blocks=blocks,
            metrics=HELDOUT_METRICS,
        ),
        "causal_logit": _absolute_summaries(
            causal_rows,
            blocks=blocks,
            metrics=CAUSAL_METRICS,
        ),
    }
    effects, families = _paired_effects(
        {"heldout": heldout_rows, "causal_logit": causal_rows},
        blocks=blocks,
    )
    router_diagnostics = _router_diagnostics(heldout_rows, blocks=blocks)

    summary_path = output_dir / SUMMARY_NAME
    manifest_path = output_dir / MANIFEST_NAME
    summary: dict[str, Any] = {
        "schema_version": 1,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "analysis_source_sha256": analysis_source_sha256,
        "source_artifact_dir": str(artifact_dir.resolve()),
        "source_files_sha256": source_hashes,
        "counts": {
            "test_blocks": len(blocks),
            "heldout_metric_rows": len(heldout_rows),
            "causal_logit_metric_rows": len(causal_rows),
            "paired_hypotheses": len(effects),
            "holm_families": len(families),
        },
        "metric_definitions": {
            "heldout": HELDOUT_METRICS,
            "causal_logit": CAUSAL_METRICS,
        },
        "scope": {
            "independent_unit": (
                "Eight held-out prompt blocks. Components, layers, positions, "
                "and epsilons within a block are repeated cases, not independent blocks."
            ),
            "absolute_summary": (
                "Arithmetic mean across equally weighted cases within each block, "
                "followed by an arithmetic mean giving each block weight 1/8."
            ),
            "paired_effect": (
                "Router and control are paired on block/layer/query/head/component/"
                "source/epsilon. Case differences are averaged within block before inference."
            ),
            "effect_sign": (
                "All favorable_router_effect values are oriented so positive means "
                "context_softmax_router is better; lower-is-better metrics are sign-reversed."
            ),
            "sign_flip": (
                "Exact enumeration of all 2^8=256 block-sign assignments. Directional "
                "p-values test router improvement; two-sided p-values use absolute means."
            ),
            "bootstrap": (
                "Paired prompt-block percentile bootstrap; 2,000 draws with replacement, "
                "seed 20260810, 95% interval. The same resampling schedule is reused."
            ),
            "heldout_metrics": (
                "Residual-space central derivatives and finite plus/minus effects pool "
                "epsilon 0.02 and 0.05 in overall/layer summaries."
            ),
            "causal_logit_metrics": (
                "Vocabulary-centered scores for epsilon-0.05 suffix-summed final-LayerNorm "
                "effects; these are not one next-token distribution or generated continuations."
            ),
            "oracle": (
                "test_local_j_oracle is an in-context ceiling in absolute summaries and "
                "is excluded from router-superiority tests and Holm families."
            ),
            "inference_boundary": (
                "Inference generalizes over this fixed set of eight held-out prompt blocks, "
                "not over independently sampled components or arbitrary corpora."
            ),
        },
        "inference_protocol": {
            "router": ROUTER,
            "router_context_mode": "query_suffix",
            "router_temperature": 1.0,
            "controls": list(CONTROLS),
            "strata": list(_strata()),
            "effect_metrics": {
                key: list(value) for key, value in EFFECT_METRICS.items()
            },
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence_level": CONFIDENCE_LEVEL,
            "exact_sign_flip_permutations": EXPECTED_SIGN_FLIPS,
            "holm_scope": (
                "Exploratory named families contain six controls for one source/metric/"
                "stratum. Two confirmatory overall families additionally correct across "
                "all headline metrics and the three context controls. Directional and "
                "two-sided p-values are always adjusted separately."
            ),
        },
        "absolute_equal_block_summaries": absolute,
        "paired_router_vs_control_effects": effects,
        "multiple_testing_families": families,
        "router_diagnostics": router_diagnostics,
        "artifacts": {
            "summary": str(summary_path.resolve()),
            "manifest": str(manifest_path.resolve()),
        },
    }
    _atomic_json(summary_path, summary)
    summary_sha256 = _sha256(summary_path)
    manifest = {
        "schema_version": 1,
        "analysis_name": ANALYSIS_NAME,
        "analysis_fingerprint": analysis_fingerprint,
        "algorithm": "sha256",
        "outputs_sha256": {SUMMARY_NAME: summary_sha256},
        "outputs_bytes": {SUMMARY_NAME: summary_path.stat().st_size},
        "source_files_sha256": source_hashes,
    }
    _atomic_json(manifest_path, manifest)
    return {
        "analysis_fingerprint": analysis_fingerprint,
        "summary": str(summary_path.resolve()),
        "summary_sha256": summary_sha256,
        "manifest": str(manifest_path.resolve()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        help=(
            "Directory containing canonical heldout_metrics.csv and "
            "causal_logit_metrics.csv. Defaults below OV_PROBE_ARTIFACTS."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory; defaults to --artifact-dir.",
    )
    args = parser.parse_args()
    artifact_dir = args.artifact_dir
    if artifact_dir is None:
        artifact_root = os.environ.get("OV_PROBE_ARTIFACTS")
        if not artifact_root:
            raise SystemExit(
                "pass --artifact-dir or source scripts/session_env.sh to set "
                "OV_PROBE_ARTIFACTS"
            )
        artifact_dir = Path(artifact_root) / SOURCE_ARTIFACT_NAME
    artifact_dir = artifact_dir.resolve()
    output_dir = (args.output_dir or artifact_dir).resolve()
    result = run_analysis(artifact_dir=artifact_dir, output_dir=output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
