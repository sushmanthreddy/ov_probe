"""Plot the GPT-2 L10 finite-selection Fisher-calibration result."""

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


PROGRAMS = ("context_program", "unscaled_program")
PROGRAM_LABELS = {
    "context_program": "Calibrated program",
    "unscaled_program": "Unscaled program",
}
PROGRAM_COLORS = {
    "context_program": "#1768AC",
    "unscaled_program": "#6B7280",
}
RECOVERY_METRICS = (
    ("direct_fisher_recovery", "Direct Fisher"),
    ("suffix_fisher_recovery", "Suffix Fisher"),
    ("direct_kl_recovery", "Direct KL"),
    ("suffix_kl_recovery", "Suffix KL"),
)
GATES = (
    ("direct_fisher_recovery", "Direct Fisher", 0.0),
    ("direct_kl_recovery", "Direct KL", 0.0),
    ("suffix_fisher_recovery", "Suffix Fisher", -0.01),
)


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
        raise RuntimeError(f"empty CSV: {path}")
    return rows


def _assert_close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
        raise RuntimeError(f"{label} mismatch: {actual!r} != {expected!r}")


def _bootstrap(values: np.ndarray, indices: np.ndarray) -> dict[str, Any]:
    means = values[indices].mean(axis=1)
    return {
        "estimate": float(values.mean()),
        "two_sided_ci_95": [
            float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)),
        ],
        "one_sided_lower_95": float(np.quantile(means, 0.05)),
        "positive_blocks": int(np.count_nonzero(values > 0.0)),
    }


def _verify_metric_replay(
    stored: dict[str, Any],
    indices: np.ndarray,
    label: str,
) -> dict[str, Any]:
    values = np.asarray(stored["block_values"], dtype=np.float64)
    if values.shape != (64,):
        raise RuntimeError(f"{label} does not contain 64 block values")
    observed = _bootstrap(values, indices)
    _assert_close(observed["estimate"], float(stored["estimate"]), f"{label} estimate")
    _assert_close(
        observed["one_sided_lower_95"],
        float(stored["one_sided_lower_95"]),
        f"{label} one-sided lower bound",
    )
    for index, (actual, expected) in enumerate(
        zip(observed["two_sided_ci_95"], stored["two_sided_ci_95"], strict=True)
    ):
        _assert_close(actual, float(expected), f"{label} CI endpoint {index}")
    if "positive_blocks" in stored and observed["positive_blocks"] != int(
        stored["positive_blocks"]
    ):
        raise RuntimeError(f"{label} positive-block count mismatch")
    return observed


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
            "savefig.dpi": 240,
            "savefig.bbox": "tight",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _verify_inputs(
    finite_dir: Path,
    proxy_dir: Path,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[dict[str, str]],
    dict[str, Any],
    list[dict[str, str]],
]:
    finite_summary = _read_json(finite_dir / "summary.json")
    finite_manifest = _read_json(finite_dir / "manifest.json")
    proxy_summary = _read_json(proxy_dir / "summary.json")
    proxy_manifest = _read_json(proxy_dir / "manifest.json")

    if (
        finite_summary.get("scientific_endpoint") != "FINITE_SELECTION_METHOD_PASS"
        or finite_summary.get("validity_passed") is not True
        or finite_summary.get("primary_acceptance", {}).get("passed") is not True
        or finite_manifest.get("complete") is not True
        or finite_manifest.get("analysis_fingerprint")
        != finite_summary.get("analysis_fingerprint")
    ):
        raise RuntimeError("finite input is not the completed, valid method-pass artifact")
    if (
        proxy_summary.get("scientific_endpoint") != "SELECTION_PROXY_COMPLETE"
        or proxy_summary.get("validity_passed") is not True
        or proxy_manifest.get("complete") is not True
        or proxy_manifest.get("analysis_fingerprint")
        != proxy_summary.get("analysis_fingerprint")
    ):
        raise RuntimeError("proxy input is not the completed, valid calibration artifact")

    finite_files = (
        "summary.json",
        "aggregate.json",
        "block_metrics.csv",
        "per_head_block_metrics.csv",
        "per_head_summary.json",
    )
    for name in finite_files:
        expected = finite_manifest.get("outputs_sha256", {}).get(name)
        if expected is None or _sha256(finite_dir / name) != expected:
            raise RuntimeError(f"finite manifest hash failed: {name}")
    proxy_files = ("summary.json", "selection_block_metrics.csv")
    for name in proxy_files:
        expected = proxy_manifest.get("outputs_sha256", {}).get(name)
        if expected is None or _sha256(proxy_dir / name) != expected:
            raise RuntimeError(f"proxy manifest hash failed: {name}")

    upstream_hashes = finite_manifest.get("input_sha256", {})
    linked_proxy_files = {
        "calibration_summary": "summary.json",
        "calibration_manifest": "manifest.json",
        "calibrated_program": "calibrated_program.py",
        "calibration_freeze": "calibration_freeze.json",
        "prediction_freeze": "prediction_freeze.json",
    }
    for label, name in linked_proxy_files.items():
        if upstream_hashes.get(label) != _sha256(proxy_dir / name):
            raise RuntimeError(f"finite-to-proxy source linkage failed: {label}")
    if (
        finite_summary.get("upstream", {}).get("calibration_analysis_fingerprint")
        != proxy_summary.get("analysis_fingerprint")
    ):
        raise RuntimeError("finite-to-proxy analysis fingerprint linkage failed")

    block_rows = _read_csv(finite_dir / "block_metrics.csv")
    per_head_rows = _read_csv(finite_dir / "per_head_block_metrics.csv")
    proxy_rows = _read_csv(proxy_dir / "selection_block_metrics.csv")
    if len(block_rows) != 128 or len(per_head_rows) != 1536 or len(proxy_rows) != 64:
        raise RuntimeError("source row inventory changed")
    if {row["program"] for row in block_rows} != set(PROGRAMS):
        raise RuntimeError("finite program inventory changed")
    if {row["block_id"] for row in block_rows} != {
        f"selection_{index:03d}" for index in range(64)
    }:
        raise RuntimeError("finite block inventory changed")
    return finite_summary, finite_manifest, block_rows, proxy_summary, proxy_rows


def run(input_dir: Path, proxy_dir: Path, output_dir: Path) -> dict[str, Any]:
    (
        summary,
        manifest,
        block_rows,
        proxy_summary,
        proxy_rows,
    ) = _verify_inputs(input_dir, proxy_dir)
    per_head_summary = _read_json(input_dir / "per_head_summary.json")

    draws = int(summary["bootstrap"]["draws"])
    seed = int(summary["bootstrap"]["seed"])
    finite_indices = np.random.default_rng(seed).integers(
        0, 64, size=(draws, 64), endpoint=False
    )
    finite_absolute: dict[str, dict[str, dict[str, Any]]] = {}
    finite_paired: dict[str, dict[str, Any]] = {}
    sorted_block_rows = {
        program: sorted(
            (row for row in block_rows if row["program"] == program),
            key=lambda row: row["block_id"],
        )
        for program in PROGRAMS
    }
    for metric, _ in RECOVERY_METRICS:
        finite_absolute[metric] = {}
        for program in PROGRAMS:
            stored = summary["aggregates"][program][metric]
            finite_absolute[metric][program] = _verify_metric_replay(
                stored, finite_indices, f"finite {program} {metric}"
            )
            csv_values = np.asarray(
                [float(row[metric]) for row in sorted_block_rows[program]],
                dtype=np.float64,
            )
            if not np.allclose(
                csv_values,
                np.asarray(stored["block_values"], dtype=np.float64),
                rtol=0.0,
                atol=1e-15,
            ):
                raise RuntimeError(f"finite CSV/summary mismatch: {program} {metric}")
        stored_pair = summary["paired_contrasts"]["unscaled_program"][metric]
        finite_paired[metric] = _verify_metric_replay(
            stored_pair, finite_indices, f"finite paired {metric}"
        )
        expected_difference = np.asarray(
            summary["aggregates"]["context_program"][metric]["block_values"],
            dtype=np.float64,
        ) - np.asarray(
            summary["aggregates"]["unscaled_program"][metric]["block_values"],
            dtype=np.float64,
        )
        if not np.allclose(
            expected_difference,
            np.asarray(stored_pair["block_values"], dtype=np.float64),
            rtol=0.0,
            atol=1e-15,
        ):
            raise RuntimeError(f"finite paired contrast mismatch: {metric}")

    proxy_draws = int(proxy_summary["bootstrap"]["draws"])
    proxy_seed = int(proxy_summary["bootstrap"]["seed"])
    proxy_indices = np.random.default_rng(proxy_seed).integers(
        0, 64, size=(proxy_draws, 64), endpoint=False
    )
    proxy_rows = sorted(proxy_rows, key=lambda row: row["block_id"])
    proxy_values = {
        "context_program": np.asarray(
            [float(row["per_head_scalar_recovery"]) for row in proxy_rows],
            dtype=np.float64,
        ),
        "unscaled_program": np.asarray(
            [float(row["unscaled_recovery"]) for row in proxy_rows],
            dtype=np.float64,
        ),
    }
    proxy_direct = {
        program: _bootstrap(values, proxy_indices)
        for program, values in proxy_values.items()
    }
    proxy_direct_pair = _bootstrap(
        proxy_values["context_program"] - proxy_values["unscaled_program"],
        proxy_indices,
    )
    _assert_close(
        proxy_direct["context_program"]["estimate"],
        float(proxy_summary["selection_recovery"]["per_head_scalar"]),
        "proxy calibrated estimate",
    )
    _assert_close(
        proxy_direct["unscaled_program"]["estimate"],
        float(proxy_summary["selection_recovery"]["unscaled"]),
        "proxy unscaled estimate",
    )
    proxy_primary = proxy_summary["primary_acceptance"]
    for key in ("estimate", "one_sided_lower_95"):
        stored_key = "mean" if key == "estimate" else "one_sided_95pct_lower"
        _assert_close(
            proxy_direct_pair[key],
            float(proxy_primary["primary_paired_gain_over_unscaled"][stored_key]),
            f"proxy paired {key}",
        )
    for actual, expected in zip(
        proxy_direct_pair["two_sided_ci_95"],
        proxy_primary["primary_paired_gain_over_unscaled"]["two_sided_95pct_ci"],
        strict=True,
    ):
        _assert_close(actual, float(expected), "proxy paired CI")

    per_head: dict[str, dict[str, Any]] = {}
    for head in range(12):
        calibrated = np.asarray(
            per_head_summary[str(head)]["context_program"]["direct_fisher_recovery"][
                "block_values"
            ],
            dtype=np.float64,
        )
        unscaled = np.asarray(
            per_head_summary[str(head)]["unscaled_program"]["direct_fisher_recovery"][
                "block_values"
            ],
            dtype=np.float64,
        )
        if calibrated.shape != (64,) or unscaled.shape != (64,):
            raise RuntimeError(f"head {head} block inventory changed")
        per_head[str(head)] = {
            **_bootstrap(calibrated - unscaled, finite_indices),
            "frozen_scale": float(summary["frozen_head_scales"][str(head)]),
        }

    _style()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Absolute finite-intervention recovery for both program variants.
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    y = np.arange(len(RECOVERY_METRICS), dtype=np.float64)
    offsets = {"context_program": -0.13, "unscaled_program": 0.13}
    for program in PROGRAMS:
        estimates = np.asarray(
            [finite_absolute[metric][program]["estimate"] * 100 for metric, _ in RECOVERY_METRICS]
        )
        lows = np.asarray(
            [
                finite_absolute[metric][program]["two_sided_ci_95"][0] * 100
                for metric, _ in RECOVERY_METRICS
            ]
        )
        highs = np.asarray(
            [
                finite_absolute[metric][program]["two_sided_ci_95"][1] * 100
                for metric, _ in RECOVERY_METRICS
            ]
        )
        ax.errorbar(
            estimates,
            y + offsets[program],
            xerr=[estimates - lows, highs - estimates],
            fmt="o",
            color=PROGRAM_COLORS[program],
            ecolor=PROGRAM_COLORS[program],
            capsize=3,
            markersize=7,
            linewidth=1.8,
            label=PROGRAM_LABELS[program],
            zorder=3,
        )
    ax.axvline(0.0, color="#374151", linewidth=1.0, alpha=0.7)
    ax.set_yticks(y, [label for _, label in RECOVERY_METRICS])
    ax.invert_yaxis()
    ax.set_xlabel("Finite-intervention recovery (%; 95% block-bootstrap CI)")
    ax.set_title(
        "Frozen Fisher scalars improve direct and suffix recovery",
        pad=30,
    )
    ax.text(
        0.5,
        1.01,
        "64 selection blocks · 4,096 tokens · 20,000 shared bootstrap draws",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        color="#4B5563",
        fontsize=9,
    )
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    absolute_path = output_dir / "finite_absolute_recovery.png"
    _save(fig, absolute_path)

    # The exact three prespecified paired gates.
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    y = np.arange(len(GATES), dtype=np.float64)
    for index, (metric, _, threshold) in enumerate(GATES):
        result = finite_paired[metric]
        estimate = result["estimate"] * 100
        low, high = (value * 100 for value in result["two_sided_ci_95"])
        one_sided_low = result["one_sided_lower_95"] * 100
        threshold_pp = threshold * 100
        ax.errorbar(
            estimate,
            y[index],
            xerr=[[estimate - low], [high - estimate]],
            fmt="o",
            color="#1768AC",
            ecolor="#1768AC",
            capsize=4,
            markersize=8,
            linewidth=2,
            zorder=3,
        )
        ax.scatter(
            one_sided_low,
            y[index],
            marker=">",
            s=65,
            color="#0F766E",
            zorder=4,
        )
        ax.vlines(
            threshold_pp,
            y[index] - 0.27,
            y[index] + 0.27,
            color="#B45309",
            linewidth=3,
            zorder=2,
        )
        ax.text(
            high + 0.12,
            y[index],
            f"PASS  lower={one_sided_low:.2f} pp",
            va="center",
            color="#0F766E",
            fontsize=9,
            fontweight="bold",
        )
    ax.axvline(0.0, color="#9CA3AF", linewidth=1.0, linestyle="--")
    ax.set_yticks(
        y,
        [
            "Direct Fisher\n(lower > 0 pp)",
            "Direct KL\n(lower > 0 pp)",
            "Suffix Fisher\n(lower > −1 pp)",
        ],
    )
    ax.invert_yaxis()
    ax.set_xlim(-1.35, 4.2)
    ax.set_xlabel("Calibrated − unscaled recovery (percentage points)")
    ax.set_title("All three prespecified finite-selection gates pass")
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.scatter([], [], marker="o", color="#1768AC", label="Mean and two-sided 95% CI")
    ax.scatter([], [], marker=">", color="#0F766E", label="One-sided 95% lower bound")
    ax.plot([], [], color="#B45309", linewidth=3, label="Gate threshold")
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        fontsize=9,
        ncol=3,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    gates_path = output_dir / "finite_paired_three_gates.png"
    _save(fig, gates_path)

    # Compare the linearized proxy with the downstream finite intervention.
    comparison = {
        "calibrated_direct_fisher": {
            "proxy": proxy_direct["context_program"],
            "finite": finite_absolute["direct_fisher_recovery"]["context_program"],
        },
        "unscaled_direct_fisher": {
            "proxy": proxy_direct["unscaled_program"],
            "finite": finite_absolute["direct_fisher_recovery"]["unscaled_program"],
        },
        "paired_gain": {
            "proxy": proxy_direct_pair,
            "finite": finite_paired["direct_fisher_recovery"],
        },
    }
    comparison_labels = (
        ("calibrated_direct_fisher", "Calibrated recovery"),
        ("unscaled_direct_fisher", "Unscaled recovery"),
        ("paired_gain", "Calibrated − unscaled"),
    )
    fig, ax = plt.subplots(figsize=(9.2, 5.3))
    y = np.arange(len(comparison_labels), dtype=np.float64)
    comparison_styles = {
        "proxy": ("Linearized proxy", "#7C3AED", "s", -0.12),
        "finite": ("Finite intervention", "#1768AC", "o", 0.12),
    }
    for source, (label, color, marker, offset) in comparison_styles.items():
        estimates = np.asarray(
            [comparison[key][source]["estimate"] * 100 for key, _ in comparison_labels]
        )
        lows = np.asarray(
            [
                comparison[key][source]["two_sided_ci_95"][0] * 100
                for key, _ in comparison_labels
            ]
        )
        highs = np.asarray(
            [
                comparison[key][source]["two_sided_ci_95"][1] * 100
                for key, _ in comparison_labels
            ]
        )
        ax.errorbar(
            estimates,
            y + offset,
            xerr=[estimates - lows, highs - estimates],
            fmt=marker,
            color=color,
            ecolor=color,
            capsize=3,
            markersize=7,
            linewidth=1.8,
            label=label,
            zorder=3,
        )
    ax.axvline(0.0, color="#374151", linewidth=1.0, alpha=0.7)
    ax.set_yticks(y, [label for _, label in comparison_labels])
    ax.invert_yaxis()
    ax.set_xlabel("Direct-query Fisher recovery (%; 95% block-bootstrap CI)")
    ax.set_title(
        "Finite intervention closely tracks the frozen linearized proxy",
        pad=30,
    )
    finite_minus_proxy = (
        comparison["paired_gain"]["finite"]["estimate"]
        - comparison["paired_gain"]["proxy"]["estimate"]
    ) * 100
    ax.text(
        0.5,
        1.01,
        f"Paired-gain estimate shifts by {finite_minus_proxy:+.2f} pp from proxy to finite",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        color="#4B5563",
        fontsize=9,
    )
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    comparison_path = output_dir / "proxy_vs_finite_direct_fisher.png"
    _save(fig, comparison_path)

    # Head-wise paired changes expose heterogeneity hidden by the pooled endpoint.
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    heads = np.arange(12)
    estimates = np.asarray([per_head[str(head)]["estimate"] * 100 for head in heads])
    lows = np.asarray(
        [per_head[str(head)]["two_sided_ci_95"][0] * 100 for head in heads]
    )
    highs = np.asarray(
        [per_head[str(head)]["two_sided_ci_95"][1] * 100 for head in heads]
    )
    colors = [
        "#1768AC" if low > 0 else "#C2410C" if high < 0 else "#6B7280"
        for low, high in zip(lows, highs, strict=True)
    ]
    for index, head in enumerate(heads):
        ax.errorbar(
            estimates[index],
            index,
            xerr=[
                [estimates[index] - lows[index]],
                [highs[index] - estimates[index]],
            ],
            fmt="o",
            color=colors[index],
            ecolor=colors[index],
            capsize=3,
            markersize=7,
            linewidth=1.7,
            zorder=3,
        )
    ax.axvline(0.0, color="#374151", linewidth=1.0)
    ax.set_yticks(
        heads,
        [
            f"H{head}   scale={per_head[str(head)]['frozen_scale']:.3f}"
            for head in heads
        ],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Calibrated − unscaled direct Fisher recovery (pp; paired 95% CI)")
    ax.set_title("The pooled gain is heterogeneous across GPT-2 layer-10 heads")
    ax.text(
        0.99,
        0.02,
        "Blue: CI > 0 · orange: CI < 0 · gray: CI overlaps 0",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="#4B5563",
        fontsize=9,
    )
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    fig.tight_layout()
    per_head_path = output_dir / "finite_per_head_direct_fisher_gain.png"
    _save(fig, per_head_path)

    outputs = (absolute_path, gates_path, comparison_path, per_head_path)
    proxy_vs_finite = {
        key: {
            "proxy": value["proxy"],
            "finite": value["finite"],
            "finite_minus_proxy_estimate": value["finite"]["estimate"]
            - value["proxy"]["estimate"],
        }
        for key, value in comparison.items()
    }
    result = {
        "schema_version": 1,
        "finite_analysis_fingerprint": summary["analysis_fingerprint"],
        "proxy_analysis_fingerprint": proxy_summary["analysis_fingerprint"],
        "source_sha256": {
            "finite/summary.json": _sha256(input_dir / "summary.json"),
            "finite/manifest.json": _sha256(input_dir / "manifest.json"),
            "finite/block_metrics.csv": _sha256(input_dir / "block_metrics.csv"),
            "finite/per_head_block_metrics.csv": _sha256(
                input_dir / "per_head_block_metrics.csv"
            ),
            "finite/per_head_summary.json": _sha256(input_dir / "per_head_summary.json"),
            "proxy/summary.json": _sha256(proxy_dir / "summary.json"),
            "proxy/manifest.json": _sha256(proxy_dir / "manifest.json"),
            "proxy/selection_block_metrics.csv": _sha256(
                proxy_dir / "selection_block_metrics.csv"
            ),
        },
        "finite_bootstrap": {"draws": draws, "seed": seed},
        "proxy_bootstrap": {"draws": proxy_draws, "seed": proxy_seed},
        "finite_absolute_recovery": finite_absolute,
        "finite_paired_contrasts": finite_paired,
        "proxy_vs_finite_direct_fisher": proxy_vs_finite,
        "per_head_calibrated_minus_unscaled_direct_fisher": per_head,
        "plot_sha256": {path.name: _sha256(path) for path in outputs},
        "aggregate_and_bootstrap_replay_passed": True,
        "finite_to_proxy_source_linkage_passed": True,
    }
    (output_dir / "plot_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--proxy-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.input_dir, args.proxy_dir, args.output_dir)
    print(
        json.dumps(
            {
                "finite_analysis_fingerprint": result["finite_analysis_fingerprint"],
                "proxy_analysis_fingerprint": result["proxy_analysis_fingerprint"],
                "plot_sha256": result["plot_sha256"],
                "aggregate_and_bootstrap_replay_passed": result[
                    "aggregate_and_bootstrap_replay_passed"
                ],
                "finite_to_proxy_source_linkage_passed": result[
                    "finite_to_proxy_source_linkage_passed"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
