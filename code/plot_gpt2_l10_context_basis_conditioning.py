"""Plot the completed GPT-2 layer-10 centered-basis diagnostic.

This script consumes only the compact, hash-bound aggregate tables from the
post-failure diagnostic.  It does not load GPT-2, inspect row-level examples,
fit a predictor, or open causal-development/final data.

Usage:
    python code/plot_gpt2_l10_context_basis_conditioning.py \
        --result-dir results/experiments/gpt2_l10_context_basis_conditioning/post_failure_development_diagnostic_v1 \
        --output-dir results/experiments/gpt2_l10_context_basis_conditioning/post_failure_development_diagnostic_v1/figs
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCHEMA_VERSION = 1
ANALYSIS_NAME = "gpt2-l10-context-basis-conditioning-post-failure-v1"
SCIENTIFIC_ENDPOINT = "POST_FAILURE_BASIS_CONDITIONING_DIAGNOSTIC_COMPLETE"
PLOT_ANALYSIS_NAME = "gpt2-l10-context-basis-conditioning-plots-v1"
EXPECTED_FINGERPRINT = (
    "326d72408a6ca9d35504e0c6b15f5d4e907f4630b77d8e34fb691174f30eef51"
)
EXPECTED_BASES = 41_472
EXPECTED_AUDIT_ROWS = 1_152

SUPPORT_ORDER = ("query", "source", "mixed")
SUPPORT_COLORS = {
    "query": "#2563EB",
    "source": "#0F9D76",
    "mixed": "#8B5CF6",
}
FAMILY_COLORS = {
    "ridge_spectral": "#0F9D76",
    "truncated_svd": "#8B5CF6",
}
FAMILY_LABELS = {
    "ridge_spectral": "Spectral ridge",
    "truncated_svd": "Truncated SVD",
}
FAMILY_MARKERS = {"ridge_spectral": "o", "truncated_svd": "s"}

COMPACT_INPUTS = (
    "basis_group_summary.csv",
    "decoder_group_summary.csv",
    "diagnostic_config.json",
    "input_artifact_audit.csv",
    "manifest.json",
    "summary.json",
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


def _validate_provenance(
    result_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str]]:
    manifest = _read_json(result_dir / "manifest.json")
    config = _read_json(result_dir / "diagnostic_config.json")
    summary = _read_json(result_dir / "summary.json")

    for name, value in (
        ("manifest", manifest),
        ("diagnostic_config", config),
        ("summary", summary),
    ):
        if value.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError(f"{name} schema version changed")
        if value.get("analysis_name") != ANALYSIS_NAME:
            raise RuntimeError(f"{name} analysis name changed")
        if value.get("analysis_fingerprint") != EXPECTED_FINGERPRINT:
            raise RuntimeError(f"{name} fingerprint changed")

    if manifest.get("scientific_endpoint") != SCIENTIFIC_ENDPOINT:
        raise RuntimeError("diagnostic completion endpoint is absent")
    if summary.get("scientific_endpoint") != SCIENTIFIC_ENDPOINT:
        raise RuntimeError("summary completion endpoint is absent")
    counts = summary.get("counts")
    if not isinstance(counts, dict) or counts.get("bases") != EXPECTED_BASES:
        raise RuntimeError("summary basis count changed")
    if counts.get("forbidden_role_blocks_opened") != 0:
        raise RuntimeError("diagnostic reports opening a forbidden role")

    source_state = summary.get("source_state")
    if not isinstance(source_state, dict):
        raise RuntimeError("summary source_state is absent")
    forbidden_flags = (
        "causal_development_artifacts_read",
        "final_model_outputs_read",
        "fitted_models_or_selection_metrics_read",
        "untouched_final_artifacts_read",
    )
    if any(source_state.get(field) is not False for field in forbidden_flags):
        raise RuntimeError("diagnostic source-state boundary changed")

    declared = manifest.get("outputs_sha256")
    if not isinstance(declared, dict):
        raise RuntimeError("manifest output hashes are absent")
    observed: dict[str, str] = {}
    for filename in COMPACT_INPUTS:
        path = result_dir / filename
        if not path.is_file():
            raise RuntimeError(f"missing compact diagnostic file: {filename}")
        observed[filename] = _sha256(path)
        if filename != "manifest.json" and declared.get(filename) != observed[filename]:
            raise RuntimeError(f"hash mismatch for {filename}")

    audit_rows = _read_csv(result_dir / "input_artifact_audit.csv")
    if len(audit_rows) != EXPECTED_AUDIT_ROWS:
        raise RuntimeError("input artifact audit does not contain 1,152 rows")
    if any(
        row.get("expected_sha256") != row.get("observed_sha256")
        for row in audit_rows
    ):
        raise RuntimeError("input artifact audit contains a hash mismatch")
    if {row.get("artifact_kind") for row in audit_rows} != {
        "allowed_preov_features",
        "target_unit_source_writes",
    }:
        raise RuntimeError("input artifact audit kinds changed")

    return manifest, config, summary, observed


def _basis_index(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, float]]:
    indexed: dict[tuple[str, str], dict[str, float]] = {}
    required_fields = (
        "count",
        "mean",
        "q05",
        "q25",
        "median",
        "q75",
        "q95",
        "q99",
        "maximum",
    )
    for row in rows:
        if row.get("scope") != "role_support":
            continue
        role = row.get("role", "")
        support = row.get("support", "")
        metric = row.get("metric", "")
        if role not in {"fit", "selection"} or support not in SUPPORT_ORDER:
            raise RuntimeError("basis summary has an unexpected role/support")
        if metric not in {"condition_number", "current_decoder_gate_pass"}:
            continue
        key = (role, support, metric)
        if key in indexed:
            raise RuntimeError(f"duplicate basis summary row: {key}")
        indexed[key] = {
            field: _finite_float(row.get(field), field=f"{key}.{field}")
            for field in required_fields
        }

    expected = {
        (role, support, metric)
        for role in ("fit", "selection")
        for support in SUPPORT_ORDER
        for metric in ("condition_number", "current_decoder_gate_pass")
    }
    if set(indexed) != expected:
        raise RuntimeError("basis summary is missing a role/support diagnostic")
    return {(role, support): {
        **indexed[(role, support, "condition_number")],
        "pass_fraction": indexed[(role, support, "current_decoder_gate_pass")]["mean"],
    } for role in ("fit", "selection") for support in SUPPORT_ORDER}


def _decoder_index(
    rows: list[dict[str, str]],
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    wanted_metrics = {"operator_l2_norm_gain", "unit_write_energy_recovery"}
    for row in rows:
        if row.get("scope") != "overall" or row.get("metric") not in wanted_metrics:
            continue
        method = row.get("method_id", "")
        if not method:
            raise RuntimeError("decoder summary has an empty method id")
        entry = indexed.setdefault(
            method,
            {
                "family": row.get("method_family", ""),
                "relative_parameter": (
                    None
                    if row.get("relative_parameter", "") == ""
                    else _finite_float(
                        row.get("relative_parameter"), field="relative_parameter"
                    )
                ),
            },
        )
        if entry["family"] != row.get("method_family", ""):
            raise RuntimeError(f"decoder family changed within {method}")
        metric = row["metric"]
        if metric in entry:
            raise RuntimeError(f"duplicate decoder metric: {method}.{metric}")
        entry[metric] = {
            field: _finite_float(row.get(field), field=f"{method}.{metric}.{field}")
            for field in ("count", "mean", "q95", "maximum")
        }

    expected_methods = {
        "current_exact_pseudoinverse",
        "truncated_svd_rtol_1em12",
        "truncated_svd_rtol_1em10",
        "truncated_svd_rtol_1em08",
        "truncated_svd_rtol_1em06",
        "ridge_relative_scale_1em10",
        "ridge_relative_scale_1em08",
        "ridge_relative_scale_1em06",
        "ridge_relative_scale_1em04",
    }
    if set(indexed) != expected_methods:
        raise RuntimeError("decoder method inventory changed")
    for method, entry in indexed.items():
        if not wanted_metrics.issubset(entry):
            raise RuntimeError(f"decoder metrics are incomplete for {method}")
        if any(entry[metric]["count"] != EXPECTED_BASES for metric in wanted_metrics):
            raise RuntimeError(f"decoder row count changed for {method}")
    return indexed


def _superscript_power(value: float) -> str:
    exponent = int(round(math.log10(value)))
    if not math.isclose(value, 10.0**exponent, rel_tol=1e-10, abs_tol=0.0):
        raise RuntimeError(f"expected a power-of-ten decoder parameter: {value}")
    translation = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return "10" + str(exponent).translate(translation)


def _plot_conditioning(
    *,
    basis: dict[tuple[str, str], dict[str, float]],
    decoders: dict[str, dict[str, Any]],
    output: Path,
) -> Path:
    _style()
    figure, (condition_axis, decoder_axis) = plt.subplots(
        1,
        2,
        figsize=(15.6, 6.7),
        gridspec_kw={"width_ratios": (1.04, 1.0), "wspace": 0.25},
    )

    groups = [
        (role, support)
        for role in ("fit", "selection")
        for support in SUPPORT_ORDER
    ]
    positions = np.arange(len(groups), dtype=np.float64)
    for position, (role, support) in zip(positions, groups, strict=True):
        values = basis[(role, support)]
        color = SUPPORT_COLORS[support]
        condition_axis.vlines(
            position,
            values["q05"],
            values["q95"],
            color=color,
            linewidth=2.0,
            alpha=0.72,
            zorder=2,
        )
        condition_axis.vlines(
            position,
            values["q25"],
            values["q75"],
            color=color,
            linewidth=8.0,
            alpha=0.88,
            zorder=3,
        )
        condition_axis.scatter(
            position,
            values["median"],
            s=52,
            marker="o",
            facecolor="white",
            edgecolor=color,
            linewidth=1.8,
            zorder=4,
        )
        condition_axis.scatter(
            position,
            values["q99"],
            s=48,
            marker="^",
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )
        condition_axis.scatter(
            position,
            values["maximum"],
            s=48,
            marker="x",
            color="#111827",
            linewidth=1.5,
            zorder=5,
        )

    maximum_condition = 1.0e8
    condition_axis.axhline(
        maximum_condition,
        color="#C2410C",
        linestyle=(0, (5, 3)),
        linewidth=1.35,
        zorder=1,
    )
    condition_axis.text(
        5.43,
        maximum_condition * 1.17,
        "decoder gate 10⁸",
        ha="right",
        va="bottom",
        color="#9A3412",
        fontsize=9.2,
    )
    condition_axis.axvline(2.5, color="#9CA3AF", linewidth=0.9, alpha=0.6)
    condition_axis.set_yscale("log")
    condition_axis.set_ylim(1.8, 3.2e11)
    condition_axis.set_xlim(-0.55, 5.55)
    labels: list[str] = []
    for role, support in groups:
        values = basis[(role, support)]
        failures = int(round(values["count"] * (1.0 - values["pass_fraction"])))
        failure_percent = 100.0 * (1.0 - values["pass_fraction"])
        failure_text = (
            "0 fail" if failures == 0 else f"{failures} fail\n({failure_percent:.2f}%)"
        )
        labels.append(f"{role.title()}\n{support}\n{failure_text}")
    condition_axis.set_xticks(positions, labels)
    condition_axis.tick_params(axis="x", labelsize=8.8)
    condition_axis.grid(axis="y", which="both", alpha=0.18, linewidth=0.7)
    condition_axis.set_ylabel("Centered-basis condition number (log scale)")
    condition_axis.set_title(
        "A  Query-centered supports dominate gate failures",
        loc="left",
        fontweight="bold",
    )
    exact = decoders["current_exact_pseudoinverse"]
    exact_x = exact["operator_l2_norm_gain"]["maximum"]
    exact_y = 100.0 * exact["unit_write_energy_recovery"]["mean"]

    for family in ("ridge_spectral", "truncated_svd"):
        points = [
            (method, entry)
            for method, entry in decoders.items()
            if entry["family"] == family
        ]
        points.sort(key=lambda item: float(item[1]["relative_parameter"]))
        x_values = np.asarray(
            [entry["operator_l2_norm_gain"]["maximum"] for _, entry in points],
            dtype=np.float64,
        )
        y_values = np.asarray(
            [100.0 * entry["unit_write_energy_recovery"]["mean"] for _, entry in points],
            dtype=np.float64,
        )
        decoder_axis.plot(
            x_values,
            y_values,
            color=FAMILY_COLORS[family],
            marker=FAMILY_MARKERS[family],
            markersize=7.0,
            markeredgecolor="white",
            markeredgewidth=0.7,
            linewidth=1.7,
            label=FAMILY_LABELS[family],
            zorder=3,
        )
        for index, ((_, entry), x_value, y_value) in enumerate(
            zip(points, x_values, y_values, strict=True)
        ):
            parameter = float(entry["relative_parameter"])
            if family == "truncated_svd" and math.isclose(parameter, 1.0e-12):
                continue
            decoder_axis.annotate(
                _superscript_power(parameter),
                (x_value, y_value),
                xytext=(5, 7 if family == "ridge_spectral" else -12),
                textcoords="offset points",
                fontsize=8.2,
                color=FAMILY_COLORS[family],
                ha="left",
                va="bottom" if family == "ridge_spectral" else "top",
            )

    decoder_axis.scatter(
        [exact_x],
        [exact_y],
        marker="D",
        s=70,
        color="#111827",
        edgecolor="white",
        linewidth=0.7,
        label="Exact pseudoinverse",
        zorder=5,
    )
    decoder_axis.annotate(
        "Exact / TSVD 10⁻¹²",
        (exact_x, exact_y),
        xytext=(-7, -13),
        textcoords="offset points",
        fontsize=8.5,
        color="#111827",
        ha="right",
        va="top",
    )
    decoder_axis.set_xscale("log")
    decoder_axis.set_xlim(2.5e2, 3.0e10)
    all_recovery = [
        100.0 * entry["unit_write_energy_recovery"]["mean"]
        for entry in decoders.values()
    ]
    decoder_axis.set_ylim(min(all_recovery) - 0.012, max(all_recovery) + 0.009)
    decoder_axis.grid(which="major", alpha=0.18, linewidth=0.7)
    decoder_axis.set_xlabel("Worst observed decoder operator gain (log scale)")
    decoder_axis.set_ylabel("Mean oracle unit-write energy recovered (%)")
    decoder_axis.set_title(
        "B  Regularization limits gain with little oracle loss",
        loc="left",
        fontweight="bold",
    )
    decoder_axis.legend(loc="lower right", fontsize=8.8)

    figure.suptitle(
        "Why probability-centering was rejected for the sparse OV decoder",
        x=0.055,
        y=0.985,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.055,
        0.093,
        "Basis summary: thin = 5th–95th percentile · thick = interquartile range "
        "· ○ median · ▲ 99th percentile · × maximum",
        ha="left",
        va="bottom",
        fontsize=8.8,
        color="#4B5563",
    )
    figure.text(
        0.055,
        0.018,
        "GPT-2 layer 10 · 41,472 bases (512 fit + 64 selection blocks) · "
        "oracle decoder diagnostic only; no learned-program or causal claim",
        ha="left",
        va="bottom",
        fontsize=9,
        color="#4B5563",
    )
    figure.subplots_adjust(
        left=0.08,
        right=0.985,
        bottom=0.22,
        top=0.86,
        wspace=0.25,
    )
    figure.savefig(
        output,
        dpi=220,
        bbox_inches="tight",
        metadata={
            "Software": "Matplotlib",
            "Title": "GPT-2 layer-10 centered OV basis conditioning diagnostic",
        },
    )
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    result_dir = args.result_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest, config, summary, input_hashes = _validate_provenance(result_dir)
    basis_rows = _read_csv(result_dir / "basis_group_summary.csv")
    decoder_rows = _read_csv(result_dir / "decoder_group_summary.csv")
    basis = _basis_index(basis_rows)
    decoders = _decoder_index(decoder_rows)

    figure_path = _plot_conditioning(
        basis=basis,
        decoders=decoders,
        output=output_dir / "centered_basis_conditioning_diagnostic.png",
    )

    script_path = Path(__file__).resolve()
    plot_manifest = {
        "analysis_name": PLOT_ANALYSIS_NAME,
        "schema_version": SCHEMA_VERSION,
        "scientific_scope": (
            "Visualization-only rendering of completed aggregate diagnostic tables; "
            "no row-level analysis, refitting, or new scientific endpoint."
        ),
        "source_result": {
            "analysis_name": manifest["analysis_name"],
            "analysis_fingerprint": manifest["analysis_fingerprint"],
            "scientific_endpoint": manifest["scientific_endpoint"],
            "manifest_sha256": input_hashes["manifest.json"],
            "claim_boundary": summary["claim_boundary"],
            "basis_definition": config["basis"]["definition"],
        },
        "inputs_sha256": input_hashes,
        "row_counts": {
            "basis_group_summary": len(basis_rows),
            "decoder_group_summary": len(decoder_rows),
            "verified_input_artifacts": EXPECTED_AUDIT_ROWS,
        },
        "generated_by": {
            "path": str(script_path),
            "sha256": _sha256(script_path),
        },
        "outputs_sha256": {figure_path.name: _sha256(figure_path)},
    }
    _atomic_json(output_dir / "plot_manifest.json", plot_manifest)

    print(
        json.dumps(
            {
                "analysis_name": PLOT_ANALYSIS_NAME,
                "figure": str(figure_path),
                "figure_sha256": _sha256(figure_path),
                "source_fingerprint": manifest["analysis_fingerprint"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
