"""Measure attended-source conditioning beyond fixed GPT-2 OV dictionaries.

This experiment reuses the discrete signed token targets from the completed
raw-logit-lens sweep.  It reruns only attention extraction, retains argmax
source metadata, and evaluates global, query-slot, and source-token-conditioned
dictionaries under five-fold sentence cross-fitting.  Raw activations,
attention matrices, and vocabulary score tensors are never retained.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ovprobe.gpt2_logit_lens_experiment import (
    MODEL_ID,
    MODEL_REVISION,
    SEED,
    _holm_adjust,
    _query_positions,
    _write_csv,
)

TOP_K_PER_SIGN = 10
DICTIONARY_SIZE_PER_SIGN = 10
POSITIONS_PER_SENTENCE = 2
POSITION_STRATEGY = "interior"
N_FOLDS = 5

SignedDictionary = tuple[tuple[int, ...], tuple[int, ...]]


def _mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    return float(array.mean()) if array.size else float("nan")


def _rank_token_counts(rows: list[dict[str, Any]], field: str) -> tuple[int, ...]:
    counts = Counter(token for row in rows for token in row[field])
    return tuple(
        token
        for token, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    )


def _backfill(primary: tuple[int, ...], fallback: tuple[int, ...]) -> tuple[int, ...]:
    selected: list[int] = []
    seen: set[int] = set()
    for token in (*primary, *fallback):
        if token in seen:
            continue
        selected.append(token)
        seen.add(token)
        if len(selected) == DICTIONARY_SIZE_PER_SIGN:
            break
    if len(selected) != DICTIONARY_SIZE_PER_SIGN:
        raise RuntimeError("dictionary does not contain ten unique tokens per sign")
    return tuple(selected)


def _fit_dictionary(
    rows: list[dict[str, Any]], *, fallback: SignedDictionary | None = None
) -> SignedDictionary:
    if not rows:
        if fallback is None:
            raise RuntimeError("cannot fit a dictionary from no observations")
        return fallback
    promote = _rank_token_counts(rows, "promote_token_ids")
    suppress = _rank_token_counts(rows, "suppress_token_ids")
    if fallback is None:
        fallback = (promote, suppress)
    return _backfill(promote, fallback[0]), _backfill(suppress, fallback[1])


def _signed_score(row: dict[str, Any], dictionary: SignedDictionary) -> float:
    promote = row["_promote_set"]
    suppress = row["_suppress_set"]
    dictionary_promote = set(dictionary[0])
    dictionary_suppress = set(dictionary[1])
    consistent = len(promote & dictionary_promote) + len(
        suppress & dictionary_suppress
    )
    flipped = len(promote & dictionary_suppress) + len(
        suppress & dictionary_promote
    )
    return (consistent - flipped) / (2 * TOP_K_PER_SIGN)


def _load_targets(
    targets_path: Path,
    *,
    n_sentences: int,
) -> tuple[list[dict[str, Any]], bytes]:
    raw = targets_path.read_bytes()
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["sentence_index"] >= n_sentences:
            continue
        key = (
            row["sentence_index"],
            row["position_slot"],
            row["layer"],
            row["head"],
        )
        if key in seen:
            raise ValueError(f"duplicate target key at line {line_number}: {key}")
        seen.add(key)
        for field in ("promote_token_ids", "suppress_token_ids"):
            tokens = tuple(int(token) for token in row[field])
            if len(tokens) != TOP_K_PER_SIGN or len(set(tokens)) != TOP_K_PER_SIGN:
                raise ValueError(f"invalid {field} at line {line_number}")
            row[field] = tokens
        if set(row["promote_token_ids"]) & set(row["suppress_token_ids"]):
            raise ValueError(f"signed target sets overlap at line {line_number}")
        row["_promote_set"] = frozenset(row["promote_token_ids"])
        row["_suppress_set"] = frozenset(row["suppress_token_ids"])
        rows.append(row)
    return rows, raw


def _validate_baseline(
    *,
    summary_path: Path,
    sentences_sha256: str,
    target_rows: list[dict[str, Any]],
    n_sentences: int,
) -> dict[str, Any]:
    summary = json.loads(summary_path.read_text())
    if summary["model"]["id"] != MODEL_ID:
        raise ValueError("baseline model ID does not match the pinned model")
    if summary["model"]["revision"] != MODEL_REVISION:
        raise ValueError("baseline model revision does not match the pinned revision")
    if summary["corpus"]["sha256"] != sentences_sha256:
        raise ValueError("baseline and current corpus hashes differ")
    if summary["corpus"]["position_strategy"] != POSITION_STRATEGY:
        raise ValueError("baseline did not use interior query positions")
    if summary["corpus"]["positions_per_sentence"] != POSITIONS_PER_SENTENCE:
        raise ValueError("baseline did not use two query positions")
    n_layers = int(summary["model"]["n_layers"])
    n_heads = int(summary["model"]["n_heads"])
    expected = n_sentences * POSITIONS_PER_SENTENCE * n_layers * n_heads
    if len(target_rows) != expected:
        raise ValueError(f"loaded {len(target_rows)} targets; expected {expected}")
    expected_sentences = set(range(n_sentences))
    if {row["sentence_index"] for row in target_rows} != expected_sentences:
        raise ValueError("target artifact does not cover the requested sentences")
    return summary


def _attach_attention_metadata(
    rows: list[dict[str, Any]],
    *,
    sentences: list[str],
    tokenizer: Any,
    model: Any,
    n_layers: int,
    n_heads: int,
) -> None:
    row_by_key = {
        (
            row["sentence_index"],
            row["position_slot"],
            row["layer"],
            row["head"],
        ): row
        for row in rows
    }
    attached = 0
    for sentence_index, sentence in enumerate(sentences):
        encoded = tokenizer(
            sentence,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )
        input_ids = encoded.input_ids
        query_positions = _query_positions(
            input_ids.shape[1],
            count=POSITIONS_PER_SENTENCE,
            strategy=POSITION_STRATEGY,
        )
        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                use_cache=False,
                output_attentions=True,
            )
        if outputs.attentions is None or len(outputs.attentions) != n_layers:
            raise RuntimeError("model did not return one attention matrix per layer")
        for layer in range(n_layers):
            attention = outputs.attentions[layer]
            if attention.shape[:2] != (1, n_heads):
                raise RuntimeError(
                    f"unexpected attention shape at layer {layer}: {attention.shape}"
                )
            for slot, query_tensor in enumerate(query_positions):
                query_index = int(query_tensor)
                valid = attention[0, :, query_index, : query_index + 1]
                maximum, source_positions = valid.max(dim=-1)
                for head in range(n_heads):
                    key = (sentence_index, slot, layer, head)
                    row = row_by_key.get(key)
                    if row is None:
                        raise RuntimeError(f"missing baseline target for {key}")
                    if int(row["query_token_index"]) != query_index:
                        raise ValueError(
                            f"query-index mismatch for {key}: "
                            f"{row['query_token_index']} vs {query_index}"
                        )
                    source_position = int(source_positions[head])
                    row["query_token_id"] = int(input_ids[0, query_index])
                    row["attended_source_position"] = source_position
                    row["attended_source_token_id"] = int(
                        input_ids[0, source_position]
                    )
                    row["max_attention_mass"] = float(maximum[head])
                    row["attended_source_is_self"] = source_position == query_index
                    attached += 1
        del outputs
    if attached != len(rows):
        raise RuntimeError(f"attached metadata to {attached} of {len(rows)} targets")


def _make_folds(sentence_indices: list[int]) -> list[set[int]]:
    generator = np.random.default_rng(SEED)
    shuffled = generator.permutation(sentence_indices)
    return [set(int(value) for value in shuffled[fold::N_FOLDS]) for fold in range(N_FOLDS)]


def _group_rows(
    rows: list[dict[str, Any]], key_fields: tuple[str, ...]
) -> dict[tuple[int, ...], list[dict[str, Any]]]:
    groups: dict[tuple[int, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(int(row[field]) for field in key_fields)].append(row)
    return groups


def _fit_fold(
    train_rows: list[dict[str, Any]],
    *,
    min_source_support: int,
    source_field: str = "attended_source_token_id",
) -> tuple[
    dict[tuple[int, int], SignedDictionary],
    dict[tuple[int, int, int], SignedDictionary],
    dict[tuple[int, int, int, int], SignedDictionary],
    dict[tuple[int, int, int, int], int],
]:
    global_groups = _group_rows(train_rows, ("layer", "head"))
    position_groups = _group_rows(train_rows, ("layer", "head", "position_slot"))
    global_dictionaries = {
        key: _fit_dictionary(group) for key, group in global_groups.items()
    }
    position_dictionaries: dict[tuple[int, int, int], SignedDictionary] = {}
    for key, group in position_groups.items():
        position_dictionaries[key] = _fit_dictionary(
            group,
            fallback=global_dictionaries[key[:2]],
        )

    conditional_groups: dict[
        tuple[int, int, int, int], list[dict[str, Any]]
    ] = defaultdict(list)
    for row in train_rows:
        key = (
            int(row["layer"]),
            int(row["head"]),
            int(row["position_slot"]),
            int(row[source_field]),
        )
        conditional_groups[key].append(row)
    conditional_dictionaries = {}
    conditional_support = {}
    for key, group in conditional_groups.items():
        distinct_sentences = len({row["sentence_index"] for row in group})
        conditional_support[key] = distinct_sentences
        if distinct_sentences < min_source_support:
            continue
        conditional_dictionaries[key] = _fit_dictionary(
            group,
            fallback=position_dictionaries[key[:3]],
        )
    return (
        global_dictionaries,
        position_dictionaries,
        conditional_dictionaries,
        conditional_support,
    )


def _evaluate_fold(
    test_rows: list[dict[str, Any]],
    *,
    fold: int,
    global_dictionaries: dict[tuple[int, int], SignedDictionary],
    position_dictionaries: dict[tuple[int, int, int], SignedDictionary],
    conditional_dictionaries: dict[tuple[int, int, int, int], SignedDictionary],
    source_field: str = "attended_source_token_id",
) -> list[dict[str, Any]]:
    evaluated = []
    for row in test_rows:
        global_key = (int(row["layer"]), int(row["head"]))
        position_key = (*global_key, int(row["position_slot"]))
        source_key = (*position_key, int(row[source_field]))
        global_dictionary = global_dictionaries[global_key]
        position_dictionary = position_dictionaries[position_key]
        conditional_dictionary = conditional_dictionaries.get(
            source_key, position_dictionary
        )
        global_score = _signed_score(row, global_dictionary)
        position_score = _signed_score(row, position_dictionary)
        conditional_score = _signed_score(row, conditional_dictionary)
        evaluated.append(
            {
                "sentence_index": int(row["sentence_index"]),
                "position_slot": int(row["position_slot"]),
                "query_token_index": int(row["query_token_index"]),
                "query_token_id": int(row["query_token_id"]),
                "layer": int(row["layer"]),
                "head": int(row["head"]),
                "fold": fold,
                "attended_source_position": int(row["attended_source_position"]),
                "attended_source_token_id": int(row["attended_source_token_id"]),
                "max_attention_mass": float(row["max_attention_mass"]),
                "attended_source_is_self": bool(row["attended_source_is_self"]),
                "source_bucket_supported": source_key in conditional_dictionaries,
                "global_stability": global_score,
                "position_stability": position_score,
                "source_stability": conditional_score,
                "position_gain": position_score - global_score,
                "source_gain": conditional_score - position_score,
                "total_gain": conditional_score - global_score,
            }
        )
    return evaluated


def _dictionary_record(
    fold: int,
    kind: str,
    key: tuple[int, ...],
    dictionary: SignedDictionary,
    *,
    support: int | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "fold": fold,
        "kind": kind,
        "layer": key[0],
        "head": key[1],
        "promote_token_ids": list(dictionary[0]),
        "suppress_token_ids": list(dictionary[1]),
    }
    if len(key) >= 3:
        record["position_slot"] = key[2]
    if len(key) == 4:
        record["attended_source_token_id"] = key[3]
        record["distinct_training_sentences"] = support
    return record


def _observed_crossfit(
    rows: list[dict[str, Any]],
    *,
    folds: list[set[int]],
    min_source_support: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    evaluated: list[dict[str, Any]] = []
    dictionaries: list[dict[str, Any]] = []
    fold_assignments: list[dict[str, Any]] = []
    all_sentences = {row["sentence_index"] for row in rows}
    for fold, test_sentences in enumerate(folds):
        train_sentences = all_sentences - test_sentences
        train_rows = [row for row in rows if row["sentence_index"] in train_sentences]
        test_rows = [row for row in rows if row["sentence_index"] in test_sentences]
        fitted = _fit_fold(train_rows, min_source_support=min_source_support)
        global_dicts, position_dicts, conditional_dicts, supports = fitted
        evaluated.extend(
            _evaluate_fold(
                test_rows,
                fold=fold,
                global_dictionaries=global_dicts,
                position_dictionaries=position_dicts,
                conditional_dictionaries=conditional_dicts,
            )
        )
        for key, dictionary in sorted(global_dicts.items()):
            dictionaries.append(_dictionary_record(fold, "global", key, dictionary))
        for key, dictionary in sorted(position_dicts.items()):
            dictionaries.append(_dictionary_record(fold, "position", key, dictionary))
        for key, dictionary in sorted(conditional_dicts.items()):
            dictionaries.append(
                _dictionary_record(
                    fold,
                    "source",
                    key,
                    dictionary,
                    support=supports[key],
                )
            )
        for sentence_index in sorted(test_sentences):
            fold_assignments.append({"sentence_index": sentence_index, "fold": fold})
    if len(evaluated) != len(rows):
        raise RuntimeError(f"cross-fit evaluated {len(evaluated)} of {len(rows)} rows")
    return evaluated, dictionaries, fold_assignments


def _sentence_layer_matrix(
    rows: list[dict[str, Any]], *, n_sentences: int, n_layers: int, field: str
) -> np.ndarray:
    sums = np.zeros((n_sentences, n_layers), dtype=np.float64)
    counts = np.zeros((n_sentences, n_layers), dtype=np.int64)
    for row in rows:
        sentence = row["sentence_index"]
        layer = row["layer"]
        sums[sentence, layer] += float(row[field])
        counts[sentence, layer] += 1
    if bool((counts == 0).any()):
        raise RuntimeError("at least one sentence/layer cell has no observations")
    return sums / counts


def _bootstrap_layer_intervals(
    matrix: np.ndarray, *, draws: int
) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(SEED + 301)
    indices = generator.integers(0, matrix.shape[0], size=(draws, matrix.shape[0]))
    bootstrap_means = matrix[indices].mean(axis=1)
    return (
        np.quantile(bootstrap_means, 0.025, axis=0),
        np.quantile(bootstrap_means, 0.975, axis=0),
    )


def _permutation_null(
    rows: list[dict[str, Any]],
    *,
    folds: list[set[int]],
    n_layers: int,
    min_source_support: int,
    draws: int,
) -> np.ndarray:
    if draws <= 0:
        return np.empty((0, n_layers), dtype=np.float64)
    all_sentences = {row["sentence_index"] for row in rows}
    fold_rows = []
    for test_sentences in folds:
        train_sentences = all_sentences - test_sentences
        train_rows = [row for row in rows if row["sentence_index"] in train_sentences]
        test_rows = [row for row in rows if row["sentence_index"] in test_sentences]
        train_groups = _group_rows(train_rows, ("layer", "head", "position_slot"))
        test_groups = _group_rows(test_rows, ("layer", "head", "position_slot"))
        global_dicts, position_dicts, _, _ = _fit_fold(
            train_rows,
            min_source_support=min_source_support,
        )
        fold_rows.append(
            (train_rows, test_rows, train_groups, test_groups, global_dicts, position_dicts)
        )

    generator = np.random.default_rng(SEED + 302)
    null = np.zeros((draws, n_layers), dtype=np.float64)
    for draw in range(draws):
        layer_sums = np.zeros(n_layers, dtype=np.float64)
        layer_counts = np.zeros(n_layers, dtype=np.int64)
        for fold, fold_state in enumerate(fold_rows):
            (
                train_rows,
                test_rows,
                train_groups,
                test_groups,
                global_dicts,
                position_dicts,
            ) = fold_state
            del global_dicts
            for group in train_groups.values():
                source_ids = np.asarray(
                    [row["attended_source_token_id"] for row in group], dtype=np.int64
                )
                shuffled = generator.permutation(source_ids)
                for row, source_id in zip(group, shuffled, strict=True):
                    row["_permuted_source_token_id"] = int(source_id)
            _, _, conditional_dicts, _ = _fit_fold(
                train_rows,
                min_source_support=min_source_support,
                source_field="_permuted_source_token_id",
            )
            for group in test_groups.values():
                source_ids = np.asarray(
                    [row["attended_source_token_id"] for row in group], dtype=np.int64
                )
                shuffled = generator.permutation(source_ids)
                for row, source_id in zip(group, shuffled, strict=True):
                    row["_permuted_source_token_id"] = int(source_id)
            evaluated = _evaluate_fold(
                test_rows,
                fold=fold,
                global_dictionaries=global_dicts,
                position_dictionaries=position_dicts,
                conditional_dictionaries=conditional_dicts,
                source_field="_permuted_source_token_id",
            )
            for row in evaluated:
                layer_sums[row["layer"]] += row["source_gain"]
                layer_counts[row["layer"]] += 1
        if bool((layer_counts == 0).any()):
            raise RuntimeError("permutation produced an empty layer")
        null[draw] = layer_sums / layer_counts
    for row in rows:
        row.pop("_permuted_source_token_id", None)
    return null


def _head_summary(
    rows: list[dict[str, Any]], *, bootstrap_draws: int
) -> list[dict[str, Any]]:
    groups = _group_rows(rows, ("layer", "head"))
    generator = np.random.default_rng(SEED + 303)
    result = []
    for (layer, head), group in sorted(groups.items()):
        sentence_groups: dict[int, list[float]] = defaultdict(list)
        for row in group:
            sentence_groups[row["sentence_index"]].append(row["source_gain"])
        sentence_means = np.asarray(
            [_mean(sentence_groups[index]) for index in sorted(sentence_groups)]
        )
        indices = generator.integers(
            0,
            len(sentence_means),
            size=(bootstrap_draws, len(sentence_means)),
        )
        boot = sentence_means[indices].mean(axis=1)
        supported = [row for row in group if row["source_bucket_supported"]]
        result.append(
            {
                "layer": layer,
                "head": head,
                "n_crossfit_observations": len(group),
                "n_supported_observations": len(supported),
                "n_supported_sentences": len(
                    {row["sentence_index"] for row in supported}
                ),
                "source_coverage": len(supported) / len(group),
                "mean_global_stability": _mean(
                    row["global_stability"] for row in group
                ),
                "mean_position_stability": _mean(
                    row["position_stability"] for row in group
                ),
                "mean_source_stability": _mean(
                    row["source_stability"] for row in group
                ),
                "mean_position_gain": _mean(row["position_gain"] for row in group),
                "mean_source_gain": _mean(row["source_gain"] for row in group),
                "mean_source_gain_supported_only": _mean(
                    row["source_gain"] for row in supported
                ),
                "source_gain_bootstrap_ci_low": float(np.quantile(boot, 0.025)),
                "source_gain_bootstrap_ci_high": float(np.quantile(boot, 0.975)),
                "mean_max_attention_mass": _mean(
                    row["max_attention_mass"] for row in group
                ),
                "fraction_self_source": _mean(
                    float(row["attended_source_is_self"]) for row in group
                ),
            }
        )
    return result


def _stratum_label(value: float) -> str:
    if value < 0.25:
        return "lt_0.25"
    if value < 0.5:
        return "0.25_to_0.5"
    if value < 0.75:
        return "0.5_to_0.75"
    return "ge_0.75"


def _diagnostic_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    strata: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    relations: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        strata[(row["layer"], _stratum_label(row["max_attention_mass"]))].append(row)
        relation = "self" if row["attended_source_is_self"] else "prior"
        relations[(row["layer"], relation)].append(row)

    def summarize(groups: dict[tuple[int, str], list[dict[str, Any]]], label: str) -> list[dict[str, Any]]:
        output = []
        for (layer, value), group in sorted(groups.items()):
            supported = [row for row in group if row["source_bucket_supported"]]
            output.append(
                {
                    "layer": layer,
                    label: value,
                    "n_observations": len(group),
                    "source_coverage": len(supported) / len(group),
                    "mean_source_gain": _mean(row["source_gain"] for row in group),
                    "mean_source_gain_supported_only": _mean(
                        row["source_gain"] for row in supported
                    ),
                }
            )
        return output

    return summarize(strata, "attention_mass_stratum"), summarize(
        relations, "source_relation"
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def run_context_conditioning_experiment(
    *,
    sentences_path: Path,
    targets_path: Path,
    baseline_summary_path: Path,
    output_dir: Path,
    n_sentences: int,
    min_source_support: int,
    threads: int,
    bootstrap_draws: int,
    permutation_draws: int,
    cache_dir: Path,
    local_files_only: bool,
) -> dict[str, Any]:
    start_time = time.monotonic()
    torch.set_num_threads(threads)
    if n_sentences < N_FOLDS:
        raise ValueError(f"n_sentences must be at least {N_FOLDS}")
    if min_source_support < 2:
        raise ValueError("min_source_support must be at least two")
    if bootstrap_draws <= 0 or permutation_draws < 0:
        raise ValueError("invalid resampling draw count")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output_dir}")

    raw_sentences = sentences_path.read_bytes()
    sentences_document = json.loads(raw_sentences)
    if not isinstance(sentences_document, list) or not all(
        isinstance(sentence, str) for sentence in sentences_document
    ):
        raise ValueError("sentence corpus must be a JSON list of strings")
    if n_sentences > len(sentences_document):
        raise ValueError("requested more sentences than the corpus contains")
    sentences = sentences_document[:n_sentences]
    corpus_sha256 = hashlib.sha256(raw_sentences).hexdigest()
    target_rows, raw_targets = _load_targets(
        targets_path,
        n_sentences=n_sentences,
    )
    baseline_summary = _validate_baseline(
        summary_path=baseline_summary_path,
        sentences_sha256=corpus_sha256,
        target_rows=target_rows,
        n_sentences=n_sentences,
    )
    n_layers = int(baseline_summary["model"]["n_layers"])
    n_heads = int(baseline_summary["model"]["n_heads"])

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if type(model).__name__ != "GPT2LMHeadModel":
        raise TypeError(f"expected GPT2LMHeadModel, got {type(model).__name__}")
    if next(model.parameters()).device.type != "cpu":
        raise RuntimeError("this bounded experiment is preregistered for CPU")
    if model.config.n_layer != n_layers or model.config.n_head != n_heads:
        raise ValueError("loaded model shape differs from the baseline artifact")
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError("tokenizer and model vocabularies differ")

    _attach_attention_metadata(
        target_rows,
        sentences=sentences,
        tokenizer=tokenizer,
        model=model,
        n_layers=n_layers,
        n_heads=n_heads,
    )
    del model

    folds = _make_folds(list(range(n_sentences)))
    evaluated, dictionaries, fold_assignments = _observed_crossfit(
        target_rows,
        folds=folds,
        min_source_support=min_source_support,
    )
    sentence_layer = _sentence_layer_matrix(
        evaluated,
        n_sentences=n_sentences,
        n_layers=n_layers,
        field="source_gain",
    )
    ci_low, ci_high = _bootstrap_layer_intervals(
        sentence_layer,
        draws=bootstrap_draws,
    )
    null = _permutation_null(
        target_rows,
        folds=folds,
        n_layers=n_layers,
        min_source_support=min_source_support,
        draws=permutation_draws,
    )
    observed_means = sentence_layer.mean(axis=0)
    if permutation_draws:
        raw_p_values = {
            layer: float(
                (1 + np.count_nonzero(null[:, layer] >= observed_means[layer]))
                / (permutation_draws + 1)
            )
            for layer in range(n_layers)
        }
        adjusted_p_values = _holm_adjust(raw_p_values)
    else:
        raw_p_values = {}
        adjusted_p_values = {}

    layer_groups = _group_rows(evaluated, ("layer",))
    per_layer_rows = []
    broad_improvement_layers = []
    for layer in range(n_layers):
        group = layer_groups[(layer,)]
        supported = [row for row in group if row["source_bucket_supported"]]
        coverage = len(supported) / len(group)
        adjusted_p = adjusted_p_values.get(layer)
        broad = bool(
            permutation_draws
            and coverage >= 0.20
            and observed_means[layer] >= 0.01
            and ci_low[layer] > 0
            and adjusted_p is not None
            and adjusted_p < 0.05
        )
        if broad:
            broad_improvement_layers.append(layer)
        per_layer_rows.append(
            {
                "layer": layer,
                "n_crossfit_observations": len(group),
                "n_supported_observations": len(supported),
                "source_coverage": coverage,
                "mean_global_stability": _mean(
                    row["global_stability"] for row in group
                ),
                "mean_position_stability": _mean(
                    row["position_stability"] for row in group
                ),
                "mean_source_stability": _mean(
                    row["source_stability"] for row in group
                ),
                "mean_position_gain": _mean(row["position_gain"] for row in group),
                "mean_source_gain": float(observed_means[layer]),
                "mean_source_gain_supported_only": _mean(
                    row["source_gain"] for row in supported
                ),
                "mean_total_gain": _mean(row["total_gain"] for row in group),
                "source_gain_sentence_bootstrap_ci_low": float(ci_low[layer]),
                "source_gain_sentence_bootstrap_ci_high": float(ci_high[layer]),
                "source_gain_permutation_p_raw": raw_p_values.get(layer),
                "source_gain_permutation_p_holm": adjusted_p,
                "mean_max_attention_mass": _mean(
                    row["max_attention_mass"] for row in group
                ),
                "fraction_self_source": _mean(
                    float(row["attended_source_is_self"]) for row in group
                ),
                "broad_improvement_threshold_met": broad,
            }
        )

    per_head_rows = _head_summary(evaluated, bootstrap_draws=bootstrap_draws)
    attention_strata, source_relations = _diagnostic_rows(evaluated)

    output_dir.mkdir(parents=True, exist_ok=True)
    per_layer_path = output_dir / "per_layer.csv"
    per_head_path = output_dir / "per_head.csv"
    attention_strata_path = output_dir / "per_attention_mass_stratum.csv"
    source_relations_path = output_dir / "per_source_relation.csv"
    metadata_path = output_dir / "source_metadata_and_scores.jsonl"
    dictionaries_path = output_dir / "crossfit_dictionaries.json"
    folds_path = output_dir / "sentence_folds.json"
    permutation_path = output_dir / "permutation_null.csv"
    _write_csv(per_layer_path, per_layer_rows)
    _write_csv(per_head_path, per_head_rows)
    _write_csv(attention_strata_path, attention_strata)
    _write_csv(source_relations_path, source_relations)
    _write_jsonl(metadata_path, evaluated)
    dictionaries_path.write_text(
        json.dumps(dictionaries, indent=2, sort_keys=True) + "\n"
    )
    folds_path.write_text(
        json.dumps(fold_assignments, indent=2, sort_keys=True) + "\n"
    )
    if permutation_draws:
        permutation_rows = [
            {
                "draw": draw,
                **{
                    f"layer_{layer}_mean_source_gain": float(null[draw, layer])
                    for layer in range(n_layers)
                },
            }
            for draw in range(permutation_draws)
        ]
        _write_csv(permutation_path, permutation_rows)

    overall_supported = [
        row for row in evaluated if row["source_bucket_supported"]
    ]
    summary = {
        "schema_version": 1,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Oracle-QK association test for incremental attended-source-token "
            "conditioning of raw-logit-lens OV token targets. This is not a "
            "source-edge intervention, causal-faithfulness, or sparse-J-space result."
        ),
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "class": "GPT2LMHeadModel",
            "n_layers": n_layers,
            "n_heads": n_heads,
            "device": "cpu",
            "dtype": "torch.float32",
        },
        "environment": {
            "torch_version": torch.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "cuda_available": torch.cuda.is_available(),
            "torch_threads": torch.get_num_threads(),
        },
        "corpus": {
            "path": str(sentences_path),
            "sha256": corpus_sha256,
            "n_sentences": n_sentences,
            "positions_per_sentence": POSITIONS_PER_SENTENCE,
            "position_strategy": POSITION_STRATEGY,
        },
        "input_targets": {
            "path": str(targets_path),
            "sha256": hashlib.sha256(raw_targets).hexdigest(),
            "baseline_summary": str(baseline_summary_path),
            "top_k_per_sign": TOP_K_PER_SIGN,
        },
        "method": {
            "folds": N_FOLDS,
            "fold_assignment": (
                "seed-20260810 permutation of sentence IDs, round-robin into folds"
            ),
            "dictionary_capacity_per_sign": DICTIONARY_SIZE_PER_SIGN,
            "global_key": "(layer, head)",
            "position_key": "(layer, head, position_slot)",
            "source_key": (
                "(layer, head, position_slot, attention-argmax source token ID)"
            ),
            "minimum_distinct_training_sentences_per_source_key": (
                min_source_support
            ),
            "fallback": (
                "supported source dictionaries backfill from position; unsupported "
                "source keys equal position; position backfills from global"
            ),
            "primary_effect": "source signed stability minus position signed stability",
            "attention_argmax_tie_rule": "lowest source position",
            "permutation_null": (
                "independent train/test source-ID permutations within each "
                "fold/layer/head/position slot followed by complete source refit"
            ),
            "permutation_draws": permutation_draws,
            "bootstrap_draws": bootstrap_draws,
            "bootstrap_cluster": "sentence",
            "multiple_comparison": "Holm over 12 layerwise permutation p-values",
            "broad_improvement_rule": (
                "coverage>=0.20, mean source gain>=0.01, bootstrap lower CI>0, "
                "and Holm permutation p<0.05"
            ),
            "deferred_controls": [
                "query-token conditioning",
                "cyclic wrong-head source conditioning",
                "per-head permutation p-values and BH correction",
            ],
        },
        "counts": {
            "observations": len(evaluated),
            "supported_observations": len(overall_supported),
            "source_coverage": len(overall_supported) / len(evaluated),
        },
        "result": {
            "broad_improvement_layers": broad_improvement_layers,
            "all_layers_meet_broad_improvement_rule": (
                broad_improvement_layers == list(range(n_layers))
            ),
            "mean_source_gain_by_layer": [
                float(value) for value in observed_means
            ],
        },
        "artifacts": {
            "per_layer": str(per_layer_path),
            "per_head": str(per_head_path),
            "per_attention_mass_stratum": str(attention_strata_path),
            "per_source_relation": str(source_relations_path),
            "source_metadata_and_scores": str(metadata_path),
            "crossfit_dictionaries": str(dictionaries_path),
            "sentence_folds": str(folds_path),
            "permutation_null": str(permutation_path) if permutation_draws else None,
        },
        "runtime_seconds": time.monotonic() - start_time,
    }
    summary_path = output_dir / "summary.json"
    summary["artifacts"]["summary"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sentences",
        type=Path,
        default=Path("data/generic_sentences.json"),
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=Path(
            "results/experiments/gpt2_logit_lens_dictionary_sweep/"
            "signed_token_targets.jsonl"
        ),
    )
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=Path(
            "results/experiments/gpt2_logit_lens_dictionary_sweep/summary.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/experiments/gpt2_attended_source_conditioning"
        ),
    )
    parser.add_argument("--n-sentences", type=int, default=100)
    parser.add_argument("--min-source-support", type=int, default=5)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--permutation-draws", type=int, default=999)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    cache_value = os.environ.get("HF_HUB_CACHE")
    data_root = os.environ.get("OV_PROBE_DATA_ROOT")
    if not cache_value or not data_root:
        raise SystemExit("source scripts/session_env.sh before running this experiment")
    cache_dir = Path(cache_value).resolve()
    if not cache_dir.is_relative_to(Path(data_root).resolve()):
        raise SystemExit(f"HF_HUB_CACHE must be below OV_PROBE_DATA_ROOT: {cache_dir}")

    summary = run_context_conditioning_experiment(
        sentences_path=args.sentences,
        targets_path=args.targets,
        baseline_summary_path=args.baseline_summary,
        output_dir=args.output_dir,
        n_sentences=args.n_sentences,
        min_source_support=args.min_source_support,
        threads=args.threads,
        bootstrap_draws=args.bootstrap_draws,
        permutation_draws=args.permutation_draws,
        cache_dir=cache_dir,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
