"""Test whether an attention-selected source token improves OV token dictionaries.

This experiment joins the existing signed GPT-2 OV token targets to argmax
attention sources from the same pinned model.  It compares sentence-cross-fit
global (G), position-slot (P), and source-token-conditioned (C) dictionaries.
The primary statistic is signed-stability(C) - signed-stability(P).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SEED = 20260810
N_SENTENCES = 100
N_LAYERS = 12
N_HEADS = 12
N_SLOTS = 2
TOP_K = 10
N_FOLDS = 5
MIN_SOURCE_SUPPORT = 5
VOCAB_SIZE = 50257
NULL_CHECKPOINT_EVERY = 25
ATTENTION_CHECKPOINT_EVERY_SENTENCES = 10
BROAD_MIN_COVERAGE = 0.20
BROAD_MIN_EFFECT = 0.01
BROAD_MAX_HOLM_P = 0.05
ATTENTION_PROTOCOL_VERSION = 2
NULL_PROTOCOL_VERSION = 2
ATTENTION_MAX_LENGTH = 128
ATTENTION_DTYPE = "torch.float32"
ATTENTION_IMPLEMENTATION = "eager"
QUERY_PROTOCOL = (
    "two interior positions: floor((slot+1)*(seq_len-1)/3), slot in {0,1}"
)


@dataclass(frozen=True)
class Dictionary:
    promote_ids: tuple[int, ...]
    suppress_ids: tuple[int, ...]
    promote_set: frozenset[int] = field(init=False, repr=False)
    suppress_set: frozenset[int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "promote_set", frozenset(self.promote_ids))
        object.__setattr__(self, "suppress_set", frozenset(self.suppress_ids))


CONDITIONS = {
    "attention_source": "attention_source_token_id",
    "query_token": "query_token_id",
    "wrong_head_source": "wrong_head_source_token_id",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    _write_csv(temporary, rows)
    os.replace(temporary, path)


def _atomic_null_checkpoint(
    path: Path,
    *,
    null_by_head: np.ndarray,
    completed_draws: int,
    generator_state: dict[str, Any],
    fingerprint: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            null_by_head=null_by_head,
            completed_draws=np.asarray(completed_draws, dtype=np.int64),
            generator_state_json=np.asarray(json.dumps(generator_state)),
            fingerprint=np.asarray(fingerprint),
        )
    os.replace(temporary, path)


def _holm_adjust(p_values: dict[Any, float]) -> dict[Any, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[Any, float] = {}
    running_max = 0.0
    for rank, (layer, p_value) in enumerate(ordered):
        candidate = min(1.0, (len(ordered) - rank) * p_value)
        running_max = max(running_max, candidate)
        adjusted[layer] = running_max
    return adjusted


def _bootstrap_interval(
    sentence_values: np.ndarray,
    *,
    generator: np.random.Generator,
    draws: int,
) -> tuple[float, float]:
    indices = generator.integers(
        0, len(sentence_values), size=(draws, len(sentence_values))
    )
    means = sentence_values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _query_positions(seq_len: int) -> tuple[int, int]:
    available = seq_len - 1
    if available < N_SLOTS:
        raise ValueError(f"sequence length {seq_len} has fewer than two targets")
    return tuple(
        ((slot + 1) * available) // (N_SLOTS + 1) for slot in range(N_SLOTS)
    )  # type: ignore[return-value]


def _read_and_validate_targets(path: Path) -> list[dict[str, Any]]:
    required = {
        "sentence_index",
        "position_slot",
        "query_token_index",
        "layer",
        "head",
        "promote_token_ids",
        "suppress_token_ids",
    }
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int, int]] = set()
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on target line {line_number}") from exc
            missing = required - row.keys()
            if missing:
                raise ValueError(f"target line {line_number} lacks {sorted(missing)}")
            integer_fields = (
                "sentence_index",
                "position_slot",
                "query_token_index",
                "layer",
                "head",
            )
            if any(type(row[field]) is not int for field in integer_fields):
                raise ValueError(f"non-integer key on target line {line_number}")
            key = (
                row["sentence_index"],
                row["position_slot"],
                row["layer"],
                row["head"],
            )
            if key in seen:
                raise ValueError(f"duplicate target key {key}")
            seen.add(key)
            if not (
                0 <= key[0] < N_SENTENCES
                and 0 <= key[1] < N_SLOTS
                and 0 <= key[2] < N_LAYERS
                and 0 <= key[3] < N_HEADS
                and row["query_token_index"] >= 0
            ):
                raise ValueError(f"out-of-range target key {key}")
            for field in ("promote_token_ids", "suppress_token_ids"):
                values = row[field]
                if (
                    not isinstance(values, list)
                    or len(values) != TOP_K
                    or len(set(values)) != TOP_K
                    or any(type(value) is not int for value in values)
                    or any(not 0 <= value < VOCAB_SIZE for value in values)
                ):
                    raise ValueError(
                        f"invalid {field} on target line {line_number}"
                    )
                row[field] = tuple(values)
            if set(row["promote_token_ids"]) & set(row["suppress_token_ids"]):
                raise ValueError(f"signed target sets overlap on line {line_number}")
            row["_promote_set"] = frozenset(row["promote_token_ids"])
            row["_suppress_set"] = frozenset(row["suppress_token_ids"])
            rows.append(row)

    expected_count = N_SENTENCES * N_SLOTS * N_LAYERS * N_HEADS
    if len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} targets, found {len(rows)}")
    expected = {
        (sentence, slot, layer, head)
        for sentence in range(N_SENTENCES)
        for slot in range(N_SLOTS)
        for layer in range(N_LAYERS)
        for head in range(N_HEADS)
    }
    if seen != expected:
        missing = sorted(expected - seen)
        raise ValueError(f"target Cartesian product is incomplete: {missing[:3]}")
    return sorted(
        rows,
        key=lambda row: (
            row["sentence_index"],
            row["position_slot"],
            row["layer"],
            row["head"],
        ),
    )


def _validate_source_summary(
    path: Path, *, corpus_sha256: str, target_count: int
) -> dict[str, Any]:
    summary = json.loads(path.read_text())
    expected = {
        "model.id": (summary["model"]["id"], MODEL_ID),
        "model.revision": (summary["model"]["revision"], MODEL_REVISION),
        "model.n_layers": (summary["model"]["n_layers"], N_LAYERS),
        "model.n_heads": (summary["model"]["n_heads"], N_HEADS),
        "corpus.sha256": (summary["corpus"]["sha256"], corpus_sha256),
        "corpus.positions_per_sentence": (
            summary["corpus"]["positions_per_sentence"],
            N_SLOTS,
        ),
        "corpus.position_strategy": (
            summary["corpus"]["position_strategy"],
            "interior",
        ),
        "counts.sentences": (summary["counts"]["sentences"], N_SENTENCES),
        "counts.observations": (summary["counts"]["observations"], target_count),
    }
    mismatches = [
        f"{name}: {actual!r} != {wanted!r}"
        for name, (actual, wanted) in expected.items()
        if actual != wanted
    ]
    if mismatches:
        raise ValueError("source summary mismatch: " + "; ".join(mismatches))
    if summary["corpus"]["selected_sentence_indices"] != list(range(N_SENTENCES)):
        raise ValueError("source summary did not select corpus sentences 0..99")
    return summary


def _experiment_fingerprint(
    *,
    targets_sha256: str,
    source_summary_sha256: str,
    corpus_sha256: str,
    fold_sentences: list[list[int]],
    device: str,
) -> str:
    value = {
        "attention_protocol_version": ATTENTION_PROTOCOL_VERSION,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "seed": SEED,
        "targets_sha256": targets_sha256,
        "source_summary_sha256": source_summary_sha256,
        "corpus_sha256": corpus_sha256,
        "sentences": N_SENTENCES,
        "layers": N_LAYERS,
        "heads": N_HEADS,
        "slots": N_SLOTS,
        "top_k": TOP_K,
        "folds": N_FOLDS,
        "fold_test_sentence_indices": fold_sentences,
        "minimum_source_support": MIN_SOURCE_SUPPORT,
        "attention": {
            "device": device,
            "dtype": ATTENTION_DTYPE,
            "implementation": ATTENTION_IMPLEMENTATION,
            "query_protocol": QUERY_PROTOCOL,
            "tokenizer_truncation": True,
            "tokenizer_max_length": ATTENTION_MAX_LENGTH,
            "argmax_tie_break": "lowest source position",
            "use_cache": False,
        },
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _load_attention_checkpoint(
    *,
    metadata_path: Path,
    manifest_path: Path,
    fingerprint: str,
) -> tuple[list[dict[str, Any]], int]:
    if not metadata_path.exists() and not manifest_path.exists():
        return [], 0
    if not manifest_path.exists():
        raise RuntimeError("attention checkpoint is incomplete")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("fingerprint") != fingerprint:
        raise RuntimeError("attention checkpoint fingerprint mismatch")
    if not metadata_path.exists():
        return [], 0
    records = [json.loads(line) for line in metadata_path.read_text().splitlines()]
    per_sentence = N_SLOTS * N_LAYERS * N_HEADS
    if len(records) % per_sentence:
        raise RuntimeError("attention checkpoint ends inside a sentence")
    completed = len(records) // per_sentence
    if completed > N_SENTENCES:
        raise RuntimeError("attention checkpoint has too many sentences")
    expected_keys = {
        (sentence, slot, layer, head)
        for sentence in range(completed)
        for slot in range(N_SLOTS)
        for layer in range(N_LAYERS)
        for head in range(N_HEADS)
    }
    actual_keys = {
        (
            record["sentence_index"],
            record["position_slot"],
            record["layer"],
            record["head"],
        )
        for record in records
    }
    if actual_keys != expected_keys or len(actual_keys) != len(records):
        raise RuntimeError("attention checkpoint is not a complete sentence prefix")
    return records, completed


def _attach_attention_records(
    rows: list[dict[str, Any]], records: list[dict[str, Any]]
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
    fields = (
        "query_token_id",
        "attention_source_token_id",
        "attention_source_position",
        "attention_argmax_mass",
        "attention_source_is_self",
    )
    for record in records:
        key = (
            record["sentence_index"],
            record["position_slot"],
            record["layer"],
            record["head"],
        )
        if key not in row_by_key:
            raise RuntimeError(f"unknown attention checkpoint key {key}")
        row = row_by_key[key]
        if row["query_token_index"] != record["query_token_index"]:
            raise RuntimeError(f"attention query index mismatch for {key}")
        for field in fields:
            row[field] = record[field]


def _add_wrong_head_control(rows: list[dict[str, Any]]) -> None:
    source_by_key = {
        (
            row["sentence_index"],
            row["position_slot"],
            row["layer"],
            row["head"],
        ): row["attention_source_token_id"]
        for row in rows
    }
    for row in rows:
        wrong_head = (row["head"] + 1) % N_HEADS
        row["wrong_head"] = wrong_head
        row["wrong_head_source_token_id"] = source_by_key[
            (
                row["sentence_index"],
                row["position_slot"],
                row["layer"],
                wrong_head,
            )
        ]


def _ranked_ids(rows: list[dict[str, Any]], field: str) -> list[int]:
    counts = Counter(token for row in rows for token in row[field])
    return [
        token
        for token, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def _fit_dictionary(
    rows: list[dict[str, Any]], *, fallback: Dictionary | None = None
) -> tuple[Dictionary, tuple[int, int]]:
    selected: list[tuple[int, ...]] = []
    backfill_counts: list[int] = []
    for sign_index, field in enumerate(("promote_token_ids", "suppress_token_ids")):
        ranked = _ranked_ids(rows, field)[:TOP_K]
        before = len(ranked)
        if fallback is not None and len(ranked) < TOP_K:
            fallback_ids = (
                fallback.promote_ids
                if sign_index == 0
                else fallback.suppress_ids
            )
            for token in fallback_ids:
                if token not in ranked:
                    ranked.append(token)
                if len(ranked) >= TOP_K:
                    break
        if len(ranked) != TOP_K:
            raise ValueError(f"could not fit a {TOP_K}-token {field} dictionary")
        selected.append(tuple(ranked))
        backfill_counts.append(TOP_K - before)
    return Dictionary(selected[0], selected[1]), (
        backfill_counts[0],
        backfill_counts[1],
    )


def _signed_stability(row: dict[str, Any], dictionary: Dictionary) -> float:
    promote = row["_promote_set"]
    suppress = row["_suppress_set"]
    consistent = len(promote & dictionary.promote_set) + len(
        suppress & dictionary.suppress_set
    )
    flipped = len(promote & dictionary.suppress_set) + len(
        suppress & dictionary.promote_set
    )
    return (consistent - flipped) / (2 * TOP_K)


def _folds() -> tuple[list[list[int]], dict[int, int]]:
    permutation = np.random.default_rng(SEED).permutation(N_SENTENCES)
    fold_sentences = [
        sorted(int(value) for value in chunk)
        for chunk in np.array_split(permutation, N_FOLDS)
    ]
    fold_by_sentence = {
        sentence: fold
        for fold, sentences in enumerate(fold_sentences)
        for sentence in sentences
    }
    return fold_sentences, fold_by_sentence


def _fit_base_dictionaries(
    train_rows: list[dict[str, Any]],
) -> tuple[
    dict[tuple[int, int], Dictionary],
    dict[tuple[int, int, int], Dictionary],
]:
    global_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    slot_groups: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        global_groups[(row["layer"], row["head"])].append(row)
        slot_key = (row["layer"], row["head"], row["position_slot"])
        slot_groups[slot_key].append(row)

    global_dictionaries = {
        key: _fit_dictionary(group)[0] for key, group in global_groups.items()
    }
    slot_dictionaries = {
        key: _fit_dictionary(group)[0] for key, group in slot_groups.items()
    }
    return global_dictionaries, slot_dictionaries


def _fit_conditionals(
    train_rows: list[dict[str, Any]],
    *,
    slot_dictionaries: dict[tuple[int, int, int], Dictionary],
    condition_field: str,
) -> dict[tuple[int, int, int, int], tuple[Dictionary, int, int, int]]:
    source_groups: dict[
        tuple[int, int, int, int], list[dict[str, Any]]
    ] = defaultdict(list)
    for row in train_rows:
        slot_key = (row["layer"], row["head"], row["position_slot"])
        source_groups[slot_key + (row[condition_field],)].append(row)

    conditional_dictionaries = {}
    for key, group in source_groups.items():
        support = len({row["sentence_index"] for row in group})
        if support < MIN_SOURCE_SUPPORT:
            continue
        dictionary, backfill = _fit_dictionary(
            group, fallback=slot_dictionaries[key[:3]]
        )
        conditional_dictionaries[key] = (
            dictionary,
            support,
            backfill[0],
            backfill[1],
        )
    return conditional_dictionaries


def _observed_crossfit(
    rows: list[dict[str, Any]], fold_by_sentence: dict[int, int]
) -> tuple[
    list[dict[str, Any]],
    dict[int, dict[tuple[int, int, int], Dictionary]],
]:
    metadata: list[dict[str, Any]] = []
    slot_by_fold: dict[int, dict[tuple[int, int, int], Dictionary]] = {}
    for fold in range(N_FOLDS):
        train_rows = [
            row
            for row in rows
            if fold_by_sentence[row["sentence_index"]] != fold
        ]
        test_rows = [
            row
            for row in rows
            if fold_by_sentence[row["sentence_index"]] == fold
        ]
        global_dictionaries, slot_dictionaries = _fit_base_dictionaries(train_rows)
        conditionals = {
            name: _fit_conditionals(
                train_rows,
                slot_dictionaries=slot_dictionaries,
                condition_field=field,
            )
            for name, field in CONDITIONS.items()
        }
        slot_by_fold[fold] = slot_dictionaries
        for row in test_rows:
            global_key = (row["layer"], row["head"])
            slot_key = global_key + (row["position_slot"],)
            global_score = _signed_stability(row, global_dictionaries[global_key])
            slot_score = _signed_stability(row, slot_dictionaries[slot_key])
            result: dict[str, Any] = {
                "sentence_index": row["sentence_index"],
                "fold": fold,
                "position_slot": row["position_slot"],
                "query_token_index": row["query_token_index"],
                "query_token_id": row["query_token_id"],
                "layer": row["layer"],
                "head": row["head"],
                "attention_source_token_id": row["attention_source_token_id"],
                "attention_source_position": row["attention_source_position"],
                "attention_argmax_mass": row["attention_argmax_mass"],
                "attention_source_is_self": row["attention_source_is_self"],
                "wrong_head": row["wrong_head"],
                "wrong_head_source_token_id": row[
                    "wrong_head_source_token_id"
                ],
                "g_signed_stability": global_score,
                "p_signed_stability": slot_score,
                "p_minus_g_signed_stability": slot_score - global_score,
            }
            for name, field in CONDITIONS.items():
                condition_key = slot_key + (row[field],)
                conditional_fit = conditionals[name].get(condition_key)
                if conditional_fit is None:
                    conditional_dictionary = slot_dictionaries[slot_key]
                    support = 0
                    supported = False
                    promote_backfill = suppress_backfill = 0
                else:
                    (
                        conditional_dictionary,
                        support,
                        promote_backfill,
                        suppress_backfill,
                    ) = conditional_fit
                    supported = True
                conditional_score = _signed_stability(row, conditional_dictionary)
                if name == "attention_source":
                    result.update(
                        {
                            "conditional_supported": supported,
                            "conditional_training_sentence_support": support,
                            "conditional_promote_backfill_count": promote_backfill,
                            "conditional_suppress_backfill_count": suppress_backfill,
                            "c_signed_stability": conditional_score,
                            "c_minus_p_signed_stability": conditional_score
                            - slot_score,
                            "c_minus_g_signed_stability": conditional_score
                            - global_score,
                        }
                    )
                else:
                    result.update(
                        {
                            f"{name}_conditional_supported": supported,
                            f"{name}_conditional_training_sentence_support": support,
                            f"{name}_conditional_promote_backfill_count": promote_backfill,
                            f"{name}_conditional_suppress_backfill_count": suppress_backfill,
                            f"{name}_c_signed_stability": conditional_score,
                            f"{name}_minus_p_signed_stability": conditional_score
                            - slot_score,
                        }
                    )
            result["c_minus_query_token_control_signed_stability"] = (
                result["c_minus_p_signed_stability"]
                - result["query_token_minus_p_signed_stability"]
            )
            result["c_minus_wrong_head_source_control_signed_stability"] = (
                result["c_minus_p_signed_stability"]
                - result["wrong_head_source_minus_p_signed_stability"]
            )
            metadata.append(result)
    return sorted(
        metadata,
        key=lambda row: (
            row["sentence_index"],
            row["position_slot"],
            row["layer"],
            row["head"],
        ),
    ), slot_by_fold


def _prepared_strata(
    rows: list[dict[str, Any]],
    fold_by_sentence: dict[int, int],
    slot_by_fold: dict[int, dict[tuple[int, int, int], Dictionary]],
) -> dict[int, dict[tuple[int, int, int], tuple[Any, ...]]]:
    prepared = {}
    for fold in range(N_FOLDS):
        train: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
        test: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            key = (row["layer"], row["head"], row["position_slot"])
            destination = (
                test
                if fold_by_sentence[row["sentence_index"]] == fold
                else train
            )
            destination[key].append(row)
        fold_prepared = {}
        for key in sorted(train):
            sorted_train = sorted(
                train[key], key=lambda row: row["sentence_index"]
            )
            sorted_test = sorted(test[key], key=lambda row: row["sentence_index"])
            fold_prepared[key] = (
                sorted_train,
                sorted_test,
                [
                    _signed_stability(row, slot_by_fold[fold][key])
                    for row in sorted_test
                ],
                np.asarray(
                    [row["sentence_index"] for row in sorted_train],
                    dtype=np.int64,
                ),
                np.asarray(
                    [row["sentence_index"] for row in sorted_test],
                    dtype=np.int64,
                ),
            )
        prepared[fold] = fold_prepared
    return prepared


def _permutation_null(
    rows: list[dict[str, Any]],
    *,
    fold_by_sentence: dict[int, int],
    slot_by_fold: dict[int, dict[tuple[int, int, int], Dictionary]],
    draws: int,
    checkpoint_path: Path,
    fingerprint: str,
) -> np.ndarray:
    prepared = _prepared_strata(rows, fold_by_sentence, slot_by_fold)
    source_tokens = np.full(
        (N_SENTENCES, N_SLOTS, N_LAYERS, N_HEADS),
        -1,
        dtype=np.int64,
    )
    for row in rows:
        source_tokens[
            row["sentence_index"],
            row["position_slot"],
            row["layer"],
            row["head"],
        ] = row["attention_source_token_id"]
    if np.any(source_tokens < 0):
        raise RuntimeError("source-token tensor is incomplete")
    generator = np.random.default_rng(SEED + 202)
    null_by_head = np.full(
        (draws, N_LAYERS, N_HEADS), np.nan, dtype=np.float64
    )
    completed_draws = 0
    if checkpoint_path.exists():
        with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
            checkpoint_fingerprint = str(checkpoint["fingerprint"].item())
            if checkpoint_fingerprint != fingerprint:
                raise RuntimeError("permutation checkpoint fingerprint mismatch")
            restored = checkpoint["null_by_head"]
            if restored.shape != null_by_head.shape:
                raise RuntimeError(
                    "permutation checkpoint shape mismatch: "
                    f"{restored.shape} != {null_by_head.shape}"
                )
            null_by_head[...] = restored
            completed_draws = int(checkpoint["completed_draws"].item())
            generator.bit_generator.state = json.loads(
                str(checkpoint["generator_state_json"].item())
            )
        if not 0 <= completed_draws <= draws:
            raise RuntimeError("invalid completed draw count in null checkpoint")
        if not np.isfinite(null_by_head[:completed_draws]).all():
            raise RuntimeError("completed permutation checkpoint contains nonfinite values")

    for draw in range(completed_draws, draws):
        donor_sentences = np.stack(
            [generator.permutation(N_SENTENCES) for _ in range(N_SLOTS)]
        )
        permuted_sources = np.empty_like(source_tokens)
        for slot in range(N_SLOTS):
            permuted_sources[:, slot] = source_tokens[
                donor_sentences[slot], slot
            ]
        head_sums = np.zeros((N_LAYERS, N_HEADS), dtype=np.float64)
        head_counts = np.zeros((N_LAYERS, N_HEADS), dtype=np.int64)
        for fold in range(N_FOLDS):
            for slot_key, (
                train_rows,
                test_rows,
                test_slot_scores,
                train_sentence_indices,
                test_sentence_indices,
            ) in prepared[fold].items():
                layer, head, slot = slot_key
                slot_dictionary = slot_by_fold[fold][slot_key]
                shuffled_train_sources = permuted_sources[
                    train_sentence_indices, slot, layer, head
                ]
                shuffled_test_sources = permuted_sources[
                    test_sentence_indices, slot, layer, head
                ]
                source_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for row, source_id in zip(
                    train_rows, shuffled_train_sources, strict=True
                ):
                    source = int(source_id)
                    source_groups[source].append(row)
                conditional = {
                    source: _fit_dictionary(group, fallback=slot_dictionary)[0]
                    for source, group in source_groups.items()
                    if len(group) >= MIN_SOURCE_SUPPORT
                }
                for row, source_id, slot_score in zip(
                    test_rows,
                    shuffled_test_sources,
                    test_slot_scores,
                    strict=True,
                ):
                    dictionary = conditional.get(int(source_id), slot_dictionary)
                    head_sums[layer, head] += (
                        _signed_stability(row, dictionary) - slot_score
                    )
                    head_counts[layer, head] += 1
        expected_per_head = N_SENTENCES * N_SLOTS
        if np.any(head_counts != expected_per_head):
            raise RuntimeError(
                f"permutation draw {draw} has invalid head counts"
            )
        null_by_head[draw] = head_sums / head_counts
        completed = draw + 1
        if completed % NULL_CHECKPOINT_EVERY == 0 or completed == draws:
            _atomic_null_checkpoint(
                checkpoint_path,
                null_by_head=null_by_head,
                completed_draws=completed,
                generator_state=generator.bit_generator.state,
                fingerprint=fingerprint,
            )
        if completed % 100 == 0 or completed == draws:
            print(f"completed permutation {draw + 1}/{draws}", file=sys.stderr)
    return null_by_head


def _sentence_values(
    rows: list[dict[str, Any]], *, field: str
) -> np.ndarray:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["sentence_index"]].append(row[field])
    if set(grouped) != set(range(N_SENTENCES)):
        raise RuntimeError("aggregate is missing one or more sentence clusters")
    return np.asarray(
        [float(np.mean(grouped[sentence])) for sentence in range(N_SENTENCES)]
    )


def _aggregate_results(
    metadata: list[dict[str, Any]],
    *,
    null_by_head: np.ndarray,
    bootstrap_draws: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[tuple[int, int]],
    list[int],
]:
    if null_by_head.ndim != 3 or null_by_head.shape[1:] != (
        N_LAYERS,
        N_HEADS,
    ):
        raise ValueError(
            "null_by_head must have shape [draw, layer, head]; got "
            f"{null_by_head.shape}"
        )
    bootstrap_generator = np.random.default_rng(SEED + 101)
    per_head = []
    head_raw_p_values: dict[tuple[int, int], float] = {}
    for layer in range(N_LAYERS):
        for head in range(N_HEADS):
            selected = [
                row
                for row in metadata
                if row["layer"] == layer and row["head"] == head
            ]
            sentence_values = _sentence_values(
                selected, field="c_minus_p_signed_stability"
            )
            ci_low, ci_high = _bootstrap_interval(
                sentence_values,
                generator=bootstrap_generator,
                draws=bootstrap_draws,
            )
            observed = float(sentence_values.mean())
            p_value = float(
                (
                    np.count_nonzero(null_by_head[:, layer, head] >= observed)
                    + 1
                )
                / (len(null_by_head) + 1)
            )
            head_raw_p_values[(layer, head)] = p_value
            result = {
                "layer": layer,
                "head": head,
                "n_observations": len(selected),
                "mean_g_signed_stability": float(
                    np.mean([row["g_signed_stability"] for row in selected])
                ),
                "mean_p_signed_stability": float(
                    np.mean([row["p_signed_stability"] for row in selected])
                ),
                "mean_c_signed_stability": float(
                    np.mean([row["c_signed_stability"] for row in selected])
                ),
                "mean_p_minus_g_signed_stability": float(
                    np.mean(
                        [row["p_minus_g_signed_stability"] for row in selected]
                    )
                ),
                "mean_c_minus_p_signed_stability": observed,
                "mean_c_minus_g_signed_stability": float(
                    np.mean(
                        [row["c_minus_g_signed_stability"] for row in selected]
                    )
                ),
                "c_minus_p_sentence_bootstrap_ci_low": ci_low,
                "c_minus_p_sentence_bootstrap_ci_high": ci_high,
                "conditional_supported_fraction": float(
                    np.mean([row["conditional_supported"] for row in selected])
                ),
                "attention_source_self_fraction": float(
                    np.mean([row["attention_source_is_self"] for row in selected])
                ),
                "mean_attention_argmax_mass": float(
                    np.mean([row["attention_argmax_mass"] for row in selected])
                ),
                "permutation_null_mean_c_minus_p": float(
                    null_by_head[:, layer, head].mean()
                ),
                "c_minus_p_permutation_p_raw": p_value,
            }
            for control in ("query_token", "wrong_head_source"):
                control_values = _sentence_values(
                    selected, field=f"{control}_minus_p_signed_stability"
                )
                control_low, control_high = _bootstrap_interval(
                    control_values,
                    generator=bootstrap_generator,
                    draws=bootstrap_draws,
                )
                result[f"mean_{control}_minus_p_signed_stability"] = float(
                    control_values.mean()
                )
                result[
                    f"{control}_minus_p_sentence_bootstrap_ci_low"
                ] = control_low
                result[
                    f"{control}_minus_p_sentence_bootstrap_ci_high"
                ] = control_high
                result[f"{control}_conditional_supported_fraction"] = float(
                    np.mean(
                        [
                            row[f"{control}_conditional_supported"]
                            for row in selected
                        ]
                    )
                )
                contrast_values = _sentence_values(
                    selected,
                    field=f"c_minus_{control}_control_signed_stability",
                )
                contrast_low, contrast_high = _bootstrap_interval(
                    contrast_values,
                    generator=bootstrap_generator,
                    draws=bootstrap_draws,
                )
                result[f"mean_c_minus_{control}_control_signed_stability"] = (
                    float(contrast_values.mean())
                )
                result[
                    f"c_minus_{control}_control_sentence_bootstrap_ci_low"
                ] = contrast_low
                result[
                    f"c_minus_{control}_control_sentence_bootstrap_ci_high"
                ] = contrast_high
            per_head.append(result)

    adjusted_head_p_values_modelwide = _holm_adjust(head_raw_p_values)
    adjusted_head_p_values_within_layer = {}
    for layer in range(N_LAYERS):
        within_layer = {
            head: head_raw_p_values[(layer, head)] for head in range(N_HEADS)
        }
        for head, adjusted in _holm_adjust(within_layer).items():
            adjusted_head_p_values_within_layer[(layer, head)] = adjusted
    broad_success_heads = []
    for row in per_head:
        key = (row["layer"], row["head"])
        row["c_minus_p_permutation_p_holm_12_heads_within_layer"] = (
            adjusted_head_p_values_within_layer[key]
        )
        row["c_minus_p_permutation_p_holm_144_heads_modelwide"] = (
            adjusted_head_p_values_modelwide[key]
        )
        success = bool(
            row["conditional_supported_fraction"] >= BROAD_MIN_COVERAGE
            and row["mean_c_minus_p_signed_stability"] >= BROAD_MIN_EFFECT
            and row["c_minus_p_sentence_bootstrap_ci_low"] > 0
            and row[
                "c_minus_query_token_control_sentence_bootstrap_ci_low"
            ]
            > 0
            and row[
                "c_minus_wrong_head_source_control_sentence_bootstrap_ci_low"
            ]
            > 0
            and row["c_minus_p_permutation_p_holm_144_heads_modelwide"]
            < BROAD_MAX_HOLM_P
        )
        row["broad_success"] = success
        if success:
            broad_success_heads.append(key)

    layer_null = null_by_head.mean(axis=2)
    per_layer = []
    raw_p_values: dict[int, float] = {}
    for layer in range(N_LAYERS):
        selected = [row for row in metadata if row["layer"] == layer]
        sentence_values = _sentence_values(
            selected, field="c_minus_p_signed_stability"
        )
        observed = float(sentence_values.mean())
        ci_low, ci_high = _bootstrap_interval(
            sentence_values,
            generator=bootstrap_generator,
            draws=bootstrap_draws,
        )
        p_value = float(
            (np.count_nonzero(layer_null[:, layer] >= observed) + 1)
            / (len(layer_null) + 1)
        )
        raw_p_values[layer] = p_value
        result = {
                "layer": layer,
                "n_observations": len(selected),
                "mean_g_signed_stability": float(
                    np.mean([row["g_signed_stability"] for row in selected])
                ),
                "mean_p_signed_stability": float(
                    np.mean([row["p_signed_stability"] for row in selected])
                ),
                "mean_c_signed_stability": float(
                    np.mean([row["c_signed_stability"] for row in selected])
                ),
                "mean_p_minus_g_signed_stability": float(
                    np.mean(
                        [row["p_minus_g_signed_stability"] for row in selected]
                    )
                ),
                "mean_c_minus_p_signed_stability": observed,
                "mean_c_minus_g_signed_stability": float(
                    np.mean(
                        [row["c_minus_g_signed_stability"] for row in selected]
                    )
                ),
                "c_minus_p_sentence_bootstrap_ci_low": ci_low,
                "c_minus_p_sentence_bootstrap_ci_high": ci_high,
                "conditional_supported_fraction": float(
                    np.mean([row["conditional_supported"] for row in selected])
                ),
                "attention_source_self_fraction": float(
                    np.mean([row["attention_source_is_self"] for row in selected])
                ),
                "mean_attention_argmax_mass": float(
                    np.mean([row["attention_argmax_mass"] for row in selected])
                ),
                "permutation_null_mean_c_minus_p": float(
                    layer_null[:, layer].mean()
                ),
                "c_minus_p_permutation_p_raw": p_value,
            }
        for control in ("query_token", "wrong_head_source"):
            control_values = _sentence_values(
                selected, field=f"{control}_minus_p_signed_stability"
            )
            control_low, control_high = _bootstrap_interval(
                control_values,
                generator=bootstrap_generator,
                draws=bootstrap_draws,
            )
            result[f"mean_{control}_minus_p_signed_stability"] = float(
                control_values.mean()
            )
            result[f"{control}_minus_p_sentence_bootstrap_ci_low"] = control_low
            result[f"{control}_minus_p_sentence_bootstrap_ci_high"] = control_high
            result[f"{control}_conditional_supported_fraction"] = float(
                np.mean(
                    [
                        row[f"{control}_conditional_supported"]
                        for row in selected
                    ]
                )
            )
            contrast_values = _sentence_values(
                selected,
                field=f"c_minus_{control}_control_signed_stability",
            )
            contrast_low, contrast_high = _bootstrap_interval(
                contrast_values,
                generator=bootstrap_generator,
                draws=bootstrap_draws,
            )
            result[f"mean_c_minus_{control}_control_signed_stability"] = float(
                contrast_values.mean()
            )
            result[
                f"c_minus_{control}_control_sentence_bootstrap_ci_low"
            ] = contrast_low
            result[
                f"c_minus_{control}_control_sentence_bootstrap_ci_high"
            ] = contrast_high
        per_layer.append(result)
    adjusted = _holm_adjust(raw_p_values)
    broad_success_layers = []
    for row in per_layer:
        layer = row["layer"]
        row["c_minus_p_permutation_p_holm"] = adjusted[layer]
        success = bool(
            row["conditional_supported_fraction"] >= BROAD_MIN_COVERAGE
            and row["mean_c_minus_p_signed_stability"] >= BROAD_MIN_EFFECT
            and row["c_minus_p_sentence_bootstrap_ci_low"] > 0
            and row[
                "c_minus_query_token_control_sentence_bootstrap_ci_low"
            ]
            > 0
            and row[
                "c_minus_wrong_head_source_control_sentence_bootstrap_ci_low"
            ]
            > 0
            and adjusted[layer] < BROAD_MAX_HOLM_P
        )
        row["broad_success"] = success
        if success:
            broad_success_layers.append(layer)
    return per_head, per_layer, broad_success_heads, broad_success_layers


def run_source_key_crossfit(
    *,
    targets_path: Path,
    sentences_path: Path,
    output_dir: Path,
    cache_dir: Path,
    threads: int,
    bootstrap_draws: int,
    permutation_draws: int,
    device: str,
    local_files_only: bool,
) -> dict[str, Any]:
    start_time = time.monotonic()
    if threads <= 0 or bootstrap_draws <= 0 or permutation_draws <= 0:
        raise ValueError("threads and draw counts must be positive")
    if device not in {"cpu", "cuda"}:
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    raw_sentences = sentences_path.read_bytes()
    sentences = json.loads(raw_sentences)
    if (
        not isinstance(sentences, list)
        or len(sentences) < N_SENTENCES
        or not all(isinstance(sentence, str) for sentence in sentences)
    ):
        raise ValueError("sentence corpus must contain at least 100 strings")
    corpus_sha256 = hashlib.sha256(raw_sentences).hexdigest()
    rows = _read_and_validate_targets(targets_path)
    source_summary_path = targets_path.parent / "summary.json"
    source_summary = _validate_source_summary(
        source_summary_path,
        corpus_sha256=corpus_sha256,
        target_count=len(rows),
    )
    targets_sha256 = _sha256(targets_path)
    source_summary_sha256 = _sha256(source_summary_path)
    fold_sentences, fold_by_sentence = _folds()
    fingerprint = _experiment_fingerprint(
        targets_sha256=targets_sha256,
        source_summary_sha256=source_summary_sha256,
        corpus_sha256=corpus_sha256,
        fold_sentences=fold_sentences,
        device=device,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    attention_path = output_dir / "attention_metadata.jsonl"
    attention_manifest_path = output_dir / "attention_metadata_manifest.json"
    attention_records, completed_sentences = _load_attention_checkpoint(
        metadata_path=attention_path,
        manifest_path=attention_manifest_path,
        fingerprint=fingerprint,
    )
    _atomic_json(
        attention_manifest_path,
        {
            "schema_version": 2,
            "attention_protocol_version": ATTENTION_PROTOCOL_VERSION,
            "fingerprint": fingerprint,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "checkpoint_unit": "complete sentence prefix",
            "records_per_sentence": N_SLOTS * N_LAYERS * N_HEADS,
        },
    )
    row_by_key = {
        (
            row["sentence_index"],
            row["position_slot"],
            row["layer"],
            row["head"],
        ): row
        for row in rows
    }
    if completed_sentences < N_SENTENCES:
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
        ).to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if type(model).__name__ != "GPT2LMHeadModel":
            raise TypeError(
                f"expected GPT2LMHeadModel, got {type(model).__name__}"
            )
        if next(model.parameters()).device.type != device:
            raise RuntimeError("model did not move to the requested device")
        if (
            model.config.n_layer != N_LAYERS
            or model.config.n_head != N_HEADS
            or model.config.vocab_size != VOCAB_SIZE
            or len(tokenizer) != VOCAB_SIZE
        ):
            raise ValueError("loaded model/tokenizer do not match pinned GPT-2-small")

        with torch.inference_mode():
            for sentence_index in range(completed_sentences, N_SENTENCES):
                sentence = sentences[sentence_index]
                encoded = tokenizer(
                    sentence,
                    return_tensors="pt",
                    truncation=True,
                    max_length=ATTENTION_MAX_LENGTH,
                )
                input_ids = encoded.input_ids.to(device)
                query_positions = _query_positions(input_ids.shape[1])
                outputs = model.transformer(
                    input_ids=input_ids,
                    output_attentions=True,
                    use_cache=False,
                    return_dict=True,
                )
                if outputs.attentions is None or len(outputs.attentions) != N_LAYERS:
                    raise RuntimeError(
                        "pinned model did not return all attention tensors"
                    )
                for slot, query_position in enumerate(query_positions):
                    for layer, attention in enumerate(outputs.attentions):
                        query_attention = attention[0, :, query_position, :]
                        if query_attention.shape != (N_HEADS, input_ids.shape[1]):
                            raise RuntimeError(
                                "unexpected attention shape "
                                f"{tuple(query_attention.shape)}"
                            )
                        max_mass, source_positions = query_attention.max(dim=-1)
                        if not torch.isfinite(max_mass).all():
                            raise RuntimeError("non-finite attention argmax mass")
                        if bool((source_positions > query_position).any()):
                            raise RuntimeError(
                                "argmax source violated causal masking"
                            )
                        for head in range(N_HEADS):
                            row = row_by_key[(sentence_index, slot, layer, head)]
                            if row["query_token_index"] != query_position:
                                raise ValueError(
                                    "target/corpus query-position mismatch at "
                                    f"sentence={sentence_index}, slot={slot}"
                                )
                            source_position = int(source_positions[head])
                            attention_records.append(
                                {
                                    "sentence_index": sentence_index,
                                    "position_slot": slot,
                                    "query_token_index": query_position,
                                    "query_token_id": int(
                                        input_ids[0, query_position]
                                    ),
                                    "layer": layer,
                                    "head": head,
                                    "attention_source_token_id": int(
                                        input_ids[0, source_position]
                                    ),
                                    "attention_source_position": source_position,
                                    "attention_argmax_mass": float(max_mass[head]),
                                    "attention_source_is_self": (
                                        source_position == query_position
                                    ),
                                }
                            )
                completed = sentence_index + 1
                if (
                    completed % ATTENTION_CHECKPOINT_EVERY_SENTENCES == 0
                    or completed == N_SENTENCES
                ):
                    _atomic_jsonl(attention_path, attention_records)
        del model, tokenizer

    if len(attention_records) != len(rows):
        raise RuntimeError(
            f"attention metadata has {len(attention_records)} rows, "
            f"expected {len(rows)}"
        )
    attention_sha256 = _sha256(attention_path)
    _attach_attention_records(rows, attention_records)
    _add_wrong_head_control(rows)

    metadata, slot_by_fold = _observed_crossfit(rows, fold_by_sentence)
    null_path = output_dir / "permutation_null_by_head.npz"
    null_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "null_protocol_version": NULL_PROTOCOL_VERSION,
                "experiment_fingerprint": fingerprint,
                "completed_attention_jsonl_sha256": attention_sha256,
                "draws": permutation_draws,
                "seed": SEED + 202,
                "permutation_unit": "global donor sentence, independently per slot",
                "retained_shape": "draw,layer,head",
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    null_by_head = _permutation_null(
        rows,
        fold_by_sentence=fold_by_sentence,
        slot_by_fold=slot_by_fold,
        draws=permutation_draws,
        checkpoint_path=null_path,
        fingerprint=null_fingerprint,
    )
    (
        per_head,
        per_layer,
        broad_success_heads,
        broad_success_layers,
    ) = _aggregate_results(
        metadata,
        null_by_head=null_by_head,
        bootstrap_draws=bootstrap_draws,
    )

    per_head_path = output_dir / "per_head.csv"
    per_layer_path = output_dir / "per_layer.csv"
    metadata_path = output_dir / "metadata.jsonl"
    summary_path = output_dir / "summary.json"
    _atomic_csv(per_head_path, per_head)
    _atomic_csv(per_layer_path, per_layer)
    _atomic_jsonl(metadata_path, metadata)

    summary = {
        "schema_version": 2,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Exploratory unsupervised test of whether the argmax-attended source "
            "token improves a cross-fitted signed OV token dictionary."
        ),
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "class": "GPT2LMHeadModel",
            "n_layers": N_LAYERS,
            "n_heads": N_HEADS,
            "vocab_size": VOCAB_SIZE,
            "dtype": "torch.float32",
            "device": device,
        },
        "environment": {
            "torch_version": torch.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "cuda_available": torch.cuda.is_available(),
            "torch_threads": torch.get_num_threads(),
        },
        "inputs": {
            "targets_path": str(targets_path),
            "targets_sha256": targets_sha256,
            "source_summary_path": str(source_summary_path),
            "source_summary_sha256": source_summary_sha256,
            "source_summary_schema_version": source_summary["schema_version"],
            "sentences_path": str(sentences_path),
            "sentences_sha256": corpus_sha256,
            "completed_attention_jsonl_sha256": attention_sha256,
            "experiment_fingerprint": fingerprint,
            "null_fingerprint": null_fingerprint,
        },
        "method": {
            "source": (
                "lowest-position argmax of eager GPT-2 attention probability at "
                "the existing query token"
            ),
            "attention_protocol": {
                "version": ATTENTION_PROTOCOL_VERSION,
                "device": device,
                "dtype": ATTENTION_DTYPE,
                "implementation": ATTENTION_IMPLEMENTATION,
                "query": QUERY_PROTOCOL,
                "tokenizer_max_length": ATTENTION_MAX_LENGTH,
                "use_cache": False,
            },
            "fold_construction": (
                "numpy.default_rng(20260810).permutation(100), then array_split "
                "into five 20-sentence test folds"
            ),
            "groups": {
                "G": "(layer, head)",
                "P": "(layer, head, position_slot)",
                "C": "(layer, head, position_slot, attention_source_token_id)",
                "query_token_control": (
                    "(layer, head, position_slot, query_token_id)"
                ),
                "wrong_head_source_control": (
                    "(layer, head, position_slot, source_token_id from "
                    "head (head+1) mod 12)"
                ),
            },
            "dictionary_size_per_sign": TOP_K,
            "conditional_minimum_distinct_training_sentences": MIN_SOURCE_SUPPORT,
            "conditional_fallback": (
                "supported C dictionaries are backfilled per sign from P to ten; "
                "unsupported C keys equal P"
            ),
            "signed_stability": (
                "(consistent signed target overlap - flipped signed target overlap) / 20"
            ),
            "primary_metric": "C signed stability minus P signed stability",
            "bootstrap": {
                "draws": bootstrap_draws,
                "cluster_unit": "sentence",
                "interval": "percentile 95%",
                "generator": "numpy.default_rng(seed + 101)",
            },
            "permutation": {
                "protocol_version": NULL_PROTOCOL_VERSION,
                "draws": permutation_draws,
                "generator": "numpy.default_rng(seed + 202)",
                "null": (
                    "for each draw, make one global donor-sentence permutation per "
                    "position slot, assign every row the same-slot/layer/head source "
                    "from its donor exactly once, then refit every fold C dictionary "
                    "and rescore held-out rows; donor maps are shared across folds, "
                    "layers, and heads and source-invariant P is reused"
                ),
                "retained_shape": "[draw, layer, head]",
                "checkpoint_every_draws": NULL_CHECKPOINT_EVERY,
                "p_value": "one-sided empirical (count(null >= observed)+1)/(draws+1)",
                "multiple_comparison": (
                    "Holm over 12 layerwise p-values; the reported model-wide "
                    "head list uses Holm over all 144 heads, with Holm over 12 "
                    "heads within each layer retained only as a diagnostic"
                ),
            },
            "broad_success_thresholds": {
                "minimum_conditional_coverage": BROAD_MIN_COVERAGE,
                "minimum_mean_c_minus_p_signed_stability": BROAD_MIN_EFFECT,
                "minimum_sentence_bootstrap_ci_low_exclusive": 0.0,
                "minimum_c_minus_query_control_sentence_ci_low_exclusive": 0.0,
                "minimum_c_minus_wrong_head_control_sentence_ci_low_exclusive": 0.0,
                "maximum_holm_p_exclusive": BROAD_MAX_HOLM_P,
                "rule": "all six thresholds must pass",
            },
            "attention_checkpoint_every_sentences": (
                ATTENTION_CHECKPOINT_EVERY_SENTENCES
            ),
        },
        "fold_test_sentence_indices": fold_sentences,
        "counts": {
            "sentences": N_SENTENCES,
            "positions": N_SENTENCES * N_SLOTS,
            "heads": N_LAYERS * N_HEADS,
            "observations": len(metadata),
            "conditionally_supported_observations": int(
                sum(row["conditional_supported"] for row in metadata)
            ),
        },
        "result": {
            "broad_success": bool(broad_success_layers),
            "broad_success_layers": broad_success_layers,
            "broad_success_heads": [
                {"layer": layer, "head": head}
                for layer, head in broad_success_heads
            ],
            "per_layer": per_layer,
        },
        "artifacts": {
            "attention_metadata": str(attention_path),
            "attention_metadata_manifest": str(attention_manifest_path),
            "permutation_null_by_head": str(null_path),
            "per_head": str(per_head_path),
            "per_layer": str(per_layer_path),
            "metadata": str(metadata_path),
            "summary": str(summary_path),
        },
        "runtime_seconds": time.monotonic() - start_time,
    }
    _atomic_json(summary_path, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        type=Path,
        default=Path(
            "results/experiments/gpt2_logit_lens_dictionary_sweep/"
            "signed_token_targets.jsonl"
        ),
    )
    parser.add_argument(
        "--sentences", type=Path, default=Path("data/generic_sentences.json")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="defaults below OV_PROBE_ARTIFACTS",
    )
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--permutation-draws", type=int, default=999)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    cache_value = os.environ.get("HF_HUB_CACHE")
    data_root = os.environ.get("OV_PROBE_DATA_ROOT")
    artifact_root = os.environ.get("OV_PROBE_ARTIFACTS")
    if not cache_value or not data_root or not artifact_root:
        raise SystemExit("source scripts/session_env.sh before running this experiment")
    cache_dir = Path(cache_value).resolve()
    if not cache_dir.is_relative_to(Path(data_root).resolve()):
        raise SystemExit(f"HF_HUB_CACHE must be below OV_PROBE_DATA_ROOT: {cache_dir}")
    artifact_root_path = Path(artifact_root).resolve()
    output_dir = args.output_dir or (
        artifact_root_path / "gpt2_source_key_crossfit_20260811_001"
    )
    output_dir = output_dir.resolve()
    if not output_dir.is_relative_to(artifact_root_path):
        raise SystemExit(
            f"output directory must be below OV_PROBE_ARTIFACTS: {output_dir}"
        )
    summary = run_source_key_crossfit(
        targets_path=args.targets,
        sentences_path=args.sentences,
        output_dir=output_dir,
        cache_dir=cache_dir,
        threads=args.threads,
        bootstrap_draws=args.bootstrap_draws,
        permutation_draws=args.permutation_draws,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
