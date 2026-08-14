"""Seal fresh WikiText blocks for the GPT-2 layer-10 causal replacement run.

This preparation step performs tokenization only.  It never loads GPT-2 model
weights or opens any OV outcome.  The validation-split blocks are firewalled
against every prompt used by the preceding GPT-2 OV experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq
from transformers import GPT2TokenizerFast


PROTOCOL_NAME = "gpt2-l10-edge-causal-sparse-replacement-v1"
SECOND_PROTOCOL_NAME = "gpt2-l10-edge-causal-sparse-replacement-v2"
SCHEMA_VERSION = 1
SELECTION_SEED = 20_260_814
SECOND_SELECTION_SEED = 2_026_081_402
MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
DATASET_SPLIT = "validation"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_FILENAME = "wikitext-103-raw-v1/validation-00000-of-00001.parquet"
SECOND_DATASET_SPLIT = "train"
SECOND_DATASET_FILENAME = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
BLOCK_TOKENS = 64
OVERLAP_TOKENS = 16
PRIMARY_BLOCKS = 32
RESERVE_BLOCKS = 8
TOTAL_BLOCKS = PRIMARY_BLOCKS + RESERVE_BLOCKS
EXPECTED_RAW_SHA256 = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
EXPECTED_SECOND_RAW_SHA256 = "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"
EXPECTED_PRIOR_CONFIG_SHA256 = "5c9b99905c3242f175297114325b7c5c0e140a59aaee251df6271f39b9cc4982"
EXPECTED_PRIOR_FRESH_SHA256 = "8e3c68453d839b94b3977fba82978793bc351ef7c7c82b666a9dae37e7d623a3"
EXPECTED_GENERIC_SHA256 = "80c0793778a8ad1125a39b92bc72f3ad403f1fdcda0dca6703b3af65c020fd02"
EXPECTED_PRIOR_CAUSAL_SHA256 = "d6af49b9dfac671a77df7a8bea3a4b83631e978cd97885fc940d67d2e845881e"
EXPECTED_TOKENIZER_ASSET_SHA256 = {
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _token_bytes(token_ids: list[int]) -> bytes:
    return struct.pack(f"<{len(token_ids)}q", *token_ids)


def _token_hash(token_ids: list[int]) -> str:
    return _sha256_bytes(_token_bytes(token_ids))


def _ngrams(token_ids: list[int]) -> set[tuple[int, ...]]:
    return {
        tuple(token_ids[offset : offset + OVERLAP_TOKENS])
        for offset in range(max(0, len(token_ids) - OVERLAP_TOKENS + 1))
    }


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _is_article_heading(text: str) -> bool:
    return re.fullmatch(r"\s*=\s+[^=].*?\s+=\s*", text) is not None


def _articles(rows: list[str]) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    current_heading: str | None = None
    current_start: int | None = None
    current_body: list[str] = []

    def finish(stop: int) -> None:
        if current_heading is None or current_start is None:
            return
        articles.append(
            {
                "heading": current_heading,
                "source_row_start": current_start,
                "source_row_stop_exclusive": stop,
                "body": " ".join(part for part in current_body if part),
            }
        )

    for row_index, raw_text in enumerate(rows):
        text = str(raw_text)
        if _is_article_heading(text):
            finish(row_index)
            current_heading = _normalize(text).strip("= ")
            current_start = row_index
            current_body = []
        elif current_heading is not None:
            normalized = _normalize(text)
            if normalized and not normalized.startswith("= ="):
                current_body.append(normalized)
    finish(len(rows))
    return articles


def _prior_blocks(config: dict[str, Any]) -> Iterable[list[int]]:
    blocks = config.get("blocks")
    if isinstance(blocks, dict):
        values = blocks.values()
    elif isinstance(blocks, list):
        values = blocks
    else:
        raise RuntimeError("prior corpus has no block collection")
    for block in values:
        token_ids = [int(token) for token in block.get("token_ids", [])]
        if len(token_ids) != BLOCK_TOKENS:
            raise RuntimeError("prior block length changed")
        yield token_ids


def prepare(
    *,
    parquet_path: Path,
    prior_config_path: Path,
    prior_fresh_path: Path,
    generic_corpus_path: Path,
    output_path: Path,
    cache_dir: Path,
    prior_causal_path: Path | None = None,
) -> dict[str, Any]:
    if output_path.exists():
        raise RuntimeError(f"refusing to overwrite sealed corpus: {output_path}")
    second_generation = prior_causal_path is not None
    protocol_name = SECOND_PROTOCOL_NAME if second_generation else PROTOCOL_NAME
    selection_seed = SECOND_SELECTION_SEED if second_generation else SELECTION_SEED
    dataset_split = SECOND_DATASET_SPLIT if second_generation else DATASET_SPLIT
    dataset_filename = (
        SECOND_DATASET_FILENAME if second_generation else DATASET_FILENAME
    )

    prior_config_raw = prior_config_path.read_bytes()
    prior_config = json.loads(prior_config_raw)
    prior_fresh_raw = prior_fresh_path.read_bytes()
    prior_fresh = json.loads(prior_fresh_raw)
    prior_causal_raw = (
        None if prior_causal_path is None else prior_causal_path.read_bytes()
    )
    prior_causal = (
        None if prior_causal_raw is None else json.loads(prior_causal_raw)
    )
    generic_raw = generic_corpus_path.read_bytes()
    generic_sentences = json.loads(generic_raw)
    observed_inputs = {
        "raw": _sha256_file(parquet_path),
        "prior_config": _sha256_bytes(prior_config_raw),
        "prior_fresh": _sha256_bytes(prior_fresh_raw),
        "generic": _sha256_bytes(generic_raw),
    }
    expected_inputs = {
        "raw": (
            EXPECTED_SECOND_RAW_SHA256
            if second_generation
            else EXPECTED_RAW_SHA256
        ),
        "prior_config": EXPECTED_PRIOR_CONFIG_SHA256,
        "prior_fresh": EXPECTED_PRIOR_FRESH_SHA256,
        "generic": EXPECTED_GENERIC_SHA256,
    }
    if prior_causal_raw is not None:
        observed_inputs["prior_causal"] = _sha256_bytes(prior_causal_raw)
        expected_inputs["prior_causal"] = EXPECTED_PRIOR_CAUSAL_SHA256
    if observed_inputs != expected_inputs:
        raise RuntimeError(
            f"corpus builder input hash mismatch: {observed_inputs} != {expected_inputs}"
        )
    if not isinstance(prior_config.get("blocks"), dict) or len(
        prior_config["blocks"]
    ) != 24:
        raise RuntimeError("expected exactly 24 prior trained-mixture blocks")
    if not isinstance(prior_fresh.get("blocks"), list) or len(
        prior_fresh["blocks"]
    ) != 40:
        raise RuntimeError("expected exactly 40 prior sealed fresh blocks")
    if prior_causal is not None and (
        not isinstance(prior_causal.get("blocks"), list)
        or len(prior_causal["blocks"]) != TOTAL_BLOCKS
    ):
        raise RuntimeError("expected exactly 40 first-generation causal blocks")
    if len(generic_sentences) != 100 or not all(
        isinstance(text, str) for text in generic_sentences
    ):
        raise RuntimeError("expected the complete 100-sentence generic corpus")

    table = pq.read_table(parquet_path, columns=["text"])
    rows = [str(value) for value in table.column("text").to_pylist()]
    tokenizer_snapshot = (
        cache_dir
        / "models--openai-community--gpt2"
        / "snapshots"
        / MODEL_REVISION
    )
    tokenizer_asset_hashes = {
        name: _sha256_file(tokenizer_snapshot / name)
        for name in EXPECTED_TOKENIZER_ASSET_SHA256
    }
    if tokenizer_asset_hashes != EXPECTED_TOKENIZER_ASSET_SHA256:
        raise RuntimeError("pinned GPT-2 tokenizer asset hash mismatch")
    tokenizer = GPT2TokenizerFast(
        vocab_file=str(tokenizer_snapshot / "vocab.json"),
        merges_file=str(tokenizer_snapshot / "merges.txt"),
        tokenizer_file=str(tokenizer_snapshot / "tokenizer.json"),
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        model_max_length=1024,
    )

    old_ngrams: set[tuple[int, ...]] = set()
    old_headings = {
        str(block["document_heading_sha256"])
        for block in prior_fresh.get("blocks", [])
    }
    if prior_causal is not None:
        old_headings.update(
            str(block["document_heading_sha256"])
            for block in prior_causal["blocks"]
        )
    prior_block_count = 0
    prior_collections = list(_prior_blocks(prior_config)) + list(
        _prior_blocks(prior_fresh)
    )
    if prior_causal is not None:
        prior_collections += list(_prior_blocks(prior_causal))
    for token_ids in prior_collections:
        prior_block_count += 1
        old_ngrams.update(_ngrams(token_ids))
    for text in generic_sentences:
        old_ngrams.update(
            _ngrams(
                [
                    int(token)
                    for token in tokenizer.encode(text, add_special_tokens=False)
                ]
            )
        )

    candidates: list[dict[str, Any]] = []
    rejection_counts = {
        "short_article": 0,
        "prior_document_heading": 0,
        "prior_16_token_overlap": 0,
        "duplicate_token_window": 0,
        "new_block_16_token_overlap": 0,
    }
    if second_generation:
        rejection_counts["new_duplicate_document_heading"] = 0
    seen_token_hashes: set[str] = set()
    for article in _articles(rows):
        heading_sha = _sha256_bytes(article["heading"].encode("utf-8"))
        if heading_sha in old_headings:
            rejection_counts["prior_document_heading"] += 1
            continue
        token_ids = [
            int(token)
            for token in tokenizer.encode(
                article["body"],
                add_special_tokens=False,
                truncation=True,
                max_length=BLOCK_TOKENS,
            )
        ]
        if len(token_ids) < BLOCK_TOKENS:
            rejection_counts["short_article"] += 1
            continue
        window = token_ids[:BLOCK_TOKENS]
        if _ngrams(window) & old_ngrams:
            rejection_counts["prior_16_token_overlap"] += 1
            continue
        token_sha = _token_hash(window)
        if token_sha in seen_token_hashes:
            rejection_counts["duplicate_token_window"] += 1
            continue
        seen_token_hashes.add(token_sha)
        rank_payload = (
            f"{protocol_name}|{selection_seed}|{DATASET_ID}|{DATASET_CONFIG}|"
            f"{dataset_split}|{DATASET_REVISION}|{heading_sha}|"
        ).encode("ascii") + _token_bytes(window)
        candidates.append(
            {
                "rank_sha256": _sha256_bytes(rank_payload),
                "document_heading_sha256": heading_sha,
                "body_text_sha256": _sha256_bytes(article["body"].encode("utf-8")),
                "source_row_start": int(article["source_row_start"]),
                "source_row_stop_exclusive": int(article["source_row_stop_exclusive"]),
                "token_ids_sha256": token_sha,
                "token_ids": window,
            }
        )

    selected: list[dict[str, Any]] = []
    selected_ngrams: set[tuple[int, ...]] = set()
    selected_headings: set[str] = set()
    for candidate in sorted(candidates, key=lambda row: row["rank_sha256"]):
        heading_sha = str(candidate["document_heading_sha256"])
        if second_generation and heading_sha in selected_headings:
            rejection_counts["new_duplicate_document_heading"] += 1
            continue
        candidate_ngrams = _ngrams(candidate["token_ids"])
        if candidate_ngrams & selected_ngrams:
            rejection_counts["new_block_16_token_overlap"] += 1
            continue
        selected.append(candidate)
        if second_generation:
            selected_headings.add(heading_sha)
        selected_ngrams.update(candidate_ngrams)
        if len(selected) == TOTAL_BLOCKS:
            break
    if len(selected) != TOTAL_BLOCKS:
        raise RuntimeError(
            f"only {len(selected)} eligible distinct articles; need {TOTAL_BLOCKS}"
        )

    blocks = [
        {
            "block_id": (
                f"causal_{index:02d}"
                if prior_causal is None
                else f"causal2_{index:02d}"
            ),
            "role": "primary" if index < PRIMARY_BLOCKS else "technical_reserve",
            **row,
        }
        for index, row in enumerate(selected)
    ]
    # This is explicitly the newline-delimited textual hash list, rather than
    # concatenated raw digest bytes.
    ordered_hash = _sha256_bytes(
        "\n".join(block["token_ids_sha256"] for block in blocks).encode("ascii")
    )
    source_url = (
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
        f"{DATASET_REVISION}/{dataset_filename}"
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol_name": protocol_name,
        "selection_seed": selection_seed,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset": {
            "id": DATASET_ID,
            "config": DATASET_CONFIG,
            "split": dataset_split,
            "revision": DATASET_REVISION,
            "filename": dataset_filename,
            "source_url": source_url,
            "source_file_sha256": _sha256_file(parquet_path),
            "source_rows": len(rows),
        },
        "firewall_inputs": {
            "prior_24_block_config_sha256": _sha256_bytes(prior_config_raw),
            "prior_fresh_40_block_manifest_sha256": _sha256_bytes(prior_fresh_raw),
            "generic_corpus_sha256": _sha256_bytes(generic_raw),
            "prior_blocks_checked": prior_block_count,
            "generic_sentences_checked": len(generic_sentences),
            "prior_document_headings_checked": len(old_headings),
            **(
                {}
                if prior_causal_raw is None
                else {
                    "prior_causal_40_block_manifest_sha256": _sha256_bytes(
                        prior_causal_raw
                    )
                }
            ),
        },
        "selection_rule": {
            "article_boundary": "single-equals WikiText headings",
            "normalization": "collapse Unicode whitespace; exclude section headings",
            "window": "first 64 GPT-2 tokens of each eligible distinct article body",
            "overlap_firewall": (
                "reject prior headings and any 16-token sequence present in all prior 24 blocks, all prior 40 sealed fresh blocks, all 100 generic prompts, or an earlier selected causal block"
                if prior_causal is None
                else "reject prior headings and any 16-token sequence present in all prior 24 blocks, all prior 40 sealed fresh blocks, all first-generation 40 causal blocks, all 100 generic prompts, or an earlier selected second-generation causal block"
            ),
            "ranking": "ascending SHA256(protocol|seed|dataset|config|split|revision|heading_sha256|token_bytes)",
            "primary_blocks": PRIMARY_BLOCKS,
            "technical_reserve_blocks": RESERVE_BLOCKS,
        },
        "candidate_articles": len(candidates),
        "rejection_counts": rejection_counts,
        "ordered_token_window_hash_sha256": ordered_hash,
        "blocks": blocks,
    }
    if second_generation:
        manifest["tokenizer_asset_sha256"] = tokenizer_asset_hashes
    manifest["selection_fingerprint"] = _sha256_bytes(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--prior-config", type=Path, required=True)
    parser.add_argument("--prior-fresh", type=Path, required=True)
    parser.add_argument("--prior-causal", type=Path)
    parser.add_argument("--generic-corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(
        parquet_path=args.parquet,
        prior_config_path=args.prior_config,
        prior_fresh_path=args.prior_fresh,
        prior_causal_path=args.prior_causal,
        generic_corpus_path=args.generic_corpus,
        output_path=args.output,
        cache_dir=args.cache_dir,
    )
    print(
        json.dumps(
            {
                "blocks": len(manifest["blocks"]),
                "candidate_articles": manifest["candidate_articles"],
                "rejection_counts": manifest["rejection_counts"],
                "ordered_token_window_hash_sha256": manifest[
                    "ordered_token_window_hash_sha256"
                ],
                "selection_fingerprint": manifest["selection_fingerprint"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
