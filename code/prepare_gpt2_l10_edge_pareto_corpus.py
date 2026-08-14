"""Seal fresh WikiText blocks for the GPT-2 layer-10 edge experiment.

This preparation step never runs GPT-2 beyond tokenization and never opens an
OV target artifact.  It selects distinct-article 64-token windows, rejects
overlap with every block in the preceding experiment, and writes the exact
token IDs consumed by the GPU job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from transformers import AutoTokenizer


PROTOCOL_NAME = "gpt2-l10-edge-support-sign-pareto-v1"
SCHEMA_VERSION = 1
SELECTION_SEED = 20_260_814
MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
DATASET_SPLIT = "test"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_FILENAME = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
BLOCK_TOKENS = 64
OVERLAP_TOKENS = 16
PRIMARY_BLOCKS = 32
RESERVE_BLOCKS = 8
TOTAL_BLOCKS = PRIMARY_BLOCKS + RESERVE_BLOCKS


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
        body = " ".join(part for part in current_body if part)
        articles.append(
            {
                "heading": current_heading,
                "source_row_start": current_start,
                "source_row_stop_exclusive": stop,
                "body": body,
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


def _old_ngrams(previous_config: dict[str, Any]) -> set[tuple[int, ...]]:
    ngrams: set[tuple[int, ...]] = set()
    blocks = previous_config.get("blocks")
    if not isinstance(blocks, dict) or len(blocks) != 24:
        raise RuntimeError("expected the previous 24-block GPT-2 source protocol")
    for block in blocks.values():
        token_ids = [int(token) for token in block["token_ids"]]
        if len(token_ids) != BLOCK_TOKENS:
            raise RuntimeError("previous block length changed")
        ngrams.update(
            tuple(token_ids[offset : offset + OVERLAP_TOKENS])
            for offset in range(BLOCK_TOKENS - OVERLAP_TOKENS + 1)
        )
    return ngrams


def _generic_ngrams(sentences: list[str], tokenizer: Any) -> set[tuple[int, ...]]:
    if len(sentences) != 100 or not all(isinstance(text, str) for text in sentences):
        raise RuntimeError("expected the complete 100-sentence generic corpus")
    ngrams: set[tuple[int, ...]] = set()
    for text in sentences:
        token_ids = [
            int(token)
            for token in tokenizer.encode(text, add_special_tokens=False)
        ]
        ngrams.update(
            tuple(token_ids[offset : offset + OVERLAP_TOKENS])
            for offset in range(max(0, len(token_ids) - OVERLAP_TOKENS + 1))
        )
    return ngrams


def prepare(
    *,
    parquet_path: Path,
    previous_config_path: Path,
    generic_corpus_path: Path,
    output_path: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise RuntimeError(f"refusing to overwrite sealed corpus: {output_path}")
    previous_raw = previous_config_path.read_bytes()
    previous_config = json.loads(previous_raw)
    generic_raw = generic_corpus_path.read_bytes()
    generic_sentences = json.loads(generic_raw)

    table = pq.read_table(parquet_path, columns=["text"])
    rows = [str(value) for value in table.column("text").to_pylist()]
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=True,
    )
    old_ngrams = _old_ngrams(previous_config) | _generic_ngrams(
        generic_sentences, tokenizer
    )

    candidates: list[dict[str, Any]] = []
    rejection_counts = {
        "short_article": 0,
        "prior_16_token_overlap": 0,
        "duplicate_token_window": 0,
        "new_block_16_token_overlap": 0,
    }
    seen_token_hashes: set[str] = set()
    for article in _articles(rows):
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
        window_ngrams = {
            tuple(window[offset : offset + OVERLAP_TOKENS])
            for offset in range(BLOCK_TOKENS - OVERLAP_TOKENS + 1)
        }
        if window_ngrams & old_ngrams:
            rejection_counts["prior_16_token_overlap"] += 1
            continue
        token_sha = _token_hash(window)
        if token_sha in seen_token_hashes:
            rejection_counts["duplicate_token_window"] += 1
            continue
        seen_token_hashes.add(token_sha)
        heading_sha = _sha256_bytes(article["heading"].encode("utf-8"))
        rank_sha = _sha256_bytes(
            (
                f"{PROTOCOL_NAME}|{SELECTION_SEED}|{heading_sha}|".encode("ascii")
                + _token_bytes(window)
            )
        )
        candidates.append(
            {
                "rank_sha256": rank_sha,
                "document_heading_sha256": heading_sha,
                "body_text_sha256": _sha256_bytes(
                    article["body"].encode("utf-8")
                ),
                "source_row_start": int(article["source_row_start"]),
                "source_row_stop_exclusive": int(
                    article["source_row_stop_exclusive"]
                ),
                "token_ids_sha256": token_sha,
                "token_ids": window,
            }
        )

    selected: list[dict[str, Any]] = []
    selected_ngrams: set[tuple[int, ...]] = set()
    for candidate in sorted(candidates, key=lambda row: row["rank_sha256"]):
        token_ids = candidate["token_ids"]
        candidate_ngrams = {
            tuple(token_ids[offset : offset + OVERLAP_TOKENS])
            for offset in range(BLOCK_TOKENS - OVERLAP_TOKENS + 1)
        }
        if candidate_ngrams & selected_ngrams:
            rejection_counts["new_block_16_token_overlap"] += 1
            continue
        selected.append(candidate)
        selected_ngrams.update(candidate_ngrams)
        if len(selected) == TOTAL_BLOCKS:
            break
    if len(selected) != TOTAL_BLOCKS:
        raise RuntimeError(
            f"only {len(selected)} eligible distinct articles; need {TOTAL_BLOCKS}"
        )
    blocks: list[dict[str, Any]] = []
    for index, row in enumerate(selected):
        blocks.append(
            {
                "block_id": f"fresh_{index:02d}",
                "role": "primary" if index < PRIMARY_BLOCKS else "technical_reserve",
                **row,
            }
        )

    source_url = (
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
        f"{DATASET_REVISION}/{DATASET_FILENAME}"
    )
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "protocol_name": PROTOCOL_NAME,
        "selection_seed": SELECTION_SEED,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset": {
            "id": DATASET_ID,
            "config": DATASET_CONFIG,
            "split": DATASET_SPLIT,
            "revision": DATASET_REVISION,
            "filename": DATASET_FILENAME,
            "source_url": source_url,
            "source_file_sha256": _sha256_file(parquet_path),
            "source_rows": len(rows),
        },
        "previous_protocol": {
            "config_sha256": _sha256_bytes(previous_raw),
            "protocol_fingerprint": previous_config["protocol_fingerprint"],
            "blocks_checked": len(previous_config["blocks"]),
        },
        "generic_corpus_firewall": {
            "path": "data/generic_sentences.json",
            "sha256": _sha256_bytes(generic_raw),
            "sentences_checked": len(generic_sentences),
        },
        "selection_rule": {
            "article_boundary": "single-equals WikiText headings",
            "normalization": "collapse Unicode whitespace; exclude section headings",
            "window": "first 64 GPT-2 tokens of each eligible distinct article body",
            "overlap_firewall": "reject any 16-token sequence present in the previous 24 blocks, any of the complete 100-sentence generic corpus, or an earlier selected fresh block",
            "ranking": "ascending SHA256(protocol|seed|heading_sha256|token_bytes)",
            "primary_blocks": PRIMARY_BLOCKS,
            "technical_reserve_blocks": RESERVE_BLOCKS,
        },
        "candidate_articles": len(candidates),
        "rejection_counts": rejection_counts,
        "blocks": blocks,
    }
    protocol["selection_fingerprint"] = _sha256_bytes(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output_path)
    return protocol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--previous-config", type=Path, required=True)
    parser.add_argument("--generic-corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(
        parquet_path=args.parquet,
        previous_config_path=args.previous_config,
        generic_corpus_path=args.generic_corpus,
        output_path=args.output,
        cache_dir=args.cache_dir,
    )
    print(
        json.dumps(
            {
                "selection_fingerprint": result["selection_fingerprint"],
                "primary_blocks": sum(
                    block["role"] == "primary" for block in result["blocks"]
                ),
                "technical_reserves": sum(
                    block["role"] == "technical_reserve"
                    for block in result["blocks"]
                ),
                "candidate_articles": result["candidate_articles"],
                "rejection_counts": result["rejection_counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
