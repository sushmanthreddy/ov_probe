"""Build the sealed GPT-2 layer-10 context-program corpus.

This is a tokenization-only preparation step.  It never loads GPT-2 model
weights or opens any OV target.  The selected WikiText train-shard windows are
firewalled against every earlier GPT-2 block corpus in this repository and the
complete generic-prompt corpus.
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


SCHEMA_VERSION = 1
PROTOCOL_NAME = "gpt2-l10-context-sparse-program-development-v1"
SELECTION_SEED = 2_026_081_403

MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
VOCAB_SIZE = 50_257

DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
DATASET_SPLIT = "train"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_FILENAME = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
EXPECTED_RAW_SHA256 = (
    "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"
)
EXPECTED_RAW_BYTES = 156_987_808
EXPECTED_SOURCE_ROWS = 900_675
EXPECTED_PARSED_ARTICLES = 14_900

BLOCK_TOKENS = 64
OVERLAP_TOKENS = 16

PARTITIONS = (
    ("fit", 512),
    ("selection", 64),
    ("causal_development", 64),
    ("untouched_final", 64),
    ("technical_reserve", 8),
)
TOTAL_BLOCKS = sum(count for _, count in PARTITIONS)

EXPECTED_GENERIC_SHA256 = (
    "80c0793778a8ad1125a39b92bc72f3ad403f1fdcda0dca6703b3af65c020fd02"
)
EXPECTED_PRIOR_INPUTS = {
    "trained_local_j_mixture": {
        "sha256": (
            "5c9b99905c3242f175297114325b7c5c0e140a59aaee251df6271f39b9cc4982"
        ),
        "blocks": 24,
    },
    "jacobian_generalization": {
        "sha256": (
            "310ef06af6999113eef16f443ff183420360bcd2627505638be665e57fea2c4f"
        ),
        "blocks": 4,
    },
    "edge_pareto": {
        "sha256": (
            "8e3c68453d839b94b3977fba82978793bc351ef7c7c82b666a9dae37e7d623a3"
        ),
        "blocks": 40,
    },
    "causal_replacement_v1": {
        "sha256": (
            "d6af49b9dfac671a77df7a8bea3a4b83631e978cd97885fc940d67d2e845881e"
        ),
        "blocks": 40,
    },
    "causal_replacement_v2": {
        "sha256": (
            "27673ad805a231f7bb9b85c1525abd3a0fce1f81cd81799d4ff92f956d7ef0e4"
        ),
        "blocks": 40,
    },
}
EXPECTED_PRIOR_BLOCKS = 148
EXPECTED_PRIOR_HEADINGS = 120
EXPECTED_FIREWALL_16GRAMS = 7_553

EXPECTED_TOKENIZER_ASSET_SHA256 = {
    "config.json": (
        "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"
    ),
    "merges.txt": (
        "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"
    ),
    "tokenizer.json": (
        "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    ),
    "tokenizer_config.json": (
        "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f"
    ),
    "vocab.json": (
        "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"
    ),
}

EXPECTED_CANDIDATE_ARTICLES = 14_369
EXPECTED_CANDIDATE_REJECTIONS = {
    "short_article": 289,
    "prior_document_heading": 41,
    "prior_16_token_overlap": 138,
    "duplicate_token_window": 63,
}
EXPECTED_ELIGIBLE_ARTICLES = 12_973
EXPECTED_FULL_SELECTION_REJECTIONS = {
    "new_block_16_token_overlap": 1_361,
    "new_duplicate_document_heading": 35,
}
EXPECTED_REJECTIONS_BEFORE_TOTAL = {
    "new_block_16_token_overlap": 8,
    "new_duplicate_document_heading": 0,
}
EXPECTED_ORDERED_TOKEN_WINDOW_HASH_SHA256 = (
    "edaa7b6743817bed61110b0384f4284a5202a8a8df1ff32301d7fd8456d764d6"
)
EXPECTED_PARTITION_TOKEN_WINDOW_HASH_SHA256 = {
    "fit": "e17197c5db94afb7f82ff726229a57188023a33c651053488ad4f64d1e5b64d5",
    "selection": (
        "6cb2b10dbf919a7bd875fcae73daaba70d329ab2246ab255c5a37f82e3acad98"
    ),
    "causal_development": (
        "55b01c15ac152dc34916ffe82eab55f309cb89722efa1c8b5e535f129d824fe8"
    ),
    "untouched_final": (
        "6c526b6ab37fb3c51b4caadbe734b86c3f3b4180cfb71a845886ea4f6bfee44b"
    ),
    "technical_reserve": (
        "d0632bdbbb266f5e7b63d4c9d72ceb11a590033d290cfc46142977c5a56e0e91"
    ),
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


def _ordered_token_hash(rows: Iterable[dict[str, Any]]) -> str:
    return _sha256_bytes(
        "\n".join(str(row["token_ids_sha256"]) for row in rows).encode("ascii")
    )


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


def _block_values(config: dict[str, Any]) -> list[dict[str, Any]]:
    blocks = config.get("blocks")
    if isinstance(blocks, dict):
        values = list(blocks.values())
    elif isinstance(blocks, list):
        values = blocks
    else:
        raise RuntimeError("prior corpus has no block collection")
    if not all(isinstance(block, dict) for block in values):
        raise RuntimeError("prior corpus block collection changed type")
    return values


def _load_prior(
    *, name: str, path: Path
) -> tuple[dict[str, Any], bytes, list[dict[str, Any]]]:
    expected = EXPECTED_PRIOR_INPUTS[name]
    raw = path.read_bytes()
    observed_hash = _sha256_bytes(raw)
    if observed_hash != expected["sha256"]:
        raise RuntimeError(
            f"{name} hash changed: {observed_hash} != {expected['sha256']}"
        )
    config = json.loads(raw)
    blocks = _block_values(config)
    if len(blocks) != expected["blocks"]:
        raise RuntimeError(
            f"{name} block count changed: {len(blocks)} != {expected['blocks']}"
        )
    return config, raw, blocks


def _validate_prior_block(block: dict[str, Any], *, collection: str) -> list[int]:
    token_ids = [int(token) for token in block.get("token_ids", [])]
    if len(token_ids) != BLOCK_TOKENS or any(
        token < 0 or token >= VOCAB_SIZE for token in token_ids
    ):
        raise RuntimeError(f"invalid prior block in {collection}")
    observed_hash = _token_hash(token_ids)
    embedded_hash = block.get("token_ids_sha256")
    if embedded_hash is not None and embedded_hash != observed_hash:
        raise RuntimeError(f"embedded token hash changed in {collection}")
    return token_ids


def _partition_rows(
    rows: list[dict[str, Any]], role: str
) -> list[dict[str, Any]]:
    return [row for row in rows if row["role"] == role]


def prepare(
    *,
    parquet_path: Path,
    trained_config_path: Path,
    jacobian_config_path: Path,
    edge_manifest_path: Path,
    causal_v1_manifest_path: Path,
    causal_v2_manifest_path: Path,
    generic_corpus_path: Path,
    output_path: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise RuntimeError(f"refusing to overwrite sealed corpus: {output_path}")

    raw_hash = _sha256_file(parquet_path)
    if raw_hash != EXPECTED_RAW_SHA256:
        raise RuntimeError(
            f"raw train shard hash changed: {raw_hash} != {EXPECTED_RAW_SHA256}"
        )
    if parquet_path.stat().st_size != EXPECTED_RAW_BYTES:
        raise RuntimeError("raw train shard byte size changed")

    prior_paths = {
        "trained_local_j_mixture": trained_config_path,
        "jacobian_generalization": jacobian_config_path,
        "edge_pareto": edge_manifest_path,
        "causal_replacement_v1": causal_v1_manifest_path,
        "causal_replacement_v2": causal_v2_manifest_path,
    }
    prior_blocks: list[tuple[str, dict[str, Any]]] = []
    prior_input_hashes: dict[str, str] = {}
    for name, path in prior_paths.items():
        _, raw, blocks = _load_prior(name=name, path=path)
        prior_input_hashes[f"{name}_sha256"] = _sha256_bytes(raw)
        prior_blocks.extend((name, block) for block in blocks)
    if len(prior_blocks) != EXPECTED_PRIOR_BLOCKS:
        raise RuntimeError("aggregate prior block count changed")

    generic_raw = generic_corpus_path.read_bytes()
    generic_hash = _sha256_bytes(generic_raw)
    if generic_hash != EXPECTED_GENERIC_SHA256:
        raise RuntimeError(
            f"generic corpus hash changed: {generic_hash} != {EXPECTED_GENERIC_SHA256}"
        )
    generic_sentences = json.loads(generic_raw)
    if len(generic_sentences) != 100 or not all(
        isinstance(text, str) for text in generic_sentences
    ):
        raise RuntimeError("expected the complete 100-sentence generic corpus")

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
    old_headings: set[str] = set()
    prior_token_hashes: set[str] = set()
    for collection, block in prior_blocks:
        token_ids = _validate_prior_block(block, collection=collection)
        token_hash = _token_hash(token_ids)
        if token_hash in prior_token_hashes:
            raise RuntimeError("duplicate exact window across prior block collections")
        prior_token_hashes.add(token_hash)
        old_ngrams.update(_ngrams(token_ids))
        heading_hash = block.get("document_heading_sha256")
        if heading_hash is not None:
            old_headings.add(str(heading_hash))
    if len(old_headings) != EXPECTED_PRIOR_HEADINGS:
        raise RuntimeError("prior document-heading set changed")
    for text in generic_sentences:
        token_ids = [
            int(token)
            for token in tokenizer.encode(text, add_special_tokens=False)
        ]
        old_ngrams.update(_ngrams(token_ids))
    if len(old_ngrams) != EXPECTED_FIREWALL_16GRAMS:
        raise RuntimeError("prior/generic 16-token firewall changed")

    table = pq.read_table(parquet_path, columns=["text"])
    rows = [str(value) for value in table.column("text").to_pylist()]
    if len(rows) != EXPECTED_SOURCE_ROWS:
        raise RuntimeError("raw train shard row count changed")
    articles = _articles(rows)
    if len(articles) != EXPECTED_PARSED_ARTICLES:
        raise RuntimeError("WikiText article parsing changed")

    rejection_counts = dict.fromkeys(EXPECTED_CANDIDATE_REJECTIONS, 0)
    candidates: list[dict[str, Any]] = []
    seen_token_hashes: set[str] = set()
    for article in articles:
        heading_hash = _sha256_bytes(article["heading"].encode("utf-8"))
        if heading_hash in old_headings:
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
        if _ngrams(token_ids) & old_ngrams:
            rejection_counts["prior_16_token_overlap"] += 1
            continue
        token_hash = _token_hash(token_ids)
        if token_hash in seen_token_hashes:
            rejection_counts["duplicate_token_window"] += 1
            continue
        seen_token_hashes.add(token_hash)
        rank_payload = (
            f"{PROTOCOL_NAME}|{SELECTION_SEED}|{DATASET_ID}|{DATASET_CONFIG}|"
            f"{DATASET_SPLIT}|{DATASET_REVISION}|{heading_hash}|"
        ).encode("ascii") + _token_bytes(token_ids)
        candidates.append(
            {
                "rank_sha256": _sha256_bytes(rank_payload),
                "document_heading_sha256": heading_hash,
                "body_text_sha256": _sha256_bytes(
                    article["body"].encode("utf-8")
                ),
                "source_row_start": int(article["source_row_start"]),
                "source_row_stop_exclusive": int(
                    article["source_row_stop_exclusive"]
                ),
                "token_ids_sha256": token_hash,
                "token_ids": token_ids,
            }
        )
    if (
        len(candidates) != EXPECTED_CANDIDATE_ARTICLES
        or rejection_counts != EXPECTED_CANDIDATE_REJECTIONS
    ):
        raise RuntimeError(
            "candidate pool changed: "
            f"{len(candidates)}, {rejection_counts}"
        )

    eligible: list[dict[str, Any]] = []
    selected_ngrams: set[tuple[int, ...]] = set()
    selected_headings: set[str] = set()
    full_selection_rejections = dict.fromkeys(
        EXPECTED_FULL_SELECTION_REJECTIONS, 0
    )
    rejections_before_total = dict.fromkeys(
        EXPECTED_REJECTIONS_BEFORE_TOTAL, 0
    )
    for candidate in sorted(candidates, key=lambda row: row["rank_sha256"]):
        reason: str | None = None
        heading_hash = str(candidate["document_heading_sha256"])
        candidate_ngrams = _ngrams(candidate["token_ids"])
        if heading_hash in selected_headings:
            reason = "new_duplicate_document_heading"
        elif candidate_ngrams & selected_ngrams:
            reason = "new_block_16_token_overlap"
        if reason is not None:
            full_selection_rejections[reason] += 1
            if len(eligible) < TOTAL_BLOCKS:
                rejections_before_total[reason] += 1
            continue
        eligible.append(candidate)
        selected_headings.add(heading_hash)
        selected_ngrams.update(candidate_ngrams)
    if (
        len(eligible) != EXPECTED_ELIGIBLE_ARTICLES
        or full_selection_rejections != EXPECTED_FULL_SELECTION_REJECTIONS
        or rejections_before_total != EXPECTED_REJECTIONS_BEFORE_TOTAL
    ):
        raise RuntimeError("globally disjoint candidate selection changed")
    if len(eligible) < TOTAL_BLOCKS:
        raise RuntimeError(
            f"only {len(eligible)} eligible distinct articles; need {TOTAL_BLOCKS}"
        )

    selected = eligible[:TOTAL_BLOCKS]
    blocks: list[dict[str, Any]] = []
    global_index = 0
    for role, count in PARTITIONS:
        for role_index in range(count):
            row = selected[global_index]
            blocks.append(
                {
                    "block_id": f"{role}_{role_index:03d}",
                    "role": role,
                    "role_index": role_index,
                    "global_index": global_index,
                    **row,
                }
            )
            global_index += 1
    if global_index != TOTAL_BLOCKS:
        raise RuntimeError("partition construction changed")

    ordered_hash = _ordered_token_hash(blocks)
    partition_hashes = {
        role: _ordered_token_hash(_partition_rows(blocks, role))
        for role, _ in PARTITIONS
    }
    if ordered_hash != EXPECTED_ORDERED_TOKEN_WINDOW_HASH_SHA256:
        raise RuntimeError("ordered 712-block token-window hash changed")
    if partition_hashes != EXPECTED_PARTITION_TOKEN_WINDOW_HASH_SHA256:
        raise RuntimeError("partition token-window hashes changed")

    source_url = (
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
        f"{DATASET_REVISION}/{DATASET_FILENAME}"
    )
    manifest = {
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
            "source_file_sha256": raw_hash,
            "source_file_bytes": parquet_path.stat().st_size,
            "source_rows": len(rows),
            "parsed_articles": len(articles),
        },
        "tokenizer_asset_sha256": tokenizer_asset_hashes,
        "firewall_inputs": {
            **prior_input_hashes,
            "generic_corpus_sha256": generic_hash,
            "prior_blocks_checked": len(prior_blocks),
            "generic_sentences_checked": len(generic_sentences),
            "prior_document_headings_checked": len(old_headings),
            "prior_and_generic_16grams_checked": len(old_ngrams),
        },
        "partition_policy": {
            "ordered_roles": [role for role, _ in PARTITIONS],
            "counts": {role: count for role, count in PARTITIONS},
            "fit": "fit program parameters only",
            "selection": "choose among frozen program families",
            "causal_development": "development-only finite interventions",
            "untouched_final": (
                "do not acquire or open OV outcomes until program and final "
                "causal protocol are frozen"
            ),
            "technical_reserve": (
                "use only for a predeclared technical replacement; never add "
                "reserves to increase sample size"
            ),
        },
        "selection_rule": {
            "article_boundary": "single-equals WikiText headings",
            "normalization": "collapse Unicode whitespace; exclude section headings",
            "window": "first 64 GPT-2 tokens of each eligible article body",
            "overlap_firewall": (
                "reject prior document headings and any 16-token sequence present "
                "in all 148 prior GPT-2 blocks, any complete generic prompt, or "
                "an earlier globally ranked eligible block"
            ),
            "document_rule": "at most one selected block per heading hash",
            "ranking": (
                "ascending SHA256(protocol|seed|dataset|config|split|revision|"
                "heading_sha256|token_bytes), followed by fixed contiguous roles"
            ),
        },
        "candidate_articles": len(candidates),
        "eligible_articles_after_global_firewall": len(eligible),
        "surplus_eligible_articles": len(eligible) - TOTAL_BLOCKS,
        "rejection_counts": {
            **rejection_counts,
            **full_selection_rejections,
        },
        "rejections_before_selected_712": rejections_before_total,
        "ordered_token_window_hash_sha256": ordered_hash,
        "partition_ordered_token_window_hash_sha256": partition_hashes,
        "blocks": blocks,
    }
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
    parser.add_argument("--trained-config", type=Path, required=True)
    parser.add_argument("--jacobian-config", type=Path, required=True)
    parser.add_argument("--edge-manifest", type=Path, required=True)
    parser.add_argument("--causal-v1-manifest", type=Path, required=True)
    parser.add_argument("--causal-v2-manifest", type=Path, required=True)
    parser.add_argument("--generic-corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(
        parquet_path=args.parquet,
        trained_config_path=args.trained_config,
        jacobian_config_path=args.jacobian_config,
        edge_manifest_path=args.edge_manifest,
        causal_v1_manifest_path=args.causal_v1_manifest,
        causal_v2_manifest_path=args.causal_v2_manifest,
        generic_corpus_path=args.generic_corpus,
        output_path=args.output,
        cache_dir=args.cache_dir,
    )
    print(
        json.dumps(
            {
                "blocks": len(manifest["blocks"]),
                "candidate_articles": manifest["candidate_articles"],
                "eligible_articles_after_global_firewall": manifest[
                    "eligible_articles_after_global_firewall"
                ],
                "partition_counts": manifest["partition_policy"]["counts"],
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
