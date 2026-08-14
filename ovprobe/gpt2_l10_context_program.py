"""Leakage-safe primitives for context-conditioned GPT-2 layer-10 OV programs.

This module deliberately contains no model hooks and no natural OV vectors.
Its feature constructors accept only token IDs, pre-OV logit-lens
probabilities, and QK-derived source metadata.  Its sparse lift accepts only a
token-row basis and predicted coordinate targets, making it impossible to
silently recover amplitudes from the natural edge being evaluated.

The model-export helpers use duck typing for fitted scikit-learn estimators.
Consequently importing this module never imports scikit-learn, and exported
programs depend only on Python's standard library.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch


TARGET_LAYER = 10
MAX_SEQ_LEN = 64
D_MODEL = 768
N_HEADS = 12
VOCAB_SIZE = 50_257
TOP_K = 20

SUPPORT_QUERY = "query"
SUPPORT_SOURCE = "source"
SUPPORT_MIXED = "mixed"
SUPPORT_MODES = (SUPPORT_QUERY, SUPPORT_SOURCE, SUPPORT_MIXED)

# The mixed support treats a token as salient when either the query or source
# pre-OV lens assigns it high probability.  Ranking probabilities is identical
# to ranking their logarithms but remains well-defined when a probability is
# exactly zero.
MIXED_SUPPORT_RULE = "maximum_query_or_source_probability"

LOG_PROBABILITY_FLOOR = 1e-300
RANK_RELATIVE_TOLERANCE = 1e-12
MAX_BASIS_CONDITION = 1e8
MAX_Q_ORTHOGONALITY_ERROR = 1e-10
MAX_SELECTED_VALUE_RELATIVE_ERROR = 1e-10
MAX_EXPORTED_TREE_DEPTH = 6

# Head identity is intentionally not a numeric feature.  A separately fitted
# predictor is selected for each head, avoiding meaningless thresholds such as
# ``head <= 6.5`` in an otherwise human-readable program.
FEATURE_NAMES = (
    "query_position",
    "source_position",
    "relative_distance",
    "attention_probability",
    "log_attention_probability",
    "support_rank",
    "query_log_probability",
    "source_log_probability",
    "query_minus_source_log_probability",
    "candidate_is_query_token",
    "candidate_is_source_token",
    "candidate_prior_count",
    "candidate_nearest_prior_distance",
    "support_is_query",
    "support_is_source",
    "support_is_mixed",
)

FeatureRow = dict[str, float]
PurePredictRow = Callable[[int, Mapping[str, float]], float]


class ContextProgramValidityError(ValueError):
    """An allowed input, sparse basis, or fitted-program artifact is invalid."""


def _require_plain_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ContextProgramValidityError(f"{name} must be an integer")
    return value


def _canonical_token_ids(token_ids: Sequence[int]) -> tuple[int, ...]:
    values = tuple(_require_plain_int("token ID", value) for value in token_ids)
    if not values or len(values) > MAX_SEQ_LEN:
        raise ContextProgramValidityError(
            f"token IDs must have length in [1, {MAX_SEQ_LEN}]"
        )
    if any(value < 0 or value >= VOCAB_SIZE for value in values):
        raise ContextProgramValidityError("token ID outside the GPT-2 vocabulary")
    return values


def _probability_vector(name: str, probabilities: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(probabilities):
        raise ContextProgramValidityError(f"{name} must be a torch tensor")
    if probabilities.shape != (VOCAB_SIZE,) or not probabilities.is_floating_point():
        raise ContextProgramValidityError(
            f"{name} must be a floating tensor with shape ({VOCAB_SIZE},)"
        )
    value = probabilities.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(value).all()) or bool((value < 0.0).any()):
        raise ContextProgramValidityError(f"{name} must be finite and nonnegative")
    total = float(value.sum())
    if not math.isclose(total, 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise ContextProgramValidityError(
            f"{name} must sum to one; observed {total!r}"
        )
    return value


def _stable_descending_topk(scores: torch.Tensor, k: int = TOP_K) -> tuple[int, ...]:
    """Return score-descending IDs with ascending token-ID tie breaking.

    ``torch.topk`` is used only to identify the kth score value.  Every item
    strictly above that boundary is then explicitly ordered, while boundary
    ties are taken in ascending tensor-index (token-ID) order.  The result does
    not depend on which tied IDs ``torch.topk`` happened to return.
    """

    if scores.shape != (VOCAB_SIZE,) or scores.device.type != "cpu":
        raise ContextProgramValidityError(
            f"scores must be a CPU tensor with shape ({VOCAB_SIZE},)"
        )
    if not scores.is_floating_point() or not bool(torch.isfinite(scores).all()):
        raise ContextProgramValidityError("support scores must be finite floats")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= VOCAB_SIZE:
        raise ContextProgramValidityError("k is outside the vocabulary")

    boundary = torch.topk(scores, k, largest=True, sorted=False).values.min()
    above = torch.nonzero(scores > boundary, as_tuple=False).flatten().tolist()
    above.sort(key=lambda token_id: (-float(scores[token_id]), token_id))
    if len(above) >= k:
        # Strictly greater values cannot normally exceed k, but keeping this
        # branch makes the ordering contract explicit if a backend changes.
        return tuple(above[:k])
    remaining = k - len(above)
    tied = torch.nonzero(scores == boundary, as_tuple=False).flatten()[:remaining]
    selected = tuple(int(value) for value in above) + tuple(
        int(value) for value in tied.tolist()
    )
    if len(selected) != k or len(set(selected)) != k:
        raise ContextProgramValidityError("stable support selection failed")
    return selected


def select_support_ids(
    query_probabilities: torch.Tensor,
    source_probabilities: torch.Tensor,
    mode: str,
) -> tuple[int, ...]:
    """Select one of the three frozen, pre-OV vocabulary supports.

    Query and source probabilities must be computed before the target layer-10
    OV write.  ``mixed`` ranks the elementwise maximum of those distributions.
    """

    query = _probability_vector("query probabilities", query_probabilities)
    source = _probability_vector("source probabilities", source_probabilities)
    if mode == SUPPORT_QUERY:
        scores = query
    elif mode == SUPPORT_SOURCE:
        scores = source
    elif mode == SUPPORT_MIXED:
        scores = torch.maximum(query, source)
    else:
        raise ContextProgramValidityError(
            f"unknown support mode {mode!r}; expected one of {SUPPORT_MODES}"
        )
    return _stable_descending_topk(scores)


def select_all_supports(
    query_probabilities: torch.Tensor,
    source_probabilities: torch.Tensor,
) -> dict[str, tuple[int, ...]]:
    """Return query, source, and mixed supports under the frozen tie rule."""

    query = _probability_vector("query probabilities", query_probabilities)
    source = _probability_vector("source probabilities", source_probabilities)
    return {
        SUPPORT_QUERY: _stable_descending_topk(query),
        SUPPORT_SOURCE: _stable_descending_topk(source),
        SUPPORT_MIXED: _stable_descending_topk(torch.maximum(query, source)),
    }


def _validate_support(
    support_ids: Sequence[int], support_ranks: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    identifiers = tuple(
        _require_plain_int("support token ID", value) for value in support_ids
    )
    ranks = tuple(_require_plain_int("support rank", value) for value in support_ranks)
    if len(identifiers) != TOP_K or len(set(identifiers)) != TOP_K:
        raise ContextProgramValidityError(
            f"support must contain exactly {TOP_K} unique token IDs"
        )
    if any(value < 0 or value >= VOCAB_SIZE for value in identifiers):
        raise ContextProgramValidityError("support token ID outside the vocabulary")
    if ranks != tuple(range(TOP_K)):
        raise ContextProgramValidityError(
            f"support ranks must be the zero-based sequence 0..{TOP_K - 1}"
        )
    return identifiers, ranks


def build_allowed_feature_rows(
    *,
    token_ids: Sequence[int],
    query_probabilities: torch.Tensor,
    source_probabilities: torch.Tensor,
    query_position: int,
    source_position: int,
    attention_probability: float,
    support_mode: str,
    support_ids: Sequence[int],
    support_ranks: Sequence[int] = tuple(range(TOP_K)),
    require_frozen_support: bool = True,
) -> tuple[FeatureRow, ...]:
    """Build coordinate-level features using only pre-target information.

    ``source_position`` and ``attention_probability`` are assumed to come from
    the QK attention pattern.  This function cannot verify their provenance,
    but it rejects non-causal positions and invalid probabilities.  By default
    it also verifies that ``support_ids`` exactly match the frozen selector;
    callers that already used :func:`select_all_supports` may disable that
    redundant vocabulary scan.

    Prior-count features inspect positions strictly before ``query_position``.
    If a candidate has not occurred previously, its nearest-prior distance is
    the sentinel ``query_position + 1``.  Support ranks are zero based.
    """

    tokens = _canonical_token_ids(token_ids)
    query_position = _require_plain_int("query position", query_position)
    source_position = _require_plain_int("source position", source_position)
    if not 0 <= source_position <= query_position < len(tokens):
        raise ContextProgramValidityError(
            "positions must satisfy 0 <= source <= query < sequence length"
        )
    if support_mode not in SUPPORT_MODES:
        raise ContextProgramValidityError(
            f"unknown support mode {support_mode!r}; expected one of {SUPPORT_MODES}"
        )
    attention = float(attention_probability)
    if not math.isfinite(attention) or not 0.0 < attention <= 1.0:
        raise ContextProgramValidityError(
            "QK attention probability must be finite and in (0, 1]"
        )

    query = _probability_vector("query probabilities", query_probabilities)
    source = _probability_vector("source probabilities", source_probabilities)
    identifiers, ranks = _validate_support(support_ids, support_ranks)
    if require_frozen_support:
        expected = select_support_ids(query, source, support_mode)
        if identifiers != expected:
            raise ContextProgramValidityError(
                "support IDs do not match the frozen pre-OV selector"
            )

    query_token = tokens[query_position]
    source_token = tokens[source_position]
    prior_positions: dict[int, list[int]] = {}
    for position, token_id in enumerate(tokens[:query_position]):
        prior_positions.setdefault(token_id, []).append(position)

    mode_values = {
        SUPPORT_QUERY: (1.0, 0.0, 0.0),
        SUPPORT_SOURCE: (0.0, 1.0, 0.0),
        SUPPORT_MIXED: (0.0, 0.0, 1.0),
    }[support_mode]
    rows: list[FeatureRow] = []
    for token_id, rank in zip(identifiers, ranks, strict=True):
        query_probability = float(query[token_id])
        source_probability = float(source[token_id])
        query_log_probability = math.log(
            max(query_probability, LOG_PROBABILITY_FLOOR)
        )
        source_log_probability = math.log(
            max(source_probability, LOG_PROBABILITY_FLOOR)
        )
        occurrences = prior_positions.get(token_id, ())
        nearest_distance = (
            query_position - occurrences[-1]
            if occurrences
            else query_position + 1
        )
        row = {
            "query_position": float(query_position),
            "source_position": float(source_position),
            "relative_distance": float(query_position - source_position),
            "attention_probability": attention,
            "log_attention_probability": math.log(attention),
            "support_rank": float(rank),
            "query_log_probability": query_log_probability,
            "source_log_probability": source_log_probability,
            "query_minus_source_log_probability": (
                query_log_probability - source_log_probability
            ),
            "candidate_is_query_token": float(token_id == query_token),
            "candidate_is_source_token": float(token_id == source_token),
            "candidate_prior_count": float(len(occurrences)),
            "candidate_nearest_prior_distance": float(nearest_distance),
            "support_is_query": mode_values[0],
            "support_is_source": mode_values[1],
            "support_is_mixed": mode_values[2],
        }
        if tuple(row) != FEATURE_NAMES or not all(
            math.isfinite(value) for value in row.values()
        ):
            raise ContextProgramValidityError("feature row construction failed")
        rows.append(row)
    return tuple(rows)


def build_all_allowed_feature_rows(
    *,
    token_ids: Sequence[int],
    query_probabilities: torch.Tensor,
    source_probabilities: torch.Tensor,
    query_position: int,
    source_position: int,
    attention_probability: float,
) -> dict[str, tuple[FeatureRow, ...]]:
    """Select all frozen supports once and build their allowed feature rows."""

    supports = select_all_supports(query_probabilities, source_probabilities)
    return {
        mode: build_allowed_feature_rows(
            token_ids=token_ids,
            query_probabilities=query_probabilities,
            source_probabilities=source_probabilities,
            query_position=query_position,
            source_position=source_position,
            attention_probability=attention_probability,
            support_mode=mode,
            support_ids=supports[mode],
            require_frozen_support=False,
        )
        for mode in SUPPORT_MODES
    }


def feature_matrix(rows: Sequence[Mapping[str, float]]) -> list[list[float]]:
    """Convert named feature rows to the frozen estimator column order."""

    matrix: list[list[float]] = []
    for row in rows:
        try:
            values = [float(row[name]) for name in FEATURE_NAMES]
        except (KeyError, TypeError, ValueError) as error:
            raise ContextProgramValidityError("malformed named feature row") from error
        if not all(math.isfinite(value) for value in values):
            raise ContextProgramValidityError("feature matrix contains nonfinite values")
        matrix.append(values)
    return matrix


def lift_sparse_targets(
    *, basis: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, dict[str, float]]:
    """Lift 20 predicted token coordinates into residual space in FP64.

    The API intentionally has no natural-vector argument.  For basis rows
    ``B`` and predicted coordinates ``y``, it returns the minimum-norm residual
    ``x`` satisfying ``B @ x = y`` using a thin QR factorization of ``B.T``.
    """

    if not torch.is_tensor(basis) or not torch.is_tensor(targets):
        raise ContextProgramValidityError("basis and targets must be torch tensors")
    if basis.shape != (TOP_K, D_MODEL) or targets.shape != (TOP_K,):
        raise ContextProgramValidityError(
            f"expected basis ({TOP_K}, {D_MODEL}) and targets ({TOP_K},)"
        )
    if not basis.is_floating_point() or not targets.is_floating_point():
        raise ContextProgramValidityError("basis and targets must be floating tensors")

    basis64 = basis.detach().to(dtype=torch.float64)
    targets64 = targets.detach().to(device=basis64.device, dtype=torch.float64)
    if not bool(torch.isfinite(basis64).all()) or not bool(
        torch.isfinite(targets64).all()
    ):
        raise ContextProgramValidityError("basis and targets must be finite")

    singular_values = torch.linalg.svdvals(basis64)
    threshold = singular_values[0] * RANK_RELATIVE_TOLERANCE
    rank = int((singular_values > threshold).sum())
    smallest = float(singular_values[-1])
    condition = (
        float(singular_values[0]) / smallest if smallest > 0.0 else math.inf
    )
    if rank != TOP_K or not math.isfinite(condition) or condition >= MAX_BASIS_CONDITION:
        raise ContextProgramValidityError(
            f"token basis rank/condition failure: rank={rank}, condition={condition}"
        )

    q_matrix, r_matrix = torch.linalg.qr(basis64.T, mode="reduced")
    coefficients = torch.linalg.solve_triangular(
        r_matrix.T, targets64[:, None], upper=False
    ).squeeze(1)
    reconstruction = q_matrix @ coefficients
    identity = torch.eye(TOP_K, dtype=torch.float64, device=basis64.device)
    orthogonality_error = float(
        torch.linalg.matrix_norm(q_matrix.T @ q_matrix - identity)
    )
    selected_error = torch.linalg.vector_norm(
        basis64 @ reconstruction - targets64
    )
    target_norm = torch.linalg.vector_norm(targets64)
    selected_relative_error = float(
        selected_error / target_norm.clamp_min(torch.finfo(torch.float64).tiny)
    )
    audits = {
        "basis_rank": float(rank),
        "basis_condition": condition,
        "q_orthogonality_error": orthogonality_error,
        "selected_value_relative_error": selected_relative_error,
        "reconstruction_l2_norm": float(torch.linalg.vector_norm(reconstruction)),
    }
    if (
        not bool(torch.isfinite(reconstruction).all())
        or orthogonality_error > MAX_Q_ORTHOGONALITY_ERROR
        or selected_relative_error > MAX_SELECTED_VALUE_RELATIVE_ERROR
    ):
        raise ContextProgramValidityError(
            f"target-only sparse lift numerical audit failed: {audits}"
        )
    return reconstruction, audits


def evaluate_sklearn_per_head(
    models_by_head: Mapping[int, Any],
    rows_by_head: Mapping[int, Sequence[Mapping[str, float]]],
) -> dict[int, tuple[float, ...]]:
    """Evaluate fitted per-head sklearn-style estimators without importing sklearn."""

    predictions: dict[int, tuple[float, ...]] = {}
    for head in sorted(rows_by_head):
        _validate_head(head)
        if head not in models_by_head:
            raise ContextProgramValidityError(f"missing fitted model for head {head}")
        matrix = feature_matrix(rows_by_head[head])
        model = models_by_head[head]
        if not callable(getattr(model, "predict", None)):
            raise ContextProgramValidityError(f"head {head} model has no predict method")
        raw = model.predict(matrix)
        if hasattr(raw, "reshape") and hasattr(raw, "tolist"):
            values = raw.reshape(-1).tolist()
        else:
            values = list(raw)
        result = tuple(float(value) for value in values)
        if len(result) != len(matrix) or not all(math.isfinite(value) for value in result):
            raise ContextProgramValidityError(
                f"invalid fitted-model predictions for head {head}"
            )
        predictions[head] = result
    return predictions


def evaluate_pure_predictor(
    predict_row: PurePredictRow,
    rows_by_head: Mapping[int, Sequence[Mapping[str, float]]],
) -> dict[int, tuple[float, ...]]:
    """Evaluate a generated pure-Python ``predict_row`` implementation."""

    predictions: dict[int, tuple[float, ...]] = {}
    for head in sorted(rows_by_head):
        _validate_head(head)
        # Run through feature_matrix for the same named-feature validation used
        # by the fitted estimator, while retaining readable mappings at call time.
        feature_matrix(rows_by_head[head])
        values = tuple(float(predict_row(head, row)) for row in rows_by_head[head])
        if not all(math.isfinite(value) for value in values):
            raise ContextProgramValidityError(
                f"pure predictor returned nonfinite values for head {head}"
            )
        predictions[head] = values
    return predictions


def _validate_head(head: Any) -> int:
    value = _require_plain_int("head", head)
    if not 0 <= value < N_HEADS:
        raise ContextProgramValidityError(f"head must be in [0, {N_HEADS - 1}]")
    return value


def _ordered_complete_models(models_by_head: Mapping[int, Any]) -> tuple[Any, ...]:
    observed = set(models_by_head)
    expected = set(range(N_HEADS))
    if observed != expected:
        raise ContextProgramValidityError(
            "export requires exactly one fitted model for every GPT-2 head"
        )
    return tuple(models_by_head[head] for head in range(N_HEADS))


def _float_literal(value: Any) -> str:
    number = float(value)
    if not math.isfinite(number):
        raise ContextProgramValidityError("cannot export a nonfinite float")
    # Python's float repr is the shortest decimal string that round-trips to
    # the identical binary64 value.
    return repr(number)


def _flat_values(value: Any) -> list[Any]:
    if hasattr(value, "reshape") and hasattr(value, "tolist"):
        flattened = value.reshape(-1).tolist()
        return flattened if isinstance(flattened, list) else [flattened]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return list(value)
    return [value]


def _export_prelude(kind: str) -> list[str]:
    return [
        '"""Pure-Python GPT-2 layer-10 context-program predictor.',
        "",
        "Generated from fitted estimators; no sklearn runtime is required.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from collections.abc import Mapping",
        "",
        f"MODEL_KIND = {kind!r}",
        f"TARGET_LAYER = {TARGET_LAYER}",
        f"FEATURE_NAMES = {FEATURE_NAMES!r}",
        "",
    ]


def _export_dispatch() -> list[str]:
    lines = [
        "def predict_row(head: int, row: Mapping[str, float]) -> float:",
        '    """Predict one attention-normalized signed sparse coordinate."""',
    ]
    for head in range(N_HEADS):
        keyword = "if" if head == 0 else "elif"
        lines.append(f"    {keyword} head == {head}:")
        lines.append(f"        return _predict_head_{head}(row)")
    lines.extend(
        [
            "    else:",
            f'        raise ValueError("head must be in [0, {N_HEADS - 1}]")',
            "",
        ]
    )
    return lines


def export_per_head_ridge_predictor(models_by_head: Mapping[int, Any]) -> str:
    """Export 12 fitted scalar Ridge-style models as readable Python source.

    Estimators must expose scalar ``intercept_``, one-dimensional ``coef_``, and
    ``n_features_in_`` matching :data:`FEATURE_NAMES`.  Fit directly on the
    frozen raw features; preprocessing pipelines are intentionally unsupported.
    """

    models = _ordered_complete_models(models_by_head)
    lines = _export_prelude("per_head_ridge")
    for head, model in enumerate(models):
        if int(getattr(model, "n_features_in_", -1)) != len(FEATURE_NAMES):
            raise ContextProgramValidityError(
                f"ridge feature count changed for head {head}"
            )
        coefficients = _flat_values(getattr(model, "coef_", None))
        intercepts = _flat_values(getattr(model, "intercept_", None))
        if len(coefficients) != len(FEATURE_NAMES) or len(intercepts) != 1:
            raise ContextProgramValidityError(
                f"ridge must have one scalar output for head {head}"
            )
        lines.extend(
            [
                f"def _predict_head_{head}(row: Mapping[str, float]) -> float:",
                f"    value = {_float_literal(intercepts[0])}",
            ]
        )
        for name, coefficient in zip(FEATURE_NAMES, coefficients, strict=True):
            literal = _float_literal(coefficient)
            if float(coefficient) != 0.0:
                lines.append(f'    value += {literal} * float(row[{name!r}])')
        lines.extend(["    return value", ""])
    lines.extend(_export_dispatch())
    return "\n".join(lines)


def _tree_leaf_value(tree: Any, node: int, head: int) -> str:
    values = _flat_values(tree.value[node])
    if len(values) != 1:
        raise ContextProgramValidityError(
            f"decision tree must have one scalar output for head {head}"
        )
    return _float_literal(values[0])


def _export_tree_node(
    *, tree: Any, node: int, head: int, indentation: str
) -> list[str]:
    left = int(tree.children_left[node])
    right = int(tree.children_right[node])
    if left == right:
        return [f"{indentation}return {_tree_leaf_value(tree, node, head)}"]
    feature_index = int(tree.feature[node])
    if not 0 <= feature_index < len(FEATURE_NAMES) or left < 0 or right < 0:
        raise ContextProgramValidityError(
            f"invalid decision-tree node {node} for head {head}"
        )
    feature_name = FEATURE_NAMES[feature_index]
    threshold = _float_literal(tree.threshold[node])
    lines = [f"{indentation}if float(row[{feature_name!r}]) <= {threshold}:"]
    lines.extend(
        _export_tree_node(
            tree=tree,
            node=left,
            head=head,
            indentation=indentation + "    ",
        )
    )
    lines.append(f"{indentation}else:")
    lines.extend(
        _export_tree_node(
            tree=tree,
            node=right,
            head=head,
            indentation=indentation + "    ",
        )
    )
    return lines


def export_per_head_decision_tree_predictor(
    models_by_head: Mapping[int, Any],
    *,
    maximum_depth: int = MAX_EXPORTED_TREE_DEPTH,
) -> str:
    """Export 12 fitted shallow DecisionTreeRegressors as pure Python source."""

    if (
        not isinstance(maximum_depth, int)
        or isinstance(maximum_depth, bool)
        or maximum_depth < 0
        or maximum_depth > MAX_EXPORTED_TREE_DEPTH
    ):
        raise ContextProgramValidityError(
            f"maximum_depth must be in [0, {MAX_EXPORTED_TREE_DEPTH}]"
        )
    models = _ordered_complete_models(models_by_head)
    lines = _export_prelude("per_head_shallow_decision_tree")
    for head, model in enumerate(models):
        if int(getattr(model, "n_features_in_", -1)) != len(FEATURE_NAMES):
            raise ContextProgramValidityError(
                f"tree feature count changed for head {head}"
            )
        if int(getattr(model, "n_outputs_", -1)) != 1:
            raise ContextProgramValidityError(
                f"tree must have one scalar output for head {head}"
            )
        tree = getattr(model, "tree_", None)
        required = (
            "children_left",
            "children_right",
            "feature",
            "threshold",
            "value",
            "max_depth",
        )
        if tree is None or any(not hasattr(tree, name) for name in required):
            raise ContextProgramValidityError(
                f"head {head} is not a fitted sklearn-style decision tree"
            )
        if int(tree.max_depth) > maximum_depth:
            raise ContextProgramValidityError(
                f"head {head} tree depth {tree.max_depth} exceeds {maximum_depth}"
            )
        lines.extend(
            [
                f"def _predict_head_{head}(row: Mapping[str, float]) -> float:",
                f"    # depth={int(tree.max_depth)}, nodes={int(tree.node_count)}",
            ]
        )
        lines.extend(
            _export_tree_node(
                tree=tree,
                node=0,
                head=head,
                indentation="    ",
            )
        )
        lines.append("")
    lines.extend(_export_dispatch())
    return "\n".join(lines)

