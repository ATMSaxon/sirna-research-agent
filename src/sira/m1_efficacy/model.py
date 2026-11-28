"""Efficacy predictors and the ranking service built on them.

Four models are compared, and the first two exist so the later two have to earn
their place. ``mean`` predicts the training mean for everything, which fixes the
score a model gets for learning nothing. ``ridge`` is a linear model on positional
one-hot columns. ``gbm`` adds composition and non-linearity. ``ridge_bio`` and
``gbm_bio`` add the M2 block, which is the comparison RQ1 asks for.

Ranking is kept separate from prediction. An operational constraint is applied as
an eligibility filter first, and only the candidates that survive it are ordered
by the model, because multiplying an efficacy score by a constraint score would
produce a number that means nothing. Candidates whose intervals overlap are
reported as a tie rather than ordered by a difference the model cannot support.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from sira.m1_efficacy import encoding, rules
from sira.schemas import (
    CandidateRecord,
    EfficacyEstimate,
    EfficacyResult,
    FeatureVector,
    Status,
    input_hash,
)

TOOL_VERSION = "m1-efficacy/0.1.0"

MODEL_SPECS: dict[str, dict] = {
    "mean": {"kind": "mean", "blocks": ()},
    "ridge_seq": {"kind": "ridge", "blocks": ("onehot",)},
    "gbm_seq": {"kind": "gbm", "blocks": ("onehot", "kmer")},
    "ridge_seq_bio": {"kind": "ridge", "blocks": ("onehot", "biophysics")},
    "gbm_seq_bio": {"kind": "gbm", "blocks": ("onehot", "kmer", "biophysics")},
    "reynolds_rules": {"kind": "rules", "blocks": (), "rule_set": "reynolds"},
    "uitei_rules": {"kind": "rules", "blocks": (), "rule_set": "uitei"},
}


@dataclass
class EfficacyModel:
    """A fitted predictor together with everything needed to apply it again."""

    model_id: str
    kind: str
    blocks: tuple[str, ...]
    estimator: object | None = None
    scaler: StandardScaler | None = None
    biophysics_names: list[str] = field(default_factory=list)
    column_names: list[str] = field(default_factory=list)
    training_mean: float = 0.0
    residual_scale: float = 0.0
    seed: int = 0
    # A published rule set returns a count of satisfied criteria, which is on no
    # particular scale. Two numbers map it onto the response scale so that the
    # error columns can be read beside the other models; the ordering a rule set
    # produces does not depend on them.
    rule_set: str = ""
    rule_slope: float = 0.0
    rule_intercept: float = 0.0

    @property
    def uses_biophysics(self) -> bool:
        return "biophysics" in self.blocks

    def _matrix(self, guides: list[str], vectors: list[FeatureVector] | None) -> np.ndarray:
        x, _ = encoding.build(
            guides,
            blocks=self.blocks,
            vectors=vectors,
            biophysics_names=self.biophysics_names or None,
        )
        return x

    def predict(self, guides: list[str], vectors: list[FeatureVector] | None = None) -> np.ndarray:
        if self.kind == "rules":
            counts = np.array([rules.score(self.rule_set, g) for g in guides], dtype=np.float64)
            return self.rule_intercept + self.rule_slope * counts
        if self.kind == "mean" or self.estimator is None:
            return np.full(len(guides), self.training_mean)
        x = self._matrix(guides, vectors)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        return np.asarray(self.estimator.predict(x), dtype=np.float64)


def fit(
    model_id: str,
    guides: list[str],
    targets: list[float],
    vectors: list[FeatureVector] | None = None,
    seed: int = 0,
) -> EfficacyModel:
    """Fit one of the named models on the development partition."""
    spec = MODEL_SPECS[model_id]
    kind, blocks = spec["kind"], tuple(spec["blocks"])
    y = np.asarray(targets, dtype=np.float64)

    model = EfficacyModel(
        model_id=model_id,
        kind=kind,
        blocks=blocks,
        training_mean=float(y.mean()) if len(y) else 0.0,
        seed=seed,
    )
    if kind == "mean":
        model.residual_scale = float(np.std(y)) if len(y) else 0.0
        return model

    if kind == "rules":
        model.rule_set = spec["rule_set"]
        counts = np.array([rules.score(model.rule_set, g) for g in guides], dtype=np.float64)
        if len(y) and float(np.std(counts)) > 0:
            model.rule_slope, model.rule_intercept = np.polyfit(counts, y, 1)
        else:
            model.rule_intercept = model.training_mean
        model.residual_scale = float(np.std(y - model.predict(guides)))
        return model

    if "biophysics" in blocks:
        if not vectors:
            raise ValueError(f"model '{model_id}' needs biophysics features")
        _, names = encoding.biophysics(vectors)
        model.biophysics_names = names

    x, column_names = encoding.build(
        guides, blocks=blocks, vectors=vectors, biophysics_names=model.biophysics_names or None
    )
    model.column_names = column_names

    if kind == "ridge":
        model.scaler = StandardScaler().fit(x)
        estimator = Ridge(alpha=10.0, random_state=None)
        estimator.fit(model.scaler.transform(x), y)
    elif kind == "gbm":
        estimator = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, max_depth=6, l2_regularization=1.0, random_state=seed
        )
        estimator.fit(x, y)
    else:
        raise ValueError(f"unknown model kind '{kind}'")

    model.estimator = estimator
    model.residual_scale = float(np.std(y - model.predict(guides, vectors)))
    return model


# --------------------------------------------------------------------------- #
# Ranking service
# --------------------------------------------------------------------------- #


def rank(
    model: EfficacyModel,
    candidates: list[CandidateRecord],
    request_id: str,
    vectors: list[FeatureVector] | None = None,
    shortlist_size: int = 3,
    interval_width: float = 1.96,
) -> EfficacyResult:
    """Predict for eligible candidates and return an ordered shortlist with its ties.

    Ineligible candidates are filtered out before ranking and reported as
    inapplicable, so a candidate that failed a strand check never appears in a
    shortlist with a number beside it.
    """
    digest = input_hash(
        {
            "model": model.model_id,
            "guides": [c.guide_sequence for c in candidates],
            "features": bool(vectors),
        }
    )
    eligible = [c for c in candidates if c.eligible]
    if not eligible:
        return EfficacyResult(
            request_id=request_id,
            tool_version=TOOL_VERSION,
            input_hash=digest,
            status=Status.INSUFFICIENT_DATA,
            error="no candidate passed the strand and complementarity checks",
            model_id=model.model_id,
        )

    endpoints = {c.context.endpoint_type for c in eligible}
    if len(endpoints) > 1:
        return EfficacyResult(
            request_id=request_id,
            tool_version=TOOL_VERSION,
            input_hash=digest,
            status=Status.UNSUPPORTED_CONTEXT,
            error=(
                "candidates span more than one endpoint "
                f"({', '.join(sorted(e.value for e in endpoints))}), which cannot be ranked "
                "on one scale"
            ),
            model_id=model.model_id,
        )

    by_id = {v.candidate_id: v for v in vectors} if vectors else {}
    subset: list[FeatureVector] | None = None
    warnings: list[str] = []
    if model.uses_biophysics:
        missing = [c.candidate_id for c in eligible if c.candidate_id not in by_id]
        if missing:
            return EfficacyResult(
                request_id=request_id,
                tool_version=TOOL_VERSION,
                input_hash=digest,
                status=Status.INSUFFICIENT_DATA,
                error=f"{len(missing)} candidates have no biophysics features",
                model_id=model.model_id,
            )
        subset = [by_id[c.candidate_id] for c in eligible]

    predictions = model.predict([c.guide_sequence for c in eligible], subset)
    half = interval_width * model.residual_scale

    estimates: list[EfficacyEstimate] = []
    endpoint = next(iter(endpoints))
    for candidate, value in zip(eligible, predictions, strict=True):
        flags = list(candidate.eligibility_flags)
        estimates.append(
            EfficacyEstimate(
                candidate_id=candidate.candidate_id,
                predicted_inhibition=float(value),
                interval_low=float(value - half),
                interval_high=float(value + half),
                endpoint_type=endpoint,
                applicable=True,
                applicability_flags=flags,
            )
        )
    for candidate in candidates:
        if candidate.eligible:
            continue
        warnings.append(
            f"{candidate.candidate_id} excluded: {'; '.join(candidate.eligibility_flags)}"
        )

    order = sorted(estimates, key=lambda e: -e.predicted_inhibition)
    shortlist = [e.candidate_id for e in order[:shortlist_size]]
    ties = _overlapping_groups(order[: max(shortlist_size * 2, shortlist_size + 2)])

    return EfficacyResult(
        request_id=request_id,
        tool_version=TOOL_VERSION,
        input_hash=digest,
        estimates=order,
        shortlist=shortlist,
        ties=ties,
        model_id=model.model_id,
        warnings=warnings,
    )


def _overlapping_groups(ordered: list[EfficacyEstimate]) -> list[list[str]]:
    """Runs of candidates whose intervals overlap, which the report states as ties."""
    groups: list[list[str]] = []
    current: list[EfficacyEstimate] = []
    for estimate in ordered:
        if not current:
            current = [estimate]
            continue
        lowest = min(e.interval_low for e in current if e.interval_low is not None)
        if estimate.interval_high is not None and estimate.interval_high >= lowest:
            current.append(estimate)
        else:
            if len(current) > 1:
                groups.append([e.candidate_id for e in current])
            current = [estimate]
    if len(current) > 1:
        groups.append([e.candidate_id for e in current])
    return groups
