"""Grouped metrics for ranking quality, with paired intervals over the grouping unit.

A single pooled correlation over all records would be dominated by the spread
between genes rather than by the ordering within a gene, which is the ordering a
researcher acts on. Every metric here is therefore computed inside a group and
then averaged across groups, and the bootstrap resamples groups rather than
records so the interval reflects how few independent targets there really are.

Groups that cannot support a correlation are excluded and counted rather than
scored as zero, because a group with one distinct label carries no ranking
information and silently scoring it as zero would understate every model equally
and flatter none.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

MIN_GROUP_SIZE = 5


def _rank(values: Sequence[float]) -> list[float]:
    """Average ranks, so ties do not depend on the input order."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        shared = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = shared
        i = j + 1
    return ranks


def spearman(y_true: Sequence[float], y_pred: Sequence[float]) -> float | None:
    """Rank correlation, or ``None`` when either side has no variation to correlate."""
    if len(y_true) < MIN_GROUP_SIZE:
        return None
    if len(set(y_true)) < 2 or len(set(y_pred)) < 2:
        return None
    a, b = _rank(y_true), _rank(y_pred)
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    if da == 0 or db == 0:
        return None
    return num / (da * db)


def mean_absolute_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred, strict=True)) / len(y_true)


def top_k_regret(y_true: Sequence[float], y_pred: Sequence[float], k: int = 3) -> float:
    """How much activity is lost by following the model's shortlist instead of the best one.

    Zero means the model's top ``k`` are as active on average as the true top ``k``.
    The value is on the label's own scale, so it only compares within one assay.
    """
    k = min(k, len(y_true))
    chosen = sorted(range(len(y_pred)), key=lambda i: -y_pred[i])[:k]
    oracle = sorted(y_true, reverse=True)[:k]
    return sum(oracle) / k - sum(y_true[i] for i in chosen) / k


# --------------------------------------------------------------------------- #
# Grouped aggregation
# --------------------------------------------------------------------------- #


@dataclass
class GroupedScore:
    """One metric averaged over groups, with the groups it could not use."""

    name: str
    per_group: dict[str, float] = field(default_factory=dict)
    skipped_groups: list[str] = field(default_factory=list)

    @property
    def macro(self) -> float | None:
        if not self.per_group:
            return None
        return sum(self.per_group.values()) / len(self.per_group)

    @property
    def n_groups(self) -> int:
        return len(self.per_group)

    def interval(self, confidence: float = 0.95, draws: int = 2000, seed: int = 0) -> tuple:
        """Bootstrap interval over groups, which is the independent unit here."""
        keys = list(self.per_group)
        if len(keys) < 2:
            return (None, None)
        rng = random.Random(seed)
        means = []
        for _ in range(draws):
            sample = [self.per_group[rng.choice(keys)] for _ in keys]
            means.append(sum(sample) / len(sample))
        means.sort()
        lo = (1 - confidence) / 2
        return (means[int(lo * draws)], means[min(draws - 1, int((1 - lo) * draws))])


def by_group(
    group_keys: Sequence[str],
    y_true: Sequence[float],
    y_pred: Sequence[float],
    metric,
    name: str,
) -> GroupedScore:
    """Apply a metric inside each group, collecting the groups it could not score."""
    buckets: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for g, t, p in zip(group_keys, y_true, y_pred, strict=True):
        buckets[g][0].append(t)
        buckets[g][1].append(p)

    score = GroupedScore(name=name)
    for g, (t, p) in sorted(buckets.items()):
        if len(t) < MIN_GROUP_SIZE:
            score.skipped_groups.append(g)
            continue
        value = metric(t, p)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            score.skipped_groups.append(g)
        else:
            score.per_group[g] = float(value)
    return score


@dataclass
class RankingReport:
    """The set of numbers reported for one model on one partition."""

    model_id: str
    n_records: int
    spearman: GroupedScore
    mae: GroupedScore
    top3_regret: GroupedScore

    def as_row(self) -> dict[str, object]:
        lo, hi = self.spearman.interval()
        return {
            "model": self.model_id,
            "records": self.n_records,
            "groups_scored": self.spearman.n_groups,
            "groups_skipped": len(self.spearman.skipped_groups),
            "macro_spearman": self.spearman.macro,
            "spearman_ci_low": lo,
            "spearman_ci_high": hi,
            "macro_mae": self.mae.macro,
            "macro_top3_regret": self.top3_regret.macro,
        }


def evaluate_ranking(
    model_id: str,
    group_keys: Sequence[str],
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> RankingReport:
    return RankingReport(
        model_id=model_id,
        n_records=len(y_true),
        spearman=by_group(group_keys, y_true, y_pred, spearman, "macro_spearman"),
        mae=by_group(group_keys, y_true, y_pred, mean_absolute_error, "macro_mae"),
        top3_regret=by_group(group_keys, y_true, y_pred, top_k_regret, "macro_top3_regret"),
    )


def paired_difference(
    a: GroupedScore, b: GroupedScore, draws: int = 2000, seed: int = 0, confidence: float = 0.95
) -> dict[str, float | None]:
    """Difference between two models on the groups both of them scored.

    Pairing on shared groups is what makes the comparison meaningful when the two
    models fail to score on different subsets.
    """
    shared = sorted(set(a.per_group) & set(b.per_group))
    if len(shared) < 2:
        return {"difference": None, "ci_low": None, "ci_high": None, "n_groups": len(shared)}
    diffs = {g: a.per_group[g] - b.per_group[g] for g in shared}
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        sample = [diffs[rng.choice(shared)] for _ in shared]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo = (1 - confidence) / 2
    return {
        "difference": sum(diffs.values()) / len(diffs),
        "ci_low": means[int(lo * draws)],
        "ci_high": means[min(draws - 1, int((1 - lo) * draws))],
        "n_groups": len(shared),
    }
