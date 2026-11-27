"""Grouped partitions for sequence evaluation, with the leakage audit that justifies them.

Partitioning is by target gene, because a model that has seen other guides against
the same transcript is not being asked the question RQ1 poses. Roughly a fifth of
the genes are locked away as the test set, and the rest support grouped cross
validation and a separate calibration partition.

Holding genes out is not enough on its own. Two guides against different genes can
still be near duplicates, so guides are clustered by sequence identity and any
development cluster that reaches into the test set is removed, with the count of
removals reported rather than absorbed.

A random split is produced alongside the grouped one. It exists to show how much
the grouped result differs from the optimistic number, and it is never the headline
result.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from sira.schemas import ObservationRecord, reverse_complement

IDENTITY_THRESHOLD = 0.80
BAND_COUNT = 4


# --------------------------------------------------------------------------- #
# Near-duplicate clustering
# --------------------------------------------------------------------------- #


def _canonical(guide: str) -> str:
    """One representative per guide and its reverse complement."""
    return min(guide, reverse_complement(guide))


def _bands(seq: str, count: int = BAND_COUNT) -> list[tuple[int, str]]:
    """Split a sequence into contiguous bands, indexed by position.

    If two equal length sequences differ in at most ``count - 1`` positions, at
    least one band is identical, so banding finds every pair above the identity
    threshold without comparing all pairs.
    """
    size = len(seq) // count
    return [
        (i, seq[i * size : (i + 1) * size if i < count - 1 else len(seq)]) for i in range(count)
    ]


def _identity(a: str, b: str) -> float:
    if len(a) != len(b):
        return 0.0
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cluster_guides(guides: Sequence[str], threshold: float = IDENTITY_THRESHOLD) -> dict[str, int]:
    """Map each guide to a cluster id, joining guides at or above the identity threshold.

    Exact duplicates and reverse complement duplicates land in the same cluster
    because the canonical form collapses them before banding.
    """
    canon = [_canonical(g) for g in guides]
    parent = list(range(len(canon)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    buckets: dict[tuple[int, str, int], list[int]] = defaultdict(list)
    for i, c in enumerate(canon):
        for pos, band in _bands(c):
            buckets[(pos, band, len(c))].append(i)

    for members in buckets.values():
        for a_pos, a in enumerate(members):
            for b in members[a_pos + 1 :]:
                if find(a) != find(b) and _identity(canon[a], canon[b]) >= threshold:
                    union(a, b)

    return {g: find(i) for i, g in enumerate(guides)}


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #


@dataclass
class SplitAudit:
    """What the partitioning did, including what it had to throw away."""

    n_records: int = 0
    n_genes: int = 0
    test_genes: list[str] = field(default_factory=list)
    calibration_genes: list[str] = field(default_factory=list)
    n_clusters: int = 0
    exact_duplicate_pairs: int = 0
    cross_partition_clusters: int = 0
    removed_from_development: int = 0
    removed_record_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return "\n".join(
            [
                f"records: {self.n_records} across {self.n_genes} genes",
                f"test genes ({len(self.test_genes)}): {', '.join(self.test_genes)}",
                f"calibration genes ({len(self.calibration_genes)}):"
                f" {', '.join(self.calibration_genes)}",
                f"near-duplicate clusters: {self.n_clusters}",
                f"clusters spanning development and test: {self.cross_partition_clusters}",
                f"development records removed for test overlap: {self.removed_from_development}",
                *[f"note: {n}" for n in self.notes],
            ]
        )


@dataclass
class GroupedSplit:
    """A locked test partition, a calibration partition and the training pool."""

    train: list[ObservationRecord]
    calibration: list[ObservationRecord]
    test: list[ObservationRecord]
    folds: list[tuple[list[str], list[str]]]
    audit: SplitAudit

    def fold_records(self, index: int) -> tuple[list[ObservationRecord], list[ObservationRecord]]:
        """Training and validation records for one cross validation fold."""
        train_genes, val_genes = self.folds[index]
        train_set, val_set = set(train_genes), set(val_genes)
        pool = self.train + self.calibration
        return (
            [r for r in pool if r.group_key in train_set],
            [r for r in pool if r.group_key in val_set],
        )


def _assign_genes(
    genes: list[str], test_fraction: float, calibration_fraction: float, seed: int
) -> tuple[list[str], list[str], list[str]]:
    shuffled = sorted(genes)
    random.Random(seed).shuffle(shuffled)
    n_test = max(1, round(len(shuffled) * test_fraction))
    n_cal = max(1, round(len(shuffled) * calibration_fraction))
    test = sorted(shuffled[:n_test])
    calibration = sorted(shuffled[n_test : n_test + n_cal])
    train = sorted(shuffled[n_test + n_cal :])
    return train, calibration, test


def make_grouped_split(
    records: Iterable[ObservationRecord],
    test_fraction: float = 0.20,
    calibration_fraction: float = 0.15,
    n_folds: int = 5,
    seed: int = 20261127,
    threshold: float = IDENTITY_THRESHOLD,
) -> GroupedSplit:
    """Partition records by gene, then remove development records that leak into test."""
    records = list(records)
    audit = SplitAudit(n_records=len(records))

    by_gene: dict[str, list[ObservationRecord]] = defaultdict(list)
    for r in records:
        by_gene[r.group_key].append(r)
    genes = sorted(by_gene)
    audit.n_genes = len(genes)

    train_genes, cal_genes, test_genes = _assign_genes(
        genes, test_fraction, calibration_fraction, seed
    )
    audit.test_genes = test_genes
    audit.calibration_genes = cal_genes

    clusters = cluster_guides([r.guide_sequence for r in records], threshold)
    audit.n_clusters = len(set(clusters.values()))
    seen: dict[str, int] = {}
    for r in records:
        seen[r.guide_sequence] = seen.get(r.guide_sequence, 0) + 1
    audit.exact_duplicate_pairs = sum(c - 1 for c in seen.values() if c > 1)

    test_set = set(test_genes)
    test_clusters = {clusters[r.guide_sequence] for r in records if r.group_key in test_set}

    train, calibration, test = [], [], []
    cross: set[int] = set()
    for r in records:
        gene = r.group_key
        if gene in test_set:
            test.append(r)
            continue
        if clusters[r.guide_sequence] in test_clusters:
            cross.add(clusters[r.guide_sequence])
            audit.removed_from_development += 1
            audit.removed_record_ids.append(r.source_record_id)
            continue
        (calibration if gene in set(cal_genes) else train).append(r)

    audit.cross_partition_clusters = len(cross)
    if audit.removed_from_development:
        audit.notes.append(
            f"{audit.removed_from_development} development records shared a "
            f"{threshold:.0%} identity cluster with a test guide and were removed"
        )

    remaining = sorted({r.group_key for r in train + calibration})
    rng = random.Random(seed + 1)
    rng.shuffle(remaining)
    folds: list[tuple[list[str], list[str]]] = []
    for k in range(n_folds):
        val = sorted(remaining[k::n_folds])
        folds.append((sorted(g for g in remaining if g not in set(val)), val))

    return GroupedSplit(train, calibration, test, folds, audit)


def make_random_split(
    records: Iterable[ObservationRecord], test_fraction: float = 0.20, seed: int = 20261127
) -> tuple[list[ObservationRecord], list[ObservationRecord]]:
    """A record level split, used only to show how optimistic ignoring genes would be."""
    records = list(records)
    rng = random.Random(seed)
    order = list(range(len(records)))
    rng.shuffle(order)
    cut = round(len(records) * test_fraction)
    test_idx = set(order[:cut])
    return (
        [r for i, r in enumerate(records) if i not in test_idx],
        [r for i, r in enumerate(records) if i in test_idx],
    )
