"""Checks on grouped partitioning and the leakage audit."""

from __future__ import annotations

import random

from sira.eval.splits import cluster_guides, make_grouped_split, make_random_split
from sira.schemas import (
    AssayContext,
    EndpointType,
    ObservationRecord,
    Provenance,
    reverse_complement,
)

BASES = "ACGU"


def guide_for(n: int) -> str:
    """A distinct 19mer per index, drawn at random so unrelated guides stay unrelated.

    A counting scheme would vary only the low positions and leave every guide
    above the identity threshold, which is the thing the clustering is meant to
    catch, so the fixture must not produce it by accident.
    """
    rng = random.Random(n)
    return "".join(rng.choice(BASES) for _ in range(19))


def record(gene: str, guide: str, value: float = 0.5, rid: str | None = None):
    return ObservationRecord(
        source_id="t",
        source_record_id=rid or f"{gene}:{guide}",
        target_id=gene,
        guide_sequence=guide,
        context=AssayContext(cell_context="HeLa", endpoint_type=EndpointType.MRNA_LEVEL),
        normalized_response=value,
        provenance=Provenance(source_id="t"),
    )


def corpus(n_genes: int = 20, per_gene: int = 10):
    out = []
    k = 0
    for g in range(n_genes):
        for _ in range(per_gene):
            out.append(record(f"GENE{g:02d}", guide_for(k)))
            k += 1
    return out


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #


def test_exact_duplicates_share_a_cluster():
    g = guide_for(5)
    clusters = cluster_guides([g, g, guide_for(900000)])
    assert clusters[g] is not None
    assert len(set(clusters.values())) == 2


def test_reverse_complement_duplicates_share_a_cluster():
    g = "ACGUACGUACGUACGUACG"
    clusters = cluster_guides([g, reverse_complement(g)])
    assert clusters[g] == clusters[reverse_complement(g)]


def test_guides_differing_in_three_of_nineteen_positions_cluster_together():
    a = "ACGUACGUACGUACGUACG"
    b = "ACGUACGUACGUACGUAAA"  # 16 of 19 identical, which is above 80 percent
    assert cluster_guides([a, b])[a] == cluster_guides([a, b])[b]


def test_distant_guides_stay_apart():
    a = "AAAAAAAAAAAAAAAAAAA"
    b = "GGGGGGGGGGGGGGGGGGG"
    clusters = cluster_guides([a, b])
    assert clusters[a] != clusters[b]


# --------------------------------------------------------------------------- #
# Grouped split
# --------------------------------------------------------------------------- #


def test_no_gene_appears_in_two_partitions():
    split = make_grouped_split(corpus())
    train = {r.group_key for r in split.train}
    cal = {r.group_key for r in split.calibration}
    test = {r.group_key for r in split.test}
    assert not train & test
    assert not cal & test
    assert not train & cal


def test_every_partition_is_non_empty_and_accounts_for_the_records():
    records = corpus()
    split = make_grouped_split(records)
    total = len(split.train) + len(split.calibration) + len(split.test)
    assert total + split.audit.removed_from_development == len(records)
    assert split.train and split.calibration and split.test


def test_split_is_reproducible_from_its_seed():
    a = make_grouped_split(corpus(), seed=7)
    b = make_grouped_split(corpus(), seed=7)
    assert a.audit.test_genes == b.audit.test_genes


def test_a_different_seed_chooses_different_test_genes():
    a = make_grouped_split(corpus(), seed=1)
    b = make_grouped_split(corpus(), seed=2)
    assert a.audit.test_genes != b.audit.test_genes


def test_a_near_duplicate_of_a_test_guide_is_removed_from_development():
    records = corpus()
    split = make_grouped_split(records)
    test_guide = split.test[0].guide_sequence
    twin = test_guide[:-3] + "".join("A" if c != "A" else "C" for c in test_guide[-3:])

    development_gene = split.train[0].group_key
    records.append(record(development_gene, twin, rid="twin"))
    rebuilt = make_grouped_split(records)

    assert "twin" in rebuilt.audit.removed_record_ids
    assert rebuilt.audit.cross_partition_clusters >= 1
    assert all(r.source_record_id != "twin" for r in rebuilt.train + rebuilt.calibration)


def test_folds_cover_the_development_genes_exactly_once():
    split = make_grouped_split(corpus(), n_folds=5)
    development = {r.group_key for r in split.train + split.calibration}
    seen: list[str] = []
    for _, val in split.folds:
        seen.extend(val)
    assert sorted(seen) == sorted(development)


def test_fold_records_exclude_the_validation_genes_from_training():
    split = make_grouped_split(corpus())
    train, val = split.fold_records(0)
    assert not {r.group_key for r in train} & {r.group_key for r in val}
    assert val


def test_folds_never_touch_the_locked_test_set():
    split = make_grouped_split(corpus())
    test_genes = set(split.audit.test_genes)
    for train_genes, val_genes in split.folds:
        assert not set(train_genes) & test_genes
        assert not set(val_genes) & test_genes


# --------------------------------------------------------------------------- #
# Random split
# --------------------------------------------------------------------------- #


def test_random_split_mixes_genes_across_partitions():
    """The point of the random split is that it leaks, which is why it is secondary."""
    records = corpus()
    train, test = make_random_split(records)
    assert {r.group_key for r in train} & {r.group_key for r in test}
    assert len(train) + len(test) == len(records)
