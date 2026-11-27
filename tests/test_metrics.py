"""Checks on the grouped metrics."""

from __future__ import annotations

import pytest

from sira.eval.metrics import (
    by_group,
    evaluate_ranking,
    mean_absolute_error,
    paired_difference,
    spearman,
    top_k_regret,
)

# --------------------------------------------------------------------------- #
# Correlation
# --------------------------------------------------------------------------- #


def test_perfect_agreement_scores_one():
    y = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert spearman(y, y) == pytest.approx(1.0)


def test_reversed_order_scores_minus_one():
    y = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert spearman(y, list(reversed(y))) == pytest.approx(-1.0)


def test_correlation_is_rank_based_not_value_based():
    y = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert spearman(y, [v**3 for v in y]) == pytest.approx(1.0)


def test_a_constant_prediction_has_no_correlation_rather_than_zero():
    assert spearman([0.1, 0.2, 0.3, 0.4, 0.5], [0.3] * 5) is None


def test_a_constant_label_has_no_correlation():
    assert spearman([0.3] * 5, [0.1, 0.2, 0.3, 0.4, 0.5]) is None


def test_a_group_too_small_to_rank_is_not_scored():
    assert spearman([0.1, 0.9], [0.2, 0.8]) is None


def test_ties_do_not_depend_on_input_order():
    true = [0.1, 0.1, 0.3, 0.4, 0.5]
    a = spearman(true, [1.0, 2.0, 3.0, 4.0, 5.0])
    b = spearman(list(reversed(true)), [5.0, 4.0, 3.0, 2.0, 1.0])
    assert a == pytest.approx(b)


# --------------------------------------------------------------------------- #
# Error and regret
# --------------------------------------------------------------------------- #


def test_mean_absolute_error():
    assert mean_absolute_error([1.0, 2.0], [1.5, 1.5]) == pytest.approx(0.5)


def test_regret_is_zero_when_the_shortlist_matches_the_best():
    true = [0.9, 0.8, 0.7, 0.2, 0.1]
    assert top_k_regret(true, true, k=3) == pytest.approx(0.0)


def test_regret_measures_the_activity_given_up():
    true = [0.9, 0.8, 0.7, 0.2, 0.1]
    worst_first = [0.1, 0.2, 0.3, 0.9, 0.8]
    expected = (0.9 + 0.8 + 0.7) / 3 - (0.7 + 0.2 + 0.1) / 3
    assert top_k_regret(true, worst_first, k=3) == pytest.approx(expected)


def test_regret_is_never_negative():
    true = [0.5, 0.4, 0.3, 0.2, 0.1]
    assert top_k_regret(true, [0.1, 0.2, 0.3, 0.4, 0.5], k=3) >= 0


# --------------------------------------------------------------------------- #
# Grouping
# --------------------------------------------------------------------------- #


def test_a_metric_is_averaged_over_groups_not_over_records():
    """A large group must not outweigh a small one once both are scored."""
    groups = ["big"] * 50 + ["small"] * 5
    true = [0.1 * (i % 5) for i in range(50)] + [0.1, 0.2, 0.3, 0.4, 0.5]
    pred = list(true[:50]) + [0.5, 0.4, 0.3, 0.2, 0.1]
    score = by_group(groups, true, pred, spearman, "s")
    assert set(score.per_group) == {"big", "small"}
    assert score.per_group["small"] == pytest.approx(-1.0)
    assert score.macro == pytest.approx((score.per_group["big"] - 1.0) / 2)


def test_unscorable_groups_are_listed_not_counted_as_zero():
    groups = ["flat"] * 5 + ["ok"] * 5
    true = [0.3] * 5 + [0.1, 0.2, 0.3, 0.4, 0.5]
    pred = [0.1, 0.2, 0.3, 0.4, 0.5] * 2
    score = by_group(groups, true, pred, spearman, "s")
    assert score.skipped_groups == ["flat"]
    assert score.n_groups == 1
    assert score.macro == pytest.approx(1.0)


def test_small_groups_are_skipped():
    score = by_group(["a", "a"], [0.1, 0.9], [0.2, 0.8], spearman, "s")
    assert score.skipped_groups == ["a"]
    assert score.macro is None


def test_interval_brackets_the_macro_value():
    groups = [f"g{i // 6}" for i in range(36)]
    true = [0.1 * (i % 6) for i in range(36)]
    pred = [v + 0.01 for v in true]
    score = by_group(groups, true, pred, spearman, "s")
    lo, hi = score.interval()
    assert lo is not None and lo <= score.macro <= hi


def test_a_single_group_gives_no_interval():
    score = by_group(["g"] * 5, [0.1, 0.2, 0.3, 0.4, 0.5], [0.1, 0.2, 0.3, 0.4, 0.5], spearman, "s")
    assert score.interval() == (None, None)


# --------------------------------------------------------------------------- #
# Paired comparison
# --------------------------------------------------------------------------- #


def test_paired_difference_uses_only_the_genes_both_models_scored():
    groups = [f"g{i // 6}" for i in range(36)]
    true = [0.1 * (i % 6) for i in range(36)]
    good = by_group(groups, true, [v + 0.01 for v in true], spearman, "s")
    bad = by_group(groups, true, [-v for v in true], spearman, "s")
    cmp = paired_difference(good, bad)
    assert cmp["n_groups"] == 6
    assert cmp["difference"] == pytest.approx(2.0)
    assert cmp["ci_low"] <= cmp["difference"] <= cmp["ci_high"]


def test_identical_models_differ_by_zero():
    groups = [f"g{i // 6}" for i in range(36)]
    true = [0.1 * (i % 6) for i in range(36)]
    score = by_group(groups, true, [v + 0.01 for v in true], spearman, "s")
    cmp = paired_difference(score, score)
    assert cmp["difference"] == pytest.approx(0.0)


def test_report_row_exposes_the_counts_behind_the_numbers():
    groups = [f"g{i // 6}" for i in range(36)]
    true = [0.1 * (i % 6) for i in range(36)]
    row = evaluate_ranking("m", groups, true, [v + 0.01 for v in true]).as_row()
    assert row["records"] == 36
    assert row["groups_scored"] == 6
    assert row["groups_skipped"] == 0
    assert row["macro_spearman"] == pytest.approx(1.0)
