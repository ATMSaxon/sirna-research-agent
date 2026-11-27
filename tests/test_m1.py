"""Checks on candidate construction, encoding and the ranking service."""

from __future__ import annotations

import random

import numpy as np
import pytest

from sira.m1_efficacy import encoding
from sira.m1_efficacy import model as m1
from sira.m1_efficacy.candidates import enumerate_windows, from_sequence
from sira.m2_biophysics.features import compute_one
from sira.schemas import (
    AssayContext,
    EndpointType,
    Status,
    StrandConvention,
    reverse_complement,
)

GUIDE = "UUCUCUGGAAUGCCUGCAC"
CTX = AssayContext(cell_context="HeLa", endpoint_type=EndpointType.MRNA_LEVEL)
FLANK = "GCAUGCAUGCAUGCAUGCA"


def window_for(guide: str) -> str:
    return FLANK + reverse_complement(guide) + FLANK


# --------------------------------------------------------------------------- #
# Candidate checks
# --------------------------------------------------------------------------- #


def test_a_complementary_guide_is_eligible_and_its_strand_is_confirmed():
    c = from_sequence("c", GUIDE, CTX, target_window=window_for(GUIDE))
    assert c.eligible
    assert c.strand_convention is StrandConvention.GUIDE_ANTISENSE
    assert c.site_start == len(FLANK)


def test_a_passenger_strand_is_refused_and_named_rather_than_flipped():
    passenger = reverse_complement(GUIDE)
    c = from_sequence("c", passenger, CTX, target_window=window_for(GUIDE))
    assert not c.eligible
    assert c.strand_convention is StrandConvention.PASSENGER_SENSE
    assert any("passenger strand" in f for f in c.eligibility_flags)
    assert c.guide_sequence == passenger


def test_an_unrelated_sequence_is_refused():
    c = from_sequence("c", "AAAAAAAAAAAAAAAAAAA", CTX, target_window=window_for(GUIDE))
    assert not c.eligible
    assert any("not complementary" in f for f in c.eligibility_flags)


def test_a_guide_of_the_wrong_length_is_refused():
    c = from_sequence("c", "ACGUACG", CTX)
    assert not c.eligible
    assert any("length" in f for f in c.eligibility_flags)


def test_without_a_window_the_strand_is_flagged_as_unverified():
    c = from_sequence("c", GUIDE, CTX)
    assert c.eligible
    assert any("unverified" in f for f in c.eligibility_flags)


def test_enumerated_windows_are_all_complementary_to_their_sites():
    transcript = "".join(random.Random(3).choice("ACGU") for _ in range(120))
    candidates = enumerate_windows(transcript, CTX, target_id="TX", step=7)
    assert candidates
    for c in candidates:
        assert c.eligible
        assert reverse_complement(c.guide_sequence) in c.target_site


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #


def test_onehot_sets_one_column_per_position():
    x, names = encoding.onehot([GUIDE])
    assert x.shape == (1, len(GUIDE) * 4)
    assert x.sum() == len(GUIDE)
    assert names[0] == "pos1_A"


def test_kmer_frequencies_sum_to_one():
    x, names = encoding.kmer([GUIDE], k=2)
    assert len(names) == 16
    assert x.sum() == pytest.approx(1.0)


def test_biophysics_block_keeps_only_features_every_candidate_has():
    with_window = compute_one(from_sequence("a", GUIDE, CTX, target_window=window_for(GUIDE)))[0]
    without = compute_one(from_sequence("b", GUIDE, CTX))[0]
    _, names = encoding.biophysics([with_window, without])
    assert "p_unpaired_site" not in names
    assert "dg_duplex" in names


def test_building_an_unknown_block_is_refused():
    with pytest.raises(ValueError):
        encoding.build([GUIDE], blocks=("mystery",))


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def guides(n: int) -> list[str]:
    rng = random.Random(11)
    return ["".join(rng.choice("ACGU") for _ in range(19)) for _ in range(n)]


def test_the_mean_model_predicts_the_training_mean_for_everything():
    fitted = m1.fit("mean", guides(20), [0.2] * 10 + [0.8] * 10)
    predicted = fitted.predict(guides(5))
    assert np.allclose(predicted, 0.5)


def test_a_ridge_model_recovers_a_signal_it_was_trained_on():
    """The label is built from the guide, so a model that learns nothing fails this."""
    train = guides(400)
    target = [g.count("G") / 19 for g in train]
    fitted = m1.fit("ridge_seq", train, target)
    predicted = fitted.predict(train)
    assert np.corrcoef(predicted, target)[0, 1] > 0.9


def test_a_biophysics_model_refuses_to_fit_without_features():
    with pytest.raises(ValueError):
        m1.fit("ridge_seq_bio", guides(10), [0.5] * 10)


# --------------------------------------------------------------------------- #
# Ranking service
# --------------------------------------------------------------------------- #


def fitted_mean_model(value: float = 0.5, spread: float = 0.0):
    model = m1.fit("mean", guides(10), [value] * 10)
    model.residual_scale = spread
    return model


def test_ranking_orders_by_prediction_and_shortlists_the_top():
    train = guides(300)
    model = m1.fit("ridge_seq", train, [g.count("G") / 19 for g in train])
    candidates = [
        from_sequence(f"c{i}", g, CTX, target_window=window_for(g))
        for i, g in enumerate(guides(10))
    ]
    result = m1.rank(model, candidates, request_id="r", shortlist_size=3)
    assert result.status is Status.OK
    values = [e.predicted_inhibition for e in result.estimates]
    assert values == sorted(values, reverse=True)
    assert result.shortlist == [e.candidate_id for e in result.estimates[:3]]


def test_an_ineligible_candidate_never_reaches_the_ranking():
    good = from_sequence("good", GUIDE, CTX, target_window=window_for(GUIDE))
    bad = from_sequence("bad", reverse_complement(GUIDE), CTX, target_window=window_for(GUIDE))
    result = m1.rank(fitted_mean_model(), [good, bad], request_id="r")
    assert [e.candidate_id for e in result.estimates] == ["good"]
    assert any("bad excluded" in w for w in result.warnings)


def test_all_candidates_ineligible_reports_insufficient_data():
    bad = from_sequence("bad", reverse_complement(GUIDE), CTX, target_window=window_for(GUIDE))
    result = m1.rank(fitted_mean_model(), [bad], request_id="r")
    assert result.status is Status.INSUFFICIENT_DATA
    assert not result.usable()


def test_mixed_endpoints_are_refused_rather_than_ranked_on_one_scale():
    reporter = AssayContext(cell_context="HeLa", endpoint_type=EndpointType.REPORTER_FLUORESCENCE)
    a = from_sequence("a", GUIDE, CTX, target_window=window_for(GUIDE))
    b = from_sequence("b", GUIDE, reporter, target_window=window_for(GUIDE))
    result = m1.rank(fitted_mean_model(), [a, b], request_id="r")
    assert result.status is Status.UNSUPPORTED_CONTEXT
    assert "endpoint" in result.error


def test_overlapping_intervals_are_reported_as_a_tie():
    model = fitted_mean_model(spread=0.5)
    candidates = [
        from_sequence(f"c{i}", g, CTX, target_window=window_for(g)) for i, g in enumerate(guides(4))
    ]
    result = m1.rank(model, candidates, request_id="r")
    assert result.ties
    assert len(result.ties[0]) > 1


def test_separated_predictions_are_not_called_a_tie():
    """Distinct predictions with no interval width leave nothing overlapping."""
    train = guides(300)
    model = m1.fit("ridge_seq", train, [g.count("G") / 19 for g in train])
    model.residual_scale = 0.0
    candidates = [
        from_sequence(f"c{i}", g, CTX, target_window=window_for(g)) for i, g in enumerate(guides(4))
    ]
    result = m1.rank(model, candidates, request_id="r")
    values = [e.predicted_inhibition for e in result.estimates]
    assert len(set(values)) == len(values)
    assert result.ties == []


def test_a_biophysics_model_refuses_to_rank_candidates_without_features():
    train = guides(60)
    vectors = [
        compute_one(from_sequence(f"t{i}", g, CTX, target_window=window_for(g)))[0]
        for i, g in enumerate(train)
    ]
    model = m1.fit("ridge_seq_bio", train, [g.count("G") / 19 for g in train], vectors)
    candidates = [from_sequence("c0", GUIDE, CTX, target_window=window_for(GUIDE))]
    result = m1.rank(model, candidates, request_id="r", vectors=None)
    assert result.status is Status.INSUFFICIENT_DATA
    assert "biophysics features" in result.error
