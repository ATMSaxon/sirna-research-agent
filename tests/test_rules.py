"""The published rule sets, checked against sequences built to satisfy or break them.

The rules are stated on the sense strand and the project stores the guide, so the
orientation is the part most easily got wrong, and it is checked first.
"""

from __future__ import annotations

import pytest

from sira.m1_efficacy import model as m1
from sira.m1_efficacy.rules import reynolds_score, uitei_score
from sira.schemas import reverse_complement


def guide_for(sense: str) -> str:
    """The guide strand whose sense strand is the given sequence."""
    return reverse_complement(sense)


def test_the_rules_are_read_on_the_sense_strand():
    """Position 19 of the sense strand is the one the criteria ask about."""
    ends_in_a = guide_for("GCGCGCGCGUGCGCGCGCA")
    ends_in_g = guide_for("GCGCGCGCGUGCGCGCGCG")
    assert reynolds_score(ends_in_a) == reynolds_score(ends_in_g) + 2


def test_a_sequence_meeting_every_reynolds_criterion_scores_eight():
    sense = "AUACAGUGUUCAUAAGCUA"
    assert len(sense) == 19
    assert reynolds_score(guide_for(sense)) == 8


def test_a_sequence_meeting_no_reynolds_criterion_scores_zero():
    sense = "GGCCGGCCGGCCGGCCGGC"
    assert reynolds_score(guide_for(sense)) == 0


def test_the_uitei_criteria_are_counted_independently():
    full = "GUACAGUGUUCAUAAGCUA"
    assert uitei_score(guide_for(full)) == 4
    # Position 1 moved to A, which drops the second criterion and nothing else.
    assert uitei_score(guide_for("A" + full[1:])) == 3


def test_a_short_sequence_scores_nothing_rather_than_raising():
    assert reynolds_score("ACGU") == 0
    assert uitei_score("ACGU") == 0


def test_the_rule_models_order_candidates_by_their_criteria():
    """Calibration maps the count onto the response scale and keeps the order."""
    good = guide_for("AUACAGUGUUCAUAAGCUA")
    bad = guide_for("GGCCGGCCGGCCGGCCGGC")
    fitted = m1.fit("reynolds_rules", [good, bad, good, bad], [0.8, 0.2, 0.7, 0.3])
    predictions = fitted.predict([good, bad])
    assert predictions[0] > predictions[1]


def test_a_rule_model_needs_no_features():
    fitted = m1.fit("uitei_rules", [guide_for("GUACAGUGUUCAUAAGCUA")], [0.5])
    assert fitted.predict([guide_for("GUACAGUGUUCAUAAGCUA")]) == pytest.approx([0.5], abs=0.2)
