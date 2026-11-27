"""Checks on the biophysics feature service."""

from __future__ import annotations

import pytest

from sira.m1_efficacy.candidates import from_sequence
from sira.m2_biophysics.features import FeatureSettings, compute, compute_one
from sira.schemas import AssayContext, EndpointType, Status, reverse_complement

GUIDE = "UUCUCUGGAAUGCCUGCAC"
CTX = AssayContext(cell_context="HeLa", endpoint_type=EndpointType.MRNA_LEVEL)


def window_for(guide: str, flank: str = "GCAUGCAUGCAUGCAUGCA") -> str:
    return flank + reverse_complement(guide) + flank


def candidate(guide: str = GUIDE, window: str | None = None, cid: str = "c1"):
    return from_sequence(cid, guide, CTX, target_window=window or window_for(guide))


# --------------------------------------------------------------------------- #
# Values carry their meaning
# --------------------------------------------------------------------------- #


def test_every_feature_has_a_unit_and_the_settings_that_produced_it():
    vector, _ = compute_one(candidate())
    assert len(vector.names) == len(vector.units) == len(vector.values)
    assert vector.settings["temperature_c"] == 37.0
    assert "vienna_version" in vector.settings


def test_free_energies_are_negative_and_probabilities_are_bounded():
    values = compute_one(candidate())[0].as_dict()
    assert values["dg_duplex"] < 0
    assert values["dg_seed_duplex"] < 0
    assert 0.0 <= values["p_unpaired_site"] <= 1.0
    assert 0.0 <= values["p_unpaired_seed_region"] <= 1.0


def test_gc_rich_guide_binds_more_tightly_than_au_rich_guide():
    gc = compute_one(candidate("GCGCGCGCGCGCGCGCGCG", cid="gc"))[0].as_dict()
    au = compute_one(candidate("AUAUAUAUAUAUAUAUAUA", cid="au"))[0].as_dict()
    assert gc["dg_duplex"] < au["dg_duplex"]
    assert gc["gc_fraction"] > au["gc_fraction"]


def test_end_stability_difference_follows_the_asymmetry_rule():
    """A guide with an AU-rich 5' end and a GC-rich 3' end has a positive difference."""
    guide = "AAUUAAUUACGCGGCGGCG"
    values = compute_one(candidate(guide, cid="asym"))[0].as_dict()
    assert values["dg_end_5prime"] > values["dg_end_3prime"]
    assert values["end_stability_difference"] > 0


def test_a_structured_target_site_is_less_accessible_than_an_unstructured_one():
    """Burying the site in a hairpin lowers the probability that it is unpaired."""
    guide = "UUCUCUGGAAUGCCUGCAC"
    site = reverse_complement(guide)
    open_window = "AAAAAAAAAAAAAAAAAAA" + site + "AAAAAAAAAAAAAAAAAAA"
    closed_window = reverse_complement(site) + site + reverse_complement(site)
    opened = compute_one(candidate(guide, open_window, cid="open"))[0].as_dict()
    closed = compute_one(candidate(guide, closed_window, cid="closed"))[0].as_dict()
    assert opened["p_unpaired_site"] > closed["p_unpaired_site"]
    assert opened["opening_energy_site"] < closed["opening_energy_site"]


# --------------------------------------------------------------------------- #
# Support is flagged rather than silently assumed
# --------------------------------------------------------------------------- #


def test_truncated_window_is_flagged():
    padded = "XXXXX" + window_for(GUIDE)
    _, flags = compute_one(candidate(GUIDE, padded, cid="trunc"))
    assert any("truncated" in f for f in flags)


def test_missing_window_drops_accessibility_and_says_so():
    cand = from_sequence("c", GUIDE, CTX)
    vector, flags = compute_one(cand)
    assert "p_unpaired_site" not in vector.as_dict()
    assert "dg_duplex" in vector.as_dict()
    assert any("no target window" in f for f in flags)


def test_non_complementary_window_is_flagged_not_computed():
    cand = from_sequence("c", GUIDE, CTX, target_window="A" * 57)
    vector, flags = compute_one(cand)
    assert "p_unpaired_site" not in vector.as_dict()
    assert any("not complementary" in f for f in flags)


def test_group_selection_restricts_the_feature_set():
    settings = FeatureSettings(groups=("composition",))
    values = compute_one(candidate(), settings)[0].as_dict()
    assert set(values) == {"gc_fraction", "u_fraction", "a_fraction", "guide_length"}


# --------------------------------------------------------------------------- #
# Batch behaviour
# --------------------------------------------------------------------------- #


def test_empty_batch_reports_insufficient_data_rather_than_an_empty_answer():
    result = compute([], request_id="r", cache_dir=None)
    assert result.status is Status.INSUFFICIENT_DATA
    assert not result.usable()


def test_batch_keeps_one_vector_per_candidate_in_order():
    cands = [candidate(cid=f"c{i}") for i in range(3)]
    result = compute(cands, request_id="r", cache_dir=None)
    assert result.status is Status.OK
    assert [f.candidate_id for f in result.features] == ["c0", "c1", "c2"]


def test_cache_returns_the_same_numbers_and_says_it_was_cached(tmp_path):
    cands = [candidate()]
    first = compute(cands, request_id="r1", cache_dir=tmp_path)
    second = compute(cands, request_id="r2", cache_dir=tmp_path)
    assert second.request_id == "r2"
    assert any("cache" in w for w in second.warnings)
    assert first.features[0].values == pytest.approx(second.features[0].values)


def test_changed_settings_do_not_hit_the_cache(tmp_path):
    cands = [candidate()]
    compute(cands, request_id="r1", cache_dir=tmp_path)
    other = compute(
        cands, request_id="r2", settings=FeatureSettings(temperature_c=25.0), cache_dir=tmp_path
    )
    assert not any("cache" in w for w in other.warnings)
