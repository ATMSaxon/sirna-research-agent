"""The contracts must refuse the mistakes they exist to prevent."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from sira.schemas import (
    AssayContext,
    CandidateRecord,
    Cost,
    EfficacyEstimate,
    EfficacyResult,
    EndpointType,
    Evidence,
    FeatureVector,
    ForecastResult,
    MechanismResult,
    Modality,
    ObservationRecord,
    Provenance,
    ResearchReport,
    Status,
    StrandConvention,
    reverse_complement,
    to_rna,
)

PROV = Provenance(source_id="test")


def ctx(endpoint=EndpointType.MRNA_LEVEL, cell="HeLa") -> AssayContext:
    return AssayContext(cell_context=cell, endpoint_type=endpoint)


# --------------------------------------------------------------------------- #
# Sequence handling
# --------------------------------------------------------------------------- #


def test_dna_is_read_as_rna():
    assert to_rna("acgt") == "ACGU"


def test_reverse_complement_round_trips():
    guide = "CUAAUAUGUUAAUUGAUUU"
    assert reverse_complement(reverse_complement(guide)) == guide


def test_non_nucleotide_sequence_is_refused():
    with pytest.raises(ValidationError):
        ObservationRecord(
            source_id="s",
            source_record_id="1",
            guide_sequence="ACGZ",
            context=ctx(),
            provenance=PROV,
        )


# --------------------------------------------------------------------------- #
# Endpoints stay separate
# --------------------------------------------------------------------------- #


def test_different_endpoints_are_not_comparable():
    mrna = ctx(EndpointType.MRNA_LEVEL)
    reporter = ctx(EndpointType.REPORTER_FLUORESCENCE)
    assert not mrna.comparable_with(reporter)
    assert mrna.comparable_with(ctx(EndpointType.MRNA_LEVEL))


def test_same_endpoint_in_a_different_cell_is_not_comparable():
    assert not ctx(cell="HeLa").comparable_with(ctx(cell="HEK293"))


def test_dose_without_units_is_refused():
    with pytest.raises(ValidationError):
        AssayContext(dose=10.0, endpoint_type=EndpointType.MRNA_LEVEL)


# --------------------------------------------------------------------------- #
# Status and evidence discipline
# --------------------------------------------------------------------------- #


def test_failed_status_must_explain_itself():
    with pytest.raises(ValidationError):
        EfficacyResult(
            request_id="r", tool_version="v", input_hash="h", status=Status.INSUFFICIENT_DATA
        )


def test_ok_status_cannot_carry_an_error():
    with pytest.raises(ValidationError):
        EfficacyResult(
            request_id="r", tool_version="v", input_hash="h", status=Status.OK, error="boom"
        )


def test_simulated_evidence_must_state_assumptions():
    with pytest.raises(ValidationError):
        Evidence(name="half_life", value=4.0, modality=Modality.SIMULATED)
    ok = Evidence(
        name="half_life",
        value=4.0,
        units="h",
        modality=Modality.SIMULATED,
        assumptions=["first-order decay, release rate fixed at the fitted value"],
    )
    assert ok.assumptions


# --------------------------------------------------------------------------- #
# Module contracts
# --------------------------------------------------------------------------- #


def test_feature_vector_requires_units_for_every_feature():
    with pytest.raises(ValidationError):
        FeatureVector(candidate_id="c", names=["dg_duplex"], values=[-30.0], units=[])


def test_feature_names_must_be_unique():
    with pytest.raises(ValidationError):
        FeatureVector(
            candidate_id="c",
            names=["dg", "dg"],
            values=[1.0, 2.0],
            units=["kcal/mol", "kcal/mol"],
        )


def test_ineligible_candidate_must_name_the_failed_check():
    with pytest.raises(ValidationError):
        CandidateRecord(
            candidate_id="c",
            guide_sequence="ACGUACGUACGUACGUACG",
            strand_convention=StrandConvention.UNKNOWN,
            context=ctx(),
            eligible=False,
            provenance=PROV,
        )


def test_inverted_interval_is_refused():
    with pytest.raises(ValidationError):
        EfficacyEstimate(
            candidate_id="c",
            predicted_inhibition=0.5,
            interval_low=0.8,
            interval_high=0.2,
            endpoint_type=EndpointType.MRNA_LEVEL,
        )


def test_half_an_interval_is_refused():
    with pytest.raises(ValidationError):
        EfficacyEstimate(
            candidate_id="c",
            predicted_inhibition=0.5,
            interval_low=0.2,
            endpoint_type=EndpointType.MRNA_LEVEL,
        )


def test_mechanism_path_must_align_to_its_times():
    with pytest.raises(ValidationError):
        MechanismResult(
            request_id="r",
            tool_version="v",
            input_hash="h",
            experiment_id="e",
            endpoint_type=EndpointType.REPORTER_FLUORESCENCE,
            model_name="two_state",
            fitted_times_hours=[0.0, 1.0],
            fitted_path=[1.0],
        )


def test_quantile_rows_must_align_to_the_horizon():
    with pytest.raises(ValidationError):
        ForecastResult(
            request_id="r",
            tool_version="v",
            input_hash="h",
            experiment_id="e",
            endpoint_type=EndpointType.REPORTER_FLUORESCENCE,
            model_name="chronos",
            cutoff_hours=6.0,
            future_times_hours=[7.0, 8.0],
            point_forecast=[0.9, 0.8],
            quantile_levels=[0.1, 0.9],
            quantile_forecast=[[0.8, 0.7]],
        )


def test_quantile_levels_must_ascend():
    with pytest.raises(ValidationError):
        ForecastResult(
            request_id="r",
            tool_version="v",
            input_hash="h",
            experiment_id="e",
            endpoint_type=EndpointType.REPORTER_FLUORESCENCE,
            model_name="chronos",
            cutoff_hours=6.0,
            future_times_hours=[7.0],
            point_forecast=[0.9],
            quantile_levels=[0.9, 0.1],
            quantile_forecast=[[0.95], [0.85]],
        )


# --------------------------------------------------------------------------- #
# Reporting discipline
# --------------------------------------------------------------------------- #


def test_an_answer_without_claims_is_refused():
    with pytest.raises(ValidationError):
        ResearchReport(
            request_id="r",
            workflow="A_candidates",
            decision_status="answered",
            summary="three candidates look good",
        )


def test_asking_for_information_must_say_what_is_missing():
    with pytest.raises(ValidationError):
        ResearchReport(
            request_id="r",
            workflow="C_insufficient",
            decision_status="needs_information",
            summary="cannot proceed",
        )


def test_abstention_needs_neither_claims_nor_missing_fields():
    report = ResearchReport(
        request_id="r",
        workflow="C_insufficient",
        decision_status="abstained",
        summary="the request mixes two endpoints that cannot be compared",
        limitations=["mRNA inhibition and reporter fluorescence were supplied together"],
    )
    assert report.decision_status == "abstained"


def test_cost_totals_tokens():
    assert Cost(llm_input_tokens=1200, llm_output_tokens=300).total_tokens == 1500
