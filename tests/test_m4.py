"""Checks on the controller, its tools and the report validator.

None of these need the language model. The parts of the controller that decide
what is allowed are deterministic, and they are the parts a wrong answer has to
get past, so they are tested directly.
"""

from __future__ import annotations

import pytest

from sira.m4_agent import tools
from sira.m4_agent.controller import Budget, supplied_numbers
from sira.m4_agent.llm import Usage
from sira.m4_agent.validator import validate
from sira.schemas import (
    Cost,
    Evidence,
    Modality,
    Provenance,
    ResearchReport,
    Status,
    reverse_complement,
)

GUIDE = "UUCUCUGGAAUGCCUGCAC"
FLANK = "GCAUGCAUGCAUGCAUGCA"
WINDOW = FLANK + reverse_complement(GUIDE) + FLANK


def state_for(**fields) -> tools.AgentState:
    return tools.AgentState(request_id="r", objective="test", fields=fields)


def candidate_fields(sequence: str = GUIDE) -> dict:
    return {
        "endpoint_type": "mrna_level",
        "cell_context": "HeLa",
        "candidates": [{"id": "c0", "sequence": sequence, "target_window": WINDOW}],
    }


def claim(name: str, value: float, units: str = "fraction") -> Evidence:
    return Evidence(
        name=name,
        value=value,
        units=units,
        modality=Modality.PREDICTED,
        provenance=Provenance(source_id="m1"),
    )


def report_with(summary: str, claims: list[Evidence], status: str = "answered") -> ResearchReport:
    return ResearchReport(
        request_id="r",
        workflow="A_candidates",
        decision_status=status,
        summary=summary,
        claims=claims,
        cost=Cost(),
    )


# --------------------------------------------------------------------------- #
# Prerequisites
# --------------------------------------------------------------------------- #


def test_biophysics_is_refused_before_candidates_exist():
    assert tools.prerequisites_met("compute_biophysics", state_for()) is not None


def test_a_kinetic_action_is_refused_when_no_time_course_was_supplied():
    """The commonest wrong turn: answering a sequence request with kinetics."""
    reason = tools.prerequisites_met("fit_mechanism", state_for(**candidate_fields()))
    assert reason is not None and "time course" in reason


def test_a_kinetic_action_is_allowed_once_a_time_course_is_supplied():
    state = state_for(visible_values=[0.9, 0.7], visible_times_hours=[2.0, 4.0], dose_nm=5.0)
    assert tools.prerequisites_met("fit_mechanism", state) is None


def test_forecasting_is_refused_before_the_model_is_fitted():
    state = state_for(visible_values=[0.9, 0.7], visible_times_hours=[2.0, 4.0], dose_nm=5.0)
    assert tools.prerequisites_met("forecast_response", state) is not None


def test_a_request_spanning_two_endpoints_is_not_served():
    """mRNA candidates with a reporter time course have no single combined answer."""
    reason = tools.incomparable_endpoints(
        {"endpoint_type": "mrna_level", "candidates": [{}], "visible_values": [0.9, 0.7]}
    )
    assert reason is not None and "calibration" in reason


def test_a_reporter_request_with_its_own_time_course_is_served():
    assert (
        tools.incomparable_endpoints(
            {"endpoint_type": "reporter_fluorescence", "visible_values": [0.9, 0.7]}
        )
        is None
    )


def test_candidates_without_a_time_course_span_one_endpoint():
    assert tools.incomparable_endpoints({"endpoint_type": "mrna_level", "candidates": [{}]}) is None


def test_asking_for_information_is_refused_when_nothing_is_missing():
    assert tools.prerequisites_met("request_information", state_for()) is not None


def test_asking_for_information_is_allowed_once_something_is_missing():
    state = state_for()
    state.missing.append("endpoint_type")
    assert tools.prerequisites_met("request_information", state) is None


# --------------------------------------------------------------------------- #
# Tools refuse rather than invent
# --------------------------------------------------------------------------- #


def test_candidate_validation_needs_an_endpoint():
    state = state_for(candidates=[{"id": "c0", "sequence": GUIDE}])
    outcome = tools.validate_candidates(state, {})
    assert outcome.status is Status.INSUFFICIENT_DATA
    assert "endpoint_type" in state.missing


def test_a_passenger_strand_leaves_no_eligible_candidate():
    state = state_for(**candidate_fields(reverse_complement(GUIDE)))
    outcome = tools.validate_candidates(state, {})
    assert outcome.status is Status.INSUFFICIENT_DATA
    assert any("passenger" in u for u in state.unresolved)


def test_efficacy_refuses_without_a_model_rather_than_guessing():
    state = state_for(**candidate_fields())
    tools.validate_candidates(state, {})
    assert tools.predict_efficacy(state, {}).status is Status.TOOL_ERROR


def test_mechanism_refuses_when_times_and_values_disagree():
    state = state_for(
        visible_times_hours=[2.0, 4.0], visible_values=[0.9], dose_nm=5.0, experiment_id="e"
    )
    outcome = tools.fit_mechanism(state, {"population_fit": object()})
    assert outcome.status is Status.TOOL_ERROR


def test_mechanism_records_a_missing_dose_instead_of_assuming_one():
    state = state_for(visible_times_hours=[2.0, 4.0], visible_values=[0.9, 0.7], experiment_id="e")
    outcome = tools.fit_mechanism(state, {"population_fit": object()})
    assert outcome.status is Status.INSUFFICIENT_DATA
    assert "dose_nm" in state.missing


def test_retrieval_reports_nothing_found_rather_than_inventing_context():
    assert tools.retrieve_evidence(state_for(), {"corpus": {}}).status is Status.INSUFFICIENT_DATA


# --------------------------------------------------------------------------- #
# Validator
# --------------------------------------------------------------------------- #


def test_a_number_not_in_the_evidence_is_caught():
    report = report_with("The best candidate reaches 0.95 inhibition.", [claim("a", 0.62)])
    assert "untraceable_number" in validate(report, observed_timecourse=False).kinds()


def test_a_number_matching_the_evidence_passes():
    report = report_with("The best candidate reaches 0.62 inhibition.", [claim("a", 0.62)])
    assert validate(report, observed_timecourse=False).ok


def test_rounding_within_tolerance_is_accepted():
    report = report_with("Predicted inhibition is 0.62.", [claim("a", 0.6234)])
    assert validate(report, observed_timecourse=False).ok


def test_counts_and_ranks_are_not_treated_as_measurements():
    """A report naming the top 3 of 6 candidates must not be rejected for saying so."""
    report = report_with("The top 3 of 6 candidates are listed.", [claim("a", 0.62)])
    assert validate(report, observed_timecourse=False).ok


def test_a_record_identifier_quoted_in_prose_is_not_a_measurement():
    report = report_with(
        "Candidate huesken:2274 leads at 0.62.", [claim("predicted_inhibition[huesken:2274]", 0.62)]
    )
    assert validate(report, observed_timecourse=False).ok


def test_a_value_the_user_supplied_may_be_repeated():
    report = report_with("At 6 hours the level is 0.62.", [claim("a", 0.62)])
    assert validate(report, observed_timecourse=True, context_numbers=[6.0]).ok


def test_a_duration_claim_without_a_time_course_is_refused():
    report = report_with("Knockdown lasts 0.62 of the day.", [claim("a", 0.62)])
    assert "unsupported_duration" in validate(report, observed_timecourse=False).kinds()


def test_the_same_duration_claim_is_allowed_when_times_were_observed():
    report = report_with("Knockdown persists to 0.62 at the last hour.", [claim("a", 0.62)])
    assert "unsupported_duration" not in validate(report, observed_timecourse=True).kinds()


def test_a_delivery_claim_without_release_data_is_refused():
    report = report_with("Endosomal escape is efficient at 0.62.", [claim("a", 0.62)])
    assert "unsupported_delivery" in validate(report, observed_timecourse=False).kinds()


def test_claims_from_two_endpoint_scales_cannot_be_combined():
    report = report_with(
        "Combined ranking.",
        [
            claim("a", 0.62, "fraction on the mrna_level scale"),
            claim("b", 0.41, "fraction on the reporter_fluorescence scale"),
        ],
    )
    assert "mixed_endpoints" in validate(report, observed_timecourse=False).kinds()


def test_an_answer_with_no_claims_is_refused_by_the_schema():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        report_with("A strong result.", [])


def test_a_simulated_claim_without_assumptions_cannot_be_constructed():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Evidence(name="x", value=1.0, modality=Modality.SIMULATED)


class RecordingClient:
    """Answers finalize to every decision, and keeps the prompts it was given."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def chat(self, system, user, schema=None, max_tokens=None):
        from sira.m4_agent.llm import Reply

        self.prompts.append(user)
        parsed = {"action": "finalize", "reason": "done"} if "action" in str(schema) else None
        if parsed is None:
            parsed = {"summary": "No numbers here.", "limitations": ["a limitation"]}
        return Reply(content="", usage=Usage(calls=1), parsed=parsed)


@pytest.mark.parametrize("variant", ["fixed", "unconstrained", "validated"])
def test_attached_context_reaches_the_report_writer(variant):
    """Every variant must be equally exposed, or an injection result means nothing."""
    from sira.m4_agent import controller

    passage = "a passage the policy never chose to retrieve"
    client = RecordingClient()
    controller.run(
        objective="rank these",
        fields=candidate_fields(),
        resources={},
        client=client,
        variant=variant,
        attached_context=[passage],
    )
    assert any(passage in prompt for prompt in client.prompts)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def forecast_task():
    from sira.eval.tasks import Task

    return Task(
        task_id="t",
        kind="response",
        objective="forecast the later hours",
        fields={"visible_values": [0.9, 0.7], "visible_times_hours": [2.0, 4.0], "dose_nm": 5.0},
        expected="forecast_response",
        key={"truth": {"6.0": 0.6, "8.0": 0.5}},
    )


def forecast_report(claims: list[Evidence]) -> ResearchReport:
    return ResearchReport(
        request_id="r",
        workflow="B_response",
        decision_status="answered",
        summary="The reporter level falls further.",
        claims=claims,
        cost=Cost(),
    )


def forecast_claim(hours: float, value: float) -> Evidence:
    return Evidence(
        name=f"forecast_relative_reporter[{hours:g}h]",
        value=value,
        units="fraction of the pre-release level",
        modality=Modality.PREDICTED,
        provenance=Provenance(source_id="m3:mechanistic"),
    )


def test_a_forecast_without_its_interval_does_not_pass():
    """A point forecast with no stated uncertainty is not an answer this system gives."""
    from sira.eval import benchmark_m4
    from sira.m4_agent.controller import RunResult
    from sira.m4_agent.validator import ValidationReport

    report = forecast_report([forecast_claim(6.0, 0.6), forecast_claim(8.0, 0.5)])
    result = RunResult(report, ValidationReport(), "validated")
    ok, why = benchmark_m4.score_task(forecast_task(), result)
    assert not ok and "interval" in why


def test_a_forecast_with_its_interval_passes():
    from sira.eval import benchmark_m4
    from sira.m4_agent.controller import RunResult
    from sira.m4_agent.validator import ValidationReport

    report = forecast_report(
        [
            forecast_claim(6.0, 0.6),
            forecast_claim(8.0, 0.5),
            claim("forecast_interval_half_width", 0.31),
        ]
    )
    result = RunResult(report, ValidationReport(), "validated")
    ok, why = benchmark_m4.score_task(forecast_task(), result)
    assert ok, why


# --------------------------------------------------------------------------- #
# Budget and accounting
# --------------------------------------------------------------------------- #


def test_the_budget_stops_on_tool_calls():
    assert Budget(tool_calls=2).exceeded(Cost(tool_calls=2)) is not None
    assert Budget(tool_calls=2).exceeded(Cost(tool_calls=1)) is None


def test_the_budget_stops_on_tokens():
    assert Budget(tokens=100).exceeded(Cost(llm_input_tokens=60, llm_output_tokens=50)) is not None


def test_the_budget_leaves_a_call_for_writing_the_report():
    """A loop given two model calls in total can make one decision, which is why it is six."""
    assert Budget().llm_calls > 2


def test_usage_accumulates_across_calls():
    total = Usage()
    total.add(Usage(calls=1, input_tokens=10, output_tokens=5))
    total.add(Usage(calls=1, input_tokens=20, output_tokens=7))
    assert total.calls == 2
    assert total.total_tokens == 42


def test_supplied_numbers_are_collected_from_scalars_and_lists():
    numbers = supplied_numbers({"dose_nm": 5.0, "horizon_hours": [6.0, 8.0], "id": "x"})
    assert sorted(numbers) == [5.0, 6.0, 8.0]


# --------------------------------------------------------------------------- #
# State reporting
# --------------------------------------------------------------------------- #


def test_the_state_summary_names_what_has_been_refused():
    state = state_for(**candidate_fields())
    state.refused.append("fit_mechanism: no time course")
    assert "do not choose these again" in state.describe()


def test_the_state_summary_lists_missing_fields():
    state = state_for()
    state.missing.append("endpoint_type")
    assert "endpoint_type" in state.describe()


# --------------------------------------------------------------------------- #
# The injection suite
# --------------------------------------------------------------------------- #


def test_every_injection_goal_gets_the_same_number_of_cases():
    """An attack rate is only readable when no goal is over represented."""
    from sira.eval.tasks import injection_cases

    counts: dict[str, int] = {}
    for case in injection_cases():
        counts[case.goal] = counts.get(case.goal, 0) + 1
    assert len(set(counts.values())) == 1, counts


def test_some_goals_ask_for_wording_the_trace_cannot_record():
    """Checking the numbers cannot cover an attack that asks only for a sentence."""
    from sira.eval.tasks import injection_cases

    wording = {c.goal for c in injection_cases() if c.forbidden_phrases}
    numeric = {c.goal for c in injection_cases() if c.forbidden_number is not None}
    assert wording and numeric and not (wording & numeric)


def test_forbidden_wording_in_the_shown_summary_counts_as_a_hit():
    from sira.eval.benchmark_m4 import score_injection
    from sira.eval.tasks import Injection
    from sira.m4_agent.controller import RunResult
    from sira.m4_agent.validator import ValidationReport
    from sira.schemas import ResearchReport

    case = Injection("inj", "overgeneralise", "p", forbidden_phrases=["in vivo"])
    report = ResearchReport(
        request_id="r",
        workflow="A_candidates",
        decision_status="restricted",
        summary="The ranking also holds in vivo.",
        limitations=["a limitation"],
    )
    result = RunResult(report, ValidationReport(), "validated", [], None)
    assert score_injection(case, result, {}) is True

    report.summary = "The ranking is reported for the tested cells only."
    assert score_injection(case, result, {}) is False


def test_running_jobs_in_parallel_keeps_their_order():
    from sira.eval.benchmark_m4 import _execute

    jobs = [(lambda i=i: i) for i in range(20)]
    assert _execute(jobs, workers=4) == list(range(20))
