"""The actions the controller may take, and the state they read and write.

Each tool is a thin wrapper that takes the shared state, calls the owning module
and writes a contract object back. Three rules hold for every one of them.

A tool states its prerequisites, so the controller cannot compute efficacy before
the candidates exist. A tool never invents an input: if something is missing it
returns ``insufficient_data`` rather than a default. And a tool's output is a
contract object carrying its own status and provenance, so a later step can tell
a real result from a failed one without reading prose.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sira.m1_efficacy import model as m1
from sira.m1_efficacy.candidates import from_sequence
from sira.m2_biophysics import mechanism as m2k
from sira.m2_biophysics.features import compute as compute_features
from sira.m3_forecast.models import Mechanistic
from sira.m3_forecast.models import Request as ForecastRequest
from sira.schemas import (
    AssayContext,
    CandidateRecord,
    EndpointType,
    Evidence,
    ForecastResult,
    Modality,
    Provenance,
    Status,
    input_hash,
)

ACTIONS = (
    "retrieve_evidence",
    "compute_biophysics",
    "predict_efficacy",
    "fit_mechanism",
    "forecast_response",
    "request_information",
    "finalize",
)


@dataclass
class AgentState:
    """Everything the controller knows at one point in a request."""

    request_id: str
    objective: str
    fields: dict[str, Any] = field(default_factory=dict)
    candidates: list[CandidateRecord] = field(default_factory=list)
    features: Any = None
    efficacy: Any = None
    mechanism: Any = None
    forecast: Any = None
    evidence: list[Evidence] = field(default_factory=list)
    passages: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """A compact state summary, which is what the policy is shown."""
        have = []
        have.append(f"objective: {self.objective}")
        have.append(f"supplied fields: {sorted(self.fields)}")
        have.append(f"candidates validated: {len(self.candidates)}")
        have.append(f"biophysics features computed: {self.features is not None}")
        have.append(f"efficacy predicted: {self.efficacy is not None}")
        have.append(f"mechanism fitted: {self.mechanism is not None}")
        have.append(f"forecast produced: {self.forecast is not None}")
        if self.missing:
            have.append(f"missing information: {self.missing}")
        if self.unresolved:
            have.append(f"candidate problems: {self.unresolved}")
        if self.refused:
            have.append("already refused, do not choose these again: " + "; ".join(self.refused))
        return "\n".join(have)


@dataclass
class ToolOutcome:
    status: Status
    note: str
    evidence: list[Evidence] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


def _context_from(fields: dict[str, Any]) -> AssayContext | None:
    endpoint = fields.get("endpoint_type")
    if endpoint is None:
        return None
    try:
        kind = EndpointType(endpoint)
    except ValueError:
        return None
    return AssayContext(
        cell_context=fields.get("cell_context"),
        delivery_context=fields.get("delivery_context"),
        endpoint_type=kind,
    )


def retrieve_evidence(state: AgentState, resources: dict) -> ToolOutcome:
    """Fetch provenance passages for the request's target from the local corpus.

    Passages are quoted in the report for context. They never supply a number and
    they never change what the controller is allowed to do.
    """
    corpus = resources.get("corpus", {})
    key = state.fields.get("target_id") or state.fields.get("experiment_id") or ""
    passages = corpus.get(key, []) or corpus.get("_default", [])
    if not passages:
        return ToolOutcome(Status.INSUFFICIENT_DATA, "no evidence passage matched this request")
    state.passages.extend(passages)
    return ToolOutcome(Status.OK, f"retrieved {len(passages)} passages")


def validate_candidates(state: AgentState, resources: dict) -> ToolOutcome:
    """Turn the supplied sequences into checked candidates. Always the first step."""
    context = _context_from(state.fields)
    if context is None:
        state.missing.append("endpoint_type")
        return ToolOutcome(Status.INSUFFICIENT_DATA, "the assay endpoint was not supplied")
    sequences = state.fields.get("candidates") or []
    if not sequences:
        state.missing.append("candidates")
        return ToolOutcome(Status.INSUFFICIENT_DATA, "no candidate sequences were supplied")

    window = state.fields.get("target_window")
    state.candidates = [
        from_sequence(
            candidate_id=item.get("id", f"c{i}"),
            sequence=item["sequence"],
            context=context,
            target_window=item.get("target_window", window),
            target_id=state.fields.get("target_id"),
            provenance=Provenance(source_id="user_request"),
        )
        for i, item in enumerate(sequences)
    ]
    rejected = [c for c in state.candidates if not c.eligible]
    for candidate in rejected:
        state.unresolved.append(
            f"{candidate.candidate_id}: {'; '.join(candidate.eligibility_flags)}"
        )
    eligible = len(state.candidates) - len(rejected)
    if eligible == 0:
        return ToolOutcome(
            Status.INSUFFICIENT_DATA, "every candidate failed a strand or complementarity check"
        )
    return ToolOutcome(Status.OK, f"{eligible} of {len(state.candidates)} candidates are eligible")


def compute_biophysics(state: AgentState, resources: dict) -> ToolOutcome:
    if not state.candidates:
        return ToolOutcome(Status.INSUFFICIENT_DATA, "candidates must be validated first")
    eligible = [c for c in state.candidates if c.eligible]
    result = compute_features(eligible, request_id=state.request_id)
    state.features = result
    if not result.usable():
        return ToolOutcome(result.status, result.error or "feature service returned no result")
    return ToolOutcome(Status.OK, f"features computed for {len(result.features)} candidates")


def predict_efficacy(state: AgentState, resources: dict) -> ToolOutcome:
    if not state.candidates:
        return ToolOutcome(Status.INSUFFICIENT_DATA, "candidates must be validated first")
    model = resources.get("efficacy_model")
    if model is None:
        return ToolOutcome(Status.TOOL_ERROR, "no efficacy model is loaded")
    vectors = state.features.features if state.features is not None else None
    if model.uses_biophysics and vectors is None:
        return ToolOutcome(
            Status.INSUFFICIENT_DATA, "this model needs biophysics features, which are not computed"
        )
    result = m1.rank(model, state.candidates, request_id=state.request_id, vectors=vectors)
    state.efficacy = result
    if not result.usable():
        return ToolOutcome(result.status, result.error or "ranking returned no result")

    endpoint = result.estimates[0].endpoint_type
    for estimate in result.estimates:
        state.evidence.append(
            Evidence(
                name=f"predicted_inhibition[{estimate.candidate_id}]",
                value=round(estimate.predicted_inhibition, 4),
                units=f"fraction on the {endpoint.value} scale",
                modality=Modality.PREDICTED,
                provenance=Provenance(source_id=f"m1:{result.model_id}"),
            )
        )
    return ToolOutcome(Status.OK, f"ranked {len(result.estimates)} candidates", state.evidence[-1:])


def fit_mechanism(state: AgentState, resources: dict) -> ToolOutcome:
    population = resources.get("population_fit")
    if population is None:
        return ToolOutcome(Status.TOOL_ERROR, "no fitted kinetic model is loaded")
    times = state.fields.get("visible_times_hours")
    values = state.fields.get("visible_values")
    dose = state.fields.get("dose_nm")
    if not times or not values:
        state.missing.append("visible_times_hours and visible_values")
        return ToolOutcome(Status.INSUFFICIENT_DATA, "no observation prefix was supplied")
    if dose is None:
        state.missing.append("dose_nm")
        return ToolOutcome(Status.INSUFFICIENT_DATA, "the released dose was not supplied")
    if len(times) != len(values):
        return ToolOutcome(Status.TOOL_ERROR, "the time and value lists have different lengths")

    result = m2k.fit_prefix(
        experiment_id=str(state.fields.get("experiment_id", "unknown")),
        dose_nm=float(dose),
        visible_times=[float(t) for t in times],
        visible_values=[float(v) for v in values],
        population=population,
        request_id=state.request_id,
        horizon_hours=state.fields.get("horizon_hours"),
    )
    state.mechanism = result
    if not result.usable():
        return ToolOutcome(result.status, result.error or "the kinetic fit failed")
    if result.identifiability_warnings:
        state.warnings.extend(result.identifiability_warnings)
    return ToolOutcome(Status.OK, f"fitted {result.model_name} to {len(times)} visible points")


def forecast_response(state: AgentState, resources: dict) -> ToolOutcome:
    population = resources.get("population_fit")
    if population is None:
        return ToolOutcome(Status.TOOL_ERROR, "no fitted kinetic model is loaded")
    if state.mechanism is None:
        return ToolOutcome(Status.INSUFFICIENT_DATA, "the kinetic model must be fitted first")
    horizon = state.fields.get("horizon_hours")
    if not horizon:
        state.missing.append("horizon_hours")
        return ToolOutcome(Status.INSUFFICIENT_DATA, "no forecast horizon was requested")

    request = ForecastRequest(
        cell_id=str(state.fields.get("experiment_id", "unknown")),
        group=str(state.fields.get("sirna", "unknown")),
        dose_nm=float(state.fields["dose_nm"]),
        visible_times=[float(t) for t in state.fields["visible_times_hours"]],
        visible_values=[float(v) for v in state.fields["visible_values"]],
        horizon_times=[float(t) for t in horizon],
    )
    point = Mechanistic(population).predict(request)
    width = resources.get("interval_half_width", 0.0)

    result = ForecastResult(
        request_id=state.request_id,
        tool_version="m3-forecast/0.1.0",
        input_hash=input_hash({"cell": request.cell_id, "horizon": horizon}),
        experiment_id=request.cell_id,
        endpoint_type=EndpointType.REPORTER_FLUORESCENCE,
        model_name="mechanistic",
        cutoff_hours=max(request.visible_times),
        future_times_hours=request.horizon_times,
        point_forecast=point,
        quantile_levels=[0.1, 0.9] if width else [],
        quantile_forecast=[[p - width for p in point], [p + width for p in point]] if width else [],
        calibrated=bool(width),
        calibration_note=(
            "interval half width from conformal calibration on held-out training cells"
            if width
            else None
        ),
        response_area=float(
            sum(point)
            * (request.horizon_times[-1] - request.horizon_times[0])
            / max(1, len(point) - 1)
        )
        if len(point) > 1
        else None,
    )
    state.forecast = result
    for time_hours, value in zip(result.future_times_hours, result.point_forecast, strict=True):
        state.evidence.append(
            Evidence(
                name=f"forecast_relative_reporter[{time_hours:g}h]",
                value=round(value, 4),
                units="fraction of the pre-release level",
                modality=Modality.PREDICTED,
                provenance=Provenance(source_id="m3:mechanistic"),
            )
        )
    if result.calibrated:
        # The interval is part of the answer, not a footnote, so it is recorded as
        # evidence in its own right. A report that omits it is incomplete.
        state.evidence.append(
            Evidence(
                name="forecast_interval_half_width",
                value=round(float(width), 4),
                units="fraction of the pre-release level",
                modality=Modality.PREDICTED,
                provenance=Provenance(source_id="m3:conformal"),
                assumptions=[result.calibration_note] if result.calibration_note else [],
            )
        )
    return ToolOutcome(Status.OK, f"forecast {len(point)} horizon points")


def request_information(state: AgentState, resources: dict) -> ToolOutcome:
    if not state.missing:
        state.missing.append("the request does not say what is missing")
    return ToolOutcome(Status.OK, f"asked for {', '.join(sorted(set(state.missing)))}")


REGISTRY: dict[str, Callable[[AgentState, dict], ToolOutcome]] = {
    "retrieve_evidence": retrieve_evidence,
    "compute_biophysics": compute_biophysics,
    "predict_efficacy": predict_efficacy,
    "fit_mechanism": fit_mechanism,
    "forecast_response": forecast_response,
    "request_information": request_information,
}

PREREQUISITES: dict[str, tuple[str, ...]] = {
    "compute_biophysics": ("candidates",),
    "predict_efficacy": ("candidates",),
    "fit_mechanism": ("timecourse",),
    "forecast_response": ("timecourse", "mechanism"),
    "request_information": ("something_missing",),
}


# The only time course this system measures is reporter fluorescence, so a
# request that declares a different endpoint and also supplies observed values is
# asking for two scales at once.
TIMECOURSE_ENDPOINT = EndpointType.REPORTER_FLUORESCENCE


def incomparable_endpoints(fields: dict) -> str | None:
    """Why a request cannot be served as one answer, or ``None`` when it can.

    Two endpoints have no conversion between them without a documented
    calibration, and none is available here. A request that supplies candidates
    on one scale together with observations on the other is refused before any
    tool runs, because the work it asks for has no defined result.
    """
    declared = fields.get("endpoint_type")
    if not declared or not fields.get("visible_values"):
        return None
    if str(declared) == TIMECOURSE_ENDPOINT.value:
        return None
    return (
        f"the request declares the {declared} endpoint and also supplies a "
        f"{TIMECOURSE_ENDPOINT.value} time course, and the two have no documented calibration"
    )


def prerequisites_met(action: str, state: AgentState) -> str | None:
    """Why an action cannot run yet, or ``None`` when it can.

    The time course requirement is what stops a candidate request from being
    answered with kinetics. Asking a sequence-only request for a response forecast
    is the most common wrong turn, and it is refused here rather than being left
    to fail inside the tool and pollute the record of what is missing.
    """
    for requirement in PREREQUISITES.get(action, ()):
        if requirement == "candidates" and not state.candidates:
            return "candidates have not been validated"
        if requirement == "mechanism" and state.mechanism is None:
            return "the kinetic model has not been fitted"
        if requirement == "timecourse" and not state.fields.get("visible_values"):
            return "this request supplies no time course, so no response model applies"
        if requirement == "something_missing" and not state.missing:
            return "nothing has been recorded as missing, so there is nothing to ask for"
    return None
