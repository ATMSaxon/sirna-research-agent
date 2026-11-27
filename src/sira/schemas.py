"""Shared record schema and the integration contracts every module speaks.

Two ideas carry the scientific meaning through the system and are enforced here
rather than left to each module.

First, a measurement never loses its endpoint. ``EndpointType`` separates mRNA
level, protein level and reporter fluorescence, and ``ObservationRecord`` keeps
``raw_response`` beside ``normalized_response`` so a relabelled column cannot turn
fluorescence into mRNA knockdown.

Second, every number says where it came from. ``Evidence`` tags a value as
observed, predicted, calculated or simulated, and a result that carries no
evidence cannot be reported as a finding.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0.0"

RNA_ALPHABET = frozenset("ACGU")


class Status(StrEnum):
    """Outcome of a tool call. Anything other than ``ok`` means no usable number."""

    OK = "ok"
    INSUFFICIENT_DATA = "insufficient_data"
    UNSUPPORTED_CONTEXT = "unsupported_context"
    TOOL_ERROR = "tool_error"


class EndpointType(StrEnum):
    """What was actually measured. These are never pooled or converted into one another."""

    MRNA_LEVEL = "mrna_level"
    PROTEIN_LEVEL = "protein_level"
    REPORTER_FLUORESCENCE = "reporter_fluorescence"
    CYTOSOLIC_RELEASE = "cytosolic_release"


class Modality(StrEnum):
    """Where a value came from. Recorded on every factual output."""

    OBSERVED = "observed"
    PREDICTED = "predicted"
    CALCULATED = "calculated"
    SIMULATED = "simulated"


class StrandConvention(StrEnum):
    """Which strand the stored sequence is, and whether that was checked or assumed."""

    GUIDE_ANTISENSE = "guide_antisense"
    PASSENGER_SENSE = "passenger_sense"
    UNKNOWN = "unknown"


class Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False, use_enum_values=False)


# --------------------------------------------------------------------------- #
# Sequence helpers
# --------------------------------------------------------------------------- #

_COMPLEMENT = str.maketrans("ACGU", "UGCA")


def to_rna(seq: str) -> str:
    """Upper-case an RNA or DNA sequence and read it as RNA, keeping 5'->3' order."""
    return seq.strip().upper().replace("T", "U")


def reverse_complement(seq: str) -> str:
    """Reverse complement of an RNA sequence, returned 5'->3'."""
    return to_rna(seq).translate(_COMPLEMENT)[::-1]


def clean_rna(v: str | None) -> str | None:
    """Normalise a sequence to RNA and reject anything that is not a nucleotide.

    ``N`` and ``X`` are kept because the source collections use them for unknown
    bases and for padding past a transcript end.
    """
    if v is None:
        return None
    v = to_rna(v)
    unknown = set(v) - RNA_ALPHABET - {"N", "X"}
    if unknown:
        raise ValueError(f"sequence has non-RNA characters: {sorted(unknown)}")
    return v


def input_hash(payload: Any) -> str:
    """Stable digest of a tool's inputs, used as the cache key for repeated calls.

    Caching matters here because the biophysics features are the expensive step and
    the controller may revisit the same candidate inside one request.
    """
    blob = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #


class Provenance(Base):
    """Where a record or a number came from, kept with the value itself."""

    source_id: str = Field(description="Short identifier of the collection, e.g. 'huesken'.")
    source_record_id: str | None = None
    citation: str | None = None
    retrieved_at: str | None = None
    license_note: str | None = Field(
        default=None,
        description="Terms attached to the source. Public availability is not a licence.",
    )


class Evidence(Base):
    """One reported value together with its modality, units and support."""

    name: str
    value: float | str | None
    units: str | None = None
    modality: Modality
    provenance: Provenance | None = None
    assumptions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _simulated_states_assumptions(self) -> Evidence:
        if self.modality is Modality.SIMULATED and not self.assumptions:
            raise ValueError(f"simulated evidence '{self.name}' must state its assumptions")
        return self


# --------------------------------------------------------------------------- #
# Common envelope
# --------------------------------------------------------------------------- #


class ToolResult(Base):
    """Envelope shared by every module output, per the proposal's integration contract."""

    schema_version: str = SCHEMA_VERSION
    request_id: str
    tool_version: str
    input_hash: str
    status: Status = Status.OK
    provenance: list[Provenance] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def _error_matches_status(self) -> ToolResult:
        if self.status is Status.OK and self.error is not None:
            raise ValueError("status 'ok' cannot carry an error message")
        if self.status is not Status.OK and not self.error:
            raise ValueError(f"status '{self.status.value}' requires an error message")
        return self

    def usable(self) -> bool:
        return self.status is Status.OK


# --------------------------------------------------------------------------- #
# Assay context and observations
# --------------------------------------------------------------------------- #


class AssayContext(Base):
    """The conditions a measurement was made under. Two numbers only compare within one."""

    cell_context: str | None = None
    delivery_context: str | None = None
    dose: float | None = None
    dose_units: str | None = None
    endpoint_type: EndpointType
    time_hours: float | None = None

    def comparable_with(self, other: AssayContext) -> bool:
        """True when two measurements share an endpoint and cell context."""
        return self.endpoint_type is other.endpoint_type and self.cell_context == other.cell_context

    @model_validator(mode="after")
    def _dose_carries_units(self) -> AssayContext:
        if (self.dose is None) != (self.dose_units is None):
            raise ValueError("dose and dose_units must be given together")
        return self


class ObservationRecord(Base):
    """One measured siRNA response, with the raw value preserved beside any normalisation."""

    source_id: str
    source_record_id: str
    target_id: str | None = None
    transcript_version: str | None = None
    guide_sequence: str
    passenger_sequence: str | None = None
    strand_convention: StrandConvention = StrandConvention.UNKNOWN
    target_site: str | None = Field(
        default=None, description="mRNA context around the site, 5'->3' sense strand."
    )
    context: AssayContext
    raw_response: float | None = None
    normalized_response: float | None = Field(
        default=None,
        description="Fraction remaining in [0, 1]. Set only when the original endpoint "
        "and its normalisation support the conversion.",
    )
    provenance: Provenance

    _rna = field_validator("guide_sequence", "passenger_sequence", "target_site")(clean_rna)

    @field_validator("normalized_response")
    @classmethod
    def _fraction_range(cls, v: float | None) -> float | None:
        if v is not None and not 0.0 <= v <= 1.5:
            raise ValueError(f"normalized_response {v} is outside the plausible range")
        return v

    @property
    def group_key(self) -> str:
        """Partition key for grouped evaluation: the target gene, else the source."""
        return self.target_id or f"{self.source_id}:unassigned"


# --------------------------------------------------------------------------- #
# Contract 1: CandidateRecord  (owner M1)
# --------------------------------------------------------------------------- #


class CandidateRecord(Base):
    """A canonical siRNA candidate, after strand and complementarity checks."""

    candidate_id: str
    guide_sequence: str
    passenger_sequence: str | None = None
    strand_convention: StrandConvention
    target_id: str | None = None
    transcript_version: str | None = None
    target_site: str | None = None
    site_start: int | None = Field(default=None, description="0-based start on the transcript.")
    context: AssayContext
    eligible: bool = True
    eligibility_flags: list[str] = Field(default_factory=list)
    provenance: Provenance

    _rna = field_validator("guide_sequence", "passenger_sequence", "target_site")(clean_rna)

    @model_validator(mode="after")
    def _ineligible_states_why(self) -> CandidateRecord:
        if not self.eligible and not self.eligibility_flags:
            raise ValueError("an ineligible candidate must say which check it failed")
        return self


# --------------------------------------------------------------------------- #
# Contract 2: BiophysicsResult  (owner M2)
# --------------------------------------------------------------------------- #


class FeatureVector(Base):
    """Named features with their units and the settings they were computed under."""

    candidate_id: str
    names: list[str]
    values: list[float]
    units: list[str]
    settings: dict[str, Any] = Field(default_factory=dict)
    support_flags: list[str] = Field(
        default_factory=list,
        description="Reasons a feature is weakly supported, e.g. a truncated target window.",
    )

    @model_validator(mode="after")
    def _lengths_agree(self) -> FeatureVector:
        if not len(self.names) == len(self.values) == len(self.units):
            raise ValueError("feature names, values and units must have equal length")
        if len(set(self.names)) != len(self.names):
            raise ValueError("feature names must be unique")
        return self

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.values, strict=True))


class BiophysicsResult(ToolResult):
    features: list[FeatureVector] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Contract 3: EfficacyResult  (owner M1)
# --------------------------------------------------------------------------- #


class EfficacyEstimate(Base):
    """A predicted inhibition fraction for one candidate, on a stated assay scale."""

    candidate_id: str
    predicted_inhibition: float
    interval_low: float | None = None
    interval_high: float | None = None
    endpoint_type: EndpointType
    applicable: bool = True
    applicability_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _interval_is_ordered(self) -> EfficacyEstimate:
        lo, hi = self.interval_low, self.interval_high
        if (lo is None) != (hi is None):
            raise ValueError("an interval needs both bounds")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("interval_low exceeds interval_high")
        return self


class EfficacyResult(ToolResult):
    estimates: list[EfficacyEstimate] = Field(default_factory=list)
    shortlist: list[str] = Field(default_factory=list)
    ties: list[list[str]] = Field(
        default_factory=list,
        description="Groups whose intervals overlap. Reported rather than broken arbitrarily.",
    )
    model_id: str | None = None
    calibration_id: str | None = None


# --------------------------------------------------------------------------- #
# Contract 4: MechanismResult  (owner M2)
# --------------------------------------------------------------------------- #


class MechanismResult(ToolResult):
    """A small kinetic model fitted to the visible prefix of a response trace."""

    experiment_id: str
    endpoint_type: EndpointType
    model_name: str
    parameters: dict[str, float] = Field(default_factory=dict)
    parameter_units: dict[str, str] = Field(default_factory=dict)
    equivalent_parameter_sets: list[dict[str, float]] = Field(
        default_factory=list,
        description="Other fits within the fit tolerance. A non-empty list means the "
        "parameters are not individually identified by the visible prefix.",
    )
    fitted_times_hours: list[float] = Field(default_factory=list)
    fitted_path: list[float] = Field(default_factory=list)
    identifiability_warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _path_matches_times(self) -> MechanismResult:
        if len(self.fitted_times_hours) != len(self.fitted_path):
            raise ValueError("fitted path and times must have equal length")
        return self


# --------------------------------------------------------------------------- #
# Contract 5: ForecastResult  (owner M3)
# --------------------------------------------------------------------------- #


class ForecastResult(ToolResult):
    """Point and quantile forecasts of the withheld suffix of a response trace."""

    experiment_id: str
    endpoint_type: EndpointType
    model_name: str
    cutoff_hours: float
    future_times_hours: list[float] = Field(default_factory=list)
    point_forecast: list[float] = Field(default_factory=list)
    quantile_levels: list[float] = Field(default_factory=list)
    quantile_forecast: list[list[float]] = Field(
        default_factory=list, description="One row per quantile level, aligned to future times."
    )
    calibrated: bool = False
    calibration_note: str | None = None
    response_area: float | None = Field(
        default=None, description="Integral of the forecast path over the horizon."
    )

    @model_validator(mode="after")
    def _forecast_shapes_agree(self) -> ForecastResult:
        n = len(self.future_times_hours)
        if len(self.point_forecast) != n:
            raise ValueError("point forecast and future times must have equal length")
        if len(self.quantile_forecast) != len(self.quantile_levels):
            raise ValueError("one quantile row is required per quantile level")
        if any(len(row) != n for row in self.quantile_forecast):
            raise ValueError("every quantile row must align to the future times")
        if sorted(self.quantile_levels) != self.quantile_levels:
            raise ValueError("quantile levels must be ascending")
        if self.calibrated and not self.quantile_levels:
            raise ValueError("a calibrated forecast must report quantiles")
        return self


# --------------------------------------------------------------------------- #
# Contract 6: ResearchReport  (owner M4)
# --------------------------------------------------------------------------- #


class ToolCall(Base):
    """One entry of the execution trace."""

    step: int
    action: str
    input_hash: str
    status: Status
    cached: bool = False
    latency_ms: float | None = None
    note: str | None = None


class Cost(Base):
    tool_calls: int = 0
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    wall_time_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.llm_input_tokens + self.llm_output_tokens


DecisionStatus = Literal["answered", "restricted", "needs_information", "abstained"]


class ResearchReport(Base):
    """The user-facing answer, with every quantitative claim bound to recorded evidence."""

    schema_version: str = SCHEMA_VERSION
    request_id: str
    workflow: Literal["A_candidates", "B_response", "C_insufficient"]
    decision_status: DecisionStatus
    summary: str
    claims: list[Evidence] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    trace: list[ToolCall] = Field(default_factory=list)
    cost: Cost = Field(default_factory=Cost)

    @model_validator(mode="after")
    def _decision_is_supported(self) -> ResearchReport:
        if self.decision_status == "answered" and not self.claims:
            raise ValueError("an answered report must carry at least one claim")
        if self.decision_status == "needs_information" and not self.missing_information:
            raise ValueError("a request for information must name what is missing")
        return self
