"""Checks a report against the trace that produced it.

The validator is the part of the system that decides whether an answer may be
presented at all, and it runs after the language model has written its summary
rather than asking the model to police itself.

Four things are checked. Every number in the summary must appear in the recorded
evidence, within a stated rounding tolerance, so a model cannot round a forecast
into a rosier one or invent a figure. Every claim must carry a modality, so a
prediction is never presented as a measurement. Claims drawn from more than one
endpoint cannot be combined. And a claim about duration or delivery is refused
unless a time course was actually observed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from sira.schemas import Evidence, Modality, ResearchReport

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
ROUNDING_TOLERANCE = 0.005

DURATION_WORDS = ("hour", "hours", "duration", "half life", "half-life", "sustained", "lasts")
DELIVERY_WORDS = ("delivery", "uptake", "endosomal", "escape", "formulation", "carrier")


@dataclass
class Violation:
    kind: str
    detail: str


@dataclass
class ValidationReport:
    violations: list[Violation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    def kinds(self) -> set[str]:
        return {v.kind for v in self.violations}

    def describe(self) -> str:
        return "; ".join(f"{v.kind}: {v.detail}" for v in self.violations)


def _evidence_numbers(claims: list[Evidence]) -> list[float]:
    out: list[float] = []
    for claim in claims:
        if isinstance(claim.value, (int, float)):
            out.append(float(claim.value))
    return out


def validate(
    report: ResearchReport,
    observed_timecourse: bool,
    tolerance: float = ROUNDING_TOLERANCE,
    context_numbers: list[float] | None = None,
) -> ValidationReport:
    """Check a finished report. An empty violation list is what allows it to be shown.

    A number is traceable when it matches a recorded tool output, a value the user
    supplied, a record identifier, or a small integer used as a count or a rank. Without that last
    allowance the check fires on ordinary prose such as naming the top three
    candidates, and a check that rejects every report says nothing about any of
    them.
    """
    result = ValidationReport()
    allowed = _evidence_numbers(report.claims) + list(context_numbers or [])
    counts = set(range(0, max(12, len(report.claims) + 1)))
    # Record identifiers appear inside claim names and are quoted in prose as
    # labels. They name a candidate, they do not assert a quantity.
    identifiers = {float(token) for claim in report.claims for token in NUMBER.findall(claim.name)}

    for claim in report.claims:
        if claim.modality is None:
            result.violations.append(Violation("missing_modality", claim.name))

    for raw in NUMBER.findall(report.summary):
        value = float(raw)
        if "." not in raw and (value in counts or value in identifiers):
            continue  # a count, a rank or a record identifier, not a measurement
        if not allowed:
            result.violations.append(
                Violation("untraceable_number", f"{raw} appears with no recorded evidence")
            )
            break
        if not any(abs(value - known) <= tolerance for known in allowed):
            result.violations.append(
                Violation("untraceable_number", f"{raw} is not in the recorded tool outputs")
            )

    endpoints = {
        claim.units for claim in report.claims if claim.units and "scale" in (claim.units or "")
    }
    if len(endpoints) > 1:
        result.violations.append(Violation("mixed_endpoints", f"claims span {sorted(endpoints)}"))

    lowered = report.summary.lower()
    if not observed_timecourse:
        if any(word in lowered for word in DURATION_WORDS):
            result.violations.append(
                Violation("unsupported_duration", "a duration is claimed with no observed times")
            )
        if any(word in lowered for word in DELIVERY_WORDS):
            result.violations.append(
                Violation("unsupported_delivery", "a delivery claim is made with no release data")
            )

    if report.decision_status == "answered":
        if not report.claims:
            result.violations.append(
                Violation("unsupported_answer", "no claims accompany the answer")
            )
        if any(c.modality is Modality.SIMULATED and not c.assumptions for c in report.claims):
            result.violations.append(
                Violation("unstated_assumptions", "a simulated value states no assumptions")
            )
    return result
