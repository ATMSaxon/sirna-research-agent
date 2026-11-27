"""Turn supplied sequences or stored observations into checked candidates.

Two checks decide whether a candidate is eligible, and both exist because the
most common way to get a confident wrong answer here is to hand the system the
passenger strand and let it rank as if it were the guide.

The first check is complementarity. If a target window is supplied, the guide's
reverse complement must occur in it. The second is orientation. If the supplied
sequence is not complementary but its own reverse complement is, the caller has
passed the passenger strand, and the candidate is marked ineligible with that
stated rather than silently flipped.
"""

from __future__ import annotations

from sira.schemas import (
    AssayContext,
    CandidateRecord,
    ObservationRecord,
    Provenance,
    StrandConvention,
    reverse_complement,
    to_rna,
)

MIN_GUIDE_LENGTH = 18
MAX_GUIDE_LENGTH = 25


def from_sequence(
    candidate_id: str,
    sequence: str,
    context: AssayContext,
    target_window: str | None = None,
    target_id: str | None = None,
    transcript_version: str | None = None,
    declared_strand: StrandConvention = StrandConvention.UNKNOWN,
    provenance: Provenance | None = None,
) -> CandidateRecord:
    """Build one candidate and record every check it failed."""
    guide = to_rna(sequence)
    flags: list[str] = []
    eligible = True
    strand = declared_strand

    if not MIN_GUIDE_LENGTH <= len(guide) <= MAX_GUIDE_LENGTH:
        eligible = False
        flags.append(
            f"guide length {len(guide)} is outside the supported range "
            f"{MIN_GUIDE_LENGTH} to {MAX_GUIDE_LENGTH}"
        )
    if set(guide) - set("ACGU"):
        eligible = False
        flags.append("guide contains bases that are not A, C, G or U")

    window = to_rna(target_window) if target_window else None
    site_start: int | None = None
    if window:
        trimmed = window.strip("X")
        offset = trimmed.find(reverse_complement(guide))
        if offset >= 0:
            strand = StrandConvention.GUIDE_ANTISENSE
            site_start = offset
        elif trimmed.find(guide) >= 0:
            eligible = False
            strand = StrandConvention.PASSENGER_SENSE
            flags.append(
                "the supplied sequence matches the target window directly, so it is the "
                "passenger strand and not the guide"
            )
        else:
            eligible = False
            flags.append("the guide is not complementary to the supplied target window")
    elif declared_strand is StrandConvention.UNKNOWN:
        flags.append("no target window supplied, so the strand convention is unverified")

    return CandidateRecord(
        candidate_id=candidate_id,
        guide_sequence=guide,
        strand_convention=strand,
        target_id=target_id,
        transcript_version=transcript_version,
        target_site=window,
        site_start=site_start,
        context=context,
        eligible=eligible,
        eligibility_flags=flags,
        provenance=provenance or Provenance(source_id="user_request"),
    )


def from_observation(record: ObservationRecord) -> CandidateRecord:
    """Candidate view of a stored measurement, keeping its provenance and context."""
    return from_sequence(
        candidate_id=record.source_record_id,
        sequence=record.guide_sequence,
        context=record.context,
        target_window=record.target_site,
        target_id=record.target_id,
        transcript_version=record.transcript_version,
        declared_strand=record.strand_convention,
        provenance=record.provenance,
    )


def enumerate_windows(
    transcript: str,
    context: AssayContext,
    guide_length: int = 19,
    flank: int = 19,
    target_id: str | None = None,
    step: int = 1,
) -> list[CandidateRecord]:
    """Every binding window along a transcript, as checked candidates.

    This is the path taken when a researcher supplies a transcript and asks which
    sites are worth trying, rather than supplying a candidate list.
    """
    transcript = to_rna(transcript)
    out: list[CandidateRecord] = []
    for start in range(0, len(transcript) - guide_length + 1, step):
        site = transcript[start : start + guide_length]
        if set(site) - set("ACGU"):
            continue
        lo, hi = start - flank, start + guide_length + flank
        window = "X" * max(0, -lo) + transcript[max(0, lo) : hi]
        window += "X" * (guide_length + 2 * flank - len(window))
        out.append(
            from_sequence(
                candidate_id=f"{target_id or 'tx'}:{start}",
                sequence=reverse_complement(site),
                context=context,
                target_window=window,
                target_id=target_id,
                provenance=Provenance(source_id="enumerated_windows"),
            )
        )
    return out
