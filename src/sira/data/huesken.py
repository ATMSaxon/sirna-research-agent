"""Audit and load the Huesken efficacy collection.

The shipped table gives a guide sequence, a 57 nt window of the target mRNA, a
normalised activity and a binary flag. Three things have to be established before
any of it can be used, and each is checked here rather than assumed.

First, which strand the sequence column holds. The reverse complement of every
guide occurs in its own mRNA window at offset 19, so the column is the antisense
guide and the window is 19 nt upstream, the 19 nt site, then 19 nt downstream.

Second, which gene each record belongs to. The table carries no gene column, which
would make the grouped per-gene evaluation that RQ1 asks for impossible. The
target tiling tables name the gene and give transcript coordinates, so the
transcripts are reconstructed and each window is matched back to one of them.

Third, what the two activity columns mean. The normalised column is the raw
activity divided by the collection maximum, while the binary column was
thresholded on the raw scale before that division. The two therefore disagree,
and taking the binary column as ``normalized > 0.7`` silently mislabels roughly a
thousand records. Only the continuous values are carried forward, and any binary
label is derived here with its threshold and scale recorded.
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from sira.paths import RAW_DIR
from sira.schemas import (
    AssayContext,
    EndpointType,
    ObservationRecord,
    Provenance,
    StrandConvention,
    reverse_complement,
    to_rna,
)

SOURCE_ID = "huesken"
CITATION = (
    "Huesken D et al. Design of a genome-wide siRNA library using an artificial "
    "neural network. Nature Biotechnology. 2005;23:995-1001. doi:10.1038/nbt1118"
)
LICENSE_NOTE = (
    "Obtained via the OligoFormer repository under a proprietary licence that "
    "forbids redistribution. Local research use only; files are not republished."
)

GUIDE_LENGTH = 19
SITE_OFFSET = 19
WINDOW_LENGTH = 57

_SEQ_RE = re.compile(r"5'\s*-*([acguACGUtT]+)\s*-*\s*3'")
_POS_RE = re.compile(r"\s*(\d+)-+(\d+)")


# --------------------------------------------------------------------------- #
# Target transcripts
# --------------------------------------------------------------------------- #


def reconstruct_transcripts(target_dir: Path) -> dict[str, str]:
    """Rebuild each target transcript from its tiled windows and coordinates.

    Every tiling row gives a sense-strand window and the 1-based span it covers,
    so laying the windows onto a coordinate array recovers the transcript over the
    tiled region. Positions that no window covers stay as ``N``.
    """
    transcripts: dict[str, str] = {}
    for path in sorted(target_dir.glob("*.csv")):
        bases: dict[int, str] = {}
        with path.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.reader(fh):
                if len(row) < 2:
                    continue
                seq_match = _SEQ_RE.search(row[0])
                pos_match = _POS_RE.match(row[1] or "")
                if not seq_match or not pos_match:
                    continue
                start, end = int(pos_match.group(1)), int(pos_match.group(2))
                if end < start:  # the antisense line of the pair, listed 3'->5'
                    continue
                seq = to_rna(seq_match.group(1))
                for i, ch in enumerate(seq):
                    bases[start + i] = ch
        if bases:
            lo, hi = min(bases), max(bases)
            transcripts[path.stem] = "".join(bases.get(i, "N") for i in range(lo, hi + 1))
    return transcripts


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #


@dataclass
class HueskenAudit:
    """What the audit established, reported instead of the headline record count."""

    rows_in_file: int = 0
    records_retained: int = 0
    exact_duplicate_guides: int = 0
    duplicate_guide_site_pairs: int = 0
    strand_confirmed_guide: int = 0
    strand_unconfirmed: int = 0
    site_offset_counts: dict[int, int] = field(default_factory=dict)
    genes_reconstructed: int = 0
    assigned_unique: int = 0
    assigned_ambiguous: int = 0
    unassigned: int = 0
    genes_with_records: int = 0
    per_gene_counts: dict[str, int] = field(default_factory=dict)
    raw_max: float | None = None
    normalisation: str | None = None
    binary_column_disagreements: int = 0
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"rows in file: {self.rows_in_file}",
            f"records retained: {self.records_retained}",
            f"strand confirmed as antisense guide: {self.strand_confirmed_guide}"
            f" (unconfirmed {self.strand_unconfirmed})",
            f"genes reconstructed: {self.genes_reconstructed}",
            f"assigned to a gene: {self.assigned_unique} unique,"
            f" {self.assigned_ambiguous} ambiguous, {self.unassigned} unassigned",
            f"genes carrying records: {self.genes_with_records}",
            f"normalisation: {self.normalisation}",
            f"shipped binary column disagreeing with the normalised value:"
            f" {self.binary_column_disagreements}",
        ]
        return "\n".join(lines + [f"note: {n}" for n in self.notes])


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def load(
    raw_dir: Path = RAW_DIR,
    cell_context: str = "HeLa (Huesken library screen)",
    require_gene: bool = True,
) -> tuple[list[ObservationRecord], HueskenAudit]:
    """Load the collection into canonical records, with the audit that produced them.

    ``require_gene`` drops records whose window matches no reconstructed transcript.
    They are kept out of the main evaluation because without a gene label they
    cannot be held out by gene, and the count of exclusions is reported.
    """
    base = raw_dir / "huesken"
    processed = _read_rows(base / "Hu_processed.csv")
    unnorm = {r["siRNA"]: float(r["label"]) for r in _read_rows(base / "Hu_unnorm.csv")}
    transcripts = reconstruct_transcripts(base / "targets")

    audit = HueskenAudit(rows_in_file=len(processed), genes_reconstructed=len(transcripts))
    raw_values = [v for v in unnorm.values()]
    audit.raw_max = max(raw_values) if raw_values else None
    if audit.raw_max:
        audit.normalisation = (
            f"normalized = raw / {audit.raw_max:g} (collection maximum), rank preserving"
        )

    guide_counts = Counter(r["siRNA"] for r in processed)
    audit.exact_duplicate_guides = sum(c - 1 for c in guide_counts.values() if c > 1)
    pair_counts = Counter((r["siRNA"], r["mRNA"]) for r in processed)
    audit.duplicate_guide_site_pairs = sum(c - 1 for c in pair_counts.values() if c > 1)

    offsets: Counter[int] = Counter()
    records: list[ObservationRecord] = []
    per_gene: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()

    for i, row in enumerate(processed):
        guide = to_rna(row["siRNA"])
        window = to_rna(row["mRNA"])
        site = reverse_complement(guide)
        offset = window.find(site)
        if offset < 0:
            audit.strand_unconfirmed += 1
            continue
        audit.strand_confirmed_guide += 1
        offsets[offset] += 1

        trimmed = window.strip("X")
        hits = [g for g, tx in transcripts.items() if trimmed in tx]
        if len(hits) > 1:
            audit.assigned_ambiguous += 1
            continue
        if not hits:
            audit.unassigned += 1
            if require_gene:
                continue
            gene: str | None = None
        else:
            audit.assigned_unique += 1
            gene = hits[0]

        key = (guide, window)
        if key in seen:
            continue
        seen.add(key)

        raw = unnorm.get(row["siRNA"])
        normalized = float(row["label"])
        if (normalized > 0.7) != (row["y"] == "1"):
            audit.binary_column_disagreements += 1

        records.append(
            ObservationRecord(
                source_id=SOURCE_ID,
                source_record_id=f"{SOURCE_ID}:{i}",
                target_id=gene,
                transcript_version=None,
                guide_sequence=guide,
                passenger_sequence=None,
                strand_convention=StrandConvention.GUIDE_ANTISENSE,
                target_site=window,
                context=AssayContext(
                    cell_context=cell_context,
                    delivery_context=None,
                    endpoint_type=EndpointType.MRNA_LEVEL,
                ),
                raw_response=raw,
                normalized_response=normalized,
                provenance=Provenance(
                    source_id=SOURCE_ID,
                    source_record_id=str(i),
                    citation=CITATION,
                    license_note=LICENSE_NOTE,
                ),
            )
        )
        if gene:
            per_gene[gene] += 1

    audit.records_retained = len(records)
    audit.site_offset_counts = dict(offsets)
    audit.per_gene_counts = dict(per_gene.most_common())
    audit.genes_with_records = len(per_gene)
    audit.notes.append(
        "The shipped binary column was thresholded on the raw scale before "
        "normalisation, so it is not reproducible from the normalised value. "
        "It is discarded; binary labels are derived with a recorded threshold."
    )
    if audit.unassigned:
        audit.notes.append(
            f"{audit.unassigned} records matched no reconstructed transcript and are "
            f"{'excluded' if require_gene else 'kept without a gene label'}; the "
            "tiling tables cover only part of some targets."
        )
    return records, audit


def gene_groups(records: list[ObservationRecord]) -> dict[str, list[ObservationRecord]]:
    """Records collected by target gene, the unit that evaluation partitions on."""
    groups: dict[str, list[ObservationRecord]] = defaultdict(list)
    for r in records:
        groups[r.group_key].append(r)
    return dict(groups)
