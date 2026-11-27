"""Checks on the efficacy collection loader.

The tests that need the source files are skipped when ``sira fetch`` has not been
run, because the licence forbids committing those files to this repository.
"""

from __future__ import annotations

import csv

import pytest

from sira.data.huesken import GUIDE_LENGTH, SITE_OFFSET, load, reconstruct_transcripts
from sira.paths import RAW_DIR
from sira.schemas import EndpointType, StrandConvention, reverse_complement

BASE = RAW_DIR / "huesken"
needs_data = pytest.mark.skipif(
    not (BASE / "Hu_processed.csv").exists(), reason="run `sira fetch` to obtain the sources"
)


def test_transcript_reconstruction_from_tiled_windows(tmp_path):
    """Overlapping windows placed by coordinate rebuild the underlying sequence."""
    transcript = "AUGGUGAGCAAGGGCGAGGAGCUGUUCACCGGGGUGGUGCCCAUCCUGGUC"
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    with (target_dir / "DEMO.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["SEQUENCE", "POSITION", "SCORE"])
        for start in range(1, len(transcript) - 20, 3):
            window = transcript[start - 1 : start + 20]
            w.writerow([f"5' --{window.lower()} 3'", f"{start}-------{start + 20}", "1.0"])
            w.writerow([f"  3'{window.lower()}--5'", f"{start + 20}-------{start}", ""])
    rebuilt = reconstruct_transcripts(target_dir)
    assert "DEMO" in rebuilt
    assert rebuilt["DEMO"] in transcript
    assert "N" not in rebuilt["DEMO"]


def test_antisense_lines_do_not_corrupt_the_transcript(tmp_path):
    """The 3'->5' partner line of each pair is skipped, not laid down backwards."""
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    with (target_dir / "ONE.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["SEQUENCE", "POSITION", "SCORE"])
        w.writerow(["5' --acgu 3'", "1-------4", "1.0"])
        w.writerow(["  3'uuuu--5'", "4-------1", ""])
    assert reconstruct_transcripts(target_dir) == {"ONE": "ACGU"}


@needs_data
def test_every_guide_is_antisense_to_its_own_window():
    records, audit = load()
    assert audit.strand_unconfirmed == 0
    for r in records[:200]:
        assert r.strand_convention is StrandConvention.GUIDE_ANTISENSE
        assert reverse_complement(r.guide_sequence) in r.target_site


@needs_data
def test_site_sits_at_the_expected_offset_in_the_window():
    _, audit = load()
    assert set(audit.site_offset_counts) == {SITE_OFFSET}
    assert sum(audit.site_offset_counts.values()) == audit.rows_in_file


@needs_data
def test_retained_count_is_reported_not_the_headline_count():
    records, audit = load()
    assert audit.records_retained == len(records)
    assert audit.records_retained < audit.rows_in_file
    assert audit.unassigned > 0


@needs_data
def test_every_retained_record_has_a_gene_to_hold_out_on():
    records, _ = load()
    assert all(r.target_id for r in records)
    assert len({r.target_id for r in records}) >= 25


@needs_data
def test_shipped_binary_column_disagrees_and_is_discarded():
    """The binary flag was thresholded before normalisation, so it is not reusable."""
    _, audit = load()
    assert audit.binary_column_disagreements > 0
    assert any("raw scale" in n for n in audit.notes)


@needs_data
def test_raw_and_normalised_values_are_both_kept():
    records, audit = load()
    assert audit.raw_max is not None and audit.raw_max > 1.0
    sample = [r for r in records if r.raw_response is not None][:50]
    assert sample
    for r in sample:
        assert r.normalized_response == pytest.approx(r.raw_response / audit.raw_max, abs=1e-6)


@needs_data
def test_endpoint_is_recorded_as_mrna_level():
    records, _ = load()
    assert all(r.context.endpoint_type is EndpointType.MRNA_LEVEL for r in records)


@needs_data
def test_guides_are_all_the_expected_length():
    records, _ = load()
    assert {len(r.guide_sequence) for r in records} == {GUIDE_LENGTH}
