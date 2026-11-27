"""Load the single-cell delivery and knockdown measurements from the Source Data workbook.

Three different quantities come out of this workbook and they are never pooled,
because each answers a different question.

``load_dose_response`` gives, for each cell, the cytosolic siRNA concentration
released into it and the relative d1-eGFP remaining at 2, 4, 6, 8 and 10 hours
after that release. This is the forecasting target: a dose and an early part of
the response are visible, and the later part is withheld.

``load_release_traces`` gives the cytosolic siRNA signal in each cell over time
together with the per-frame event labels the authors assigned. This is the
delivery channel, measured on a different scale from eGFP.

``load_protein_decay`` gives d1-eGFP under cycloheximide, where translation is
blocked. Fitting it measures the protein turnover rate, which the kinetic model
would otherwise have to assume. Measuring it is what makes the remaining
parameters identifiable from a short prefix.

The imaging interval is 5 minutes per frame, stated in the study's methods, and
every time in this module is converted to hours while the original frame index
is kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sira.paths import RAW_DIR
from sira.schemas import AssayContext, EndpointType, Provenance

SOURCE_ID = "natcomm2023_delivery"
CITATION = (
    "Hedlund H, du Rietz H, Johansson JM, Eriksson HC, et al. Single-cell quantification "
    "and dose-response of cytosolic siRNA delivery. Nature Communications. 2023;14:1075. "
    "doi:10.1038/s41467-023-36752-1"
)
LICENSE_NOTE = "Creative Commons Attribution 4.0 International; reuse requires attribution."

MINUTES_PER_FRAME = 5.0
WORKBOOK = "natcomm2023/source_data.xlsx"

DOSE_RESPONSE_SHEETS = {"siGFP-1": "Fig. 5c", "siGFP-2": "Fig. 5d"}
RELEASE_TRACE_SHEET = "Fig. 3b"
RELEASE_LABEL_SHEET = "Fig. 3c"
PROTEIN_DECAY_SHEET = "S Fig. 8"
DRIFT_CONTROL_SHEET = "S Fig. 13a"


def provenance(record_id: str | None = None) -> Provenance:
    return Provenance(
        source_id=SOURCE_ID,
        source_record_id=record_id,
        citation=CITATION,
        license_note=LICENSE_NOTE,
    )


def reporter_context(time_hours: float | None = None) -> AssayContext:
    """Every measurement here is reporter fluorescence in HeLa, never mRNA level."""
    return AssayContext(
        cell_context="HeLa d1-eGFP",
        delivery_context="lipoplex, cytosolic release measured per cell",
        endpoint_type=EndpointType.REPORTER_FLUORESCENCE,
        time_hours=time_hours,
    )


def _grid(path: Path, sheet: str) -> list[list[Any]]:
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return [list(row) for row in book[sheet].iter_rows(values_only=True)]
    finally:
        book.close()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _header_row(grid: list[list[Any]], label: str) -> int:
    for i, row in enumerate(grid):
        if any(isinstance(v, str) and v.strip().lower() == label for v in row):
            return i
    raise ValueError(f"no header row containing '{label}'")


# --------------------------------------------------------------------------- #
# Dose to response
# --------------------------------------------------------------------------- #


@dataclass
class DoseResponseCell:
    """One cell: the dose released into it and the response measured afterwards."""

    cell_id: str
    sirna: str
    dose_nm: float
    times_hours: list[float]
    relative_egfp: list[float]

    @property
    def n_observations(self) -> int:
        return len(self.times_hours)

    def prefix_suffix(
        self, n_visible: int
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        """Split the response into the visible prefix and the withheld suffix."""
        return (
            self.times_hours[:n_visible],
            self.relative_egfp[:n_visible],
            self.times_hours[n_visible:],
            self.relative_egfp[n_visible:],
        )


@dataclass
class KineticsAudit:
    """What the workbook actually supports, counted rather than assumed."""

    cells_in_file: int = 0
    cells_retained: int = 0
    per_sirna: dict[str, int] = field(default_factory=dict)
    observations_per_cell: dict[int, int] = field(default_factory=dict)
    dose_range_nm: tuple[float, float] | None = None
    times_hours: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"cells in file: {self.cells_in_file}",
            f"cells retained: {self.cells_retained}",
            f"per siRNA: {self.per_sirna}",
            f"observations per cell: {dict(sorted(self.observations_per_cell.items()))}",
            f"measurement times (h): {self.times_hours}",
        ]
        if self.dose_range_nm:
            lines.append(
                f"cytosolic dose (nM): {self.dose_range_nm[0]:.3g} to {self.dose_range_nm[1]:.3g}"
            )
        return "\n".join(lines + [f"note: {n}" for n in self.notes])


def load_dose_response(
    raw_dir: Path = RAW_DIR, min_observations: int = 2
) -> tuple[list[DoseResponseCell], KineticsAudit]:
    """Per-cell cytosolic dose with the knockdown that followed it.

    Cells are kept only when they carry a dose and at least ``min_observations``
    response points, because a cell with one point supports no forecast and
    padding it would invent measurements that were never made.
    """
    path = raw_dir / WORKBOOK
    audit = KineticsAudit()
    cells: list[DoseResponseCell] = []

    for sirna, sheet in DOSE_RESPONSE_SHEETS.items():
        grid = _grid(path, sheet)
        header_index = _header_row(grid, "cell")
        header = grid[header_index]
        cell_col = next(
            j for j, v in enumerate(header) if isinstance(v, str) and v.strip().lower() == "cell"
        )
        dose_col = next(
            j
            for j, v in enumerate(header)
            if isinstance(v, str) and v.strip().lower().startswith("sirna")
        )
        time_cols = [
            (j, float(v))
            for j, v in enumerate(header)
            if j > dose_col and (_is_number(v) or (isinstance(v, str) and v.strip().isdigit()))
        ]
        audit.times_hours = [t for _, t in time_cols]

        kept = 0
        for row in grid[header_index + 1 :]:
            if cell_col >= len(row) or not _is_number(row[cell_col]):
                continue
            audit.cells_in_file += 1
            dose = row[dose_col] if dose_col < len(row) else None
            points = [
                (hours, float(row[j]))
                for j, hours in time_cols
                if j < len(row) and _is_number(row[j])
            ]
            audit.observations_per_cell[len(points)] = (
                audit.observations_per_cell.get(len(points), 0) + 1
            )
            if not _is_number(dose) or len(points) < min_observations:
                continue
            cells.append(
                DoseResponseCell(
                    cell_id=f"{sirna}:{int(row[cell_col])}",
                    sirna=sirna,
                    dose_nm=float(dose),
                    times_hours=[p[0] for p in points],
                    relative_egfp=[p[1] for p in points],
                )
            )
            kept += 1
        audit.per_sirna[sirna] = kept

    audit.cells_retained = len(cells)
    if cells:
        doses = [c.dose_nm for c in cells]
        audit.dose_range_nm = (min(doses), max(doses))
    audit.notes.append(
        "Times are hours after the cell's own release event, not hours after treatment, "
        "so cells are aligned to their release rather than to the start of imaging."
    )
    audit.notes.append(
        f"Cells with fewer than {min_observations} response points are excluded; "
        "no value is interpolated or carried forward to fill them."
    )
    return cells, audit


# --------------------------------------------------------------------------- #
# Traces
# --------------------------------------------------------------------------- #


@dataclass
class Trace:
    """One cell measured over time on one channel."""

    trace_id: str
    group: str
    channel: str
    units: str
    minutes: list[float]
    times_hours: list[float]
    values: list[float]
    labels: list[int] | None = None

    def __len__(self) -> int:
        return len(self.values)


def _read_blocks(
    grid: list[list[Any]], frame_label: str = "frame"
) -> list[tuple[str, int, int, int, int]]:
    """Locate every block as (label, header row, first column, end column, end row).

    Blocks sit beside each other and also stack vertically. The cycloheximide
    sheet puts treated cells above vehicle controls under a second header, and
    reading the two as one block would mix a translation block with its control
    and bias the turnover rate it is there to measure.
    """
    header_rows = [
        i
        for i, row in enumerate(grid)
        if any(isinstance(v, str) and v.strip().lower().startswith(frame_label) for v in row)
    ]
    if not header_rows:
        raise ValueError(f"no header row containing '{frame_label}'")

    blocks: list[tuple[str, int, int, int, int]] = []
    for position, header_index in enumerate(header_rows):
        # A stacked block ends where the next header's own label begins.
        if position + 1 < len(header_rows):
            end_row = header_rows[position + 1]
            for i in range(header_rows[position + 1] - 1, header_index, -1):
                if any(isinstance(v, str) and v.strip() for v in grid[i]):
                    end_row = i
                else:
                    break
        else:
            end_row = len(grid)

        header = grid[header_index]
        starts = [
            j
            for j, v in enumerate(header)
            if isinstance(v, str) and v.strip().lower().startswith(frame_label)
        ]
        for column_position, start in enumerate(starts):
            end_column = (
                starts[column_position + 1] if column_position + 1 < len(starts) else len(header)
            )
            label = f"block{position}_{column_position}"
            for i in range(max(0, header_index - 3), header_index):
                value = grid[i][start] if start < len(grid[i]) else None
                if isinstance(value, str) and frame_label not in value.lower():
                    label = value.strip()
            blocks.append((label, header_index, start, end_column, end_row))
    return blocks


def _traces_from_sheet(
    grid: list[list[Any]],
    channel: str,
    units: str,
    minutes_per_index: float,
    frame_label: str = "frame",
) -> list[Trace]:
    """Read every column of every block as a trace.

    ``minutes_per_index`` converts the sheet's own index column to minutes, because
    the workbook writes some axes as frame numbers and others already in minutes.
    """
    traces: list[Trace] = []
    for label, header_index, start, end, end_row in _read_blocks(grid, frame_label):
        body = grid[header_index + 1 : end_row]
        rows = [r for r in body if start < len(r) and _is_number(r[start])]
        if not rows:
            continue
        index = [float(r[start]) for r in rows]
        for column in range(start + 1, end):
            values: list[float] = []
            kept: list[float] = []
            for position, row in zip(index, rows, strict=True):
                value = row[column] if column < len(row) else None
                if _is_number(value):
                    kept.append(position * minutes_per_index)
                    values.append(float(value))
            if not values:
                continue
            name = grid[header_index][column]
            traces.append(
                Trace(
                    trace_id=f"{label}:{name}",
                    group=label,
                    channel=channel,
                    units=units,
                    minutes=kept,
                    times_hours=[m / 60.0 for m in kept],
                    values=values,
                )
            )
    return traces


def load_release_traces(raw_dir: Path = RAW_DIR) -> list[Trace]:
    """Cytosolic siRNA signal per cell, with the authors' per-frame event labels attached."""
    path = raw_dir / WORKBOOK
    traces = _traces_from_sheet(
        _grid(path, RELEASE_TRACE_SHEET),
        "cytosolic_sirna",
        "arbitrary fluorescence units",
        minutes_per_index=MINUTES_PER_FRAME,
    )
    labels = {
        t.trace_id.split(":")[-1]: t
        for t in _traces_from_sheet(
            _grid(path, RELEASE_LABEL_SHEET), "event_class", "class index", minutes_per_index=1.0
        )
    }
    for trace in traces:
        labelled = labels.get(trace.trace_id.split(":")[-1])
        if labelled is None:
            continue
        by_minute = dict(zip(labelled.minutes, labelled.values, strict=True))
        if all(m in by_minute for m in trace.minutes):
            trace.labels = [int(by_minute[m]) for m in trace.minutes]
    return traces


def load_protein_decay(raw_dir: Path = RAW_DIR, treatment: str = "CHX") -> list[Trace]:
    """d1-eGFP under cycloheximide, which measures protein turnover with translation blocked.

    The sheet stacks cycloheximide cells above vehicle controls. Only the
    requested treatment is returned, because the controls keep translating and
    their decay is not the protein turnover rate.
    """
    grid = _grid(raw_dir / WORKBOOK, PROTEIN_DECAY_SHEET)
    traces = _traces_from_sheet(
        grid, "relative_egfp", "fraction of initial", minutes_per_index=MINUTES_PER_FRAME
    )
    wanted = treatment.lower()
    return [t for t in traces if wanted in t.group.lower()]


def load_drift_controls(raw_dir: Path = RAW_DIR) -> list[Trace]:
    """Control and non-event cells, which show what a trace does when nothing is released.

    A forecaster that always predicts a decline is wrong on these, so they belong
    in the benchmark rather than being discarded as uninteresting.
    """
    grid = _grid(raw_dir / WORKBOOK, DRIFT_CONTROL_SHEET)
    return _traces_from_sheet(
        grid, "relative_egfp", "fraction of initial", minutes_per_index=MINUTES_PER_FRAME
    )
