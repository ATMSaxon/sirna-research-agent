"""Biophysical features for an siRNA candidate in its target context.

The features are grouped so that an ablation can select a group rather than a
hand picked list, and so that the contribution of each group is separable.

``composition`` depends on the guide sequence alone. ``duplex`` describes the
guide and target site pairing, including the end stability asymmetry that decides
which strand is loaded. ``accessibility`` depends on how the surrounding mRNA
folds and is the only group that cannot be reproduced from the guide sequence,
which is what makes it worth computing separately from any sequence model.

Every value carries its unit and the settings it was computed under, because a
free energy at one temperature is not the same quantity as one at another.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import log
from pathlib import Path
from typing import Literal

import RNA

from sira.paths import CACHE_DIR
from sira.schemas import (
    BiophysicsResult,
    CandidateRecord,
    FeatureVector,
    Provenance,
    Status,
    input_hash,
    reverse_complement,
)

TOOL_VERSION = f"m2-features/0.1.0+vienna{RNA.__version__}"

FeatureGroup = Literal["composition", "duplex", "accessibility"]
ALL_GROUPS: tuple[FeatureGroup, ...] = ("composition", "duplex", "accessibility")

SEED_START, SEED_END = 1, 8  # guide positions 2 to 8, zero based slice
TERMINAL_LENGTH = 5


@dataclass(frozen=True)
class FeatureSettings:
    """Everything that changes a computed value, recorded with the value itself."""

    temperature_c: float = 37.0
    plfold_window: int = 80
    plfold_max_bp_span: int = 40
    unpaired_length: int = 19
    groups: tuple[FeatureGroup, ...] = ALL_GROUPS

    def as_dict(self) -> dict[str, object]:
        return {
            "temperature_c": self.temperature_c,
            "plfold_window": self.plfold_window,
            "plfold_max_bp_span": self.plfold_max_bp_span,
            "unpaired_length": self.unpaired_length,
            "groups": list(self.groups),
            "vienna_version": RNA.__version__,
        }


def _model_details(settings: FeatureSettings) -> RNA.md:
    md = RNA.md()
    md.temperature = settings.temperature_c
    return md


def _duplex_energy(a: str, b: str, settings: FeatureSettings) -> float:
    """Hybridisation free energy of two strands, in kcal/mol."""
    RNA.cvar.temperature = settings.temperature_c
    return float(RNA.duplexfold(a, b).energy)


def _fold_energy(seq: str, settings: FeatureSettings) -> float:
    """Minimum free energy of a single strand folding on itself, in kcal/mol."""
    fc = RNA.fold_compound(seq, _model_details(settings))
    return float(fc.mfe()[1])


# --------------------------------------------------------------------------- #
# Feature groups
# --------------------------------------------------------------------------- #


def _composition(guide: str) -> dict[str, tuple[float, str]]:
    n = len(guide)
    return {
        "gc_fraction": (sum(guide.count(c) for c in "GC") / n, "fraction"),
        "u_fraction": (guide.count("U") / n, "fraction"),
        "a_fraction": (guide.count("A") / n, "fraction"),
        "guide_length": (float(n), "nt"),
    }


def _duplex(guide: str, settings: FeatureSettings) -> dict[str, tuple[float, str]]:
    """Pairing energetics of the guide against its perfect complement.

    The end stability difference is the classic asymmetry rule. A guide whose
    5' end is the weaker of the two duplex ends is the strand the silencing
    complex loads, so a positive value favours the intended strand.
    """
    site = reverse_complement(guide)
    seed = guide[SEED_START:SEED_END]
    five_prime = guide[:TERMINAL_LENGTH]
    three_prime = guide[-TERMINAL_LENGTH:]

    dg_five = _duplex_energy(five_prime, reverse_complement(five_prime), settings)
    dg_three = _duplex_energy(three_prime, reverse_complement(three_prime), settings)
    return {
        "dg_duplex": (_duplex_energy(guide, site, settings), "kcal/mol"),
        "dg_seed_duplex": (_duplex_energy(seed, reverse_complement(seed), settings), "kcal/mol"),
        "dg_guide_self_fold": (_fold_energy(guide, settings), "kcal/mol"),
        "dg_end_5prime": (dg_five, "kcal/mol"),
        "dg_end_3prime": (dg_three, "kcal/mol"),
        "end_stability_difference": (dg_five - dg_three, "kcal/mol"),
    }


def _accessibility(
    window: str, site_start: int, site_length: int, settings: FeatureSettings
) -> tuple[dict[str, tuple[float, str]], list[str]]:
    """How open the target site is in the folded mRNA window.

    ``pfl_fold_up`` gives the probability that a stretch of ``u`` bases ending at
    position ``i`` is unpaired. The probability for the whole site, and for the
    seed-facing end of it, is read off that table. An opening energy is reported
    alongside because the ranking model uses an energy scale elsewhere.
    """
    flags: list[str] = []
    n = len(window)
    span = min(settings.plfold_max_bp_span, n)
    win = min(settings.plfold_window, n)
    u_max = min(settings.unpaired_length, site_length, win)
    if u_max < site_length:
        flags.append(
            f"unpaired probability read over {u_max} nt, not the full {site_length} nt site"
        )

    RNA.cvar.temperature = settings.temperature_c
    table = RNA.pfl_fold_up(window, u_max, win, span)

    end = site_start + site_length  # 1-based index of the last site base
    p_site = float(table[min(end, n)][u_max])
    seed_end = min(site_start + SEED_END, n)
    u_seed = min(SEED_END - SEED_START, u_max)
    p_seed = float(table[seed_end][u_seed])

    kt = 0.001987 * (settings.temperature_c + 273.15)
    floor = 1e-6
    return (
        {
            "p_unpaired_site": (p_site, "probability"),
            "p_unpaired_seed_region": (p_seed, "probability"),
            "opening_energy_site": (-kt * log(max(p_site, floor)), "kcal/mol"),
            "dg_local_window_fold": (_fold_energy(window, settings), "kcal/mol"),
        },
        flags,
    )


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


def compute_one(
    candidate: CandidateRecord, settings: FeatureSettings | None = None
) -> tuple[FeatureVector, list[str]]:
    """Features for a single candidate, with any flags that weaken their support."""
    settings = settings or FeatureSettings()
    guide = candidate.guide_sequence
    values: dict[str, tuple[float, str]] = {}
    flags: list[str] = []

    if "composition" in settings.groups:
        values.update(_composition(guide))
    if "duplex" in settings.groups:
        values.update(_duplex(guide, settings))
    if "accessibility" in settings.groups:
        window = candidate.target_site
        if not window:
            flags.append("no target window supplied, accessibility not computed")
        else:
            trimmed = window.strip("X")
            if len(trimmed) != len(window):
                flags.append("target window is truncated at a transcript end")
            site = reverse_complement(guide)
            offset = trimmed.find(site)
            if offset < 0:
                flags.append("guide is not complementary to the supplied window")
            elif "N" in trimmed:
                flags.append("target window contains unknown bases")
            else:
                acc, acc_flags = _accessibility(trimmed, offset, len(site), settings)
                values.update(acc)
                flags.extend(acc_flags)

    names = sorted(values)
    return (
        FeatureVector(
            candidate_id=candidate.candidate_id,
            names=names,
            values=[values[k][0] for k in names],
            units=[values[k][1] for k in names],
            settings=settings.as_dict(),
            support_flags=flags,
        ),
        flags,
    )


def compute(
    candidates: list[CandidateRecord],
    request_id: str,
    settings: FeatureSettings | None = None,
    cache_dir: Path | None = CACHE_DIR,
) -> BiophysicsResult:
    """Features for a batch of candidates.

    Batching matters because the controller is given a tool-call budget, and the
    folding calls are the expensive step of a candidate request. Results are
    cached under the input hash so a revisit inside one request costs nothing.
    """
    settings = settings or FeatureSettings()
    payload = {
        "guides": [c.guide_sequence for c in candidates],
        "windows": [c.target_site for c in candidates],
        "settings": settings.as_dict(),
    }
    digest = input_hash(payload)

    cached = _cache_read(cache_dir, digest) if cache_dir else None
    if cached is not None:
        cached.request_id = request_id
        cached.warnings.append("features served from cache")
        return cached

    if not candidates:
        return BiophysicsResult(
            request_id=request_id,
            tool_version=TOOL_VERSION,
            input_hash=digest,
            status=Status.INSUFFICIENT_DATA,
            error="no candidates were supplied",
        )

    vectors: list[FeatureVector] = []
    warnings: list[str] = []
    for candidate in candidates:
        vector, flags = compute_one(candidate, settings)
        vectors.append(vector)
        warnings.extend(f"{candidate.candidate_id}: {f}" for f in flags)

    result = BiophysicsResult(
        request_id=request_id,
        tool_version=TOOL_VERSION,
        input_hash=digest,
        features=vectors,
        warnings=warnings,
        provenance=[
            Provenance(
                source_id="viennarna",
                citation=f"ViennaRNA Package {RNA.__version__}, RNAduplex, RNAfold and RNAplfold",
            )
        ],
    )
    if cache_dir:
        _cache_write(cache_dir, digest, result)
    return result


def _cache_path(cache_dir: Path, digest: str) -> Path:
    return cache_dir / "m2_features" / f"{digest}.json"


def _cache_read(cache_dir: Path, digest: str) -> BiophysicsResult | None:
    path = _cache_path(cache_dir, digest)
    if not path.exists():
        return None
    try:
        stored = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if stored.get("tool_version") != TOOL_VERSION:
        return None  # a different ViennaRNA produces different numbers
    return BiophysicsResult.model_validate(stored)


def _cache_write(cache_dir: Path, digest: str, result: BiophysicsResult) -> None:
    path = _cache_path(cache_dir, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(indent=2))
