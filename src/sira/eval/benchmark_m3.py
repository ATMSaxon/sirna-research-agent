"""Evaluation of early response forecasting on the single-cell delivery data.

The task is fixed before any model is run. Each cell's cytosolic dose and its
reporter level at 2 and 4 hours after its own release are visible, and the levels
at 6, 8 and 10 hours are withheld.

Two protocols are reported, and the harder one is the headline. Under
``cross_sirna`` a model is fitted on the cells of one siRNA and tested on the
cells of the other, which asks whether anything learned transfers to a sequence
the model has not seen. Under ``within_sirna`` the folds are over cells inside one
siRNA, which is the easier question of transferring to new cells under the same
treatment. Nothing from a test cell reaches the fit, including the population
kinetic parameters and the conformal widths.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sira.data.kinetics import load_dose_response, load_protein_decay
from sira.m2_biophysics.mechanism import fit_population, measure_protein_turnover
from sira.m3_forecast.models import (
    Chronos,
    ConformalWrapper,
    DoseHill,
    Forecaster,
    LastValue,
    Mechanistic,
    PopulationMean,
    Request,
    ResidualHybrid,
    make_requests,
    truth_for,
)

CUTOFF_HOURS = 4.0
HORIZONS = (6.0, 8.0, 10.0)
COVERAGE_LEVEL = 0.8


@dataclass
class ModelScore:
    name: str
    n_cells: int = 0
    n_points: int = 0
    mae: float = float("nan")
    mae_by_horizon: dict[float, float] = field(default_factory=dict)
    mae_ci: tuple[float, float] | None = None
    coverage: float | None = None
    mean_interval_width: float | None = None
    skipped: str | None = None


@dataclass
class ProtocolResult:
    protocol: str
    scores: dict[str, ModelScore] = field(default_factory=dict)
    paired_vs_last_value: dict[str, dict] = field(default_factory=dict)
    # Whether the learned residual adds anything to the kinetic model it corrects is a
    # different question from whether either one beats carrying the last value forward.
    paired_hybrid_vs_mechanistic: dict | None = None
    folds: list[str] = field(default_factory=list)

    def table(self) -> str:
        header = (
            f"{'model':<17}{'cells':>6}{'points':>8}{'MAE':>8}{'95% CI':>18}"
            f"{'6h':>7}{'8h':>7}{'10h':>7}{'cover':>7}{'width':>7}"
        )
        lines = [f"[{self.protocol}]", header, "-" * len(header)]
        for name, s in self.scores.items():
            if s.skipped:
                lines.append(f"{name:<17}{'not run: ' + s.skipped}")
                continue
            ci = "n/a" if s.mae_ci is None else f"[{s.mae_ci[0]:.3f}, {s.mae_ci[1]:.3f}]"
            cover = "n/a" if s.coverage is None else f"{s.coverage:.2f}"
            width = "n/a" if s.mean_interval_width is None else f"{s.mean_interval_width:.3f}"
            by = [s.mae_by_horizon.get(h) for h in HORIZONS]
            cells = "".join(f"{v:>7.3f}" if v is not None else f"{'-':>7}" for v in by)
            lines.append(
                f"{name:<17}{s.n_cells:>6}{s.n_points:>8}{s.mae:>8.3f}{ci:>18}"
                f"{cells}{cover:>7}{width:>7}"
            )
        lines.append("")
        lines.append("paired MAE difference against last_value (negative is better):")
        for name, cmp in self.paired_vs_last_value.items():
            lines.append(
                f"  {name:<17}{cmp['difference']:+.4f}  "
                f"[{cmp['ci_low']:+.4f}, {cmp['ci_high']:+.4f}]  over {cmp['n_cells']} cells"
            )
        cmp = self.paired_hybrid_vs_mechanistic
        if cmp:
            lines.append("")
            lines.append(
                f"residual_hybrid against mechanistic  {cmp['difference']:+.4f}  "
                f"[{cmp['ci_low']:+.4f}, {cmp['ci_high']:+.4f}]  over {cmp['n_cells']} cells"
            )
        return "\n".join(lines)


def _bootstrap_mean(values: list[float], draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return (means[int(0.025 * draws)], means[min(draws - 1, int(0.975 * draws))])


def _build_models(population, with_chronos: bool) -> dict[str, Forecaster]:
    models: dict[str, Forecaster] = {
        "last_value": LastValue(),
        "population_mean": PopulationMean(),
        "dose_hill": DoseHill(),
        "mechanistic": Mechanistic(population),
        "residual_hybrid": ResidualHybrid(population),
    }
    if with_chronos:
        models["chronos"] = Chronos()
    return models


def _evaluate(
    train: list[tuple[Request, list[float]]],
    calibrate: list[tuple[Request, list[float]]],
    test: list[tuple[Request, list[float]]],
    k_p: float,
    with_chronos: bool,
    seed: int,
) -> dict[str, tuple[list[float], list[float], dict[float, list[float]], list[float], list[float]]]:
    """Fit on train, calibrate intervals, then score on test. Returns per-model errors."""
    # Training cells are fully observed, so the kinetic fit uses all of their
    # points. Test cells contribute nothing to it.
    population = fit_population(
        doses=[request.dose_nm for request, _ in train],
        times=[request.visible_times + request.horizon_times for request, _ in train],
        values=[request.visible_values + truth for request, truth in train],
        k_p=k_p,
        seed=seed,
    )

    out = {}
    for name, model in _build_models(population, with_chronos).items():
        try:
            model.fit([r for r, _ in train], [y for _, y in train])
            wrapper = ConformalWrapper(model, level=COVERAGE_LEVEL)
            wrapper.calibrate([r for r, _ in calibrate], [y for _, y in calibrate])

            per_cell: list[float] = []
            all_errors: list[float] = []
            by_horizon: dict[float, list[float]] = {}
            covered: list[float] = []
            widths: list[float] = []
            for request, truth in test:
                forecast = wrapper.predict(request)
                errors = [abs(p - y) for p, y in zip(forecast.point, truth, strict=True)]
                per_cell.append(float(np.mean(errors)))
                all_errors.extend(errors)
                for t, e in zip(request.horizon_times, errors, strict=True):
                    by_horizon.setdefault(t, []).append(e)
                for lo, hi, y in zip(forecast.lower, forecast.upper, truth, strict=True):
                    covered.append(1.0 if lo <= y <= hi else 0.0)
                    widths.append(hi - lo)
            out[name] = (per_cell, all_errors, by_horizon, covered, widths)
        except Exception as exc:  # a missing optional model must not stop the rest
            out[name] = exc
    return out


def run(
    protocol: str = "cross_sirna",
    with_chronos: bool = True,
    seed: int = 20261127,
    calibration_fraction: float = 0.25,
) -> ProtocolResult:
    cells, _ = load_dose_response()
    turnover = measure_protein_turnover(load_protein_decay())
    requests = make_requests(cells, CUTOFF_HOURS)
    by_id = {c.cell_id: c for c in cells}
    pairs = [(r, truth_for(by_id[r.cell_id], r.horizon_times)) for r in requests]

    groups = sorted({r.group for r, _ in pairs})
    folds: list[tuple[str, list, list]] = []
    if protocol == "cross_sirna":
        for held_out in groups:
            train = [p for p in pairs if p[0].group != held_out]
            test = [p for p in pairs if p[0].group == held_out]
            folds.append(
                (
                    f"train {'+'.join(g for g in groups if g != held_out)} -> test {held_out}",
                    train,
                    test,
                )
            )
    elif protocol == "within_sirna":
        rng = random.Random(seed)
        for group in groups:
            members = [p for p in pairs if p[0].group == group]
            rng.shuffle(members)
            cut = len(members) // 2
            folds.append((f"{group} half A -> half B", members[:cut], members[cut:]))
            folds.append((f"{group} half B -> half A", members[cut:], members[:cut]))
    else:
        raise ValueError(f"unknown protocol '{protocol}'")

    result = ProtocolResult(protocol=protocol, folds=[f[0] for f in folds])
    pooled: dict[str, dict] = {}

    for label, train, test in folds:
        rng = random.Random(seed + len(label))
        shuffled = list(train)
        rng.shuffle(shuffled)
        n_cal = max(10, int(len(shuffled) * calibration_fraction))
        calibrate, core = shuffled[:n_cal], shuffled[n_cal:]
        scored = _evaluate(core, calibrate, test, turnover.k_p, with_chronos, seed)
        for name, value in scored.items():
            bucket = pooled.setdefault(
                name,
                {
                    "per_cell": [],
                    "errors": [],
                    "by_horizon": {},
                    "cover": [],
                    "width": [],
                    "error": None,
                },
            )
            if isinstance(value, Exception):
                bucket["error"] = f"{type(value).__name__}: {value}"
                continue
            per_cell, errors, by_horizon, covered, widths = value
            bucket["per_cell"].extend(per_cell)
            bucket["errors"].extend(errors)
            for t, e in by_horizon.items():
                bucket["by_horizon"].setdefault(t, []).extend(e)
            bucket["cover"].extend(covered)
            bucket["width"].extend(widths)

    for name, bucket in pooled.items():
        if bucket["error"] and not bucket["per_cell"]:
            result.scores[name] = ModelScore(name=name, skipped=bucket["error"])
            continue
        score = ModelScore(
            name=name,
            n_cells=len(bucket["per_cell"]),
            n_points=len(bucket["errors"]),
            mae=float(np.mean(bucket["errors"])),
            mae_by_horizon={t: float(np.mean(v)) for t, v in sorted(bucket["by_horizon"].items())},
            mae_ci=_bootstrap_mean(bucket["per_cell"], seed=seed),
            coverage=float(np.mean(bucket["cover"])) if bucket["cover"] else None,
            mean_interval_width=float(np.mean(bucket["width"])) if bucket["width"] else None,
        )
        result.scores[name] = score

    def paired(model: str, against: str) -> dict | None:
        """Mean per-cell error difference and its bootstrap interval, or None."""
        a, b = pooled.get(model), pooled.get(against)
        if not a or not b or not a["per_cell"] or not b["per_cell"]:
            return None
        n = min(len(a["per_cell"]), len(b["per_cell"]))
        diffs = [a["per_cell"][i] - b["per_cell"][i] for i in range(n)]
        lo, hi = _bootstrap_mean(diffs, seed=seed)
        return {"difference": float(np.mean(diffs)), "ci_low": lo, "ci_high": hi, "n_cells": n}

    for name in pooled:
        if name == "last_value":
            continue
        cmp = paired(name, "last_value")
        if cmp:
            result.paired_vs_last_value[name] = cmp
    result.paired_hybrid_vs_mechanistic = paired("residual_hybrid", "mechanistic")
    return result


def save(results: list[ProtocolResult], path: Path, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": {
            "cutoff_hours": CUTOFF_HOURS,
            "horizons_hours": list(HORIZONS),
            "coverage_level": COVERAGE_LEVEL,
        },
        **(extra or {}),
        "protocols": [
            {
                "protocol": r.protocol,
                "folds": r.folds,
                "models": {
                    name: {
                        "n_cells": s.n_cells,
                        "n_points": s.n_points,
                        "mae": s.mae,
                        "mae_by_horizon": {str(k): v for k, v in s.mae_by_horizon.items()},
                        "mae_ci": s.mae_ci,
                        "coverage": s.coverage,
                        "mean_interval_width": s.mean_interval_width,
                        "skipped": s.skipped,
                    }
                    for name, s in r.scores.items()
                },
                "paired_vs_last_value": r.paired_vs_last_value,
                "paired_hybrid_vs_mechanistic": r.paired_hybrid_vs_mechanistic,
            }
            for r in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
