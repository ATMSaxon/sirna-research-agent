"""Forecasters for the withheld part of a single-cell knockdown response.

Every model receives the same thing: the cell's measured cytosolic dose and its
observations up to a cutoff. None of them sees the withheld points, and none sees
anything from the cell's own future, including for scaling or normalisation.

The order of the models is the argument. ``LastValue`` carries the last visible
point forward and is what any useful forecaster has to beat. ``PopulationMean``
ignores the cell and predicts the average response shape, which fixes how much of
the problem is just knowing that reporter levels fall. ``DoseHill`` uses only the
dose through a saturating curve fitted per horizon time, which is the form the
original study reports. ``Mechanistic`` uses the kinetic model. ``Chronos`` is a
pretrained time series model applied without fine tuning. ``ResidualHybrid``
corrects the kinetic model with a linear term learned from the prefix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge

from sira.data.kinetics import DoseResponseCell
from sira.m2_biophysics.mechanism import PopulationFit, simulate


@dataclass
class Request:
    """One forecasting question: what is visible, and which times are asked for."""

    cell_id: str
    group: str
    dose_nm: float
    visible_times: list[float]
    visible_values: list[float]
    horizon_times: list[float]


def make_requests(cells: list[DoseResponseCell], cutoff_hours: float = 4.0) -> list[Request]:
    """Split each cell at the cutoff, keeping only cells with both sides present."""
    out: list[Request] = []
    for cell in cells:
        visible = [
            (t, v)
            for t, v in zip(cell.times_hours, cell.relative_egfp, strict=True)
            if t <= cutoff_hours
        ]
        horizon = [t for t in cell.times_hours if t > cutoff_hours]
        if len(visible) < 2 or not horizon:
            continue
        out.append(
            Request(
                cell_id=cell.cell_id,
                group=cell.sirna,
                dose_nm=cell.dose_nm,
                visible_times=[t for t, _ in visible],
                visible_values=[v for _, v in visible],
                horizon_times=horizon,
            )
        )
    return out


def truth_for(cell: DoseResponseCell, times: list[float]) -> list[float]:
    lookup = dict(zip(cell.times_hours, cell.relative_egfp, strict=True))
    return [lookup[t] for t in times]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


class Forecaster:
    name = "base"

    def fit(self, requests: list[Request], truths: list[list[float]]) -> None:
        """Learn whatever the model needs from training cells only."""

    def predict(self, request: Request) -> list[float]:
        raise NotImplementedError


class LastValue(Forecaster):
    name = "last_value"

    def predict(self, request: Request) -> list[float]:
        return [request.visible_values[-1]] * len(request.horizon_times)


class PopulationMean(Forecaster):
    """The average response at each horizon time, ignoring dose and prefix."""

    name = "population_mean"

    def __init__(self) -> None:
        self.by_time: dict[float, float] = {}
        self.fallback = 1.0

    def fit(self, requests: list[Request], truths: list[list[float]]) -> None:
        buckets: dict[float, list[float]] = {}
        for request, truth in zip(requests, truths, strict=True):
            for t, y in zip(request.horizon_times, truth, strict=True):
                buckets.setdefault(t, []).append(y)
        self.by_time = {t: float(np.mean(v)) for t, v in buckets.items()}
        self.fallback = float(np.mean([y for v in buckets.values() for y in v])) if buckets else 1.0

    def predict(self, request: Request) -> list[float]:
        return [self.by_time.get(t, self.fallback) for t in request.horizon_times]


class DoseHill(Forecaster):
    """A saturating dose-response fitted separately at each horizon time."""

    name = "dose_hill"

    def __init__(self) -> None:
        self.params: dict[float, tuple[float, float, float]] = {}

    @staticmethod
    def _curve(dose: np.ndarray, bottom: float, ic50: float, slope: float) -> np.ndarray:
        return bottom + (1.0 - bottom) / (1.0 + (dose / max(ic50, 1e-6)) ** slope)

    def fit(self, requests: list[Request], truths: list[list[float]]) -> None:
        buckets: dict[float, list[tuple[float, float]]] = {}
        for request, truth in zip(requests, truths, strict=True):
            for t, y in zip(request.horizon_times, truth, strict=True):
                buckets.setdefault(t, []).append((request.dose_nm, y))
        for t, pairs in buckets.items():
            dose = np.array([p[0] for p in pairs])
            y = np.array([p[1] for p in pairs])
            fit = least_squares(
                lambda theta, d=dose, obs=y: self._curve(d, theta[0], theta[1], theta[2]) - obs,
                x0=[0.2, 5.0, 1.0],
                bounds=([0.0, 1e-3, 0.1], [1.0, 1e4, 5.0]),
            )
            self.params[t] = (float(fit.x[0]), float(fit.x[1]), float(fit.x[2]))

    def predict(self, request: Request) -> list[float]:
        out = []
        for t in request.horizon_times:
            if t not in self.params:
                out.append(request.visible_values[-1])
                continue
            bottom, ic50, slope = self.params[t]
            out.append(float(self._curve(np.array([request.dose_nm]), bottom, ic50, slope)[0]))
        return out


class Mechanistic(Forecaster):
    """The two-state kinetic model, with population parameters and a per-cell scale."""

    name = "mechanistic"

    def __init__(self, population: PopulationFit) -> None:
        self.population = population

    def predict(self, request: Request) -> list[float]:
        params = self.population.parameters
        visible = simulate(params, request.dose_nm, np.array(request.visible_times))
        scale = float(np.mean(np.array(request.visible_values) / np.clip(visible, 1e-6, None)))
        path = simulate(params, request.dose_nm, np.array(request.horizon_times))
        return np.nan_to_num(path * scale, nan=request.visible_values[-1]).tolist()


class ResidualHybrid(Forecaster):
    """The kinetic model plus a linear correction learned from the prefix and dose.

    The correction is fitted on training cells only and is deliberately small:
    with two visible points there is not enough per-cell information to support
    anything larger without fitting noise.
    """

    name = "residual_hybrid"

    def __init__(self, population: PopulationFit, alpha: float = 1.0) -> None:
        self.mechanistic = Mechanistic(population)
        self.models: dict[float, Ridge] = {}
        self.alpha = alpha

    def _features(self, request: Request, horizon: float, base: float) -> list[float]:
        visible = request.visible_values
        slope = (visible[-1] - visible[0]) / max(
            request.visible_times[-1] - request.visible_times[0], 1e-6
        )
        return [
            base,
            visible[-1],
            slope,
            float(np.log10(max(request.dose_nm, 1e-3))),
            horizon,
        ]

    def fit(self, requests: list[Request], truths: list[list[float]]) -> None:
        rows: dict[float, tuple[list[list[float]], list[float]]] = {}
        for request, truth in zip(requests, truths, strict=True):
            base_path = self.mechanistic.predict(request)
            for t, base, y in zip(request.horizon_times, base_path, truth, strict=True):
                x, target = rows.setdefault(t, ([], []))
                x.append(self._features(request, t, base))
                target.append(y - base)
        for t, (x, target) in rows.items():
            if len(x) < 10:
                continue
            model = Ridge(alpha=self.alpha)
            model.fit(np.array(x), np.array(target))
            self.models[t] = model

    def predict(self, request: Request) -> list[float]:
        base_path = self.mechanistic.predict(request)
        out = []
        for t, base in zip(request.horizon_times, base_path, strict=True):
            model = self.models.get(t)
            if model is None:
                out.append(base)
                continue
            correction = float(model.predict(np.array([self._features(request, t, base)]))[0])
            out.append(base + correction)
        return out


class Chronos(Forecaster):
    """A pretrained time series model applied to the prefix without fine tuning.

    The prefix is two points, which is far shorter than the contexts this kind of
    model is built for, so a poor result here is a statement about the task rather
    than a defect in the model, and it is reported as such.
    """

    name = "chronos"

    def __init__(self, model_id: str = "amazon/chronos-2", device: str = "cpu") -> None:
        self.model_id = model_id
        self.device = device
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            from chronos import BaseChronosPipeline

            self._pipeline = BaseChronosPipeline.from_pretrained(
                self.model_id, device_map=self.device
            )
        return self._pipeline

    def predict(self, request: Request) -> list[float]:
        import torch

        step = request.visible_times[-1] - request.visible_times[-2]
        last = request.visible_times[-1]
        steps = max(1, int(round((max(request.horizon_times) - last) / step)))
        # Chronos-2 takes (series, variates, history); the earlier models take
        # (series, history). The checkpoint is pinned, so the shape is known.
        values = request.visible_values
        context = (
            torch.tensor([[values]], dtype=torch.float32)
            if self.model_id.startswith("amazon/chronos-2")
            else torch.tensor([values], dtype=torch.float32)
        )
        quantiles, _mean = self.pipeline.predict_quantiles(
            inputs=context, prediction_length=steps, quantile_levels=[0.1, 0.5, 0.9]
        )
        # Chronos-2 returns a list of (variates, horizon, quantiles) tensors; the
        # earlier models return one (series, horizon, quantiles) tensor.
        first = quantiles[0]
        array = np.asarray(first.detach() if hasattr(first, "detach") else first)
        if array.ndim == 3:
            array = array[0]
        median = array[:, 1]
        grid = [last + step * (i + 1) for i in range(steps)]
        return [float(np.interp(t, grid, median)) for t in request.horizon_times]


@dataclass
class QuantileForecast:
    """Point forecast with an interval, calibrated on held-out training residuals."""

    point: list[float]
    lower: list[float]
    upper: list[float]
    level: float = 0.8


class ConformalWrapper:
    """Turn any point forecaster into an interval by calibrating its own residuals.

    The residual quantile is taken per horizon time on calibration cells that the
    model was not fitted on, so the stated coverage is a claim the data can check
    rather than a width chosen by hand.
    """

    def __init__(self, base: Forecaster, level: float = 0.8) -> None:
        self.base = base
        self.level = level
        self.widths: dict[float, float] = {}
        self.fallback = 0.0

    def calibrate(self, requests: list[Request], truths: list[list[float]]) -> None:
        residuals: dict[float, list[float]] = {}
        for request, truth in zip(requests, truths, strict=True):
            predicted = self.base.predict(request)
            for t, p, y in zip(request.horizon_times, predicted, truth, strict=True):
                residuals.setdefault(t, []).append(abs(y - p))
        for t, values in residuals.items():
            self.widths[t] = float(np.quantile(values, self.level))
        pooled = [v for values in residuals.values() for v in values]
        self.fallback = float(np.quantile(pooled, self.level)) if pooled else 0.0

    def predict(self, request: Request) -> QuantileForecast:
        point = self.base.predict(request)
        widths = [self.widths.get(t, self.fallback) for t in request.horizon_times]
        return QuantileForecast(
            point=point,
            lower=[p - w for p, w in zip(point, widths, strict=True)],
            upper=[p + w for p, w in zip(point, widths, strict=True)],
            level=self.level,
        )
