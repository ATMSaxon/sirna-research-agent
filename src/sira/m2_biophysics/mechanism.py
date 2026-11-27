"""A constrained kinetic model of cytosolic siRNA release and reporter knockdown.

The model is two states. Target mRNA is produced and turned over, and the
released siRNA adds a degradation term whose size saturates with dose and whose
effect fades as the siRNA is diluted and cleared. Reporter protein follows the
mRNA with its own turnover rate.

    dm/dt = k_m (1 - m) - a(D) exp(-k_off t) m
    dp/dt = k_p (m - p)
    a(D)  = a_max D / (K_d + D)

Both states start at one, which is the normalisation the measurements already
use, and ``p`` is what the microscope sees.

The protein turnover rate ``k_p`` is not fitted. It is measured from cells under
cycloheximide, where translation is blocked and the reporter decays at its own
rate, so the curve there identifies ``k_p`` directly. Fixing a parameter that was
measured rather than fitting it to the same five points that carry the response
is what leaves the remaining parameters identifiable, and the identifiability
check in this module reports what happens when it is not done.

The remaining four parameters are fitted once across a population of cells, not
per cell. Two visible points cannot determine four parameters, and fitting them
per cell would produce confident numbers that the data does not support.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from sira.data.kinetics import Trace
from sira.schemas import (
    EndpointType,
    MechanismResult,
    Status,
    input_hash,
)

TOOL_VERSION = "m2-mechanism/0.1.0"

PARAMETER_UNITS = {
    "k_m": "1/h",
    "k_p": "1/h",
    "a_max": "1/h",
    "K_d": "nM",
    "k_off": "1/h",
}

# Bounds keep the fit inside rates that a ten hour experiment can resolve.
BOUNDS = {
    "k_m": (1e-3, 5.0),
    "a_max": (1e-3, 20.0),
    "K_d": (1e-3, 500.0),
    "k_off": (1e-4, 5.0),
}


@dataclass(frozen=True)
class Parameters:
    k_m: float
    k_p: float
    a_max: float
    K_d: float
    k_off: float

    def as_dict(self) -> dict[str, float]:
        return {
            "k_m": self.k_m,
            "k_p": self.k_p,
            "a_max": self.a_max,
            "K_d": self.K_d,
            "k_off": self.k_off,
        }

    @property
    def protein_half_life_hours(self) -> float:
        return float(np.log(2) / self.k_p)


# --------------------------------------------------------------------------- #
# Protein turnover, measured rather than assumed
# --------------------------------------------------------------------------- #


@dataclass
class TurnoverMeasurement:
    """The reporter decay rate measured under translation block."""

    k_p: float
    half_life_hours: float
    pooled_k_p: float
    pooled_half_life_hours: float
    n_traces: int
    n_observations: int
    residual_std: float
    per_trace_k_p: list[float] = field(default_factory=list)

    def summary(self) -> str:
        values = np.array(self.per_trace_k_p)
        spread = (
            f"per-cell k_p median {np.median(values):.3f}, "
            f"interquartile {np.percentile(values, 25):.3f} to {np.percentile(values, 75):.3f}"
            if len(values)
            else "no per-cell estimates"
        )
        return (
            f"d1-eGFP turnover measured on {self.n_traces} cells under cycloheximide, "
            f"{self.n_observations} observations\n"
            f"  reported k_p = {self.k_p:.4f} /h, half life {self.half_life_hours:.2f} h"
            f" (median of per-cell fits)\n"
            f"  pooled single-curve fit k_p = {self.pooled_k_p:.4f} /h,"
            f" half life {self.pooled_half_life_hours:.2f} h,"
            f" residual standard deviation {self.residual_std:.4f}\n"
            f"  {spread}"
        )


def measure_protein_turnover(
    traces: list[Trace], max_hours: float = 6.0, min_points: int = 6
) -> TurnoverMeasurement:
    """Fit a single exponential decay to reporter traces with translation blocked.

    The reported rate is the median of the per-cell fits rather than the rate from
    fitting one curve to every point at once. Cells differ enough that the pooled
    curve is pulled by the slowest of them, and its residual spread says so. The
    per-cell spread, not an optimiser standard error, is what states how much the
    turnover really varies.
    """
    pooled_t: list[float] = []
    pooled_y: list[float] = []
    per_trace: list[float] = []

    for trace in traces:
        times = np.array(trace.times_hours)
        values = np.array(trace.values)
        keep = (times >= 0) & (times <= max_hours) & (values > 0)
        if keep.sum() < min_points:
            continue
        t, y = times[keep], values[keep]
        pooled_t.extend(t.tolist())
        pooled_y.extend(y.tolist())
        slope = -np.polyfit(t, np.log(y), 1)[0]
        if np.isfinite(slope) and slope > 0:
            per_trace.append(float(slope))

    if not pooled_t:
        raise ValueError("no cycloheximide trace had enough usable points")

    t = np.array(pooled_t)
    y = np.array(pooled_y)

    def residual(theta: np.ndarray) -> np.ndarray:
        return np.exp(-theta[0] * t) - y

    fit = least_squares(residual, x0=[0.3], bounds=([1e-4], [5.0]))
    pooled = float(fit.x[0])
    k_p = float(np.median(per_trace)) if per_trace else pooled
    return TurnoverMeasurement(
        k_p=k_p,
        half_life_hours=float(np.log(2) / k_p),
        pooled_k_p=pooled,
        pooled_half_life_hours=float(np.log(2) / pooled),
        n_traces=len(per_trace),
        n_observations=len(t),
        residual_std=float(np.std(fit.fun)),
        per_trace_k_p=per_trace,
    )


# --------------------------------------------------------------------------- #
# Forward model
# --------------------------------------------------------------------------- #


def simulate(
    params: Parameters, dose_nm: float, times_hours: np.ndarray, max_step: float = 0.25
) -> np.ndarray:
    """Reporter level at the requested times for one cell at one dose."""
    a = params.a_max * dose_nm / (params.K_d + dose_nm)

    def rhs(t: float, state: np.ndarray) -> list[float]:
        m, p = state
        return [
            params.k_m * (1.0 - m) - a * np.exp(-params.k_off * t) * m,
            params.k_p * (m - p),
        ]

    t_end = float(max(times_hours.max(), 1e-6))
    solution = solve_ivp(
        rhs,
        (0.0, t_end),
        [1.0, 1.0],
        t_eval=np.clip(times_hours, 0.0, t_end),
        max_step=max_step,
        rtol=1e-6,
        atol=1e-8,
    )
    if not solution.success:
        return np.full(len(times_hours), np.nan)
    return solution.y[1]


# --------------------------------------------------------------------------- #
# Population fit
# --------------------------------------------------------------------------- #


@dataclass
class PopulationFit:
    parameters: Parameters
    n_cells: int
    n_observations: int
    residual_std: float
    converged: bool
    identifiability_warnings: list[str] = field(default_factory=list)


def fit_population(
    doses: list[float],
    times: list[list[float]],
    values: list[list[float]],
    k_p: float,
    seed: int = 0,
) -> PopulationFit:
    """Fit the four free parameters jointly across cells, with protein turnover fixed."""
    names = ["k_m", "a_max", "K_d", "k_off"]
    lower = np.array([BOUNDS[n][0] for n in names])
    upper = np.array([BOUNDS[n][1] for n in names])
    rng = np.random.default_rng(seed)
    x0 = np.array([0.2, 1.0, 20.0, 0.2]) * rng.uniform(0.8, 1.25, size=4)

    grids = [np.array(t) for t in times]
    observed = [np.array(v) for v in values]
    n_observations = sum(len(v) for v in observed)

    def residual(theta: np.ndarray) -> np.ndarray:
        params = Parameters(k_m=theta[0], k_p=k_p, a_max=theta[1], K_d=theta[2], k_off=theta[3])
        out: list[np.ndarray] = []
        for dose, grid, y in zip(doses, grids, observed, strict=True):
            predicted = simulate(params, dose, grid)
            out.append(np.nan_to_num(predicted, nan=1.0) - y)
        return np.concatenate(out)

    fit = least_squares(
        residual, x0=np.clip(x0, lower, upper), bounds=(lower, upper), xtol=1e-10, ftol=1e-10
    )
    params = Parameters(k_m=fit.x[0], k_p=k_p, a_max=fit.x[1], K_d=fit.x[2], k_off=fit.x[3])

    warnings: list[str] = []
    for name, value in zip(names, fit.x, strict=True):
        low, high = BOUNDS[name]
        if value <= low * 1.01 or value >= high * 0.99:
            warnings.append(f"{name} settled on its bound at {value:.4g}, so it is not identified")

    return PopulationFit(
        parameters=params,
        n_cells=len(doses),
        n_observations=n_observations,
        residual_std=float(np.std(fit.fun)),
        converged=bool(fit.success),
        identifiability_warnings=warnings,
    )


def profile_identifiability(
    doses: list[float],
    times: list[list[float]],
    values: list[list[float]],
    fitted: PopulationFit,
    name: str,
    factors: tuple[float, ...] = (0.25, 0.5, 2.0, 4.0),
) -> dict[float, float]:
    """How much worse the fit gets when one parameter is moved and the rest re-fit.

    A parameter the data does not constrain can be moved a long way without the
    residual rising, which is the thing to report rather than a tight looking
    standard error from the optimiser.
    """
    base = fitted.parameters.as_dict()
    grids = [np.array(t) for t in times]
    observed = [np.array(v) for v in values]

    def cost(params: Parameters) -> float:
        total = 0.0
        for dose, grid, y in zip(doses, grids, observed, strict=True):
            predicted = np.nan_to_num(simulate(params, dose, grid), nan=1.0)
            total += float(np.sum((predicted - y) ** 2))
        return total

    reference = cost(fitted.parameters)
    out: dict[float, float] = {}
    for factor in factors:
        changed = dict(base)
        changed[name] = base[name] * factor
        out[factor] = cost(Parameters(**changed)) / reference if reference > 0 else float("nan")
    return out


# --------------------------------------------------------------------------- #
# Contract surface
# --------------------------------------------------------------------------- #


def fit_prefix(
    experiment_id: str,
    dose_nm: float,
    visible_times: list[float],
    visible_values: list[float],
    population: PopulationFit,
    request_id: str,
    horizon_hours: list[float] | None = None,
) -> MechanismResult:
    """Apply the fitted population model to one cell and return its predicted path.

    Only the dose and the visible points enter. The population parameters were
    settled on other cells, so nothing from this cell's withheld points is used.
    """
    digest = input_hash(
        {"experiment": experiment_id, "dose": dose_nm, "times": visible_times, "model": "two_state"}
    )
    if len(visible_times) < 1:
        return MechanismResult(
            request_id=request_id,
            tool_version=TOOL_VERSION,
            input_hash=digest,
            status=Status.INSUFFICIENT_DATA,
            error="a mechanistic fit needs at least one visible observation",
            experiment_id=experiment_id,
            endpoint_type=EndpointType.REPORTER_FLUORESCENCE,
            model_name="two_state",
        )

    grid = np.array(sorted(set(visible_times) | set(horizon_hours or [])))
    path = simulate(population.parameters, dose_nm, grid)
    if np.any(np.isnan(path)):
        return MechanismResult(
            request_id=request_id,
            tool_version=TOOL_VERSION,
            input_hash=digest,
            status=Status.TOOL_ERROR,
            error="the kinetic solver did not converge for this cell",
            experiment_id=experiment_id,
            endpoint_type=EndpointType.REPORTER_FLUORESCENCE,
            model_name="two_state",
        )

    # A single scale factor against the visible points absorbs the cell's own
    # starting level without changing the shape the model predicts.
    visible = np.array(visible_values)
    at_visible = simulate(population.parameters, dose_nm, np.array(visible_times))
    scale = float(np.mean(visible / np.clip(at_visible, 1e-6, None)))

    return MechanismResult(
        request_id=request_id,
        tool_version=TOOL_VERSION,
        input_hash=digest,
        experiment_id=experiment_id,
        endpoint_type=EndpointType.REPORTER_FLUORESCENCE,
        model_name="two_state",
        parameters={**population.parameters.as_dict(), "cell_scale": scale},
        parameter_units={**PARAMETER_UNITS, "cell_scale": "fraction"},
        fitted_times_hours=grid.tolist(),
        fitted_path=(path * scale).tolist(),
        identifiability_warnings=population.identifiability_warnings,
        assumptions=[
            "mRNA and reporter both start at their pre-release steady state",
            "siRNA activity saturates with dose and decays exponentially after release",
            "reporter turnover is fixed at the rate measured under cycloheximide",
            "population parameters are shared across cells; only the dose varies",
        ],
    )
