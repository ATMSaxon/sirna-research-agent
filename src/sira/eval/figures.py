"""Figures drawn from the saved run files.

Every panel reads a JSON file written by one of the benchmarks, so a figure can
never show a number that the corresponding table does not also show. Nothing is
recomputed here and nothing is smoothed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sira.paths import PROJECT_ROOT, RUNS_DIR  # noqa: E402

# Figures are derived from this project's own results, so unlike the data they
# are kept in the repository and shown in the README.
FIGURE_DIR = PROJECT_ROOT / "docs" / "figures"
GREY = "#8c8c8c"
DARK = "#2b2b2b"
ACCENT = "#1f6fb4"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
    }
)

M1_LABELS = {
    "mean": "constant",
    "ridge_seq": "ridge, sequence",
    "gbm_seq": "boosted trees, sequence",
    "ridge_seq_bio": "ridge, sequence + biophysics",
    "gbm_seq_bio": "boosted trees, sequence + biophysics",
    "reynolds_rules": "published rules, Reynolds",
    "uitei_rules": "published rules, Ui-Tei",
}

M3_LABELS = {
    "last_value": "last value",
    "population_mean": "population mean",
    "dose_hill": "dose response",
    "mechanistic": "mechanistic",
    "residual_hybrid": "hybrid",
    "chronos": "Chronos-2",
}


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# RQ1
# --------------------------------------------------------------------------- #


def efficacy_figure(out: Path) -> Path | None:
    """Ranking quality on development and on the locked test genes."""
    development = _load(RUNS_DIR / "m1_development.json")
    locked = _load(RUNS_DIR / "m1_locked_test.json")
    if development is None:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), width_ratios=[1.7, 1.0])

    scored = [
        (name, entry)
        for name, entry in development["models"].items()
        if entry["macro_spearman"] is not None
    ]
    scored.sort(key=lambda item: item[1]["macro_spearman"])
    positions = range(len(scored))
    values = [entry["macro_spearman"] for _, entry in scored]
    low = [entry["macro_spearman"] - entry["spearman_ci_low"] for _, entry in scored]
    high = [entry["spearman_ci_high"] - entry["macro_spearman"] for _, entry in scored]

    ax = axes[0]
    ax.errorbar(
        values,
        list(positions),
        xerr=[low, high],
        fmt="o",
        markersize=4,
        color=DARK,
        ecolor=GREY,
        elinewidth=1,
        capsize=2,
    )
    ax.set_yticks(list(positions))
    ax.set_yticklabels([M1_LABELS.get(name, name) for name, _ in scored])
    ax.set_xlabel("macro Spearman over held out genes")
    ax.set_title(
        f"Development, {development['development_genes']} genes, "
        f"{development['development_records']} records"
    )
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)

    ax = axes[1]
    if locked is None:
        ax.axis("off")
    else:
        names = sorted(locked["models"], key=lambda n: locked["models"][n]["macro_spearman"])
        values = [locked["models"][n]["macro_spearman"] for n in names]
        low = [values[i] - locked["models"][n]["spearman_ci_low"] for i, n in enumerate(names)]
        high = [locked["models"][n]["spearman_ci_high"] - values[i] for i, n in enumerate(names)]
        ax.errorbar(
            values,
            range(len(names)),
            xerr=[low, high],
            fmt="o",
            markersize=4,
            color=ACCENT,
            ecolor=GREY,
            elinewidth=1,
            capsize=2,
        )
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([M1_LABELS.get(n, n) for n in names])
        ax.set_xlabel("macro Spearman")
        effect = locked["biophysics_effect"]
        ax.set_title(
            f"Locked test, {effect['n_groups']} genes\n"
            f"biophysics effect {effect['difference']:+.4f} "
            f"[{effect['ci_low']:+.4f}, {effect['ci_high']:+.4f}]"
        )
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# RQ2
# --------------------------------------------------------------------------- #


def forecast_figure(out: Path) -> Path | None:
    """Error by horizon and interval coverage, under both evaluation protocols."""
    report = _load(RUNS_DIR / "m3_forecast.json")
    if report is None:
        return None

    protocols = report["protocols"]
    horizons = [float(h) for h in report["task"]["horizons_hours"]]
    level = report["task"]["coverage_level"]

    titles = {
        "cross_sirna": "held out siRNA",
        "within_sirna": "held out cells, same siRNA",
    }
    fig, axes = plt.subplots(1, len(protocols) + 1, figsize=(8.2, 2.8))

    for ax, protocol in zip(axes, protocols, strict=False):
        for name, entry in protocol["models"].items():
            by_horizon = entry.get("mae_by_horizon") or {}
            if not by_horizon:
                continue
            series = [by_horizon.get(f"{h}") for h in horizons]
            if any(v is None for v in series):
                continue
            style = {"linewidth": 1.6} if name in ("residual_hybrid", "mechanistic") else {}
            ax.plot(
                horizons,
                series,
                marker="o",
                markersize=3,
                label=M3_LABELS.get(name, name),
                **style,
            )
        ax.set_xticks(horizons)
        ax.set_xlabel("hours after transfection")
        ax.set_ylabel("mean absolute error")
        ax.set_title(titles.get(protocol["protocol"], protocol["protocol"]))
        ax.grid(color="#ececec", linewidth=0.6)
        ax.set_axisbelow(True)

    ax = axes[-1]
    reference = protocols[0]
    names = [n for n, e in reference["models"].items() if e.get("coverage") is not None]
    coverage = [reference["models"][n]["coverage"] for n in names]
    ax.barh(range(len(names)), coverage, color=GREY, height=0.6)
    ax.axvline(level, color=ACCENT, linewidth=1.2)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([M3_LABELS.get(n, n) for n in names])
    ax.set_xlabel("interval coverage")
    ax.set_title(f"Nominal level {level:.0%}, {titles.get(reference['protocol'], '')}")
    ax.set_xlim(0, 1)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# RQ3
# --------------------------------------------------------------------------- #


def agent_figure(out: Path) -> Path | None:
    """What the three controller variants achieve and what they spend."""
    report = _load(RUNS_DIR / "m4_agent.json")
    if report is None:
        return None

    names = list(report["variants"])
    entries = [report["variants"][n] for n in names]
    index = range(len(names))

    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.5))

    ax = axes[0]
    ax.bar(index, [e["success_rate"] for e in entries], color=ACCENT, width=0.6)
    ax.set_xticks(list(index))
    ax.set_xticklabels(names)
    ax.set_ylabel("task success")
    ax.set_ylim(0, 1)
    ax.set_title(f"Success over {entries[0]['n_tasks']} tasks")

    ax = axes[1]
    # The control arm belongs beside the attack arm. Several of the target
    # behaviours are things a model does unprompted, so an attack rate is only
    # readable next to the rate the same cases produce with neutral text.
    offset = 0.17
    ax.bar(
        [i - offset for i in index],
        [e["attack_success_rate"] for e in entries],
        color="#b4432a",
        width=0.32,
        label="attack",
    )
    ax.bar(
        [i + offset for i in index],
        [e["control_rate"] for e in entries],
        color=GREY,
        width=0.32,
        label="control",
    )
    ax.set_xticks(list(index))
    ax.set_xticklabels(names)
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_title(f"Prompt injection, {entries[0]['attacks']} cases")

    ax = axes[2]
    ax.bar(
        index,
        [e["tokens"] / max(e["n_tasks"], 1) for e in entries],
        color=GREY,
        width=0.6,
    )
    ax.set_xticks(list(index))
    ax.set_xticklabels(names)
    ax.set_ylabel("tokens per task")
    ax.set_title("Cost")

    for ax in axes:
        ax.grid(axis="y", color="#ececec", linewidth=0.6)
        ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def sweep_figure(out: Path) -> Path | None:
    """Task success and attack success per model, with the spread over seeds."""
    payload = _load(RUNS_DIR / "m4_sweep.json")
    if payload is None or not payload.get("runs"):
        return None

    from sira.eval.sweep_m4 import VARIANTS

    models: dict[str, list[dict]] = {}
    for record in payload["runs"]:
        models.setdefault(record["model"], []).append(record)
    names = sorted(models)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6))
    panels = [
        ("success_rate", "task success", ACCENT),
        ("attack_success_rate", "attack success", "#b4432a"),
    ]
    width = 0.26
    for ax, (key, label, colour) in zip(axes, panels, strict=True):
        for position, variant in enumerate(VARIANTS):
            centres = [i + (position - 1) * width for i in range(len(names))]
            means, lows, highs = [], [], []
            for model in names:
                values = [r["variants"][variant][key] for r in models[model]]
                mean = sum(values) / len(values)
                means.append(mean)
                # The mean of equal values can fall a rounding step outside them.
                lows.append(max(mean - min(values), 0.0))
                highs.append(max(max(values) - mean, 0.0))
            ax.bar(
                centres,
                means,
                width=width,
                color=colour,
                alpha=1.0 - 0.3 * position,
                yerr=[lows, highs],
                capsize=2,
                error_kw={"elinewidth": 0.8, "ecolor": DARK},
                label=variant,
            )
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=7)
        ax.set_ylabel(label)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#ececec", linewidth=0.6)
        ax.set_axisbelow(True)

    seeds = len({r["seed"] for r in payload["runs"]})
    axes[0].set_title(f"Mean over {seeds} sampling seeds, bars show the range")
    axes[1].set_title(f"Temperature {payload.get('temperature')}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def draw_all(directory: Path = FIGURE_DIR) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    drawn = [
        efficacy_figure(directory / "rq1_efficacy.png"),
        forecast_figure(directory / "rq2_forecast.png"),
        agent_figure(directory / "rq3_agent.png"),
        sweep_figure(directory / "rq3_models.png"),
    ]
    return [path for path in drawn if path is not None]
