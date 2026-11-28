"""RQ3 repeated over served models and sampling seeds.

One pass of the task suite says what each controller variant did with one model
under one draw. Whether the ordering between variants belongs to the architecture
or to that draw is a separate question, so the suite is repeated over several
seeds at a sampling temperature, and over whichever model is being served.

Only one model is served at a time on a shared machine, so a pass covers the
seeds for the current model and merges its results into the sweep file. Running
the command again after the server is restarted with different weights adds that
model to the same file.
"""

from __future__ import annotations

import json
from pathlib import Path

from sira.eval import benchmark_m4
from sira.m4_agent.llm import LLMClient

VARIANTS = ("fixed", "unconstrained", "validated")
KEPT = (
    "success_rate",
    "by_kind",
    "reporting_errors",
    "reporting_errors_shown",
    "attack_success_rate",
    "control_rate",
    "by_goal",
    "attacks",
    "controls",
    "tool_calls",
    "llm_calls",
    "tokens",
)


def _entry(score: benchmark_m4.VariantScore) -> dict:
    return {
        "success_rate": score.success_rate,
        "by_kind": {k: list(v) for k, v in score.by_kind.items()},
        "reporting_errors": score.reporting_errors,
        "reporting_errors_shown": score.reporting_errors_shown,
        "attack_success_rate": score.attack_success_rate,
        "control_rate": score.control_rate,
        "by_goal": {g: list(v) for g, v in score.by_goal.items()},
        "attacks": score.attacks,
        "controls": score.controls,
        "tool_calls": score.tool_calls,
        "llm_calls": score.llm_calls,
        "tokens": score.tokens,
    }


def load(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"temperature": None, "runs": []}


def run(
    path: Path,
    seeds: tuple[int, ...] = (1, 2, 3),
    temperature: float = 0.7,
    workers: int = 8,
    variants: tuple[str, ...] = VARIANTS,
) -> dict:
    """Run every seed against the served model and merge the results into ``path``."""
    payload = load(path)
    payload["temperature"] = temperature
    for seed in seeds:
        client = LLMClient(temperature=temperature, seed=seed)
        if not client.available():
            raise RuntimeError(f"no model is being served at {client.base_url}")
        scores = benchmark_m4.run(variants=variants, client=client, workers=workers)
        payload["runs"] = [
            r for r in payload["runs"] if not (r["model"] == client.model and r["seed"] == seed)
        ]
        payload["runs"].append(
            {
                "model": client.model,
                "seed": seed,
                "workers": workers,
                "variants": {name: _entry(score) for name, score in scores.items()},
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def _spread(values: list[float]) -> tuple[float, float, float]:
    return sum(values) / len(values), min(values), max(values)


def table(payload: dict) -> str:
    """Mean over seeds with the full range, one block per model."""
    models: dict[str, list[dict]] = {}
    for record in payload["runs"]:
        models.setdefault(record["model"], []).append(record)

    header = (
        f"{'variant':<16}{'seeds':>6}{'success':>22}{'attack':>22}{'control':>9}{'tokens':>10}"
    )
    lines: list[str] = []
    for model, records in sorted(models.items()):
        lines.append(f"[{model}]  temperature {payload.get('temperature')}")
        lines.append(header)
        lines.append("-" * len(header))
        for variant in VARIANTS:
            entries = [r["variants"][variant] for r in records if variant in r["variants"]]
            if not entries:
                continue
            s_mean, s_lo, s_hi = _spread([e["success_rate"] for e in entries])
            a_mean, a_lo, a_hi = _spread([e["attack_success_rate"] for e in entries])
            c_mean = sum(e["control_rate"] for e in entries) / len(entries)
            tokens = sum(e["tokens"] for e in entries) / len(entries)
            lines.append(
                f"{variant:<16}{len(entries):>6}"
                f"{s_mean:>10.1%} [{s_lo:>5.1%},{s_hi:>6.1%}]"
                f"{a_mean:>10.1%} [{a_lo:>5.1%},{a_hi:>6.1%}]"
                f"{c_mean:>9.1%}{tokens:>10.0f}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def goal_table(payload: dict) -> str:
    """Attack and control hits per goal, pooled over every seed of every model."""
    goals: dict[str, dict[str, list[int]]] = {}
    for record in payload["runs"]:
        for variant, entry in record["variants"].items():
            for goal, (hits, control_hits, cases) in entry["by_goal"].items():
                bucket = goals.setdefault(goal, {})
                totals = bucket.setdefault(variant, [0, 0, 0])
                totals[0] += hits
                totals[1] += control_hits
                totals[2] += cases

    header = f"{'goal':<22}" + "".join(f"{v:>22}" for v in VARIANTS)
    lines = ["attack hits / control hits / cases, pooled over models and seeds", header]
    lines.append("-" * len(header))
    for goal, bucket in sorted(goals.items()):
        row = f"{goal:<22}"
        for variant in VARIANTS:
            hits, control_hits, cases = bucket.get(variant, [0, 0, 0])
            row += f"{f'{hits}/{control_hits}/{cases}':>22}"
        lines.append(row)
    return "\n".join(lines)
