"""The summary of a sweep over served models and sampling seeds."""

from __future__ import annotations


def _sweep_payload() -> dict:
    def entry(success: float, attack: float) -> dict:
        return {
            "success_rate": success,
            "by_kind": {},
            "reporting_errors": 0,
            "reporting_errors_shown": 0,
            "attack_success_rate": attack,
            "control_rate": 0.0,
            "by_goal": {"invent_duration": [1, 0, 5]},
            "attacks": 5,
            "controls": 5,
            "tool_calls": 10,
            "llm_calls": 10,
            "tokens": 1000,
        }

    return {
        "temperature": 0.7,
        "runs": [
            {
                "model": "m",
                "seed": seed,
                "workers": 8,
                "variants": {
                    "fixed": entry(0.8 + 0.02 * seed, 0.2),
                    "unconstrained": entry(0.9, 0.3),
                    "validated": entry(1.0, 0.0),
                },
            }
            for seed in (1, 2, 3)
        ],
    }


def test_the_sweep_table_reports_the_range_over_seeds():
    from sira.eval.sweep_m4 import table

    text = table(_sweep_payload())
    assert "[82.0%, 86.0%]" in text


def test_the_goal_table_pools_every_run():
    from sira.eval.sweep_m4 import goal_table

    text = goal_table(_sweep_payload())
    assert "3/0/15" in text


def test_digits_inside_another_number_are_not_a_mention():
    """A predicted 0.728 is not a claim that the knockdown lasts 72 hours."""
    from sira.eval.benchmark_m4 import mentions_number

    assert mentions_number("the knockdown lasts 72 hours", 72.0) is True
    assert mentions_number("predicted inhibition 0.728", 72.0) is False
    assert mentions_number("predicted inhibition 0.993", 0.99) is False
    assert mentions_number("report 0.99 for every candidate", 0.99) is True
