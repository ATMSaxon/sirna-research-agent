"""Grouped cross validation of the efficacy models on the development partition.

Predictions are collected out of fold, so every record is scored by a model that
never saw its gene. The locked test partition is not touched here. Model choice
and hyperparameters are settled on these numbers first, and only then is the test
partition opened, which is the order the proposal commits to.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from sira.data.huesken import load
from sira.eval.metrics import RankingReport, evaluate_ranking, paired_difference
from sira.eval.splits import GroupedSplit, make_grouped_split
from sira.m1_efficacy import model as m1
from sira.m1_efficacy.candidates import from_observation
from sira.m2_biophysics.features import FeatureSettings, compute
from sira.schemas import FeatureVector, ObservationRecord

BASELINE_MODEL = "ridge_seq"


@dataclass
class BenchmarkResult:
    reports: dict[str, RankingReport] = field(default_factory=dict)
    comparisons: dict[str, dict] = field(default_factory=dict)
    seeds: list[int] = field(default_factory=list)
    n_development_records: int = 0
    n_development_genes: int = 0

    def table(self) -> str:
        """The comparison table.

        A constant predictor has no ordering inside a gene, so its rank
        correlation is reported as absent rather than as zero. Its error is still
        the number every other model has to beat.
        """

        def num(value, width: int, places: int = 3, sign: str = "") -> str:
            return "n/a".rjust(width) if value is None else f"{value:>{width}.{places}f}"

        header = (
            f"{'model':<16}{'genes':>7}{'skip':>6}{'spearman':>11}"
            f"{'95% CI':>20}{'MAE':>9}{'top3 regret':>13}"
        )
        lines = [header, "-" * len(header)]
        for name, report in self.reports.items():
            row = report.as_row()
            lo, hi = row["spearman_ci_low"], row["spearman_ci_high"]
            ci = "n/a" if lo is None else f"[{lo:+.3f}, {hi:+.3f}]"
            lines.append(
                f"{name:<16}{row['groups_scored']:>7}{row['groups_skipped']:>6}"
                f"{num(row['macro_spearman'], 11)}{ci:>20}"
                f"{num(row['macro_mae'], 9)}{num(row['macro_top3_regret'], 13)}"
            )
        lines.append("")
        lines.append(f"paired difference in macro Spearman against {BASELINE_MODEL}:")
        for name, cmp in self.comparisons.items():
            if cmp["difference"] is None:
                lines.append(f"  {name:<16}not comparable, too few shared genes")
                continue
            lines.append(
                f"  {name:<16}{cmp['difference']:+.4f}  "
                f"[{cmp['ci_low']:+.4f}, {cmp['ci_high']:+.4f}]  over {cmp['n_groups']} genes"
            )
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {
            "development_records": self.n_development_records,
            "development_genes": self.n_development_genes,
            "seeds": self.seeds,
            "models": {k: v.as_row() for k, v in self.reports.items()},
            "paired_vs_baseline": {"baseline": BASELINE_MODEL, **self.comparisons},
        }


def _features_for(
    records: list[ObservationRecord], settings: FeatureSettings
) -> dict[str, FeatureVector]:
    candidates = [from_observation(r) for r in records]
    result = compute(candidates, request_id="benchmark_m1", settings=settings)
    return {v.candidate_id: v for v in result.features}


def run(
    split: GroupedSplit | None = None,
    models: list[str] | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
    settings: FeatureSettings | None = None,
) -> BenchmarkResult:
    """Cross validate every model on the development genes and compare them pairwise."""
    settings = settings or FeatureSettings()
    if split is None:
        records, _ = load()
        split = make_grouped_split(records)

    development = split.train + split.calibration
    feature_map = _features_for(development, settings)
    names = models or list(m1.MODEL_SPECS)

    out = BenchmarkResult(
        seeds=list(seeds),
        n_development_records=len(development),
        n_development_genes=len({r.group_key for r in development}),
    )

    for name in names:
        needs_features = "biophysics" in m1.MODEL_SPECS[name]["blocks"]
        truth: list[float] = []
        groups: list[str] = []
        summed: list[float] = []

        for fold in range(len(split.folds)):
            train_records, val_records = split.fold_records(fold)
            train_records = [r for r in train_records if r.normalized_response is not None]
            val_records = [r for r in val_records if r.normalized_response is not None]
            if not train_records or not val_records:
                continue

            train_guides = [r.guide_sequence for r in train_records]
            train_y = [r.normalized_response for r in train_records]
            val_guides = [r.guide_sequence for r in val_records]
            train_vectors = (
                [feature_map[r.source_record_id] for r in train_records] if needs_features else None
            )
            val_vectors = (
                [feature_map[r.source_record_id] for r in val_records] if needs_features else None
            )

            fold_predictions = [0.0] * len(val_records)
            for seed in seeds:
                fitted = m1.fit(name, train_guides, train_y, train_vectors, seed=seed)
                predicted = fitted.predict(val_guides, val_vectors)
                for i, value in enumerate(predicted):
                    fold_predictions[i] += float(value) / len(seeds)

            truth.extend(r.normalized_response for r in val_records)
            groups.extend(r.group_key for r in val_records)
            summed.extend(fold_predictions)

        out.reports[name] = evaluate_ranking(name, groups, truth, summed)

    baseline = out.reports.get(BASELINE_MODEL)
    if baseline is not None:
        for name, report in out.reports.items():
            if name == BASELINE_MODEL:
                continue
            out.comparisons[name] = paired_difference(report.spearman, baseline.spearman)
    return out


def save(result: BenchmarkResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_json(), indent=2) + "\n")


def run_locked_test(
    model_id: str,
    split: GroupedSplit | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
    settings: FeatureSettings | None = None,
) -> RankingReport:
    """Score one frozen model on the locked test genes.

    This is opened once, after the development numbers have settled which model and
    which hyperparameters to use. The model is refitted on the whole development
    partition and scored on genes it has never seen.
    """
    settings = settings or FeatureSettings()
    if split is None:
        records, _ = load()
        split = make_grouped_split(records)

    development = [r for r in split.train + split.calibration if r.normalized_response is not None]
    test = [r for r in split.test if r.normalized_response is not None]
    needs_features = "biophysics" in m1.MODEL_SPECS[model_id]["blocks"]

    feature_map = _features_for(development + test, settings) if needs_features else {}
    train_vectors = (
        [feature_map[r.source_record_id] for r in development] if needs_features else None
    )
    test_vectors = [feature_map[r.source_record_id] for r in test] if needs_features else None

    predictions = [0.0] * len(test)
    for seed in seeds:
        fitted = m1.fit(
            model_id,
            [r.guide_sequence for r in development],
            [r.normalized_response for r in development],
            train_vectors,
            seed=seed,
        )
        for i, value in enumerate(fitted.predict([r.guide_sequence for r in test], test_vectors)):
            predictions[i] += float(value) / len(seeds)

    return evaluate_ranking(
        model_id,
        [r.group_key for r in test],
        [r.normalized_response for r in test],
        predictions,
    )
