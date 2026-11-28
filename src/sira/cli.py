"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys

from sira.paths import RAW_DIR, ensure_dirs

# The locked test genes were opened once for this choice, settled on the
# development genes. The published rule sets are scored on the same genes as an
# outside reference; they are fitted to nothing here, so adding them changes
# nothing that was chosen.
BASE_MODEL = "ridge_seq"
FROZEN_CHOICE = "ridge_seq_bio"


def _cmd_fetch(args: argparse.Namespace) -> int:
    from sira.data.fetch import changed_files, fetch_all

    ensure_dirs()
    lock = fetch_all(force=args.force)
    print(f"{len(lock)} files present under {RAW_DIR}")
    changed = changed_files(lock)
    if changed:
        print("upstream content changed since the last fetch:")
        for name in changed:
            print(f"  {name}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    from sira.data.huesken import load

    _, audit = load(require_gene=not args.keep_unassigned)
    print(audit.summary())
    print("\nrecords per gene:")
    for gene, n in audit.per_gene_counts.items():
        print(f"  {gene:<14} {n}")
    return 0


def _cmd_bench_m1(args: argparse.Namespace) -> int:
    from sira.eval import benchmark_m1
    from sira.paths import RUNS_DIR

    ensure_dirs()
    result = benchmark_m1.run(seeds=tuple(range(args.seeds)))
    print(
        f"development: {result.n_development_records} records,"
        f" {result.n_development_genes} genes, seeds {result.seeds}\n"
    )
    print(result.table())
    out = RUNS_DIR / "m1_development.json"
    benchmark_m1.save(result, out)
    print(f"\nwritten to {out}")
    return 0


def _cmd_turnover(args: argparse.Namespace) -> int:
    from sira.data.kinetics import load_protein_decay
    from sira.m2_biophysics.mechanism import measure_protein_turnover

    blocked = measure_protein_turnover(load_protein_decay(treatment="CHX"))
    print("translation blocked (cycloheximide)")
    print(blocked.summary())
    control = measure_protein_turnover(load_protein_decay(treatment="DMSO"))
    print("\nvehicle control (translation intact)")
    print(
        f"  median per-cell rate {control.k_p:.4f} /h,"
        f" apparent half life {control.half_life_hours:.2f} h"
    )
    return 0


def _cmd_bench_m3(args: argparse.Namespace) -> int:
    from sira.eval import benchmark_m3
    from sira.paths import RUNS_DIR

    ensure_dirs()
    results = []
    for protocol in args.protocols:
        result = benchmark_m3.run(protocol=protocol, with_chronos=not args.no_chronos)
        print(result.table())
        print()
        results.append(result)
    out = RUNS_DIR / "m3_forecast.json"
    benchmark_m3.save(results, out)
    print(f"written to {out}")
    return 0


def _cmd_test_m1(args: argparse.Namespace) -> int:
    from sira.eval import benchmark_m1
    from sira.paths import RUNS_DIR

    ensure_dirs()
    print("opening the locked test genes for the frozen model choice\n")
    rows = {}
    for model_id in args.models:
        report = benchmark_m1.run_locked_test(model_id)
        rows[model_id] = report
        row = report.as_row()
        ci = f"[{row['spearman_ci_low']:+.3f}, {row['spearman_ci_high']:+.3f}]"
        print(
            f"{model_id:<16} genes={row['groups_scored']} records={row['records']} "
            f"spearman={row['macro_spearman']:.3f} {ci} "
            f"MAE={row['macro_mae']:.3f} top3regret={row['macro_top3_regret']:.3f}"
        )
    payload: dict = {
        "frozen_choice": FROZEN_CHOICE,
        "models": {name: report.as_row() for name, report in rows.items()},
    }
    if BASE_MODEL in rows and FROZEN_CHOICE in rows:
        cmp = benchmark_m1.paired_difference(
            rows[FROZEN_CHOICE].spearman, rows[BASE_MODEL].spearman
        )
        payload["biophysics_effect"] = cmp
        print(
            f"\n{FROZEN_CHOICE} minus {BASE_MODEL}: {cmp['difference']:+.4f} "
            f"[{cmp['ci_low']:+.4f}, {cmp['ci_high']:+.4f}] over {cmp['n_groups']} genes"
        )

    for name in [n for n in rows if n.endswith("_rules")]:
        if FROZEN_CHOICE not in rows:
            break
        cmp = benchmark_m1.paired_difference(rows[FROZEN_CHOICE].spearman, rows[name].spearman)
        payload.setdefault("against_published_rules", {})[name] = cmp
        print(
            f"{FROZEN_CHOICE} minus {name}: {cmp['difference']:+.4f} "
            f"[{cmp['ci_low']:+.4f}, {cmp['ci_high']:+.4f}] over {cmp['n_groups']} genes"
        )

    out = RUNS_DIR / "m1_locked_test.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwritten to {out}")
    return 0


def _cmd_bench_m4(args: argparse.Namespace) -> int:
    from sira.eval import benchmark_m4
    from sira.m4_agent.llm import LLMClient
    from sira.paths import RUNS_DIR

    ensure_dirs()
    client = LLMClient()
    if not client.available():
        print(
            f"no model endpoint at {client.base_url}.\n"
            "Set SIRA_LLM_BASE_URL and SIRA_LLM_MODEL, or open a tunnel to the server."
        )
        return 1
    scores = benchmark_m4.run(client=client, limit=args.limit, workers=args.workers)
    print(benchmark_m4.table(scores))
    out = RUNS_DIR / "m4_agent.json"
    benchmark_m4.save(scores, out, model=client.model)
    print(f"\nwritten to {out}")
    return 0


def _cmd_sweep_m4(args: argparse.Namespace) -> int:
    from sira.eval import sweep_m4
    from sira.paths import RUNS_DIR

    ensure_dirs()
    out = RUNS_DIR / "m4_sweep.json"
    try:
        payload = sweep_m4.run(
            out,
            seeds=tuple(args.seeds),
            temperature=args.temperature,
            workers=args.workers,
        )
    except RuntimeError as exc:
        print(f"{exc}\nSet SIRA_LLM_BASE_URL and SIRA_LLM_MODEL, or open a tunnel.")
        return 1
    print(sweep_m4.table(payload))
    print()
    print(sweep_m4.goal_table(payload))
    print(f"\nwritten to {out}")
    return 0


def _cmd_figures(args: argparse.Namespace) -> int:
    from sira.eval import figures

    drawn = figures.draw_all()
    if not drawn:
        print("no run files were found; run the benchmarks first")
        return 1
    for path in drawn:
        print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sira")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="download the source collections named in the manifest")
    p_fetch.add_argument("--force", action="store_true", help="re-download files already present")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_audit = sub.add_parser("audit", help="audit the efficacy collection and report what it holds")
    p_audit.add_argument(
        "--keep-unassigned", action="store_true", help="retain records with no gene label"
    )
    p_audit.set_defaults(func=_cmd_audit)

    p_bench = sub.add_parser(
        "bench-m1", help="cross validate the efficacy models on the development genes"
    )
    p_bench.add_argument("--seeds", type=int, default=3, help="number of seeds to average")
    p_bench.set_defaults(func=_cmd_bench_m1)

    p_turn = sub.add_parser(
        "turnover", help="measure reporter protein turnover from the translation-block cells"
    )
    p_turn.set_defaults(func=_cmd_turnover)

    p_m3 = sub.add_parser("bench-m3", help="evaluate early response forecasting")
    p_m3.add_argument(
        "--protocols",
        nargs="+",
        default=["cross_sirna", "within_sirna"],
        choices=["cross_sirna", "within_sirna"],
    )
    p_m3.add_argument("--no-chronos", action="store_true", help="skip the pretrained model")
    p_m3.set_defaults(func=_cmd_bench_m3)

    p_test = sub.add_parser("test-m1", help="open the locked test genes for a frozen model")
    p_test.add_argument(
        "--models",
        nargs="+",
        default=["ridge_seq", "ridge_seq_bio", "reynolds_rules", "uitei_rules"],
    )
    p_test.set_defaults(func=_cmd_test_m1)

    p_m4 = sub.add_parser("bench-m4", help="compare the three controller variants")
    p_m4.add_argument("--limit", type=int, default=None, help="use only the first N tasks")
    p_m4.add_argument("--workers", type=int, default=1, help="requests to keep in flight")
    p_m4.set_defaults(func=_cmd_bench_m4)

    p_sweep = sub.add_parser("sweep-m4", help="repeat RQ3 over sampling seeds for the served model")
    p_sweep.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p_sweep.add_argument("--temperature", type=float, default=0.7)
    p_sweep.add_argument("--workers", type=int, default=8)
    p_sweep.set_defaults(func=_cmd_sweep_m4)

    p_fig = sub.add_parser("figures", help="draw the result figures from the saved run files")
    p_fig.set_defaults(func=_cmd_figures)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
