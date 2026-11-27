"""Command line entry point."""

from __future__ import annotations

import argparse
import sys

from sira.paths import RAW_DIR, ensure_dirs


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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
