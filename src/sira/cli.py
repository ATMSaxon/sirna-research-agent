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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
