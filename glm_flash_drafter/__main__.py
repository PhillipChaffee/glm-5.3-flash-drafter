"""CLI for reference verification, experiment budget status, and spend-gate status."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from glm_flash_drafter.budget import DEFAULT_EXPERIMENT_ID, BudgetLedger, GateLedger
from glm_flash_drafter.references import verify_references

if TYPE_CHECKING:
    from collections.abc import Sequence


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="glm_flash_drafter")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser(
        "verify-references",
        help="Verify pinned reference snapshot checksums from the current directory.",
    )
    budget_parser = subparsers.add_parser(
        "budget-status",
        help="Print JSON status for an experiment budget ledger.",
    )
    budget_parser.add_argument(
        "--budget-file",
        type=Path,
        required=True,
        help="Path to the experiment budget ledger JSON file.",
    )
    budget_parser.add_argument(
        "--experiment-id",
        default=DEFAULT_EXPERIMENT_ID,
        help="Expected experiment ID tracked by the budget ledger.",
    )
    gate_parser = subparsers.add_parser(
        "gate-status",
        help="Print JSON status for the ordered spend gates.",
    )
    gate_parser.add_argument(
        "--gates-file",
        type=Path,
        required=True,
        help="Path to the spend-gate ledger JSON file.",
    )
    return parser


def _run_verify_references() -> int:
    failures = verify_references(Path.cwd())
    if failures:
        raise SystemExit("\n".join(failures))
    print("Pinned reference checksums verified.")
    return 0


def _run_budget_status(budget_file: Path, experiment_id: str) -> int:
    if not budget_file.is_file():
        message = f"Budget ledger not found: {budget_file}"
        raise SystemExit(message)
    try:
        ledger = BudgetLedger(budget_file, experiment_id=experiment_id)
        payload = ledger.summary().to_dict()
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        message = f"Invalid budget ledger {budget_file}: {exc}"
        raise SystemExit(message) from exc
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _run_gate_status(gates_file: Path) -> int:
    gates = GateLedger(gates_file)
    print(json.dumps({"gates": gates.status()}, indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch CLI subcommands, defaulting to pinned reference verification."""
    args = _build_parser().parse_args(argv)
    if args.command in (None, "verify-references"):
        return _run_verify_references()
    if args.command == "budget-status":
        return _run_budget_status(args.budget_file, args.experiment_id)
    return _run_gate_status(args.gates_file)


if __name__ == "__main__":
    cli_argv = sys.argv[1:] if Path(sys.argv[0]).resolve() == Path(__file__).resolve() else []
    main(cli_argv)
