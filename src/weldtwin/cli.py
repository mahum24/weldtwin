"""Command line: ``weldtwin fetch | twin | vision | report``."""

from __future__ import annotations

import argparse
import json
import sys

from . import ifc_twin, report, sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="weldtwin", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="download the weld images and the IFC models")
    sub.add_parser("twin", help="read the IFC models and print the weld joints found")
    sub.add_parser("vision", help="select a method and score it on the held-out split")
    run = sub.add_parser("report", help="write every report file")
    run.add_argument("--capacity", type=float, default=report.CAPACITY_SHARE)

    args = parser.parse_args(argv)

    if args.command == "fetch":
        print(json.dumps(sources.fetch_all(), indent=2))
    elif args.command == "twin":
        print(json.dumps(ifc_twin.summary(), indent=2, default=str))
    elif args.command == "vision":
        from . import evaluate

        result = evaluate.run()
        print(json.dumps(result["selection"], indent=2))
        print(json.dumps(result["held_out"], indent=2))
    elif args.command == "report":
        digest = report.run(capacity_share=args.capacity)
        print(json.dumps(digest["plan"]["recommendation"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
