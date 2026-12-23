#!/usr/bin/env python3
"""Summarize estimated provider costs from local call JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from humantruths_agent.reporting import summarize_costs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path, help="call JSON files")
    args = parser.parse_args()

    records = []
    seen = set()
    for path in args.records:
        try:
            with path.open(encoding="utf-8") as source:
                payload = json.load(source)
        except (OSError, json.JSONDecodeError) as error:
            parser.error(f"could not read {path}: {error}")
        if not isinstance(payload, dict) or not isinstance(payload.get("usage", []), list):
            parser.error(f"{path} is not a call record with a usage list")
        if payload.get("call_id"):
            if payload["call_id"] in seen:
                continue
            seen.add(payload["call_id"])
        records.append(payload)

    try:
        summary = summarize_costs(records)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
