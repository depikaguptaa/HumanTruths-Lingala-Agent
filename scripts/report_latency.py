#!/usr/bin/env python3
"""Aggregate server-side response samples from one or more call JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from humantruths_agent.reporting import summarize_latency


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path, help="call JSON files")
    args = parser.parse_args()

    metrics = []
    seen = set()
    for path in args.records:
        with path.open(encoding="utf-8") as source:
            payload = json.load(source)
        if not isinstance(payload, dict) or not isinstance(payload.get("metrics", []), list):
            parser.error(f"{path} is not a call record with a metrics list")
        if payload.get("call_id"):
            if payload["call_id"] in seen:
                continue
            seen.add(payload["call_id"])
        metrics.extend(payload.get("metrics", []))
    print(json.dumps(summarize_latency(metrics), indent=2))


if __name__ == "__main__":
    main()
