"""Small, reproducible summaries for recorded server-side latency samples."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from decimal import Decimal, InvalidOperation
from typing import Any


def _nearest_rank(values: list[int], percentile: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def summarize_latency(metrics: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    samples: list[int] = []
    failures = 0
    for metric in metrics:
        value = metric.get("response_ms")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            samples.append(value)
        if metric.get("failure") is not None:
            failures += 1

    under_target = sum(value < 1000 for value in samples)
    return {
        "clock_source": "server_monotonic_proxy",
        "sample_count": len(samples),
        "p50_ms": _nearest_rank(samples, 0.50),
        "p95_ms": _nearest_rank(samples, 0.95),
        "max_ms": max(samples) if samples else None,
        "under_1000_ms_count": under_target,
        "under_1000_ms_percent": round(100 * under_target / len(samples), 1) if samples else None,
        "failure_count": failures,
    }


def summarize_costs(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []
    provider_totals: dict[tuple[str, str, str], Decimal] = {}
    request_kind_totals: dict[tuple[str, str], Decimal] = {}
    currency_totals: dict[str, Decimal] = {}
    unpriced_usage_entries = 0

    for record in records:
        usage = record.get("usage", [])
        if not isinstance(usage, list):
            raise ValueError("call record usage must be a list")
        per_call: dict[tuple[str, str, str, str], Decimal] = {}
        seconds = Decimal(0)
        by_currency: dict[str, Decimal] = {}
        call_unpriced_entries = 0
        for item in usage:
            if not isinstance(item, Mapping):
                raise ValueError("usage entries must be objects")
            provider = str(item.get("provider", "unknown"))
            model = str(item.get("model", "unknown"))
            currency = str(item.get("currency", "unknown"))
            request_kind = str(item.get("request_kind", "unspecified"))
            raw_cost = item.get("cost", 0)
            if raw_cost is None:
                unpriced_usage_entries += 1
                call_unpriced_entries += 1
                if item.get("unit") == "session_seconds":
                    try:
                        duration = Decimal(str(item.get("quantity")))
                    except InvalidOperation as error:
                        raise ValueError("invalid session duration") from error
                    if not duration.is_finite() or duration < 0:
                        raise ValueError("invalid session duration")
                    seconds += duration
                continue
            try:
                cost = Decimal(str(raw_cost))
            except InvalidOperation as error:
                raise ValueError("usage entry cost must be numeric") from error
            if not cost.is_finite() or cost < 0:
                raise ValueError("usage entry cost must be finite and non-negative")
            if item.get("unit") == "session_seconds":
                try:
                    duration = Decimal(str(item.get("quantity")))
                except InvalidOperation as error:
                    raise ValueError("invalid session duration") from error
                if not duration.is_finite() or duration < 0:
                    raise ValueError("invalid session duration")
                seconds += duration
            by_currency[currency] = by_currency.get(currency, Decimal(0)) + cost
            key = (provider, model, currency, request_kind)
            per_call[key] = per_call.get(key, Decimal(0)) + cost
            provider_key = (provider, model, currency)
            provider_totals[provider_key] = provider_totals.get(provider_key, Decimal(0)) + cost
            request_key = (request_kind, currency)
            request_kind_totals[request_key] = (
                request_kind_totals.get(request_key, Decimal(0)) + cost
            )
            currency_totals[currency] = currency_totals.get(currency, Decimal(0)) + cost

        calls.append(
            {
                "call_id": str(record.get("call_id", "unknown")),
                "outcome": record.get("outcome", "unknown"),
                "has_usage_records": bool(usage),
                "cost_estimate_complete": call_unpriced_entries == 0,
                "unpriced_usage_entries": call_unpriced_entries,
                "estimated_cost_per_minute": {
                    currency: float(cost * 60 / seconds)
                    for currency, cost in sorted(by_currency.items())
                }
                if seconds and call_unpriced_entries == 0
                else None,
                "estimated_costs": [
                    {
                        "provider": provider,
                        "model": model,
                        "currency": currency,
                        "request_kind": request_kind,
                        "cost": float(cost),
                    }
                    for (provider, model, currency, request_kind), cost in sorted(per_call.items())
                ],
            }
        )

    return {
        "costs_are_estimates": True,
        "cost_estimates_complete": unpriced_usage_entries == 0,
        "unpriced_usage_entries": unpriced_usage_entries,
        "call_count": len(calls),
        "calls": calls,
        "totals_by_provider_model_currency": [
            {
                "provider": provider,
                "model": model,
                "currency": currency,
                "cost": float(cost),
            }
            for (provider, model, currency), cost in sorted(provider_totals.items())
        ],
        "totals_by_request_kind_currency": [
            {"request_kind": request_kind, "currency": currency, "cost": float(cost)}
            for (request_kind, currency), cost in sorted(request_kind_totals.items())
        ],
        "totals_by_currency": [
            {"currency": currency, "cost": float(cost)}
            for currency, cost in sorted(currency_totals.items())
        ],
    }
