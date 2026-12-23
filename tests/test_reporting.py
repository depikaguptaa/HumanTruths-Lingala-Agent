from humantruths_agent.reporting import summarize_costs, summarize_latency


def test_latency_summary_uses_nearest_rank_and_reports_misses() -> None:
    summary = summarize_latency(
        [
            {"response_ms": 400, "failure": None},
            {"response_ms": 700, "failure": None},
            {"response_ms": 1100, "failure": None},
            {"response_ms": None, "failure": "tts"},
        ]
    )

    assert summary == {
        "clock_source": "server_monotonic_proxy",
        "sample_count": 3,
        "p50_ms": 700,
        "p95_ms": 1100,
        "max_ms": 1100,
        "under_1000_ms_count": 2,
        "under_1000_ms_percent": 66.7,
        "failure_count": 1,
    }


def test_latency_summary_marks_empty_sample_as_unmeasured() -> None:
    summary = summarize_latency([{"response_ms": None, "failure": "provider"}])

    assert summary["sample_count"] == 0
    assert summary["p50_ms"] is None
    assert summary["p95_ms"] is None
    assert summary["under_1000_ms_percent"] is None
    assert summary["failure_count"] == 1


def test_cost_summary_groups_by_call_provider_model_and_currency() -> None:
    summary = summarize_costs(
        [
            {
                "call_id": "call-1",
                "outcome": "completed",
                "usage": [
                    {
                        "provider": "openai",
                        "model": "gpt-6-luna",
                        "currency": "USD",
                        "cost": 0.000001,
                    },
                    {
                        "provider": "gladia",
                        "model": "solaria-1",
                        "currency": "EUR",
                        "cost": 0.0005,
                    },
                ],
            },
            {"call_id": "call-2", "outcome": "declined", "usage": []},
        ]
    )

    assert summary["call_count"] == 2
    assert summary["calls"][0]["estimated_costs"] == [
        {
            "provider": "gladia",
            "model": "solaria-1",
            "currency": "EUR",
            "request_kind": "unspecified",
            "cost": 0.0005,
        },
        {
            "provider": "openai",
            "model": "gpt-6-luna",
            "currency": "USD",
            "request_kind": "unspecified",
            "cost": 0.000001,
        },
    ]
    assert summary["calls"][0]["cost_estimate_complete"] is True
    assert summary["calls"][0]["unpriced_usage_entries"] == 0
    assert summary["calls"][1]["has_usage_records"] is False
    assert summary["calls"][1]["cost_estimate_complete"] is True
    assert summary["unpriced_usage_entries"] == 0
    assert summary["totals_by_currency"] == [
        {"currency": "EUR", "cost": 0.0005},
        {"currency": "USD", "cost": 0.000001},
    ]


def test_cost_report_separates_hedged_requests():
    summary = summarize_costs(
        [
            {
                "usage": [
                    {
                        "provider": "openai",
                        "model": "gpt-6-luna",
                        "currency": "USD",
                        "request_kind": "classification_primary",
                        "cost": 0.001,
                    },
                    {
                        "provider": "openai",
                        "model": "gpt-6-luna",
                        "currency": "USD",
                        "request_kind": "classification_hedge",
                        "cost": 0.002,
                    },
                ]
            }
        ]
    )

    assert summary["totals_by_request_kind_currency"] == [
        {"request_kind": "classification_hedge", "currency": "USD", "cost": 0.002},
        {"request_kind": "classification_primary", "currency": "USD", "cost": 0.001},
    ]


def test_cost_summary_does_not_turn_unknown_rates_into_zero_costs():
    summary = summarize_costs(
        [
            {
                "call_id": "unknown-price",
                "usage": [
                    {
                        "provider": "openai",
                        "model": "future-model",
                        "unit": "input_tokens",
                        "quantity": 100,
                        "currency": "USD",
                        "cost": None,
                    },
                    {
                        "provider": "future-stt",
                        "model": "future-model",
                        "unit": "session_seconds",
                        "quantity": 60,
                        "currency": "USD",
                        "cost": None,
                    },
                ],
            }
        ]
    )

    assert summary["costs_are_estimates"] is True
    assert summary["cost_estimates_complete"] is False
    assert summary["unpriced_usage_entries"] == 2
    assert summary["calls"][0]["cost_estimate_complete"] is False
    assert summary["calls"][0]["estimated_cost_per_minute"] is None
    assert summary["totals_by_currency"] == []


def test_minute_rate_uses_session_duration_and_keeps_currencies_separate():
    import pytest

    duration = dict(
        provider="gladia", currency="EUR", cost=0.003, unit="session_seconds", quantity=30
    )
    usage = [duration, dict(provider="openai", currency="USD", cost=0.002)]
    calls = summarize_costs([dict(usage=usage), dict(usage=usage[1:])])["calls"]
    assert calls[0]["estimated_cost_per_minute"] == {"EUR": 0.006, "USD": 0.004}
    assert calls[1]["estimated_cost_per_minute"] is None
    duration["quantity"] = -1
    with pytest.raises(ValueError, match="duration"):
        summarize_costs([dict(usage=usage)])
