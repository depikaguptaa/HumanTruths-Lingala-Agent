"""Speech recognition provider selection, settings and cost estimates."""

from __future__ import annotations

import os
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

DEFAULT_ELEVENLABS_KEYTERMS = (
    "nazali,nandimi,nakanisi,mituna na ngai,nazali na,mangwele,mangwɛlɛ,monganga,lopitalo,"
    "bokono,lisalisi,mituna,"
    "vaccin,vaccins,effets secondaires,médecin"
)
ELEVENLABS_PRICING_URL = "https://elevenlabs.io/pricing/api"
GLADIA_PRICING_URL = "https://www.gladia.io/pricing"


def configured_stt_provider() -> str:
    provider = os.getenv("STT_PROVIDER", "elevenlabs").strip().lower()
    if provider not in {"gladia", "elevenlabs"}:
        raise ValueError("STT_PROVIDER must be 'gladia' or 'elevenlabs'")
    return provider


def configured_stt_model() -> str:
    if configured_stt_provider() == "elevenlabs":
        return os.getenv("ELEVENLABS_STT_MODEL", "scribe_v3_live")
    return os.getenv("GLADIA_MODEL", "solaria-1")


def elevenlabs_keyterms() -> list[str]:
    raw = os.getenv("ELEVENLABS_STT_KEYTERMS", DEFAULT_ELEVENLABS_KEYTERMS)
    return [term.strip() for term in raw.split(",") if term.strip()]


def append_scribe_live_options(uri: str) -> str:
    """Set project languages and Scribe v3 Live's multilingual/short-turn options."""
    parts = urlsplit(uri)
    query = parse_qsl(parts.query, keep_blank_values=True)
    if not any(key == "language_code" for key, _ in query):
        query.append(("language_code", "lin"))
    if not any(key == "multilang_mode" for key, _ in query):
        query.append(("multilang_mode", "true"))
    turn_prediction = any(
        key == "commit_strategy" and value == "turn_prediction" for key, value in query
    )
    if turn_prediction and not any(key == "end_of_turn_silence_ms" for key, _ in query):
        raw_ms = os.getenv("ELEVENLABS_STT_END_OF_TURN_SILENCE_MS", "250")
        try:
            silence_ms = int(raw_ms)
        except ValueError as error:
            raise ValueError("ELEVENLABS_STT_END_OF_TURN_SILENCE_MS must be an integer") from error
        if not 100 <= silence_ms <= 2500:
            raise ValueError("ELEVENLABS_STT_END_OF_TURN_SILENCE_MS must be between 100 and 2500")
        query.append(("end_of_turn_silence_ms", str(silence_ms)))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def stt_identity() -> tuple[str, str]:
    return configured_stt_provider(), configured_stt_model()


def estimate_stt_usage(session_seconds: float) -> dict[str, object]:
    provider, model = stt_identity()
    if provider == "elevenlabs":
        base_rate = {"scribe_v3_live": 0.22, "scribe_v2_realtime": 0.22}.get(model)
        hourly_rate = (
            base_rate + (0.05 if elevenlabs_keyterms() else 0.0) if base_rate is not None else None
        )
        currency = "USD"
        pricing_source = ELEVENLABS_PRICING_URL
    else:
        hourly_rate = {"solaria-1": 0.43, "solaria-3": 0.35}.get(model)
        currency = "EUR"
        pricing_source = GLADIA_PRICING_URL
    seconds = max(0.0, session_seconds)
    return {
        "provider": provider,
        "model": model,
        "unit": "session_seconds",
        "quantity": round(seconds, 3),
        "currency": currency,
        "cost": round(seconds * hourly_rate / 3600, 6) if hourly_rate is not None else None,
        "rate_per_hour": hourly_rate,
        "basis": (
            "public_list_price_estimate"
            if hourly_rate is not None
            else "no_price_configured_for_model"
        ),
        "pricing_source": pricing_source,
    }
