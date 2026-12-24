from urllib.parse import parse_qs, urlsplit

from pipecat.services.elevenlabs.stt import CommitStrategy, ElevenLabsRealtimeSTTService

from humantruths_agent.bot import (
    MultilingualScribeLiveSTTService,
    build_stt_service,
    required_environment_variables,
)
from humantruths_agent.stt_config import append_scribe_live_options, estimate_stt_usage


def test_scribe_url_enables_multilingual_and_qualified_short_turn_commit(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_STT_END_OF_TURN_SILENCE_MS", "400")
    url = append_scribe_live_options(
        "wss://api.elevenlabs.io/v1/speech-to-text/realtime?"
        "model_id=scribe_v3_live&language_code=lin&secondary_languages=fra&"
        "commit_strategy=turn_prediction&keyterms=mangwele&keyterms=vaccin"
    )
    query = parse_qs(urlsplit(url).query)
    assert query["multilang_mode"] == ["true"]
    assert query["end_of_turn_silence_ms"] == ["400"]
    assert query["secondary_languages"] == ["fra"]
    assert query["keyterms"] == ["mangwele", "vaccin"]


def test_scribe_url_does_not_add_short_turn_commit_without_turn_prediction():
    url = append_scribe_live_options(
        "wss://api.elevenlabs.io/v1/speech-to-text/realtime?commit_strategy=manual"
    )
    query = parse_qs(urlsplit(url).query)
    assert query["language_code"] == ["lin"]
    assert query["multilang_mode"] == ["true"]
    assert "end_of_turn_silence_ms" not in query


async def test_scribe_service_sends_lingala_primary_language(monkeypatch):
    from humantruths_agent.bot import interview_vad

    captured = {}

    async def capture_uri(self, uri, **kwargs):
        if not captured:
            captured["attempted"] = True
            raise ConnectionResetError()
        captured["heartbeat"] = (kwargs["ping_interval"], kwargs["ping_timeout"])
        captured["query"] = parse_qs(urlsplit(uri).query)
        return None

    monkeypatch.setenv("STT_PROVIDER", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    monkeypatch.setattr(ElevenLabsRealtimeSTTService, "_websocket_connect", capture_uri)
    service = build_stt_service()

    assert interview_vad()._params.stop_secs == 0.256
    await service._websocket_connect(
        "wss://api.elevenlabs.io/v1/speech-to-text/realtime?"
        "model_id=scribe_v3_live&secondary_languages=fra&commit_strategy=turn_prediction"
    )

    assert captured["heartbeat"] == (3, 3)
    assert captured["query"]["language_code"] == ["lin"]
    assert captured["query"]["secondary_languages"] == ["fra"]
    assert captured["query"]["multilang_mode"] == ["true"]


def test_scribe_service_uses_multilingual_turn_prediction(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    service = build_stt_service()
    assert isinstance(service, MultilingualScribeLiveSTTService)
    assert isinstance(service, ElevenLabsRealtimeSTTService)
    assert service._settings.model == "scribe_v3_live"
    assert service._settings.language is None
    assert service._settings.secondary_languages == ["fra"]
    assert service._commit_strategy == CommitStrategy.TURN_PREDICTION
    assert service._settings.vad_silence_threshold_secs == 0.65
    assert service._settings.end_of_turn_threshold == 0.9
    assert not service._include_language_detection


def test_required_keys_follow_selected_stt_provider(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "elevenlabs")
    assert required_environment_variables() == [
        "OPENAI_API_KEY",
        "ELEVENLABS_API_KEY",
        "ELEVENLABS_VOICE_ID",
    ]

    monkeypatch.setenv("STT_PROVIDER", "gladia")
    assert required_environment_variables() == [
        "OPENAI_API_KEY",
        "ELEVENLABS_API_KEY",
        "ELEVENLABS_VOICE_ID",
        "GLADIA_API_KEY",
    ]


def test_elevenlabs_stt_cost_includes_keyterm_rate(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_STT_KEYTERMS", "mangwele")
    usage = estimate_stt_usage(60)
    assert usage == {
        "provider": "elevenlabs",
        "model": "scribe_v3_live",
        "unit": "session_seconds",
        "quantity": 60,
        "currency": "USD",
        "cost": 0.0045,
        "rate_per_hour": 0.27,
        "basis": "public_list_price_estimate",
        "pricing_source": "https://elevenlabs.io/pricing/api",
    }


def test_unknown_stt_model_is_reported_as_unpriced(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "gladia")
    monkeypatch.setenv("GLADIA_MODEL", "future-model")

    usage = estimate_stt_usage(60)

    assert usage["cost"] is None
    assert usage["rate_per_hour"] is None
    assert usage["basis"] == "no_price_configured_for_model"


def test_gladia_turn_silence_waits_through_brief_thinking_pause(monkeypatch):
    from humantruths_agent.bot import TURN_SILENCE_SECONDS, build_stt_service, interview_vad

    monkeypatch.setenv("STT_PROVIDER", "gladia")
    monkeypatch.setenv("GLADIA_API_KEY", "test")

    service = build_stt_service()

    assert TURN_SILENCE_SECONDS == 0.5
    assert interview_vad()._params.stop_secs == 0.5
    assert service._settings.endpointing == 0.5


async def test_dialogue_handshake_recovery(monkeypatch):
    import ssl
    from unittest.mock import AsyncMock

    import pytest

    from humantruths_agent.bot import ElevenLabsDialogueTTSService, ResilientDialogueTTSService

    service = object.__new__(ResilientDialogueTTSService)
    connect = AsyncMock(side_effect=[ssl.SSLError("record layer failure"), "connected"])
    monkeypatch.setattr(ElevenLabsDialogueTTSService, "_websocket_connect", connect)
    assert await service._websocket_connect("wss://example.test", max_size=42) == "connected"
    assert connect.await_count == 2
    connect.assert_awaited_with("wss://example.test", max_size=42)

    for error, attempts in [(ssl.SSLCertVerificationError(), 1), (ConnectionResetError(), 3)]:
        connect.reset_mock()
        connect.side_effect = error
        with pytest.raises(type(error)):
            await service._websocket_connect("wss://example.test")
        assert connect.await_count == attempts
