from urllib.parse import parse_qs, urlsplit

from pipecat.services.elevenlabs.stt import CommitStrategy, ElevenLabsRealtimeSTTService

from humantruths_agent.bot import MultilingualScribeLiveSTTService, build_stt_service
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
    captured = {}

    async def capture_uri(self, uri, **kwargs):
        captured["query"] = parse_qs(urlsplit(uri).query)
        return None

    monkeypatch.setenv("STT_PROVIDER", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    monkeypatch.setattr(ElevenLabsRealtimeSTTService, "_websocket_connect", capture_uri)
    service = build_stt_service()

    await service._websocket_connect(
        "wss://api.elevenlabs.io/v1/speech-to-text/realtime?"
        "model_id=scribe_v3_live&secondary_languages=fra&commit_strategy=turn_prediction"
    )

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
    assert service._settings.vad_silence_threshold_secs == 1.5
    assert service._settings.end_of_turn_threshold == 0.9
    assert not service._include_language_detection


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
        "basis": "estimated_from_published_rate",
    }
