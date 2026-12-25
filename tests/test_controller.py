import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    StartFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from humantruths_agent.bot import InterviewController
from humantruths_agent.flow import Stage
from humantruths_agent.llm import Extraction, TurnDecision
from humantruths_agent.records import CallRecord


class UncalledLuna:
    async def turn(self, **kwargs):
        raise AssertionError("Luna must not receive a transcript before disclosure delivery")

    def drain_usage(self):
        return []


class SlowOpeningLuna(UncalledLuna):
    def __init__(self):
        self.opening_started = asyncio.Event()
        self.finish_opening = asyncio.Event()

    async def opening(self):
        self.opening_started.set()
        await self.finish_opening.wait()
        return "Lingala consent disclosure"


class StopLuna:
    async def turn(self, **kwargs):
        return TurnDecision(intent="stop", reply="Tokosukisi interview.", early_answer=False)

    def drain_usage(self):
        return []


class StopPipeline:
    def __init__(self):
        self.stop_requests = 0

    async def stop_when_done(self):
        self.stop_requests += 1


class CorrectionLuna:
    async def turn(self, **kwargs):
        return TurnDecision(
            intent="correction",
            reply="Thank you. What shaped that view?",
            early_answer=False,
            correction_question_id="vaccine_perceptions",
        )


class ScriptedLuna:
    def __init__(self, decisions):
        self.decisions = iter(decisions)

    async def turn(self, **kwargs):
        return next(self.decisions)

    async def extract(self, *args, **kwargs):
        return Extraction(findings=[])

    def drain_usage(self):
        return []


def test_tts_cost_uses_model_specific_public_list_price(tmp_path, monkeypatch):
    from humantruths_agent.bot import InterviewController

    monkeypatch.setenv("STT_PROVIDER", "gladia")
    monkeypatch.setenv("GLADIA_MODEL", "solaria-1")
    monkeypatch.setenv("ELEVENLABS_MODEL", "eleven_v4_turbo")
    controller = InterviewController(ScriptedLuna([]), tmp_path)
    controller.tts_submitted_characters = 1000

    estimates = controller.usage_estimates()
    tts = next(item for item in estimates if item["provider"] == "elevenlabs")

    assert tts["cost"] == 0.04
    assert tts["rate_per_1000_characters"] == 0.04
    assert tts["basis"] == "public_list_price_estimate"
    assert tts["pricing_source"] == "https://elevenlabs.io/pricing/api"


def test_unknown_tts_model_is_not_reported_as_zero_cost(tmp_path, monkeypatch):
    monkeypatch.setenv("ELEVENLABS_MODEL", "unlisted-model")
    controller = InterviewController(ScriptedLuna([]), tmp_path)

    tts = next(item for item in controller.usage_estimates() if item["provider"] == "elevenlabs")

    assert tts["cost"] is None
    assert tts["rate_per_1000_characters"] is None
    assert tts["basis"] == "no_price_configured_for_model"


async def test_consent_input_before_disclosure_delivery_is_not_sent_to_luna(tmp_path) -> None:
    controller = InterviewController(UncalledLuna(), tmp_path)
    frame = TranscriptionFrame(
        text="Yes, I agree",
        user_id="participant",
        timestamp="1",
    )

    await controller._handle_turn("Yes, I agree", frame, task_id=0)

    records = list(tmp_path.glob("*.json"))
    assert len(records) == 1
    payload = json.loads(records[0].read_text())
    assert payload["outcome"] == "unconfirmed"
    assert "turns" not in payload
    assert {item["unit"] for item in payload["usage"]} >= {
        "session_seconds",
        "characters_submitted",
    }


async def test_ambient_speech_does_not_cancel_consent_opening(tmp_path, monkeypatch) -> None:
    async def base_process_frame(self, frame, direction):
        return None

    monkeypatch.setattr(FrameProcessor, "process_frame", base_process_frame)
    luna = SlowOpeningLuna()
    controller = InterviewController(luna, tmp_path)

    async def push_frame(*args, **kwargs):
        return None

    controller.push_frame = push_frame
    await controller.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.wait_for(luna.opening_started.wait(), timeout=1)
    opening_task = controller.turn_task

    await controller.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await controller.process_frame(
        TranscriptionFrame("Merci.", "participant", "before-consent"),
        FrameDirection.DOWNSTREAM,
    )

    assert controller.turn_task is opening_task
    assert opening_task is not None and not opening_task.cancelled()
    assert controller.flow.stage == Stage.CONSENT
    assert list(tmp_path.glob("*.json")) == []

    opening_task.cancel()
    try:
        await opening_task
    except asyncio.CancelledError:
        pass


def test_interrupted_consent_prompt_does_not_open_consent_gate(tmp_path) -> None:
    controller = InterviewController(UncalledLuna(), tmp_path)
    controller.pending_agent_kind = "consent"
    controller.agent_tts_active = True
    controller.agent_was_interrupted = True

    controller.observe_tts_stopped()

    assert controller.flow.consent_disclosure_delivered is False


def test_completed_consent_prompt_opens_consent_gate(tmp_path) -> None:
    controller = InterviewController(UncalledLuna(), tmp_path)
    controller.pending_agent_kind = "consent"
    controller.agent_tts_active = True

    controller.observe_tts_stopped()

    assert controller.flow.consent_disclosure_delivered is True


async def test_withdrawal_removes_checkpoint_before_closing_speech(tmp_path) -> None:
    controller = InterviewController(StopLuna(), tmp_path)
    controller.flow.mark_consent_disclosure_delivered()
    controller.flow.transition("consent_yes", "Yes")
    controller.flow.transition("adult", "I am 24")
    controller.flow.stage = Stage.OPENING
    controller.question_id = "vaccine_perceptions"
    controller.record = CallRecord(tmp_path)
    controller.record.add_turn("vaccine_perceptions", "participant", "Sensitive response")
    checkpoint = controller.record.checkpoint()
    assert checkpoint is not None

    async def push_frame(*args, **kwargs):
        controller.observe_tts_stopped()

    controller.push_frame = push_frame
    frame = TranscriptionFrame("Stop", "participant", "2")
    await controller._handle_turn("Stop", frame, task_id=0)

    payload = json.loads(checkpoint.read_text())
    assert payload["schema_version"] == 1
    assert payload["call_id"] == controller.record.call_id
    assert payload["outcome"] == "withdrawn"
    assert controller.flow.stage == Stage.CLOSED
    assert "turns" not in payload
    assert {item["unit"] for item in payload["usage"]} >= {
        "session_seconds",
        "characters_submitted",
    }
    assert "Sensitive response" not in checkpoint.read_text()


async def test_terminal_goodbye_stops_the_pipeline_after_tts_finishes(tmp_path) -> None:
    controller = InterviewController(StopLuna(), tmp_path)
    controller.flow.mark_consent_disclosure_delivered()
    controller.flow.transition("consent_yes", "Yes")
    controller.flow.transition("adult", "I am 24")
    controller.flow.stage = Stage.OPENING
    controller.question_id = "vaccine_perceptions"
    controller.record = CallRecord(tmp_path)
    controller.record.add_turn("vaccine_perceptions", "participant", "Fictional answer")
    pipeline = StopPipeline()
    controller.runner_task = pipeline

    async def push_frame(*args, **kwargs):
        controller.observe_tts_stopped()

    controller.push_frame = push_frame
    frame = TranscriptionFrame("Stop", "participant", "2")
    await controller._handle_turn("Stop", frame, task_id=0)

    assert pipeline.stop_requests == 1


async def test_terminal_goodbye_tts_error_preserves_withdrawal_outcome(tmp_path) -> None:
    controller = InterviewController(StopLuna(), tmp_path)
    controller.flow.mark_consent_disclosure_delivered()
    controller.flow.transition("consent_yes", "Yes")
    controller.flow.transition("adult", "I am 24")
    controller.flow.stage = Stage.OPENING
    controller.question_id = "vaccine_perceptions"
    controller.record = CallRecord(tmp_path)
    controller.record.add_turn("vaccine_perceptions", "participant", "Sensitive response")
    pipeline = StopPipeline()
    controller.runner_task = pipeline

    async def push_frame(*args, **kwargs):
        await controller.handle_tts_error()

    controller.push_frame = push_frame
    frame = TranscriptionFrame("Stop", "participant", "3")
    await controller._handle_turn("Stop", frame, task_id=0)

    payload = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert payload["outcome"] == "withdrawn"
    assert "turns" not in payload
    assert pipeline.stop_requests == 1


async def test_correction_links_to_the_earlier_question_and_reasks_current_question(
    tmp_path,
) -> None:
    controller = InterviewController(CorrectionLuna(), tmp_path)
    controller.flow.mark_consent_disclosure_delivered()
    controller.flow.transition("consent_yes", "Yes")
    controller.flow.transition("adult", "I am 24")
    controller.flow.transition("answer", "My family shaped my view.")
    controller.question_id = "influences"
    controller.record = CallRecord(tmp_path)
    previous = controller.record.add_turn(
        "vaccine_perceptions", "participant", "My family shaped my view."
    )

    async def push_frame(*args, **kwargs):
        return None

    controller.push_frame = push_frame
    frame = TranscriptionFrame("Actually, my neighbors shaped my view.", "participant", "3")
    await controller._handle_turn("Actually, my neighbors shaped my view.", frame, task_id=0)

    correction = next(turn for turn in controller.record.turns if turn.corrects_turn_id)
    assert correction.question_id == "vaccine_perceptions"
    assert correction.corrects_turn_id == previous.turn_id
    assert controller.flow.stage == Stage.FOLLOW_UP
    assert controller.question_id == "influences"


async def test_mocked_full_interview_writes_completed_record(tmp_path) -> None:
    luna = ScriptedLuna(
        [
            TurnDecision(intent="adult", reply="Are you 18 or older?", early_answer=False),
            TurnDecision(
                intent="answer",
                reply="What shaped that view?",
                early_answer=False,
            ),
            TurnDecision(
                intent="answer",
                reply="Would you like to add anything else?",
                early_answer=False,
            ),
            TurnDecision(
                intent="answer",
                reply="Thank you for sharing.",
                early_answer=False,
            ),
        ]
    )
    controller = InterviewController(luna, tmp_path)
    controller.flow.mark_consent_disclosure_delivered()
    controller.flow.transition("consent_yes", "Yes")

    async def push_frame(frame, direction):
        controller.observe_tts_stopped()

    controller.push_frame = push_frame
    utterances = [
        ("I am 24", "adult"),
        ("Vaccines protect my family", "answer"),
        ("My nurse explained them", "answer"),
        ("Nothing else", "answer"),
    ]
    for index, (text, _) in enumerate(utterances, start=1):
        frame = TranscriptionFrame(text, "participant", str(index))
        await controller._handle_turn(text, frame, task_id=0)

    records = list(tmp_path.glob("*.json"))
    assert len(records) == 1
    payload = json.loads(records[0].read_text())
    assert payload["outcome"] == "completed"
    assert payload["consent"] is True
    assert payload["adult_confirmed"] is True
    assert payload["extraction_status"] == "complete"
    tts_usage = next(item for item in payload["usage"] if item["provider"] == "elevenlabs")
    assert tts_usage["quantity"] > 0
    assert {turn["question_id"] for turn in payload["turns"]} >= {
        "vaccine_perceptions",
        "influences",
        "additional_thoughts",
    }


async def test_tts_failure_closes_incomplete_without_marking_extraction_failed(tmp_path) -> None:
    controller = InterviewController(StopLuna(), tmp_path)
    controller.flow.mark_consent_disclosure_delivered()
    controller.flow.transition("consent_yes", "Yes")
    controller.flow.transition("adult", "I am 24")
    controller.record = CallRecord(tmp_path)
    controller.record.add_turn("vaccine_perceptions", "participant", "Fictional answer")
    controller.record.checkpoint()

    await controller.handle_tts_error()

    payload = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert payload["outcome"] == "incomplete"
    assert payload["extraction_status"] == "pending"
    assert payload["turns"][0]["text"] == "Fictional answer"


async def test_wait_for_media_and_recognition(tmp_path):
    controller = InterviewController(SlowOpeningLuna(), tmp_path)
    controller.media_ready = asyncio.Event()
    task = asyncio.create_task(controller._start_consent())
    await asyncio.sleep(0)
    assert not controller.luna.opening_started.is_set()
    controller.media_ready.set()
    await asyncio.wait_for(controller.luna.opening_started.wait(), 1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_stt_error_cancels_pending_consent_prompt(tmp_path, monkeypatch):
    async def ignore(*args, **kwargs):
        pass

    monkeypatch.setattr(FrameProcessor, "process_frame", ignore)
    luna = SlowOpeningLuna()
    controller = InterviewController(luna, tmp_path)
    controller.push_frame = AsyncMock()
    controller._speak = AsyncMock()
    controller.turn_task = asyncio.create_task(controller._start_consent())
    await asyncio.wait_for(luna.opening_started.wait(), 1)

    await controller.process_frame(ErrorFrame("STT unavailable"), FrameDirection.DOWNSTREAM)

    assert controller.flow.stage == Stage.CLOSED
    assert controller.flow.outcome == "incomplete"
    controller._speak.assert_not_awaited()
    assert controller.turn_task.cancelled()
    payload = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert payload["outcome"] == "incomplete"
    assert "turns" not in payload


async def test_final_fragments_wait_for_speech_end(tmp_path, monkeypatch):
    from pipecat.frames.frames import VADUserStoppedSpeakingFrame

    async def ignore(*args, **kwargs):
        pass

    monkeypatch.setattr(FrameProcessor, "process_frame", ignore)
    controller = InterviewController(UncalledLuna(), tmp_path)
    controller.push_frame = ignore
    controller.flow.stage = Stage.OPENING
    heard = []

    async def accept(text, *args, **kwargs):
        heard.append(text)

    controller._handle_turn = accept
    for frame in (
        VADUserStartedSpeakingFrame(),
        TranscriptionFrame("Oui", "p", "1"),
        TranscriptionFrame("mais...", "p", "2"),
    ):
        await controller.process_frame(frame, FrameDirection.DOWNSTREAM)
    assert controller.turn_task is None
    await controller.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await controller.turn_task
    assert heard == ["Oui mais..."]


async def test_barge_in_during_each_prompt(tmp_path, monkeypatch):
    from pipecat.frames.frames import BotStoppedSpeakingFrame, InterruptionFrame

    async def ignore(*args, **kwargs):
        pass

    monkeypatch.setattr(FrameProcessor, "process_frame", ignore)
    for stage in (Stage.CONSENT, Stage.AGE, Stage.OPENING, Stage.FOLLOW_UP, Stage.FINAL_QUESTION):
        c = InterviewController(UncalledLuna(), tmp_path)
        sent = []

        async def push(frame, direction):
            sent.append(frame)

        c.push_frame = push
        c.flow.stage = stage
        c.agent_tts_active = True
        c.pending_agent_text = "unfinished question"
        c.pending_agent_kind = "consent" if stage == Stage.CONSENT else "gate"
        if stage not in (Stage.CONSENT, Stage.AGE):
            c.pending_agent_kind = "interview"
            c.flow.consent_confirmed = c.flow.adult_confirmed = True
            c.record = CallRecord(tmp_path)
            c.pending_agent_turn = c.record.add_turn("influences", "agent", "unfinished question")
            c.active_turn_metric = {}
        c.turn_task = asyncio.create_task(asyncio.sleep(60))
        await c.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.gather(c.turn_task, return_exceptions=True)
        assert c.turn_task.cancelled()
        assert isinstance(sent[0], InterruptionFrame)
        await c.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        assert not c.history and not c.flow.consent_disclosure_delivered
        assert not c.agent_tts_active
        if c.record:
            assert c.record.turns[-1].delivery == "partial"
            assert c.record.turns[-1].interrupted
            path = c.record.output_dir / f"{c.record.call_id}.json"
            saved = json.loads(path.read_text())["turns"][-1]
            assert saved["delivery"] == "partial" and saved["interrupted"] is True
            assert c.active_turn_metric["interruption_stop_ms"] >= 0


async def test_partial_revisions_and_duplicate_final(tmp_path, monkeypatch):
    from pipecat.frames.frames import InterimTranscriptionFrame

    async def ignore(*args, **kwargs):
        pass

    monkeypatch.setattr(FrameProcessor, "process_frame", ignore)
    c = InterviewController(UncalledLuna(), tmp_path)
    c.flow.mark_consent_disclosure_delivered()
    c.push_frame = ignore
    heard = []

    async def handle(text, *args, **kwargs):
        heard.append(text)

    c._handle_turn = handle
    for text in ["Oui", "Oui mais", "Non"]:
        await c.process_frame(InterimTranscriptionFrame(text, "p", "1"), FrameDirection.DOWNSTREAM)
    assert c.turn_task is None
    for _ in range(2):
        await c.process_frame(TranscriptionFrame("Non", "p", "2"), FrameDirection.DOWNSTREAM)
        await c.turn_task
    assert heard == ["Non"]


async def test_timeout_after_gates_is_incomplete(tmp_path):
    class TimedOut(UncalledLuna):
        async def turn(self, **kwargs):
            raise TimeoutError

    c = InterviewController(TimedOut(), tmp_path)
    c.flow.stage = Stage.OPENING
    c.flow.consent_confirmed = c.flow.adult_confirmed = True
    c.record = CallRecord(tmp_path)
    c.runner_task = StopPipeline()
    await c._handle_turn("test", TranscriptionFrame("test", "p", "1"), 0)
    assert c.runner_task.stop_requests == 1
    record = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert record["outcome"] == "incomplete" and not record["findings"]


async def test_parallel_sessions_and_extraction_failure(tmp_path):
    class BrokenExtractor(UncalledLuna):
        async def extract(self, *args, **kwargs):
            raise TimeoutError

    async def finish(index):
        controller = InterviewController(BrokenExtractor(), tmp_path)
        controller.flow.consent_confirmed = controller.flow.adult_confirmed = True
        controller.record = CallRecord(tmp_path)
        controller.record.add_turn("influences", "participant", str(index))
        controller.flow.answers["influences"] = str(index)
        controller.flow.answer_status["influences"] = "answered"
        controller.record.checkpoint()
        await asyncio.sleep(0)
        await controller._close("completed" if index % 2 else "withdrawn")
        return controller.record.call_id

    ids = await asyncio.gather(*(finish(i) for i in range(12)))
    assert len(set(ids)) == len(list(tmp_path.glob("*.json"))) == 12
    for index, call_id in enumerate(ids):
        record = json.loads((tmp_path / f"{call_id}.json").read_text())
        if index % 2:
            assert record["extraction_status"] == "answers_only"
            assert [turn["text"] for turn in record["turns"]] == [str(index)]
            assert record["findings"][0]["answer"] == str(index)
            assert record["findings"][0]["themes"] == []
            assert record["findings"][0]["evidence_turn_ids"] == [record["turns"][0]["turn_id"]]
        else:
            assert "turns" not in record and record["outcome"] == "withdrawn"


async def test_preview_requires_matching_final_and_never_runs_at_gates(tmp_path, monkeypatch):
    from pipecat.frames.frames import InterimTranscriptionFrame, VADUserStoppedSpeakingFrame

    async def noop(*args, **kwargs):
        pass

    monkeypatch.setattr(FrameProcessor, "process_frame", noop)
    for stage, final in [
        (Stage.CONSENT, None),
        (Stage.AGE, None),
        (Stage.OPENING, None),
        (Stage.OPENING, "Makanisi"),
        (Stage.OPENING, "Makanisi na ngai"),
    ]:
        calls = []

        async def classify(**kwargs):
            calls.append(kwargs["transcript"])
            return TurnDecision(intent="answer", reply="Nini?", early_answer=False)

        luna = UncalledLuna()
        luna.turn = classify
        c = InterviewController(luna, tmp_path)
        c.push_frame = noop
        c.flow.mark_consent_disclosure_delivered()
        if stage != Stage.CONSENT:
            c.flow.transition("consent_yes", "Ee")
        if stage == Stage.OPENING:
            c.flow.transition("adult", "25")

        async def send(frame):
            await c.process_frame(frame, FrameDirection.DOWNSTREAM)

        await send(VADUserStartedSpeakingFrame())
        if final == "Makanisi":
            await send(VADUserStoppedSpeakingFrame())
            await send(InterimTranscriptionFrame("Makanisi", "u", "1"))
        else:
            await send(InterimTranscriptionFrame("Makanisi", "u", "1"))
            await send(InterimTranscriptionFrame("Makanisi", "u", "2"))
            await asyncio.sleep(0)
            assert calls == (["Makanisi"] if stage == Stage.OPENING else [])
            await send(VADUserStoppedSpeakingFrame())
        await asyncio.sleep(0)
        assert c.flow.stage == stage
        assert calls == (["Makanisi"] if stage == Stage.OPENING else [])
        if final:
            await send(TranscriptionFrame(final, "u", "2"))
            await c.turn_task
            assert calls == (["Makanisi"] if final == "Makanisi" else ["Makanisi", final])
            assert c.flow.stage == Stage.FOLLOW_UP
        else:
            await send(VADUserStartedSpeakingFrame())
            assert c.preview is None and c.flow.stage == stage


async def test_gladia_sdk_settings_keep_language_and_reconnect_codes():
    from types import SimpleNamespace

    from gladiaio_sdk import GladiaClient, LiveV2InitRequest
    from pipecat.services.gladia.config import LanguageConfig
    from pipecat.services.gladia.stt import GladiaSTTService

    from humantruths_agent.bot import LiveRecognition, gladia_websocket_retry_options

    service = LiveRecognition(
        api_key="test-key",
        url="https://eu.api.gladia.io/v2/live",
        sample_rate=16000,
        channels=1,
        should_interrupt=False,
        settings=GladiaSTTService.Settings(
            model="solaria-1",
            language_config=LanguageConfig(languages=["ln", "fr"], code_switching=True),
            enable_vad=False,
            endpointing=0.2,
        ),
    )
    request = LiveV2InitRequest.from_dict(service._prepare_settings())
    assert request.language_config.languages == ["ln", "fr"]
    assert request.language_config.code_switching is True
    assert request.endpointing == 0.2
    retry_options = gladia_websocket_retry_options()
    client = GladiaClient(
        api_key="test-key",
        api_url="https://eu.api.gladia.io",
        region=None,
        ws_retry=retry_options,
    )
    assert client.options.ws_retry.close_codes == [1006, 1012]
    assert client.options.ws_retry.max_attempts_per_connection == 5
    assert client.options.ws_retry.max_connections == 0

    sent = []
    service._sdk_session = SimpleNamespace(send_audio=sent.append)
    async for _ in service.run_stt(b"audio"):
        pass
    assert sent == [b"audio"]


async def test_gladia_finalize_waits_for_reconnected_socket(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from humantruths_agent.bot import LiveRecognition

    service = LiveRecognition(api_key="test", sample_rate=16000)
    socket = Mock()
    service._sdk_session = SimpleNamespace(status="connecting", _ws=socket)
    service._on_sdk_connecting(SimpleNamespace(attempt=2))
    await service._send_finalize()
    socket.send.assert_not_called()
    assert service._pending_finalize

    service._sdk_session.status = "connected"
    service._on_sdk_connected(SimpleNamespace(attempt=2))
    await asyncio.sleep(0)
    socket.send.assert_called_once_with('{"type":"finalize"}')
    assert not service._pending_finalize


async def test_gladia_keepalive_uses_control_message_not_silence():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from humantruths_agent.bot import LiveRecognition

    service = LiveRecognition(api_key="test-key", sample_rate=16000)
    socket = SimpleNamespace(_ws=object(), send=Mock())
    service._sdk_session = SimpleNamespace(status="connected", _ws=socket)

    await service._send_keepalive(bytes(320))

    socket.send.assert_called_once_with('{"type":"keep_alive"}')


async def test_gladia_keepalive_skips_during_reconnect():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from humantruths_agent.bot import LiveRecognition

    service = LiveRecognition(api_key="test-key", sample_rate=16000)
    socket = SimpleNamespace(_ws=None, send=Mock())
    service._sdk_session = SimpleNamespace(status="connecting", _ws=socket)

    await service._send_keepalive(bytes(320))

    socket.send.assert_not_called()


async def test_incomplete_thought_resumes_after_900ms(tmp_path, monkeypatch):
    from pipecat.frames.frames import VADUserStoppedSpeakingFrame

    async def noop(*args, **kwargs):
        pass

    monkeypatch.setattr(FrameProcessor, "process_frame", noop)
    calls = []

    async def classify(**kwargs):
        calls.append(kwargs["transcript"])
        return TurnDecision(
            intent="unclear" if len(calls) == 1 else "answer", reply="Nini?", early_answer=False
        )

    luna = UncalledLuna()
    luna.turn = classify
    c = InterviewController(luna, tmp_path)
    c.push_frame = noop
    c.flow.mark_consent_disclosure_delivered()
    c.flow.transition("consent_yes", "Ee")
    c.flow.transition("adult", "25")

    async def say(text, stamp):
        for frame in [
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text, "u", stamp),
            VADUserStoppedSpeakingFrame(),
        ]:
            await c.process_frame(frame, FrameDirection.DOWNSTREAM)

    await say("Nakanisi ete", "1")
    await asyncio.sleep(0.9)
    assert c.flow.stage == Stage.OPENING and not c.agent_tts_active
    await say("mangwele ezali na ntina.", "2")
    await c.turn_task
    assert calls == ["Nakanisi ete", "Nakanisi ete mangwele ezali na ntina."]
    assert c.flow.stage == Stage.FOLLOW_UP


async def test_sdk_transcript_frames(monkeypatch):
    from datetime import datetime
    from unittest.mock import AsyncMock

    from gladiaio_sdk import LiveV2TranscriptMessage, LiveV2TranscriptMessageData, LiveV2Utterance
    from pipecat.frames.frames import InterimTranscriptionFrame

    from humantruths_agent.bot import LiveRecognition

    service = LiveRecognition(api_key="test", sample_rate=16000)
    push = AsyncMock()
    monkeypatch.setattr(service, "push_frame", push)
    monkeypatch.setattr(service, "emit_stt_usage_metrics", AsyncMock())
    for final in (False, True):
        utterance = LiveV2Utterance(0, 1, 0.9, 0, [], "Nandimi.", "ln")
        message = LiveV2TranscriptMessage(
            "session",
            "2026-12-22T00:00:00Z",
            "transcript",
            LiveV2TranscriptMessageData("id", final, utterance),
        )
        await service._on_sdk_message(message)
        frame = push.await_args.args[0]
        assert isinstance(frame, TranscriptionFrame if final else InterimTranscriptionFrame)
        assert frame.text == "Nandimi."
        assert frame.language == "ln"
        assert datetime.fromisoformat(frame.timestamp)
    await service._on_sdk_message(message)
    assert push.await_count == 2


async def test_short_age_final_waits_for_remaining_audio(tmp_path, monkeypatch):
    import time

    async def noop(*args, **kwargs):
        pass

    monkeypatch.setattr(FrameProcessor, "process_frame", noop)
    calls = []

    async def classify(**kwargs):
        calls.append(kwargs["transcript"])
        return TurnDecision(intent="adult", reply="Makanisi?", early_answer=False)

    luna = UncalledLuna()
    luna.turn = classify
    c = InterviewController(luna, tmp_path)
    c.push_frame = noop
    c.flow.mark_consent_disclosure_delivered()
    c.flow.transition("consent_yes", "Ee")
    c.last_speech_end = time.monotonic()
    c.last_speech_start = c.last_speech_end - 1.6
    await c.process_frame(
        TranscriptionFrame(
            "Oui.", "u", "1", result={"data": {"utterance": {"start": 3, "end": 3.25}}}
        ),
        FrameDirection.DOWNSTREAM,
    )
    await asyncio.sleep(0.7)
    assert c.flow.stage == Stage.AGE
    await c.process_frame(TranscriptionFrame("J'ai 25 ans.", "u", "2"), FrameDirection.DOWNSTREAM)
    await c.turn_task
    assert calls == ["Oui.", "Oui. J'ai 25 ans."]
    assert c.flow.stage == Stage.OPENING


async def test_startup_failure_unblocks_and_disconnect_is_private(tmp_path):
    from types import SimpleNamespace

    from humantruths_agent.bot import LiveRecognition

    service = LiveRecognition(api_key="test", sample_rate=16000)
    service._on_sdk_ended(SimpleNamespace(code=1006))
    assert service._sdk_connected.is_set() and service._sdk_terminal_code == 1006
    c = InterviewController(UncalledLuna(), tmp_path)
    await c._close("incomplete")
    await c._close("incomplete")
    (path,) = tmp_path.glob("*.json")
    payload = json.loads(path.read_text())
    assert payload["usage"] and "turns" not in payload


async def test_sdk_reconnect_keeps_buffered_chunk_without_resend():
    from types import SimpleNamespace
    from unittest.mock import Mock

    import pytest

    from humantruths_agent.bot import LiveRecognition

    stt = LiveRecognition(api_key="test", sample_rate=16000)
    send = Mock(side_effect=RuntimeError("readyState is open but ws is not initialized"))
    stt._sdk_session = SimpleNamespace(send_audio=send)
    assert [frame async for frame in stt.run_stt(b"chunk")] == [None]
    send.assert_called_once_with(b"chunk")
    send.side_effect = RuntimeError("other")
    with pytest.raises(RuntimeError, match="other"):
        await anext(stt.run_stt(b"next"))


async def test_gladia_timeout_retries_to_configured_attempt_limit(monkeypatch):
    from unittest.mock import AsyncMock

    from gladiaio_sdk.client_options import WebSocketRetryOptions
    from gladiaio_sdk.network.websocket_client import async_ws_client

    from humantruths_agent.bot import _RetrySocket

    connect = AsyncMock(side_effect=TimeoutError())
    monkeypatch.setattr(async_ws_client, "connect", connect)
    socket = _RetrySocket("wss://example.invalid", WebSocketRetryOptions(delay=lambda _: 0), 6)
    closed = []
    socket.onclose = closed.append
    await socket._task
    assert connect.await_count == 5
    assert all(
        attempt.args == connect.await_args_list[0].args
        and attempt.kwargs == connect.await_args_list[0].kwargs
        for attempt in connect.await_args_list
    )
    assert [event["code"] for event in closed] == [1006]


async def test_gladia_recovers_after_one_handshake_timeout(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from gladiaio_sdk.client_options import WebSocketRetryOptions
    from gladiaio_sdk.network.websocket_client import async_ws_client

    from humantruths_agent.bot import _RetrySocket

    done = asyncio.Event()
    ws = SimpleNamespace(
        wait_closed=done.wait, recv=asyncio.Event().wait, close_code=1000, close_reason=""
    )
    connect = AsyncMock(side_effect=[TimeoutError(), ws])
    monkeypatch.setattr(async_ws_client, "connect", connect)
    socket = _RetrySocket("wss://example.invalid", WebSocketRetryOptions(delay=lambda _: 0), 6)
    opened = []
    socket.onopen = lambda event: (opened.append(event), done.set())
    await asyncio.wait_for(socket._task, 1)
    assert opened == [{"connection": 1, "attempt": 2}]
    assert connect.await_args_list[0] == connect.await_args_list[1]


async def test_gladia_startup_timeout_reset(monkeypatch):
    from unittest.mock import AsyncMock

    from humantruths_agent.bot import LiveRecognition

    service = LiveRecognition(api_key="test", sample_rate=16000)

    async def start():
        if mock.await_count == 1:
            service._sdk_terminal_code = 1006
            from gladiaio_sdk.network.http_client import TimeoutError as GladiaTimeout

            service._sdk_connection_error = GladiaTimeout("test", 6)
            service._sdk_stopping = True
            service._sdk_connected.set()
            raise RuntimeError("startup failed")
        assert not service._sdk_connected.is_set()
        assert not service._sdk_stopping
        assert service._sdk_terminal_code is None

    mock = AsyncMock(side_effect=start)
    monkeypatch.setattr(service, "_start_sdk", mock)
    monkeypatch.setattr(service, "_create_keepalive_task", lambda: None)
    await service._connect()
    assert mock.await_count == 2


async def test_finalize_only_for_live_socket(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from humantruths_agent.bot import LiveRecognition

    service = LiveRecognition(api_key="test", sample_rate=16000)
    socket = Mock()
    session = SimpleNamespace(status="connecting", _ws=socket)
    service._sdk_session = session
    monkeypatch.setenv("GLADIA_FINALIZE", "1")
    await service._send_finalize()
    socket.send.assert_not_called()
    session.status = "connected"
    await service._send_finalize()
    monkeypatch.setenv("GLADIA_FINALIZE", "0")
    await service._send_finalize()
    socket.send.assert_called_once_with('{"type":"finalize"}')
    socket.close.assert_not_called()


async def test_clear_webrtc_chunks_and_resume():
    from types import SimpleNamespace

    from pipecat.transports.smallwebrtc.transport import RawAudioTrack

    from humantruths_agent.bot import flush_playback

    track = RawAudioTrack(sample_rate=24000, auto_silence=True)
    transport = SimpleNamespace(_client=SimpleNamespace(_audio_output_track=track))
    pending = track.add_audio_bytes(bytes(960))
    flush_playback(transport)
    assert pending.result() is False
    assert not track._chunk_queue
    resumed = track.add_audio_bytes(bytes(480))
    await track.recv()
    assert resumed.done() and track.readyState == "live"
    track.stop()


async def test_pause_window_adapts_only_after_gates(tmp_path, monkeypatch):
    import time

    async def noop(*args, **kwargs):
        pass

    monkeypatch.setattr(FrameProcessor, "process_frame", noop)
    c = InterviewController(UncalledLuna(), tmp_path)
    c.push_frame = noop
    c.flow.mark_consent_disclosure_delivered()
    for eligible in (False, True):
        if eligible:
            c.flow.transition("consent_yes", "Ee")
            c.flow.transition("adult", "25")
        c.last_speech_end = time.monotonic() - 0.8
        await c.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        if eligible:
            assert 0.97 <= c.pause_window <= 1.25
        else:
            assert c.pause_window == 0.42


async def test_cache_discard_interrupted_and_isolate_voice(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from pipecat.frames.frames import InterruptionFrame, TTSAudioRawFrame, TTSStoppedFrame

    from humantruths_agent import bot

    monkeypatch.setattr(bot, "_PROMPTS", {})
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "voice-a")
    controller = SimpleNamespace(
        pending_agent_kind="gate", agent_tts_active=True, observe_audio=Mock()
    )
    tap = bot.LatencyTap(controller)
    monkeypatch.setattr(tap, "push_frame", AsyncMock())
    monkeypatch.setattr(FrameProcessor, "process_frame", AsyncMock())
    direction = FrameDirection.DOWNSTREAM
    for interrupted in (True, False):
        assert not await tap.replay("fixed prompt")
        await tap.process_frame(TTSAudioRawFrame(bytes(320), 16000, 1), direction)
        if interrupted:
            await tap.process_frame(InterruptionFrame(), direction)
        await tap.process_frame(TTSStoppedFrame(), direction)
        assert bool(bot._PROMPTS) is not interrupted
    assert await tap.replay("fixed prompt")
    controller.pending_agent_kind = "interview"
    controller.question_id = "information_needs"
    assert not await tap.replay("personal probe")
    assert tap.key is None
    controller.pending_agent_kind = "gate"
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "voice-b")
    assert not await tap.replay("fixed prompt")


async def test_startup_retry_bounded(monkeypatch):
    from unittest.mock import AsyncMock

    import pytest

    from humantruths_agent.bot import LiveRecognition

    for code, attempts in [(3008, 3), (1008, 1)]:
        service = LiveRecognition(api_key="test", sample_rate=16000)

        async def fail(status=code, instance=service):
            instance._sdk_terminal_code = status
            raise RuntimeError("startup")

        mock = AsyncMock(side_effect=fail)
        monkeypatch.setattr(service, "_start_sdk", mock)
        with pytest.raises(RuntimeError, match="startup"):
            await service._connect()
        assert mock.await_count == attempts


def test_preview_keeps_questions_and_changed_words_distinct():
    from humantruths_agent.bot import preview_text

    assert preview_text("Makanisi.") == preview_text("Makanisi")
    for changed in ("Makanisi?", "Makanisi...", "Makanisi na ngai"):
        assert preview_text(changed) != preview_text("Makanisi")


async def test_rate_limit_obeys_startup_budget(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import pytest

    from humantruths_agent.bot import LiveRecognition

    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    for delay, expected in [("2", 3), ("60", 1)]:
        service = LiveRecognition(api_key="test", sample_rate=16000)

        async def fail(instance=service, seconds=delay):
            instance._sdk_connection_error = SimpleNamespace(
                status=429, response_headers={"Retry-After": seconds}
            )
            raise RuntimeError("limited")

        mock = AsyncMock(side_effect=fail)
        monkeypatch.setattr(service, "_start_sdk", mock)
        with pytest.raises(RuntimeError, match="limited"):
            await service._connect()
        assert mock.await_count == expected
    assert [entry.args[0] for entry in sleep.await_args_list] == [2, 3]
    sleep.reset_mock()
    service = LiveRecognition(api_key="test", sample_rate=16000)

    async def limited():
        service._sdk_terminal_code = 4429
        raise RuntimeError("socket limited")

    monkeypatch.setattr(service, "_start_sdk", limited)
    with pytest.raises(RuntimeError, match="socket limited"):
        await service._connect()
    assert [entry.args[0] for entry in sleep.await_args_list] == [1.5, 3]


async def test_silence_reminds_then_closes_without_consent(tmp_path):
    c = InterviewController(UncalledLuna(), tmp_path)
    c.flow.mark_consent_disclosure_delivered()
    spoken = []

    async def push(frame, direction):
        spoken.append(frame.text)
        c.observe_tts_stopped()

    c.push_frame = push
    await c.on_quiet(0)
    assert c.flow.stage == Stage.CONSENT
    await c.on_quiet(0)
    assert len(spoken) == 2 and c.flow.outcome == "unconfirmed"
    assert not c.flow.consent_confirmed
    payload = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert payload["outcome"] == "unconfirmed" and "turns" not in payload


async def test_pause_does_not_reprompt_during_speech(tmp_path):
    c = InterviewController(UncalledLuna(), tmp_path)
    c.speaking = True
    await c.on_quiet(0)
    assert not c.reminded


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [None, 1006])
async def test_gladia_retries_two_transient_startup_failures(code):
    from humantruths_agent.bot import LiveRecognition

    service = LiveRecognition.__new__(LiveRecognition)
    service._sdk_connected = asyncio.Event()
    service._sdk_stopping = False
    service._sdk_terminal_code = None
    service._sdk_connection_error = None
    service._disconnect = AsyncMock()
    attempts = 0

    async def start_sdk():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            service._sdk_terminal_code = code
            service._sdk_connection_error = TimeoutError()
            raise RuntimeError("transient startup timeout")
        service._sdk_connected.set()

    service._start_sdk = start_sdk
    service._create_keepalive_task = lambda: None
    await service._connect()
    assert attempts == 3
    assert service._disconnect.await_count == 0


async def test_inflight_preview_timeout_uses_final_once(tmp_path):
    luna = UncalledLuna()
    luna.turn = AsyncMock(
        return_value=TurnDecision(intent="answer", reply="Nini?", early_answer=False)
    )
    c = InterviewController(luna, tmp_path)
    c.flow.stage = Stage.OPENING
    c.flow.consent_confirmed = c.flow.adult_confirmed = True
    c.record = CallRecord(tmp_path)
    c._speak = AsyncMock()
    c.preview_key = (Stage.OPENING, "Makanisi")
    c.preview = asyncio.get_running_loop().create_future()
    asyncio.get_running_loop().call_soon(c.preview.set_exception, TimeoutError())
    await c._handle_turn("Makanisi", TranscriptionFrame("Makanisi", "p", "1"), 0)
    luna.turn.assert_awaited_once()
    assert c.flow.stage == Stage.FOLLOW_UP
    assert len(c.record.turns) == 2


def test_lingala_only_requires_explicit_selection(monkeypatch):
    from humantruths_agent.bot import recognition_languages

    monkeypatch.delenv("GLADIA_LINGALA_ONLY", raising=False)
    mixed = recognition_languages()
    assert mixed.languages == ["ln", "fr"] and mixed.code_switching
    monkeypatch.setenv("GLADIA_LINGALA_ONLY", "1")
    single = recognition_languages()
    assert single.languages == ["ln"] and not single.code_switching


async def test_reflective_pause_preserves_opinion_before_influences(tmp_path, monkeypatch):
    from pipecat.frames.frames import VADUserStoppedSpeakingFrame

    monkeypatch.setattr(FrameProcessor, "process_frame", AsyncMock())
    luna = UncalledLuna()
    luna.turn = AsyncMock(
        return_value=TurnDecision(intent="answer", reply="Nini?", early_answer=False)
    )
    c = InterviewController(luna, tmp_path)
    c.push_frame = AsyncMock()
    c._speak = AsyncMock()
    c.flow.stage = Stage.OPENING
    c.question_id = "vaccine_perceptions"
    c.flow.consent_confirmed = c.flow.adult_confirmed = True
    c.record = CallRecord(tmp_path)
    for i, text in enumerate(["Nakanisi ete mangwele ezali na ntina.", "Mpo na bana na ngai."]):
        for frame in (
            VADUserStartedSpeakingFrame(),
            TranscriptionFrame(text, "p", str(i)),
            VADUserStoppedSpeakingFrame(),
        ):
            await c.process_frame(frame, FrameDirection.DOWNSTREAM)
        if not i:
            await asyncio.sleep(1.02)
            c._speak.assert_not_awaited()
    await c.turn_task
    assert c.flow.stage == Stage.FOLLOW_UP
    assert c.record.turns[0].question_id == "vaccine_perceptions"
    assert c.record.turns[0].text == "Nakanisi ete mangwele ezali na ntina. Mpo na bana na ngai."


async def test_missing_scribe_final_reprompts_without_accepting_consent(tmp_path):
    c = InterviewController(UncalledLuna(), tmp_path)
    c.flow.mark_consent_disclosure_delivered()
    c.last_speech_start, c.last_speech_end = 1, 2
    c._speak = AsyncMock()
    await c.on_quiet(0, missing_final=True)
    c._speak.assert_awaited_once()
    assert "kozongela" in c._speak.await_args.args[0]
    assert c.flow.stage == Stage.CONSENT and not c.flow.consent_confirmed
    assert c.last_speech_start is None and c.last_speech_end is None
    assert not c.flow.answers and c.record is None


async def test_resume_cancels_missing_final_deadline(tmp_path, monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "elevenlabs")
    monkeypatch.setattr(FrameProcessor, "process_frame", AsyncMock())
    c = InterviewController(UncalledLuna(), tmp_path)
    c.flow.mark_consent_disclosure_delivered()
    c.runner_task = asyncio.current_task()
    c.push_frame = AsyncMock()
    c.last_speech_start = 1
    c.on_quiet = AsyncMock()
    await c.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    c.on_quiet.assert_called_once_with(2.0, missing_final=True)
    deadline = c.quiet_task
    await c.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.gather(deadline, return_exceptions=True)
    assert deadline.cancelled() and c.speaking


@pytest.mark.parametrize("fails", [False, True], ids=["late-reply", "late-error"])
async def test_cancelled_luna_result_cannot_change_the_interview(tmp_path, monkeypatch, fails):
    started = asyncio.Event()

    class LateLuna:
        async def turn(self, **kwargs):
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                if fails:
                    raise RuntimeError("late provider error")
                return TurnDecision(intent="stop", reply="Stale goodbye", early_answer=False)

    monkeypatch.setattr(FrameProcessor, "process_frame", AsyncMock())
    controller = InterviewController(LateLuna(), tmp_path)
    controller.push_frame = AsyncMock()
    controller._speak = AsyncMock()
    controller._close = AsyncMock()
    controller.flow.stage = Stage.OPENING
    controller.flow.consent_confirmed = controller.flow.adult_confirmed = True
    direction = FrameDirection.DOWNSTREAM
    await controller.process_frame(TranscriptionFrame("My first answer", "caller", ""), direction)
    pending = controller.turn_task
    await asyncio.wait_for(started.wait(), timeout=1)
    await controller.process_frame(VADUserStartedSpeakingFrame(), direction)
    await asyncio.wait_for(pending, timeout=1)

    assert controller.flow.stage == Stage.OPENING
    assert not controller.history
    controller._speak.assert_not_awaited()
    controller._close.assert_not_awaited()


@pytest.mark.parametrize(
    ("intent", "utterance"),
    [("backchannel", "Mm-hm"), ("answer", "My family"), ("correction", "Actually, my doctor")],
)
async def test_recover_only_confirmed_backchannel(tmp_path, monkeypatch, intent, utterance):
    from pipecat.frames.frames import BotStoppedSpeakingFrame, InterruptionFrame

    monkeypatch.setattr(FrameProcessor, "process_frame", AsyncMock())
    luna = ScriptedLuna([])
    luna.turn = AsyncMock(return_value=TurnDecision(
        intent=intent, reply="Next question", early_answer=False,
        correction_question_id="vaccine_perceptions" if intent == "correction" else None,
    ))
    c = InterviewController(luna, tmp_path)
    c.push_frame = AsyncMock()
    c._speak = AsyncMock()
    c.flow.stage = Stage.FOLLOW_UP
    c.flow.consent_confirmed = c.flow.adult_confirmed = True
    c.question_id = "influences"
    c.record = CallRecord(tmp_path)
    earlier = c.record.add_turn("vaccine_perceptions", "participant", "Earlier answer")
    c.flow.answer_status["vaccine_perceptions"] = "answered"
    c.agent_tts_active = True
    c.pending_agent_kind = "interview"
    c.pending_agent_text = "Whose advice do you follow?"
    direction = FrameDirection.DOWNSTREAM

    await c.process_frame(VADUserStartedSpeakingFrame(), direction)
    assert isinstance(c.push_frame.await_args_list[0].args[0], InterruptionFrame)
    luna.turn.assert_not_awaited()
    await c.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    await c.process_frame(TranscriptionFrame(utterance, "caller", ""), direction)
    await c.process_frame(VADUserStoppedSpeakingFrame(), direction)
    await asyncio.wait_for(c.turn_task, timeout=2)

    assert luna.turn.await_args.kwargs["interrupted_question"] == "Whose advice do you follow?"
    participant = [turn for turn in c.record.turns if turn.speaker == "participant"]
    if intent == "backchannel":
        assert c.flow.stage == Stage.FOLLOW_UP
        assert participant == [earlier]
        c._speak.assert_awaited_once_with("Whose advice do you follow?")
    else:
        assert participant[-1].text == utterance
        assert participant[-1].corrects_turn_id == (
            earlier.turn_id if intent == "correction" else None
        )
        c._speak.assert_awaited_once_with("Next question")


@pytest.mark.parametrize(
    ("stage", "text"),
    [
        pytest.param(Stage.CONSENT, "I guess I might agree.", id="consent-hedge"),
        pytest.param(Stage.AGE, "My son is 18.", id="third-party-age"),
        pytest.param(Stage.AGE, "I'm 18. Actually, I'm 17.", id="contradictory-age"),
    ],
)
async def test_unclear_gate_stays_closed_and_never_saves_research(tmp_path, stage, text):
    unclear = TurnDecision(intent="unclear", reply="Please clarify.", early_answer=False)
    c = InterviewController(ScriptedLuna([unclear, unclear]), tmp_path)
    c.flow.mark_consent_disclosure_delivered()
    if stage == Stage.AGE:
        c.flow.transition("consent_yes", "I agree.")

    async def push(*args, **kwargs):
        c.observe_tts_stopped()

    c.push_frame = push
    frame = TranscriptionFrame(text, "participant", "")
    await c._handle_turn(text, frame, task_id=0)
    assert c.flow.stage == stage
    assert c.flow.consent_confirmed == (stage == Stage.AGE)
    assert not c.flow.adult_confirmed
    assert not list(tmp_path.glob("*.json"))

    await c._handle_turn(text, frame, task_id=0)
    assert c.flow.stage == Stage.CLOSED
    assert c.flow.outcome == "unconfirmed"
    payload = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert payload["outcome"] == "unconfirmed"
    assert "turns" not in payload and "findings" not in payload
    assert text not in json.dumps(payload)


async def test_stopping_vaccines_as_research_answer_keeps_interview_open(tmp_path):
    text = "I want to stop taking vaccines."
    answer = TurnDecision(intent="answer", reply="What led you to that view?", early_answer=False)
    c = InterviewController(ScriptedLuna([answer]), tmp_path)
    c.flow.mark_consent_disclosure_delivered()
    c.flow.transition("consent_yes", "I agree.")
    c.flow.transition("adult", "I am 30.")
    c.question_id = "vaccine_perceptions"
    c.record = CallRecord(tmp_path)
    c.push_frame = AsyncMock()

    await c._handle_turn(text, TranscriptionFrame(text, "participant", ""), task_id=0)

    assert c.flow.stage == Stage.FOLLOW_UP
    assert c.flow.outcome is None
    assert c.flow.answers["vaccine_perceptions"] == text
    saved = json.loads((tmp_path / f"{c.record.call_id}.json").read_text())
    assert saved["ended_at"] is None
    assert any(turn["text"] == text and turn["speaker"] == "participant" for turn in saved["turns"])


async def test_generated_follow_up_to_closed_topic_uses_fixed_question(tmp_path):
    for status in ("answered", "skipped"):
        draft = TurnDecision(
            intent="answer",
            reply="How do you feel about vaccines?",
            fixed_reply="What shaped your view?",
            follow_up_target="vaccine_perceptions",
            early_answer=False,
        )
        c = InterviewController(ScriptedLuna([draft]), tmp_path / status)
        c.flow.mark_consent_disclosure_delivered()
        c.flow.transition("consent_yes", "I agree.")
        c.flow.transition("adult", "I am 30.")
        c.flow.stage = Stage.FOLLOW_UP
        c.flow.follow_up = "influences"
        c.flow.answer_status["vaccine_perceptions"] = status
        c.question_id = "influences"
        c.record = CallRecord(tmp_path / status)
        c._speak = AsyncMock()

        text = "My child had a fever."
        await c._handle_turn(text, TranscriptionFrame(text, "participant", ""), task_id=0)

        c._speak.assert_awaited_once_with("What shaped your view?")
        assert c.record.metrics[-1]["follow_up_fallback"] == "target_already_answered_or_skipped"


async def test_final_arriving_during_playback_flush_is_saved_exactly_once(tmp_path, monkeypatch):
    from pipecat.frames.frames import InterruptionFrame, TextFrame
    from pipecat.utils.frame_queue import FrameQueue

    monkeypatch.setattr(FrameProcessor, "process_frame", AsyncMock())
    c = InterviewController(
        ScriptedLuna([TurnDecision(intent="answer", reply="Tell me more?", early_answer=False)]),
        tmp_path,
    )
    c.flow.stage = Stage.OPENING
    c.flow.consent_confirmed = c.flow.adult_confirmed = True
    c.question_id = "vaccine_perceptions"
    c.record = CallRecord(tmp_path)
    c.pending_agent_turn = c.record.add_turn(c.question_id, "agent", "What do you think?")
    c.pending_agent_kind = "interview"
    c.agent_tts_active = True
    c._speak = AsyncMock()
    direction = FrameDirection.DOWNSTREAM
    final = TranscriptionFrame("Vaccines protect my children.", "caller", "final-at-flush")

    queue = FrameQueue(frame_getter=lambda item: item[0])

    async def enqueue(self, frame, direction, callback):
        queue.put_nowait((frame, direction, callback))

    monkeypatch.setattr(FrameProcessor, "queue_frame", enqueue)

    async def push(frame, direction):
        if isinstance(frame, InterruptionFrame):
            await c.queue_frame(TextFrame("discard me"), direction)
            await c.queue_frame(final, direction)
            queue.reset()
            assert queue.qsize() == 1
            preserved, saved_direction, _ = queue.get_nowait()
            assert preserved is final
            await c.process_frame(preserved, saved_direction)

    c.push_frame = push
    await c.process_frame(VADUserStartedSpeakingFrame(), direction)
    await c.process_frame(final, direction)
    await c.process_frame(VADUserStoppedSpeakingFrame(), direction)
    await c.turn_task
    assert [turn.text for turn in c.record.turns if turn.speaker == "participant"] == [final.text]
    assert c.record.turns[0].interrupted and c.record.turns[0].delivery == "partial"


async def test_two_second_media_gap_inside_active_turn_preserves_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(FrameProcessor, "process_frame", AsyncMock())
    c = InterviewController(
        ScriptedLuna([TurnDecision(intent="answer", reply="Tell me more?", early_answer=False)]),
        tmp_path,
    )
    c.flow.stage = Stage.OPENING
    c.flow.consent_confirmed = c.flow.adult_confirmed = True
    c.question_id = "vaccine_perceptions"
    c.record = CallRecord(tmp_path)
    c.push_frame = AsyncMock()
    c._speak = AsyncMock()
    direction = FrameDirection.DOWNSTREAM
    await c.process_frame(VADUserStartedSpeakingFrame(), direction)
    await c.process_frame(TranscriptionFrame("Vaccines matter.", "caller", "first"), direction)
    # Media is absent, so VAD receives no silence frames and stays in the same turn.
    await asyncio.sleep(2)
    assert c.turn_task is None
    await c.process_frame(TranscriptionFrame("They protect my children.", "caller", "second"), direction)
    await c.process_frame(VADUserStoppedSpeakingFrame(), direction)
    await c.turn_task
    answer = next(turn for turn in c.record.turns if turn.speaker == "participant")
    c.luna.extract = AsyncMock(side_effect=TimeoutError)
    await c._close("completed")
    saved = json.loads((tmp_path / f"{c.record.call_id}.json").read_text())
    assert answer.text == "Vaccines matter. They protect my children."
    assert saved["findings"][0]["evidence_turn_ids"] == [answer.turn_id]


async def test_experimental_overlap_window_ignores_ack_and_releases_urgent_barge(tmp_path, monkeypatch):
    from pipecat.frames.frames import InterimTranscriptionFrame, InterruptionFrame

    monkeypatch.setenv("EXPERIMENTAL_BARGE_CONFIRMATION", "1")
    monkeypatch.setattr(FrameProcessor, "process_frame", AsyncMock())
    direction = FrameDirection.DOWNSTREAM
    for transcript, cuts in [("Mmh.", False), ("Attends", True)]:
        c = InterviewController(UncalledLuna(), tmp_path)
        c.flow.stage = Stage.OPENING
        c.agent_tts_active = True
        c.pending_agent_kind = "interview"
        c.push_frame = AsyncMock()
        await c.process_frame(VADUserStartedSpeakingFrame(), direction)
        assert c.barge_confirmation_task is not None
        frame_type = InterimTranscriptionFrame if cuts else TranscriptionFrame
        await c.process_frame(frame_type(transcript, "caller", "1"), direction)
        assert c.barge_confirmation_task is None
        assert sum(
            isinstance(call.args[0], InterruptionFrame) for call in c.push_frame.await_args_list
        ) == int(cuts)
        assert not c.fragments
