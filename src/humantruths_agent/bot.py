"""Local Pipecat WebRTC entry point."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import ssl
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv
from gladiaio_sdk import GladiaClient, LiveV2InitRequest
from gladiaio_sdk.client_options import WebSocketRetryOptions
from gladiaio_sdk.network.http_client import TimeoutError as GladiaTimeout
from gladiaio_sdk.network.websocket_client import WS_STATES, AsyncWebSocketSession
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.run import main
from pipecat.runner.types import RunnerArguments, SmallWebRTCRunnerArguments
from pipecat.services.elevenlabs.dialogue.tts import ElevenLabsDialogueTTSService
from pipecat.services.elevenlabs.stt import (
    CommitStrategy,
    ElevenLabsRealtimeSTTService,
)
from pipecat.services.gladia.config import LanguageConfig
from pipecat.services.gladia.stt import GladiaSTTService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from .flow import InterviewFlow, Stage
from .llm import Extraction, LunaInterviewer
from .records import CallRecord, utc_now
from .stt_config import (
    append_scribe_live_options,
    configured_stt_model,
    configured_stt_provider,
    elevenlabs_keyterms,
    estimate_stt_usage,
)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("humantruths")
TURN_SILENCE_SECONDS = 0.5

ELEVENLABS_PRICING_URL = "https://elevenlabs.io/pricing/api"
ELEVENLABS_TTS_PRICE_PER_1000_CHARACTERS = {"eleven_v4_turbo": 0.04}


def required_environment_variables() -> list[str]:
    """Return credentials required by the active STT provider and the shared voice stack."""
    required = ["OPENAI_API_KEY", "ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID"]
    if configured_stt_provider() == "gladia":
        required.append("GLADIA_API_KEY")
    return required


def gladia_websocket_retry_options() -> WebSocketRetryOptions:
    """Let the Gladia SDK resume the same live session after each transient drop."""
    return WebSocketRetryOptions(
        max_attempts_per_connection=5,
        max_connections=0,
        close_codes=[1006, 1012],
    )


@dataclass
class PendingGateTurn:
    speaker: str
    text: str
    question_id: str | None
    language: str
    start_monotonic: float
    end_monotonic: float
    interrupted: bool = False
    delivery: str = "unknown"


def flush_playback(transport):
    """Discard unsent SmallWebRTC chunks without closing the live track."""
    track = getattr(getattr(transport, "_client", None), "_audio_output_track", None)
    queue = getattr(track, "_chunk_queue", None)
    while queue:
        _, pending = queue.popleft()
        if pending is not None and not pending.done():
            pending.set_result(False)


def preview_text(text: str) -> str:
    """Ignore a single added full stop, preserving questions and ellipses."""
    text = text.strip()
    return text[:-1] if text.endswith(".") and not text.endswith("..") else text


class InterviewController(FrameProcessor):
    def __init__(
        self,
        luna: LunaInterviewer,
        output_dir: Path,
        on_agent_turn=None,
    ) -> None:
        super().__init__()
        self.luna = luna
        self.output_dir = output_dir
        self.on_agent_turn = on_agent_turn
        self.session_started = time.monotonic()
        self.session_started_at = utc_now()
        self.flow = InterviewFlow()
        self.record: CallRecord | None = None
        self.pending_gate_turns: list[PendingGateTurn] = []
        self.history: list[dict[str, str]] = []
        self.seen_transcriptions: set[tuple[str, str, str]] = set()
        self.turn_task: asyncio.Task[None] | None = None
        self.fragments = []
        self.partial = ""
        self.preview = None
        self.preview_key = None
        self.speaking = False
        self.current_task_id = 0
        self.question_id: str | None = None
        self.unclear_count = 0
        self.pending_response_start: float | None = None
        self.pending_tts_start: float | None = None
        self.interruption_started: float | None = None
        self.flush_output = lambda: None
        self.pause_window = 0.42
        self.last_speech_end: float | None = None
        self.last_speech_start: float | None = None
        self.last_final_transcript_at: float | None = None
        self.active_turn_metric: dict[str, Any] | None = None
        self.pending_agent_turn: Any | None = None
        self.pending_agent_text: str | None = None
        self.pending_agent_kind: str | None = None
        self.pending_tts_stopped: asyncio.Event | None = None
        self.agent_tts_active = False
        self.interrupted_question: str | None = None
        self.agent_was_interrupted = False
        self.barge_confirmation_task: asyncio.Task | None = None
        self.barge_confirmation_seconds = 0.18 if os.getenv("EXPERIMENTAL_BARGE_CONFIRMATION") == "1" else 0
        self.tts_submitted_characters = 0
        self.playback = None
        self.runner_task: PipelineTask | None = None
        self.pipeline_stop_requested = False
        self.quiet_task = None
        self.reminded = False
        self.media_ready: asyncio.Event | None = None

    async def queue_frame(self, frame, direction=FrameDirection.DOWNSTREAM, callback=None):
        # An interruption may reset the processor queue before STT finals are consumed.
        if isinstance(frame, TranscriptionFrame):
            frame.interruptible = False
        await super().queue_frame(frame, direction, callback)

    def cancel_quiet(self):
        if self.quiet_task and self.quiet_task is not asyncio.current_task():
            self.quiet_task.cancel()
        self.quiet_task = None

    def arm_quiet(self, *, missing_final=False):
        self.cancel_quiet()
        if self.runner_task and not self.speaking and self.flow.stage != Stage.CLOSED:
            self.quiet_task = asyncio.create_task(
                self.on_quiet(2.0, missing_final=True) if missing_final else self.on_quiet()
            )

    async def on_quiet(self, delay=10, *, missing_final=False):
        await asyncio.sleep(delay)
        if (
            self.speaking
            or self.agent_tts_active
            or self.fragments
            or self.flow.stage == Stage.CLOSED
        ):
            return
        closing = self.reminded or not self.flow.consent_disclosure_delivered
        self.reminded = True
        if closing:
            self.flow.stage = Stage.CLOSED
            self.flow.outcome = "incomplete" if self.flow.adult_confirmed else "unconfirmed"
            text = "Matɔndi mpo na ntango na yo. Tikala malamu."
        elif missing_final:
            # A lost transcript is not consent, an answer, or a reason to advance.
            logger.warning("Scribe final missing after speech, asking for a repeat")
            self.cancel_preview()
            self.last_speech_start = self.last_speech_end = None
            text = "Limbisa, nayoki yo malamu te. Okoki kozongela?"
        elif self.flow.adult_confirmed:
            text = "Nazali koyoka yo. Okoki kozwa ntango to koleka motuna oyo."
        else:
            text = "Ozali wana? Okoki kozwa ntango to kotika lisolo."
        self.pending_agent_kind = "reminder"
        self.pending_agent_text = text
        self.pending_agent_turn = None
        self.active_turn_metric = None
        self.pending_tts_stopped = asyncio.Event()
        self.agent_tts_active = True
        if self.record:
            self.pending_agent_turn = self.record.add_turn(self.question_id, "agent", text, "ln")
            self.record.checkpoint()
        await self._speak(text)
        if closing:
            try:
                await asyncio.wait_for(self.pending_tts_stopped.wait(), 15)
            except TimeoutError:
                pass
            await self._close(self.flow.outcome)
            await self._stop_pipeline()

    async def process_frame(self, frame: Any, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            await self.push_frame(frame, direction)
            self.turn_task = asyncio.create_task(self._start_consent())
            return
        if isinstance(frame, ErrorFrame):
            if direction == FrameDirection.UPSTREAM:
                await self.handle_tts_error()
                await self.push_frame(frame, direction)
                return
            logger.error("Speech recognition processor reported an error")
            self.flow.stage = Stage.CLOSED
            self.flow.outcome = "incomplete"
            self.cancel_preview()
            self.cancel_quiet()
            self.cancel_barge_confirmation()
            if self.turn_task and self.turn_task is not asyncio.current_task():
                self.turn_task.cancel()
                await asyncio.gather(self.turn_task, return_exceptions=True)
            await self._close("incomplete", error="stt")
            await self.push_frame(frame, direction)
            await self._stop_pipeline()
            return
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self.speaking = False
            self.last_speech_end = time.monotonic()
            logger.info("Timing vad_end %.3f", self.last_speech_end)
            if self.preview is None:
                self._preview_partial()
            if self.fragments:
                self._schedule_turn()
            elif not self.agent_tts_active:
                self.arm_quiet(
                    missing_final=(
                        configured_stt_provider() == "elevenlabs"
                        and self.last_speech_start is not None
                        and self.last_speech_end - self.last_speech_start >= 0.5
                        and self.flow.consent_disclosure_delivered
                    )
                )
            self.partial = ""
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, VADUserStartedSpeakingFrame):
            # The initial consent wording is still being generated or prepared for
            # playback. Ambient audio at this point must not cancel that task.
            if (
                self.flow.stage == Stage.CONSENT
                and not self.flow.consent_disclosure_delivered
                and not self.agent_tts_active
            ):
                await self.push_frame(frame, direction)
                return
            speech_started = time.monotonic()
            logger.info("Timing vad_start %.3f", speech_started)
            if self.flow.stage == Stage.CLOSED:
                await self.push_frame(frame, direction)
                return
            self.cancel_preview()
            self.cancel_quiet()
            self.speaking = True
            if self.last_speech_end is not None and self.flow.stage in {
                Stage.OPENING,
                Stage.FOLLOW_UP,
                Stage.FINAL_QUESTION,
            }:
                gap = speech_started - self.last_speech_end
                if 0.15 < gap < 1.5:
                    self.pause_window = min(1.25, max(self.pause_window, gap + 0.18))
            self.last_speech_end = None
            self.last_final_transcript_at = None
            self.last_speech_start = self.last_speech_start or speech_started
            self.interruption_started = speech_started if self.agent_tts_active else None
            if self.agent_tts_active and self.pending_agent_kind == "interview":
                self.interrupted_question = self.pending_agent_text
            self.current_task_id += 1
            if self.turn_task and not self.turn_task.done():
                self.turn_task.cancel()
            if (
                self.barge_confirmation_seconds
                and self.agent_tts_active
                and self.pending_agent_kind == "interview"
                and not self.fragments
            ):
                self.cancel_barge_confirmation()
                self.barge_confirmation_task = asyncio.create_task(self._confirm_barge_after_window())
            else:
                await self._interrupt_playback()
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, BotStoppedSpeakingFrame):
            self.cancel_barge_confirmation()
            self.observe_interruption()
            self.observe_tts_stopped()
            if not self.fragments:
                self.arm_quiet()
        if isinstance(frame, InterimTranscriptionFrame):
            if self.barge_confirmation_task is not None:
                tokens = self._overlap_tokens(frame.text)
                if tokens and (
                    tokens[0] in {"zela", "tika", "attends", "attendez", "stop"}
                    or len(tokens) >= 2 and not set(tokens) <= {"mm", "mmh", "mhm", "mh", "hm", "hum", "hmm"}
                ):
                    self.cancel_barge_confirmation()
                    await self._interrupt_playback()
            if self.speaking:
                text = frame.text.strip()
                # Only one speculative request per utterance. Repeated text is stable.
                stable = text == self.partial
                self.partial = text
                if stable and self.preview is None:
                    self._preview_partial()
            elif self.last_speech_end is not None and self.preview is None:
                # Network delay can place the last interim after local VAD stop.
                self.partial = frame.text.strip()
                self._preview_partial()
            return
        if isinstance(frame, TranscriptionFrame):
            transcript = frame.text.strip()
            if not transcript or self.flow.stage == Stage.CLOSED:
                return
            self.last_final_transcript_at = time.monotonic()
            logger.info("Timing transcript_frame_final %.3f", self.last_final_transcript_at)
            # Do not treat speech captured before the disclosure is delivered as
            # consent, and do not cancel the opening request because of ambient audio.
            if (
                self.flow.stage == Stage.CONSENT
                and not self.flow.consent_disclosure_delivered
                and not self.agent_tts_active
            ):
                self.last_speech_start = None
                self.last_speech_end = None
                return
            if frame.timestamp:
                signature = (frame.user_id, frame.timestamp, transcript)
                if signature in self.seen_transcriptions:
                    return
                self.seen_transcriptions.add(signature)
            if self.barge_confirmation_task is not None:
                self.cancel_barge_confirmation()
                tokens = self._overlap_tokens(transcript)
                # Only recognize isolated overlap cues during research playback.
                if tokens and set(tokens) <= {"mm", "mmh", "mhm", "mh", "hm", "hum", "hmm", "ee", "iyo", "oui"}:
                    self.last_speech_start = self.last_speech_end = None
                    self.interruption_started = None
                    logger.info("Timing backchannel_kept_playing %.3f", time.monotonic())
                    return
                await self._interrupt_playback()
            self.cancel_quiet()
            self.reminded = False
            self.fragments.append(frame)
            if not self.speaking:
                self._schedule_turn()
            return
        await self.push_frame(frame, direction)

    def cancel_barge_confirmation(self):
        if self.barge_confirmation_task is not None:
            self.barge_confirmation_task.cancel()
            self.barge_confirmation_task = None

    async def _confirm_barge_after_window(self):
        await asyncio.sleep(self.barge_confirmation_seconds)
        self.barge_confirmation_task = None
        if self.agent_tts_active:
            await self._interrupt_playback()

    @staticmethod
    def _overlap_tokens(text):
        return re.findall(r"[^\W_]+", text.casefold())

    async def _interrupt_playback(self):
        checkpoint = None
        if self.agent_tts_active:
            self.flush_output()
            self.agent_was_interrupted = True
            if self.pending_agent_turn is not None:
                if self.active_turn_metric:
                    self.active_turn_metric["failure"] = "interrupted"
                self.pending_agent_turn.interrupted = True
                self.pending_agent_turn.delivery = "partial"
                if self.record:
                    self.pending_agent_turn.end_ms = self.record.offset_ms(self.interruption_started)
                    checkpoint = self.record
            elif self.pending_agent_kind in {"consent", "gate"}:
                self._finish_pending_gate_turn(self.interruption_started or time.monotonic())
                if self.pending_gate_turns:
                    self.pending_gate_turns[-1].interrupted = True
                    self.pending_gate_turns[-1].delivery = "partial"
        # Stop playback before writing to disk. Delivery state is set before yielding.
        await self.push_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        if checkpoint is not None:
            checkpoint.checkpoint()

    def _preview_partial(self):
        if (
            not self.fragments
            and self.partial
            and self.flow.stage
            in {
                Stage.OPENING,
                Stage.FOLLOW_UP,
                Stage.FINAL_QUESTION,
            }
        ):
            # Start classification while Gladia finalizes. A preview is used only
            # for matching final text, allowing one terminal full stop.
            self.preview_key = (self.flow.stage, preview_text(self.partial))
            self.preview = asyncio.create_task(
                self.luna.turn(
                    stage=self.flow.stage,
                    transcript=self.partial,
                    instruction=self._instruction(self.flow.stage),
                    history=list(self.history),
                    unclear_count=self.unclear_count,
                    current_question_id=self.question_id,
                )
            )
            self.preview.add_done_callback(lambda t: None if t.cancelled() else t.exception())

    def cancel_preview(self):
        self.partial = ""
        if self.preview is not None:
            self.preview.cancel()
        self.preview = self.preview_key = None

    def _schedule_turn(self):
        if self.turn_task and not self.turn_task.done():
            self.turn_task.cancel()
        self.current_task_id += 1
        ended = self.last_speech_end or self.last_final_transcript_at or time.monotonic()
        self.turn_task = asyncio.create_task(
            self._handle_turn(
                " ".join(f.text.strip() for f in self.fragments),
                self.fragments[-1],
                self.current_task_id,
                speech_started=self.last_speech_start or ended,
                speech_ended=ended,
                transcript_final_at=self.last_final_transcript_at,
            )
        )

    async def _start_consent(self) -> None:
        try:
            if self.media_ready is not None:
                await asyncio.wait_for(self.media_ready.wait(), timeout=55)
            prompt = await self.luna.opening()
            started = time.monotonic()
            self.pending_gate_turns.append(
                PendingGateTurn("agent", prompt, "consent", "ln", started, started)
            )
            self.pending_agent_text = prompt
            self.pending_agent_kind = "consent"
            self.agent_tts_active = True
            self.agent_was_interrupted = False
            self.pending_tts_stopped = asyncio.Event()
            await self._speak(prompt)
        except Exception:
            logger.exception("Could not generate consent prompt")
            await self._close("incomplete")
            await self._stop_pipeline()

    async def _handle_turn(
        self,
        transcript: str,
        frame: TranscriptionFrame,
        task_id: int,
        *,
        speech_started: float | None = None,
        speech_ended: float | None = None,
        transcript_final_at: float | None = None,
    ) -> None:
        stage_before = self.flow.stage
        if stage_before == Stage.CONSENT and not self.flow.consent_disclosure_delivered:
            self.flow.transition("unclear", "")
            await self._close(self.flow.outcome or "unconfirmed")
            await self._stop_pipeline()
            return
        started = speech_ended or self.last_speech_end or time.monotonic()
        speech_started = speech_started or started
        speech_ended = speech_ended or started
        self.pending_response_start = started
        llm_started = time.monotonic()
        stt_final_offset_ms = (
            round((transcript_final_at - speech_ended) * 1000)
            if transcript_final_at is not None and speech_ended is not None
            else None
        )
        llm_dispatch_ms = round((llm_started - started) * 1000)
        previous_history = list(self.history)
        interrupted_question = self.interrupted_question
        language = str(frame.language or "unknown")
        try:
            instruction = self._instruction(stage_before)
            preview = (
                self.preview
                if not interrupted_question
                and self.preview_key == (stage_before, preview_text(transcript))
                else None
            )
            if preview is not None:
                self.preview = self.preview_key = None
                if preview.done() and (preview.cancelled() or preview.exception()):
                    preview = None
            else:
                self.cancel_preview()
            classify = getattr(self.luna, "confirmed_turn", self.luna.turn)
            logger.info("Timing preview_reused=%s", preview is not None)
            # A preview can fail after the final arrives. Recover within the same
            # deadline, without racing two eligibility decisions.
            async with asyncio.timeout(18):
                decision = None
                options = {"checking_identity": True} if self.flow.checking_identity else {}
                if interrupted_question:
                    options["interrupted_question"] = interrupted_question
                if preview is not None and isinstance(self.luna, LunaInterviewer):
                    # Only a matching final can promote a speculative request.
                    options["preview"] = preview
                elif preview is not None:
                    try:
                        decision = await asyncio.wait_for(preview, timeout=1.0)
                    except Exception:
                        logger.warning("Preview failed, classifying final transcript")
                if decision is None:
                    decision = await classify(
                        **options,
                        stage=stage_before,
                        transcript=transcript,
                        instruction=instruction,
                        history=previous_history,
                        unclear_count=self.unclear_count,
                        current_question_id=self.question_id,
                    )
            llm_ms = round((time.monotonic() - llm_started) * 1000)
            if task_id != self.current_task_id:
                return
            # Let brief pauses resolve while inference is in flight.
            if stage_before in {Stage.CONSENT, Stage.AGE}:
                # A short final can cover only the beginning of a longer VAD turn.
                # Keep the gate closed while the remaining speech is transcribed.
                if isinstance(frame.result, dict) and len(self.fragments) == 1:
                    utterance = frame.result.get("data", {}).get("utterance", {})
                    duration = utterance.get("end", 0) - utterance.get("start", 0)
                    if frame.result.get("message_type") == "committed_transcript":
                        # Scribe has no Gladia utterance timestamps. Allow late fragments
                        # to arrive while classifying the committed text.
                        await asyncio.sleep(max(0, speech_ended + 0.55 - time.monotonic()))
                    elif speech_ended - speech_started - duration > 0.45:
                        await asyncio.sleep(max(0, llm_started + 1.6 - time.monotonic()))
            else:
                # Incomplete thoughts get a longer window to resume before clarification.
                # A complete first clause may be followed by a reflective pause.
                # Let VAD cancel before committing the first opinion or a clarification.
                hold = (
                    1.25
                    if decision.intent == "unclear"
                    else max(
                        # Leave room for a reflective pause plus VAD onset jitter.
                        1.20
                        if stage_before == Stage.OPENING and len(self.fragments) == 1
                        else 0.30,
                        self.pause_window,
                    )
                )
                await asyncio.sleep(max(0, started + hold - time.monotonic()))
            if task_id != self.current_task_id or self.speaking:
                return
            self.last_speech_end = None
            self.pause_window = max(0.30, self.pause_window * 0.85)
            self.fragments.clear()
            self.last_speech_start = None

            self.interrupted_question = None
            if decision.intent == "backchannel" and interrupted_question:
                self.pending_agent_text = interrupted_question
                self.pending_agent_kind = "interview"
                self.pending_agent_turn = None
                self.active_turn_metric = None
                self.pending_tts_stopped = asyncio.Event()
                self.agent_tts_active = True
                self.agent_was_interrupted = False
                if self.record:
                    self.pending_agent_turn = self.record.add_turn(
                        self.question_id, "agent", interrupted_question, "ln"
                    )
                    self.record.checkpoint()
                await self._speak(interrupted_question)
                return

            correction_target = (
                decision.correction_question_id
                if decision.intent == "correction"
                and decision.correction_question_id in self.flow.answer_status
                else None
            )
            logger.info("Timing intent %.3f %s", time.monotonic(), decision.intent)
            participant_question_id = (
                None if decision.intent == "advice" else (correction_target or self.question_id)
            )
            transition = self.flow.transition(
                decision.intent,
                transcript,
                early_answer=(stage_before == Stage.AGE and decision.early_answer),
                correction_question_id=correction_target,
                probe_experience=decision.probe_experience,
            )
            # The model labels its draft. Python only accepts the next open protocol topic.
            if decision.intent == "answer" and decision.fixed_reply is not None:
                target = decision.follow_up_target
                if self.flow.answer_status.get(target) in {"answered", "skipped"}:
                    decision.follow_up_fallback = "target_already_answered_or_skipped"
                elif target is None or target != transition.question_id:
                    decision.follow_up_fallback = "target_not_next_question"
                elif sum(decision.reply.count(mark) for mark in ("?", "？")) > 1:
                    decision.follow_up_fallback = "multiple_questions"
                if decision.follow_up_fallback:
                    decision.reply = decision.fixed_reply
            if transition.outcome in {"incomplete", "unconfirmed"}:
                decision.reply = "Matɔndi mpo na ntango na yo. Tikala malamu."
            self.unclear_count = self.flow.clarifications
            if stage_before in {Stage.CONSENT, Stage.AGE}:
                question = (
                    "vaccine_perceptions"
                    if stage_before == Stage.AGE
                    and decision.intent == "adult"
                    and decision.early_answer
                    else stage_before.value
                )
                self.pending_gate_turns.append(
                    PendingGateTurn(
                        "participant",
                        transcript,
                        question,
                        language,
                        speech_started,
                        speech_ended,
                    )
                )
            if (
                self.record is None
                and not transition.persist
                and stage_before in {Stage.CONSENT, Stage.AGE}
                and self.flow.stage != Stage.CLOSED
            ):
                gate_prompt_start = time.monotonic()
                self.pending_gate_turns.append(
                    PendingGateTurn(
                        "agent",
                        decision.reply,
                        transition.question_id or self.flow.stage.value,
                        "ln",
                        gate_prompt_start,
                        gate_prompt_start,
                    )
                )
            if transition.persist and self.record is None and self.flow.adult_confirmed:
                self.record = CallRecord(
                    self.output_dir,
                    started_at=self.session_started_at,
                    clock_origin=self.session_started,
                )
                for pending in self.pending_gate_turns:
                    turn = self.record.add_turn(
                        pending.question_id,
                        pending.speaker,
                        pending.text,
                        pending.language,
                        start_monotonic=pending.start_monotonic,
                        end_monotonic=pending.end_monotonic,
                    )
                    turn.interrupted = pending.interrupted
                    turn.delivery = pending.delivery
                self.pending_gate_turns.clear()
            elif (
                self.record is not None
                and stage_before not in {Stage.CONSENT, Stage.AGE}
                and transition.outcome != "withdrawn"
            ):
                participant_turn = self.record.add_turn(
                    participant_question_id,
                    "participant",
                    transcript,
                    language,
                    start_monotonic=speech_started,
                    end_monotonic=speech_ended,
                )
                participant_turn.delivery = "complete"
                if decision.intent == "correction":
                    previous_turn = next(
                        (
                            item
                            for item in reversed(self.record.turns[:-1])
                            if item.speaker == "participant"
                            and item.question_id == participant_question_id
                        ),
                        None,
                    )
                    if previous_turn is not None:
                        participant_turn.corrects_turn_id = previous_turn.turn_id
                if decision.intent != "stop":
                    self.record.checkpoint()

            if transition.outcome != "withdrawn":
                self.history.append(
                    {
                        "speaker": "participant",
                        "question_id": participant_question_id or stage_before.value,
                        "text": transcript,
                    }
                )
            self.question_id = transition.question_id
            if self.record is not None and transition.outcome != "withdrawn":
                agent_turn = self.record.add_turn(
                    transition.question_id, "agent", decision.reply, "ln"
                )
                metric = {
                    "turn_id": agent_turn.turn_id,
                    "response_kind": "dynamic",
                    "clock_source": "server_monotonic_proxy",
                    "stage_offsets_ms": {
                        "transcript_final_vs_vad_stop_ms": stt_final_offset_ms,
                        "vad_stop_to_llm_start_ms": llm_dispatch_ms,
                        "transcript_final_to_llm_start_ms": (
                            round((llm_started - transcript_final_at) * 1000)
                            if transcript_final_at is not None
                            else None
                        ),
                        "llm_ms": llm_ms,
                        "hold_ms": max(0, round((time.monotonic() - llm_started) * 1000) - llm_ms),
                    },
                    "response_ms": None,
                    "interruption_stop_ms": None,
                    "failure": None,
                }
                if decision.follow_up_fallback:
                    metric["follow_up_fallback"] = decision.follow_up_fallback
                self.record.metrics.append(metric)
                self.record.checkpoint()
                self.active_turn_metric = metric
                self.pending_agent_turn = agent_turn
                self.pending_agent_text = decision.reply
                self.pending_agent_kind = "interview"
                self.agent_tts_active = True
                self.agent_was_interrupted = False
                self.pending_tts_stopped = asyncio.Event()
                self.pending_tts_start = time.monotonic()
            elif (
                transition.outcome is None
                and self.record is None
                and stage_before in {Stage.CONSENT, Stage.AGE}
            ):
                self.pending_agent_text = decision.reply
                self.pending_agent_kind = "gate"
                self.agent_tts_active = True
                self.agent_was_interrupted = False
                self.pending_tts_stopped = asyncio.Event()
            if self.flow.stage == Stage.CLOSED:
                outcome = self.flow.outcome or "incomplete"
                if outcome == "completed":
                    tts_stopped = self.pending_tts_stopped
                    await self._speak(decision.reply)
                    if tts_stopped is not None:
                        try:
                            await asyncio.wait_for(tts_stopped.wait(), timeout=15.0)
                        except TimeoutError:
                            logger.warning("Final TTS completion was not observed")
                    await self._close(self.flow.outcome or outcome)
                else:
                    cached = isinstance(self.playback, LatencyTap) and self.playback.cached(
                        decision.reply
                    )
                    await self._close(outcome, closing_tts_text="" if cached else decision.reply)
                    self.pending_tts_stopped = asyncio.Event()
                    self.pending_agent_text = decision.reply
                    self.pending_agent_kind = "closing"
                    self.agent_tts_active = True
                    self.agent_was_interrupted = False
                    await self._speak(decision.reply)
                    try:
                        await asyncio.wait_for(self.pending_tts_stopped.wait(), timeout=15.0)
                    except TimeoutError:
                        logger.warning("Final TTS completion was not observed")
                await self._stop_pipeline()
                return
            await self._speak(decision.reply)
        except asyncio.CancelledError:
            # A canceled inference does not invalidate the previous reply.
            raise
        except Exception as exc:
            if task_id != self.current_task_id:
                return
            logger.exception("Interview turn failed")
            if self.record:
                self.record.extraction_status = "pending"
            self.flow.stage = Stage.CLOSED
            self.flow.outcome = "incomplete"
            await self._close("incomplete", error=type(exc).__name__)
            await self._stop_pipeline()

    async def _stop_pipeline(self) -> None:
        if self.runner_task is None or self.pipeline_stop_requested:
            return
        self.pipeline_stop_requested = True
        await self.runner_task.stop_when_done()

    def _instruction(self, stage: Stage) -> str:
        if stage == Stage.CONSENT:
            return (
                "Classify clear consent, refusal, stop, or uncertainty. A yes advances to age "
                "eligibility. A refusal or stop ends immediately. For unclear consent ask one "
                "clear clarification."
            )
        if stage == Stage.AGE:
            return (
                "Classify whether the participant explicitly confirms being at least 18, is "
                "under 18, wants to stop, or is unclear. Only explicit adult confirmation "
                "advances to the first interview question."
            )
        if stage == Stage.OPENING:
            return (
                "Classify answer, correction, skip, stop or uncertainty. For an answer, ask "
                "one short follow-up about the experiences or information that shaped this view."
            )
        if stage == Stage.FOLLOW_UP:
            return (
                "Classify answer, correction, skip, stop or uncertainty. Then ask whether the "
                "participant would like to add anything else."
            )
        if stage == Stage.FINAL_QUESTION:
            return "Classify answer, correction, skip, stop or uncertainty, then close warmly."
        return "Close warmly."

    async def _close(
        self,
        outcome: str,
        error: str | None = None,
        *,
        closing_tts_text: str = "",
    ) -> None:
        if self.record and self.record.ended_at:
            return
        if isinstance(self.luna, LunaInterviewer) and outcome != "withdrawn":
            await self.luna.finish_usage()
        if self.record is None:
            self.pending_gate_turns.clear()
            self.history.clear()
            self.record = CallRecord(self.output_dir)
            self.record.usage.extend(
                self.usage_estimates(extra_tts_characters=len(closing_tts_text))
            )
            self.record.finish(
                outcome,
                consent=self.flow.consent_confirmed,
                adult_confirmed=self.flow.adult_confirmed,
            )
            return
        if error:
            logger.warning("Closing call after provider or model failure: %s", error)
        if outcome == "completed":
            try:
                payload = [
                    {
                        "turn_id": turn.turn_id,
                        "corrects_turn_id": turn.corrects_turn_id or "",
                        "question_id": turn.question_id or "",
                        "speaker": turn.speaker,
                        "text": turn.text,
                    }
                    for turn in self.record.turns
                ]
                extraction = await asyncio.wait_for(
                    self.luna.extract(
                        payload,
                        answers=self.flow.answers,
                        answer_status=self.flow.answer_status,
                    ),
                    timeout=8.0,
                )
                self.record.findings = [finding.model_dump() for finding in extraction.findings]
                self.record.extraction_status = "complete"
            except Exception:
                logger.exception("Post-call extraction failed")
                self.record.extraction_status = "failed"
                # Preserve verbatim answers when optional theme generation is unavailable.
                fallback = LunaInterviewer._normalize_extraction(
                    Extraction(findings=[]), payload, self.flow.answers, self.flow.answer_status
                )
                if fallback.findings:
                    self.record.findings = [item.model_dump() for item in fallback.findings]
                    self.record.extraction_status = "answers_only"
        self.record.usage.extend(self.usage_estimates(extra_tts_characters=len(closing_tts_text)))
        self.record.finish(
            outcome,
            consent=self.flow.consent_confirmed,
            adult_confirmed=self.flow.adult_confirmed,
            skipped_question_ids=tuple(
                question for question, status in self.flow.answer_status.items()
                if status == "skipped"
            ),
        )
        if outcome in {"declined", "ineligible", "unconfirmed", "withdrawn"}:
            self.pending_gate_turns.clear()
            self.history.clear()

    async def handle_tts_error(self) -> None:
        logger.error("Text-to-speech processor reported an error")
        terminal_outcome = self.flow.outcome if self.flow.stage == Stage.CLOSED else None
        if terminal_outcome is None:
            self.flow.stage = Stage.CLOSED
            self.flow.outcome = "incomplete"
        if self.pending_agent_turn is not None:
            self.pending_agent_turn.delivery = "unknown"
            if self.active_turn_metric is not None:
                self.active_turn_metric["failure"] = "tts"
        self.agent_tts_active = False
        self.agent_was_interrupted = False
        self.pending_agent_text = None
        self.pending_agent_turn = None
        self.pending_agent_kind = None
        if self.pending_tts_stopped is not None:
            self.pending_tts_stopped.set()
        if terminal_outcome is None:
            await self._close("incomplete", error="tts")
        await self._stop_pipeline()

    async def _speak(self, text: str) -> None:
        if self.on_agent_turn is not None:
            self.on_agent_turn(text)
        if self.playback and await self.playback.replay(text):
            logger.info("Timing prompt cache hit")
            return
        await self.push_frame(
            TTSSpeakFrame(text, append_to_context=False), FrameDirection.DOWNSTREAM
        )
        self.tts_submitted_characters += len(text)

    def usage_estimates(self, *, extra_tts_characters: int = 0) -> list[dict[str, Any]]:
        usage = list(self.luna.drain_usage())
        tts_characters = self.tts_submitted_characters + extra_tts_characters
        tts_model = os.getenv("ELEVENLABS_MODEL", "eleven_v4_turbo")
        tts_rate = ELEVENLABS_TTS_PRICE_PER_1000_CHARACTERS.get(tts_model)
        usage.append(
            {
                "provider": "elevenlabs",
                "model": tts_model,
                "unit": "characters_submitted",
                "quantity": tts_characters,
                "currency": "USD",
                "cost": round(tts_characters * tts_rate / 1000, 6)
                if tts_rate is not None
                else None,
                "rate_per_1000_characters": tts_rate,
                "basis": (
                    "public_list_price_estimate"
                    if tts_rate is not None
                    else "no_price_configured_for_model"
                ),
                "pricing_source": ELEVENLABS_PRICING_URL,
            }
        )
        audio_seconds = max(0.0, time.monotonic() - self.session_started)
        usage.append(estimate_stt_usage(audio_seconds))
        return usage

    def observe_audio(self) -> None:
        now = time.monotonic()
        if self.active_turn_metric is not None and self.pending_tts_start is not None:
            self.active_turn_metric["stage_offsets_ms"]["tts_first_audio_ms"] = round(
                (now - self.pending_tts_start) * 1000
            )
            logger.info("Timing first_audio %.3f", now)
            self.pending_tts_start = None
        if self.pending_response_start is None or self.active_turn_metric is None:
            return
        if self.active_turn_metric["response_ms"] is None:
            self.active_turn_metric["response_ms"] = round(
                (now - self.pending_response_start) * 1000
            )
            self.pending_response_start = None

    def observe_interruption(self) -> None:
        if self.interruption_started is None:
            return
        if self.active_turn_metric is not None:
            self.active_turn_metric["interruption_stop_ms"] = round(
                (time.monotonic() - self.interruption_started) * 1000
            )
        self.interruption_started = None

    def observe_tts_stopped(self) -> None:
        if self.agent_tts_active:
            if not self.agent_was_interrupted:
                if self.pending_agent_kind == "consent":
                    self.flow.mark_consent_disclosure_delivered()
                if self.pending_agent_kind in {"consent", "gate"}:
                    self._finish_pending_gate_turn(time.monotonic())
                    if self.pending_gate_turns:
                        self.pending_gate_turns[-1].delivery = "complete"
                if self.pending_agent_turn is not None:
                    self.pending_agent_turn.delivery = "complete"
                    if self.record is not None:
                        self.pending_agent_turn.end_ms = self.record.offset_ms()
                if self.pending_agent_text:
                    if self.pending_agent_turn is not None:
                        question_id = self.pending_agent_turn.question_id
                    elif self.pending_agent_kind in {"consent", "gate"} and self.pending_gate_turns:
                        question_id = self.pending_gate_turns[-1].question_id
                    else:
                        question_id = None
                    self.history.append(
                        {
                            "speaker": "agent",
                            "question_id": question_id or "unknown",
                            "text": self.pending_agent_text,
                        }
                    )
            if self.pending_agent_kind == "interview" and self.record is not None:
                self.record.checkpoint()
            self.agent_tts_active = False
            self.agent_was_interrupted = False
            self.pending_agent_text = None
            self.pending_agent_turn = None
            self.pending_agent_kind = None
            if self.pending_tts_stopped is not None:
                self.pending_tts_stopped.set()

    def _finish_pending_gate_turn(self, ended_at: float) -> None:
        if not self.pending_gate_turns:
            return
        pending = self.pending_gate_turns[-1]
        if pending.speaker == "agent":
            pending.end_monotonic = max(pending.start_monotonic, ended_at)


# Only complete outgoing fixed prompts, scoped to this process and voice.
_PROMPTS: dict[tuple, tuple] = {}


class LatencyTap(FrameProcessor):
    def __init__(self, controller: InterviewController) -> None:
        super().__init__()
        self.controller = controller
        controller.playback = self
        self.key = None
        self.parts = []

    @staticmethod
    def cached(text):
        return _PROMPTS.get(
            (os.getenv("ELEVENLABS_MODEL"), os.getenv("ELEVENLABS_VOICE_ID"), "ln", text)
        )

    async def replay(self, text):
        self.parts = []
        self.key = None
        if self.controller.pending_agent_kind not in {"interview", "gate", "consent", "closing"}:
            return False
        # Research probes may echo personal details. Keep them out of the shared cache.
        if self.controller.pending_agent_kind == "interview" and self.controller.question_id in {
            "influences",
            "information_needs",
            "decision_source",
        }:
            return False
        key = (os.getenv("ELEVENLABS_MODEL"), os.getenv("ELEVENLABS_VOICE_ID"), "ln", text)
        parts = _PROMPTS.get(key)
        if not parts:
            self.key = key
            return False
        metric = getattr(self.controller, "active_turn_metric", None)
        if metric is not None:
            metric["response_kind"] = "prompt_cache"
        self.controller.observe_audio()
        await self.push_frame(TTSStartedFrame())
        for data, rate, channels in parts:
            await self.push_frame(TTSAudioRawFrame(data, rate, channels))
        await self.push_frame(TTSStoppedFrame())
        return True

    async def process_frame(self, frame: Any, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, (InterruptionFrame, ErrorFrame)):
            self.key = None
            self.parts.clear()
        if isinstance(frame, TTSAudioRawFrame):
            self.controller.observe_audio()
            if self.key:
                self.parts.append((frame.audio, frame.sample_rate, frame.num_channels))
        if isinstance(frame, TTSStoppedFrame) and self.key:
            if self.parts and self.controller.agent_tts_active and len(_PROMPTS) < 32:
                _PROMPTS[self.key] = tuple(self.parts)
            self.key = None
            self.parts.clear()
        if isinstance(frame, ErrorFrame):
            await self.controller.handle_tts_error()
        await self.push_frame(frame, direction)


class _RetrySocket(AsyncWebSocketSession):  # type: ignore[misc]
    """Retry timed-out handshakes within the SDK's configured attempt budget."""

    def send(self, data):
        """Consume async send failures after a socket drop; the SDK replays audio on reconnect."""
        if self.ready_state != WS_STATES.OPEN:
            raise RuntimeError("WebSocket is not open")
        socket = self._ws
        if socket is None:
            raise RuntimeError("readyState is open but ws is not initialized")

        async def write():
            try:
                await socket.send(data)
            except Exception as error:
                logger.debug("Gladia send ended with socket (%s)", type(error).__name__)

        asyncio.create_task(write())

    def _handle_error(self, err):
        logger.warning(
            "Gladia handshake attempt %s failed (%s)", self._connection_attempt, type(err).__name__
        )
        if isinstance(err, TimeoutError):
            # Let the SDK retry, preserving this session URL and its acknowledgment buffer.
            err = ConnectionError("Transient Gladia handshake timeout")
        return super()._handle_error(err)

    def _emit_open(self):
        # Capture finalize acknowledgements for timing and forward other events.
        if self.onmessage and not getattr(self, "_ack_filter", False):
            original = self.onmessage

            def receive(event):
                try:
                    message = json.loads(event["data"])
                except (ValueError, TypeError):
                    return original(event)
                if isinstance(message, dict) and message.get("type") == "finalize":
                    logger.info(
                        "Timing finalize_ack %.3f finalized=%s",
                        time.monotonic(),
                        (message.get("data") or {}).get("finalized"),
                    )
                    return
                return original(event)

            self.onmessage = receive
            self._ack_filter = True
        super()._emit_open()
        socket = self._ws
        if socket:

            async def monitor():
                await socket.wait_closed()
                logger.info(
                    "Gladia socket closed code=%s reason=%s",
                    socket.close_code,
                    socket.close_reason,
                )

            self._monitor = asyncio.create_task(monitor())


class TimedVAD(VADProcessor):
    """Observe decoded PCM before Silero. Keep only boundary timestamps."""

    last_signal = None

    async def process_frame(self, frame, direction):
        if isinstance(frame, InputAudioRawFrame):
            now = time.monotonic()
            if max(map(abs, array("h", frame.audio)), default=0) > 700:
                if self.last_signal is None:
                    logger.info("Timing decoded_start %.3f", now)
                self.last_signal = now
            elif self.last_signal is not None and now - self.last_signal >= 0.15:
                logger.info("Timing decoded_end %.3f", self.last_signal)
                self.last_signal = None
        await super().process_frame(frame, direction)


class _RetryElevenLabsHandshake:
    """Retry before any audio is sent, preserving Pipecat's connection checks."""

    async def _websocket_connect(self, uri: str, **kwargs):
        for attempt in range(3):
            try:
                return await super()._websocket_connect(uri, **kwargs)
            except ssl.SSLCertVerificationError:
                raise
            except (ssl.SSLError, ConnectionResetError, TimeoutError):
                if attempt == 2:
                    raise
                await asyncio.sleep(0.1 * (attempt + 1))


class ResilientDialogueTTSService(_RetryElevenLabsHandshake, ElevenLabsDialogueTTSService):
    """Use the same bounded handshake recovery for dialogue synthesis."""


class MultilingualScribeLiveSTTService(_RetryElevenLabsHandshake, ElevenLabsRealtimeSTTService):
    """Pipecat ElevenLabs STT with Scribe v3 Live's mid-turn language switching."""

    async def _websocket_connect(self, uri: str, **kwargs):
        # Detect half-open connections sooner. Pipecat owns the reconnect loop.
        kwargs.setdefault("ping_interval", 3)
        kwargs.setdefault("ping_timeout", 3)
        uri = append_scribe_live_options(uri)
        return await super()._websocket_connect(uri, **kwargs)


class LiveRecognition(GladiaSTTService):
    def __init__(self, *, api_key: str, **kwargs):
        super().__init__(api_key=api_key, **kwargs)
        self._sdk_api_key = api_key
        self._sdk_session = None
        self._sdk_connected = asyncio.Event()
        self._sdk_connection_error: Exception | None = None
        self._sdk_stopping = False
        self._sdk_terminal_code = None
        self._pending_finalize = False
        self._final_ids: set[str] = set()

    async def _connect(self):
        max_start_attempts = 3
        for attempt in range(max_start_attempts):
            self._sdk_connected.clear()
            self._sdk_stopping = False
            self._sdk_terminal_code = None
            self._sdk_connection_error = None
            try:
                await self._start_sdk()
                self._create_keepalive_task()
                return
            except RuntimeError:
                transient = self._sdk_terminal_code == 3008 or (
                    self._sdk_terminal_code in (None, 1006)
                    and isinstance(self._sdk_connection_error, (TimeoutError, GladiaTimeout))
                )
                error = self._sdk_connection_error
                if self._sdk_terminal_code == 4429 or getattr(error, "status", None) == 429:
                    if attempt + 1 >= max_start_attempts:
                        raise
                    headers = getattr(error, "response_headers", None) or {}
                    value = next((v for k, v in headers.items() if k.lower() == "retry-after"), "0")
                    # Leave room for three 16s attempts within the media deadline.
                    if not str(value).isdigit() or int(value) > 3:
                        raise
                    delay = max(1.5 * (attempt + 1), int(value))
                    logger.warning("Gladia rate limited, retrying after %.1fs", delay)
                    await asyncio.sleep(delay)
                    continue
                if attempt + 1 >= max_start_attempts or not transient:
                    raise
                delay = 0.3 * (attempt + 1)
                logger.warning(
                    "Gladia session creation transient failure, retry %s/%s in %.1fs",
                    attempt + 1,
                    max_start_attempts - 1,
                    delay,
                )
                await asyncio.sleep(delay)

    async def _start_sdk(self):
        endpoint = os.getenv("GLADIA_API_URL")
        if not endpoint:
            configured = os.getenv("GLADIA_URL", "https://eu.api.gladia.io/v2/live")
            parsed = urlsplit(configured)
            path = parsed.path.removesuffix("/v2/live").rstrip("/")
            endpoint = urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
        sdk = GladiaClient(
            api_key=self._sdk_api_key,
            api_url=endpoint,
            region=None,
            ws_retry=gladia_websocket_retry_options(),
            http_timeout=8,
            ws_timeout=4,
        ).live_v2_async()
        # Scope the transport override to this call. Never patch other providers.
        factory = sdk._ws_client
        factory.create_async_session = lambda url: _RetrySocket(
            url, factory._retry, factory._timeout
        )
        settings = self._prepare_settings()
        settings["sample_rate"] = self.sample_rate or 16000
        settings["messages_config"] = {
            "receive_partial_transcripts": True,
            "receive_final_transcripts": True,
        }
        if os.getenv("GLADIA_VOCABULARY", "1") == "1":
            settings["realtime_processing"] = {
                **(settings.get("realtime_processing") or {}),
                "custom_vocabulary": True,
                "custom_vocabulary_config": {
                    "vocabulary": [
                        "mangwele",
                        "lopitalo",
                        "monganga",
                        "bokono",
                        "lisalisi",
                        "mituna",
                        "nazali",
                        "ntina",
                        "ngai",
                        "mwana",
                        "kobanga",
                        "libota",
                        "motema",
                        "natyelaka",
                        "nabangaka",
                        "mangwɛlɛ",
                        "ntango",
                        "minganga",
                        "nakanisi",
                        "makanisi",
                        "bana",
                    ]
                },
            }
        request = LiveV2InitRequest.from_dict(settings)
        self._sdk_session = sdk.start_session(request)
        # The SDK has a sibling background task that awaits the same init request.
        # Consume its mirrored exception so a handled timeout cannot become an
        # unhandled-task warning after get_session_id() has already surfaced it.
        start_task = getattr(self._sdk_session, "_start_session_task", None)
        if start_task is not None:
            start_task.add_done_callback(self._consume_sdk_start_task)
        self._sdk_session.on("connecting", self._on_sdk_connecting)
        self._sdk_session.on("connected", self._on_sdk_connected)
        self._sdk_session.on("message", self._on_sdk_message)
        self._sdk_session.on("error", self._on_sdk_error)
        self._sdk_session.on("ended", self._on_sdk_ended)
        try:
            # The SDK starts HTTP initialization in a background task. Awaiting the
            # session ID retrieves startup failures instead of leaving task exceptions
            # unobserved while the pipeline waits for the WebSocket.
            await self._sdk_session.get_session_id()
            await asyncio.wait_for(self._sdk_connected.wait(), timeout=16)
            if self._sdk_terminal_code is not None:
                raise RuntimeError(f"Gladia startup failed ({self._sdk_terminal_code})")
        except asyncio.CancelledError:
            await self._disconnect()
            raise
        except Exception as exc:
            if self._sdk_connection_error is None:
                self._sdk_connection_error = exc
            if self._sdk_terminal_code is None:
                status = getattr(exc, "status", None)
                self._sdk_terminal_code = (
                    4429
                    if status == 429
                    else 1006
                    if isinstance(exc, (TimeoutError, GladiaTimeout))
                    else 1008
                )
            await self._disconnect()
            raise RuntimeError("Gladia SDK could not connect") from self._sdk_connection_error
        await self._call_event_handler("on_connected")

    def _is_keepalive_ready(self) -> bool:
        return self._sdk_session is not None and self._sdk_session.status == "connected"

    @staticmethod
    def _consume_sdk_start_task(task):
        if task.cancelled():
            return
        try:
            error = task.exception()
        except asyncio.CancelledError:
            return
        if error is not None:
            logger.debug("Gladia SDK startup task ended (%s)", type(error).__name__)

    def _on_sdk_connecting(self, event):
        self._sdk_connected.clear()
        logger.info("Gladia SDK websocket connection attempt %s", event.attempt)

    def _on_sdk_connected(self, event):
        logger.info("Gladia SDK websocket connected on attempt %s", event.attempt)
        self._sdk_connected.set()
        if self._pending_finalize and not self._sdk_stopping:
            asyncio.create_task(self._flush_pending_finalize())

    async def _flush_pending_finalize(self):
        if not self._pending_finalize or self._sdk_stopping:
            return
        self._pending_finalize = False
        await self._send_finalize()

    def _on_sdk_error(self, error: Exception):
        self._sdk_connection_error = error
        logger.warning(
            "Gladia SDK attempt failed: %s status=%s",
            type(error).__name__,
            getattr(error, "status", None),
        )

    def _on_sdk_ended(self, ended):
        logger.warning("Gladia SDK live session ended with code %s", ended.code)
        if self._sdk_stopping or self._sdk_terminal_code is not None:
            return
        self._sdk_terminal_code = ended.code
        if not self._sdk_connected.is_set():
            self._sdk_connected.set()
            return
        if ended.code != 1000:
            asyncio.create_task(
                self.push_error(
                    error_msg=f"Gladia SDK session ended ({ended.code})",
                    force_treat_as_permanent=True,
                )
            )

    async def _on_sdk_message(self, message):
        if message.type != "transcript":
            return
        utterance = message.data.utterance
        transcript = utterance.text
        language = utterance.language
        if message.data.is_final:
            if message.data.id in self._final_ids:
                return
            self._final_ids.add(message.data.id)
            logger.info("Timing transcript_final %.3f", time.monotonic())
            await self.emit_stt_usage_metrics()
            words = None
            if self._settings.diarization:
                words = [
                    (word.word.strip(), getattr(word, "speaker", None))
                    for word in utterance.words or []
                ]
            runs = self._diarized_runs(transcript, words)
            await self._push_transcription_runs(runs, language=language, result=message.to_dict())
            await self._handle_transcription(
                transcript=transcript, is_final=True, language=language
            )
        else:
            await self.push_frame(
                InterimTranscriptionFrame(
                    transcript, self._user_id, utc_now(), language, result=message.to_dict()
                )
            )

    async def run_stt(self, audio: bytes):
        if self._sdk_session is not None:
            # The SDK retains the chunk before scheduling the socket write.
            # During reconnect it can briefly report OPEN with no socket.
            try:
                self._sdk_session.send_audio(audio)
            except RuntimeError as exc:
                if str(exc) != "readyState is open but ws is not initialized":
                    raise
                logger.warning("SDK retained audio while replacing its socket")
        yield None

    async def _send_finalize(self):
        if os.getenv("GLADIA_FINALIZE", "1") != "1" or self._sdk_stopping:
            return
        session = self._sdk_session
        if session is None:
            return
        socket = session._ws
        if session.status != "connected" or socket is None or socket._ws is None:
            self._pending_finalize = True
            logger.info("Gladia finalize queued until socket reconnects")
            return
        # The SDK replays unacknowledged audio before emitting connected. Sending
        # finalize from that event preserves the end-of-turn boundary after a drop.
        try:
            socket.send('{"type":"finalize"}')
            self._pending_finalize = False
            logger.info("Timing finalize_sent %.3f", time.monotonic())
        except RuntimeError:
            self._pending_finalize = True
            logger.info("Gladia finalize queued until socket reconnects")

    async def _send_keepalive(self, _silence: bytes):
        session = self._sdk_session
        if session is None or session.status != "connected":
            return
        socket = session._ws
        if socket and socket._ws:
            try:
                socket.send('{"type":"keep_alive"}')
            except RuntimeError:
                logger.warning("Gladia keepalive skipped during reconnect")

    async def _send_stop_recording(self):
        if self._sdk_session is not None:
            self._sdk_session.stop_recording()

    async def _disconnect(self):
        await self._cancel_keepalive_task()
        self._sdk_stopping = True
        self._pending_finalize = False
        if self._sdk_session is not None:
            self._sdk_session.end_session()
            self._sdk_session = None
        await self._call_event_handler("on_disconnected")


def trace_sender(sender):
    """Log voiced packet boundaries on the same monotonic clock as the local peer."""
    encode = sender._next_encoded_frame
    last = None

    async def timed(*args, **kwargs):
        nonlocal last
        packet = await encode(*args, **kwargs)
        now = time.monotonic()
        if packet and packet.audio_level is not None and packet.audio_level > -50:
            if last is None:
                logger.info("Timing encoded_start %.3f", now)
            last = now
        elif last is not None and now - last > 0.6:
            logger.info("Timing encoded_end %.3f", last)
            last = None
        return packet

    sender._next_encoded_frame = timed


async def bot(runner_args: RunnerArguments) -> None:
    load_dotenv()
    if not isinstance(runner_args, SmallWebRTCRunnerArguments):
        raise RuntimeError("This assignment supports local SmallWebRTC only.")
    required = required_environment_variables()
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing .env values: {', '.join(missing)}")

    # Local WebRTC only. Leave remote playback and benchmark clocks untouched.
    for receiver in runner_args.webrtc_connection.pc.getReceivers():
        if getattr(receiver.track, "kind", None) == "audio":
            jitter = getattr(receiver, "_RTCRtpReceiver__jitter_buffer", None)
            if getattr(jitter, "_keep", None) == 3:
                jitter._keep = 0
    for sender in runner_args.webrtc_connection.pc.getSenders():
        if getattr(sender, "kind", None) == "audio" and hasattr(sender, "_next_encoded_frame"):
            trace_sender(sender)
    from .echo import EchoGuard, PlaybackReference

    playback = PlaybackReference()
    transport = SmallWebRTCTransport(
        webrtc_connection=runner_args.webrtc_connection,
        params=TransportParams(
            audio_in_filter=EchoGuard(playback),
            audio_out_filter=playback,
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_10ms_chunks=1,
        ),
    )
    await run_interview(transport)


def interview_vad():
    return SileroVADAnalyzer(
        params=VADParams(
            start_secs=0.032,
            stop_secs=0.256 if configured_stt_provider() == "elevenlabs" else TURN_SILENCE_SECONDS,
            min_volume=0.38,
            confidence=0.65,
        )
    )


def recognition_languages():
    if os.getenv("GLADIA_LINGALA_ONLY") == "1":
        return LanguageConfig(languages=["ln"], code_switching=False)
    return LanguageConfig(languages=["ln", "fr"], code_switching=True)


def build_stt_service():
    """Build the selected live STT with provider-specific low-latency settings."""
    if configured_stt_provider() == "elevenlabs":
        return MultilingualScribeLiveSTTService(
            api_key=os.environ["ELEVENLABS_API_KEY"],
            sample_rate=16000,
            should_interrupt=False,
            commit_strategy=CommitStrategy.TURN_PREDICTION,
            settings=ElevenLabsRealtimeSTTService.Settings(
                model=configured_stt_model(),
                secondary_languages=["fra"],
                keyterms=elevenlabs_keyterms(),
                # Keep provider commits separate from the controller's pause window.
                vad_silence_threshold_secs=0.45,
                end_of_turn_threshold=0.9,
                min_speech_duration_ms=100,
            ),
        )
    return LiveRecognition(
        api_key=os.environ["GLADIA_API_KEY"],
        url=os.getenv("GLADIA_URL", "https://eu.api.gladia.io/v2/live"),
        sample_rate=16000,
        channels=1,
        should_interrupt=False,
        settings=GladiaSTTService.Settings(
            model=configured_stt_model(),
            language_config=recognition_languages(),
            enable_vad=False,
            endpointing=TURN_SILENCE_SECONDS,
        ),
    )


async def run_interview(transport, *, on_stage=None, on_agent_turn=None):
    """Run the same interview with WebRTC or the local PCM verification transport."""
    vad = TimedVAD(vad_analyzer=interview_vad())
    stt = build_stt_service()
    luna = LunaInterviewer(
        api_key=os.environ["OPENAI_API_KEY"],
        model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
    )
    controller = InterviewController(
        luna,
        Path(os.getenv("OUTPUT_DIR", "output")),
        on_agent_turn=on_agent_turn,
    )
    tts = ResilientDialogueTTSService(
        api_key=os.environ["ELEVENLABS_API_KEY"],
        # Pipecat expires an idle audio context after 3s by default. Allow
        # cold synthesis to finish without replaying a consent disclosure.
        stop_frame_timeout_s=7.0,
        settings=ElevenLabsDialogueTTSService.Settings(
            model=os.getenv("ELEVENLABS_MODEL", "eleven_v4_turbo"),
            voice=os.environ["ELEVENLABS_VOICE_ID"],
            language="ln",
        ),
    )
    if on_stage is not None:
        # In-process synthetic caller observes the question stage only.
        on_stage(lambda: controller.flow.stage.value)
    controller.flush_output = lambda: flush_playback(transport)
    pipeline = Pipeline(
        [
            transport.input(),
            vad,
            stt,
            controller,
            tts,
            LatencyTap(controller),
            transport.output(),
        ]
    )
    task = PipelineTask(
        pipeline,
        setup_timeout_secs=60,
        idle_timeout_secs=60,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )
    controller.runner_task = task
    controller.media_ready = asyncio.Event()

    media_connected = asyncio.Event()
    recognition_connected = asyncio.Event()

    @stt.event_handler("on_connected")
    async def recognition_ready(service):
        recognition_connected.set()
        if media_connected.is_set():
            controller.media_ready.set()

    @transport.event_handler("on_client_connected")
    async def connected(transport, client):
        media_connected.set()
        if recognition_connected.is_set():
            controller.media_ready.set()

    @task.event_handler("on_pipeline_error")
    async def failed(worker, frame):
        if not controller.pipeline_stop_requested:
            await worker.cancel()

    @transport.event_handler("on_client_disconnected")
    async def disconnected(transport, client):
        if not controller.pipeline_stop_requested:
            await task.cancel()

    try:
        await PipelineRunner().run(task)
    finally:
        controller.cancel_quiet()
        controller.cancel_barge_confirmation()
        controller.cancel_preview()
        if controller.turn_task and not controller.turn_task.done():
            controller.turn_task.cancel()
            await asyncio.gather(controller.turn_task, return_exceptions=True)
        if not controller.record or not controller.record.ended_at:
            await controller._close("incomplete")
        await luna.client.close()


if __name__ == "__main__":
    main()
