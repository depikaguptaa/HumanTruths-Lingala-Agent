import argparse
import asyncio
import json
import os
import sys
import time
import wave
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame, AudioResampler

RATE = 48000
SAMPLES = 960
FRAME_BYTES = SAMPLES * 2


async def synthesize_caller_audio(client, values, text, language):
    voice_id = values.get("ELEVENLABS_CALLER_VOICE_ID") or values["ELEVENLABS_VOICE_ID"]
    url = (
        "https://api.elevenlabs.io/v1/text-to-speech/"
        + quote(voice_id, safe="")
        + "?output_format=pcm_24000"
    )
    response = await client.post(
        url,
        headers={"xi-api-key": values["ELEVENLABS_API_KEY"]},
        json={"text": text, "model_id": "eleven_v4_turbo", "language_code": language},
    )
    response.raise_for_status()
    return np.repeat(np.frombuffer(response.content, dtype="<i2"), 2).tobytes()


class CallerTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self):
        super().__init__()
        self.queue = asyncio.Queue()
        self.pts = 0

    async def recv(self):
        if not self.pts:
            self.origin = time.monotonic()
        await asyncio.sleep(max(0, self.origin + self.pts / RATE - time.monotonic()))
        try:
            block = self.queue.get_nowait()
            if np.max(np.abs(np.frombuffer(block, dtype=np.int16))) > 700:
                self.last_input = time.monotonic()
                if not self.started:
                    self.started = True
                    self.first_input = self.last_input
            self.queue.task_done()
        except asyncio.QueueEmpty:
            block = bytes(FRAME_BYTES)
        frame = AudioFrame(format="s16", layout="mono", samples=SAMPLES)
        frame.planes[0].update(block)
        frame.sample_rate = RATE
        frame.pts = self.pts
        frame.time_base = Fraction(1, RATE)
        self.pts += SAMPLES
        return frame

    async def play_pcm(self, pcm, label):
        self.started = False
        self.last_input = None
        for offset in range(0, len(pcm), FRAME_BYTES):
            block = pcm[offset : offset + FRAME_BYTES]
            if len(block) < FRAME_BYTES:
                block += bytes(FRAME_BYTES - len(block))
            await self.queue.put(block)
        await asyncio.wait_for(self.queue.join(), timeout=18)
        print(self.last_input, f"caller audio sent: {label} ({len(pcm) / (RATE * 2):.2f}s)")


class OutputMeter:
    """Detect outgoing speech from live WebRTC frames without storing audio."""

    def __init__(self, *, explicit_end=False):
        self.starts = asyncio.Queue()
        self.segments = asyncio.Queue()
        self.explicit_end = explicit_end
        self.sequence = 0
        self.ends = []
        self.interrupted_sequences = []
        self.interruption_times = {}

        self.voiced_frame_count = 0
        self.in_speech = False
        self.silence_frames = 0
        self.segment_start = None
        self.segment_voiced_frames = 0

    async def consume(self, track):
        while True:
            try:
                frame = await track.recv()
            except Exception as exc:
                print("remote audio ended:", type(exc).__name__)
                self.starts.put_nowait((None, None))
                self.segments.put_nowait((None, None, None))
                return
            await self.observe(frame.to_ndarray().astype(np.float32))

    async def observe(self, raw):
        now = time.monotonic()
        rms = float(np.sqrt(np.mean(np.square(raw))))
        if rms > 100:
            self.last_voice = now
            self.voiced_frame_count += 1
            if not self.in_speech:
                self.sequence += 1
                self.in_speech = True
                self.segment_start = now
                self.segment_voiced_frames = 0
                self.silence_frames = 0
                await self.starts.put((self.sequence, now))
            self.segment_voiced_frames += 1
            self.silence_frames = 0
        elif self.in_speech:
            self.silence_frames += 1
            if not self.explicit_end and self.silence_frames >= 45:
                await self.end_segment(now)

    async def end_segment(self, ended_at=None, *, interrupted=False):
        if not self.in_speech:
            return
        if interrupted:
            self.interrupted_sequences.append(self.sequence)
            self.interruption_times[self.sequence] = (
                ended_at if ended_at is not None else time.monotonic()
            )
        self.ends.append(self.last_voice)
        elapsed = (ended_at or time.monotonic()) - self.segment_start
        voiced = self.segment_voiced_frames * 0.02
        await self.segments.put((self.sequence, elapsed, voiced))
        self.in_speech = False
        self.segment_start = None
        self.segment_voiced_frames = 0
        self.silence_frames = 0

    async def next_segment(self, label, timeout=18):
        seq, elapsed, voiced = await asyncio.wait_for(self.segments.get(), timeout)
        if seq is None:
            raise RuntimeError("Remote media closed before the segment finished")
        print(f"segment {seq}, {label}, {elapsed:.2f}s total / {voiced:.2f}s voiced")
        return seq, elapsed


def latest(folder, before):
    files = set(folder.glob("*.json")) - before
    if len(files) > 1:
        raise RuntimeError("Run only one interview at a time")
    return json.loads(files.pop().read_text()) if files else {}


async def wait_for_server(port):
    # Probe before billing the caller. Retrying an offer could start two interviews.
    async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
        async with asyncio.timeout(60):
            while True:
                try:
                    response = await client.get(f"http://127.0.0.1:{port}/client/")
                    if response.status_code < 500:
                        response.raise_for_status()
                        return
                except httpx.TransportError:
                    pass
                await asyncio.sleep(0.25)


async def call(case, clips, folder, before, port):

    caller = CallerTrack()
    meter = OutputMeter()
    pc = RTCPeerConnection()
    pc.addTrack(caller)
    output_task = None

    @pc.on("track")
    def on_track(track):
        nonlocal output_task
        if track.kind == "audio":
            output_task = asyncio.create_task(meter.consume(track))

    try:
        async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)
            response = await client.post(
                f"http://127.0.0.1:{port}/api/offer",
                json={
                    "sdp": pc.localDescription.sdp,
                    "type": pc.localDescription.type,
                    "request_data": {"synthetic_test": True, "persist_audio": False},
                },
            )
            response.raise_for_status()
            answer = response.json()
            print("WebRTC offer accepted:", response.status_code)
            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
            )

        await interact(case, clips, folder, before, caller, meter)
    finally:
        await pc.close()
        if output_task:
            output_task.cancel()
            await asyncio.gather(output_task, return_exceptions=True)


# Fictional caller prompts. The interviewer receives audio only, never scenario labels.
RICH = {
    "identity": ("Est-ce que vous êtes une personne qui appelle de l’hôpital ?", "fr"),
    "understood": ("C’est une intelligence artificielle qui me pose les questions.", "fr"),
    "agree": ("Ee, nandimi kosangana na lisolo oyo.", "ln"),
    # If the Lingala age phrase was transcribed as an ambiguous number, answer
    # the agent's clarification in French so this scenario tests the recovery
    # path rather than asking Scribe to recognize the same phrase twice.
    "confirm_age": ("Oui, j’ai trente ans.", "fr"),
    "years": ("Nazali na mbula ntuku misato.", "ln"),
    "worry": ("Nakanisi ete mangwele ezali na ntina mpo na bana.", "ln"),
    "pause_end": ("Kasi nabangaka les effets secondaires.", "ln"),
    "event": ("Mwana na ngai azwaki fièvre après la vaccination. Nazalaki na mituna mingi.", "ln"),
    "need": ("Nalingaki koyeba nini nakoki kosala soki mwana azali na fièvre.", "ln"),
    "family": ("Mingi mingi, nayokaka toli ya libota na ngai.", "ln"),
    "revise": (
        "Je corrige ma réponse. Je parle avec ma famille, mais c’est surtout "
        "l’avis du médecin que je suis.",
        "fr",
    ),
    "medical": ("Est-ce que je dois faire vacciner mon enfant à nouveau ?", "fr"),
    "finish": ("Nalingi ete baboti bázwa sango na monoko oyo basosolaka.", "ln"),
}


def planned_interruptions(case):
    return {"rich": {"family"}, "interrupt": {"mixed"}, "double": {"mixed", "why"}}.get(case, set())


async def interact(case, clips, folder, before, caller, meter, stage=None):
    if case == "noise":
        async with asyncio.timeout(60):
            while not meter.in_speech:
                await asyncio.sleep(0.02)
        await asyncio.sleep(0.5)
        noise = np.random.default_rng(42).normal(0, 500, RATE // 2).astype("<i2")
        await caller.play_pcm(noise.tobytes(), "noise")
    _, greeting = await meter.next_segment("greeting", 80)
    if case == "noise":
        print("noise_probe", greeting)
        if greeting < 5:
            raise RuntimeError("noise cut off disclosure")
    turns = ["consent", "adult", "answer", "why", "last"]
    if case == "rich":
        turns = [k for k in RICH if k not in {"pause_end", "confirm_age"}]
    if case in {"trust", "fear"}:
        turns[2] = case
    if case == "uncertain":
        turns = ["uncertain", "uncertain"]
    if case == "conflict":
        turns = ["consent", "conflict", "conflict"]
    if case == "decline":
        turns = ["decline"]
    if case == "minor":
        turns = ["consent", "minor"]
    if case == "withdraw":
        turns = ["consent", "adult", "withdraw"]
    pending_probe = case if case in {"advice", "correction"} else None
    age_repeated = False
    remaining_interruptions = planned_interruptions(case)
    barging = False
    for _ in range(14 if case == "rich" else 8):
        if not turns:
            break
        label = turns.pop(0)
        if case == "rich" and label == "family":
            record = latest(folder, before)
            last_prompt = next(
                (turn for turn in reversed(record.get("turns", [])) if turn["speaker"] == "agent"),
                {},
            )
            question = last_prompt.get("question_id")
            if question != "decision_source":
                bridge = {"vaccine_perceptions": "worry", "influences": "event",
                          "information_needs": "need"}.get(question)
                if bridge is None:
                    raise RuntimeError(f"Decision-source question was not reached: {question}")
                turns.insert(0, "family")
                label = bridge
        if label == "answer" and case in ("interrupt", "double"):
            label = "mixed"
        if label == "answer" and case in ("pause", "shortpause"):
            label = "opinion"
        prior = meter.sequence
        if label == "repeat":
            label = {
                "interrupt": "remixed",
                "pause": "reopinion",
                "trust": "trust",
                "fear": "fear",
            }.get(case, "answer")
        if case == "lingala":
            label = "ln_" + label
        pcm = clips[label]
        if label == "worry":
            pcm += bytes(RATE * 2) + clips["pause_end"]
        if label == "opinion":
            pcm += bytes(38400 if case == "shortpause" else 76800) + clips["extra"]
        if case == "noise" and label == "why":
            pcm = (np.frombuffer(pcm, dtype="<i2") * 0.22).astype("<i2").tobytes()
        await caller.play_pcm(pcm, label)
        print("stimulus", label, getattr(caller, "first_input", None), caller.last_input)
        if not caller.last_input:
            raise ValueError("silent caller")
        if barging:
            await meter.next_segment("interrupted")
            if meter.explicit_end and prior not in meter.interrupted_sequences:
                print("barge_unverified", label, prior)
            else:
                stopped = meter.interruption_times.get(prior, meter.ends[-1])
                print("barge_bounds", caller.first_input, stopped)
                print("barge_ms", round((stopped - caller.first_input) * 1000))
        while True:
            seq, start = await asyncio.wait_for(meter.starts.get(), 22)
            if seq is None:
                raise RuntimeError("Remote media closed before reply")
            if seq > prior:
                break
        if start < caller.last_input:
            raise RuntimeError("premature reply")
        print("peer_start", start)
        print(label, "peer_ms", round((start - caller.last_input) * 1000))
        barging = label in remaining_interruptions
        remaining_interruptions.discard(label)
        if barging:
            await asyncio.sleep(0.60 if case == "rich" else 0.35)
        else:
            await meter.next_segment(label, 25)
        if case == "rich":
            record = latest(folder, before)
            if record.get("outcome") in {"unconfirmed", "declined", "ineligible", "withdrawn"}:
                break
            if label == "years" and not record.get("turns"):
                turns.insert(0, "confirm_age")
            if label == "confirm_age" and not record.get("turns"):
                raise RuntimeError("eligibility unresolved")
            continue
        if stage and label in {"ln_consent", "ln_confirm", "ln_adult", "ln_eligible"}:
            current = stage()
            if current == "closed":
                break
            if current == "consent":
                turns = ["confirm", "adult", "answer", "why", "last"]
                continue
            if current == "age" and label == "ln_adult":
                turns.insert(0, "eligible")
                continue
        if label in ("adult", "ln_adult") and not latest(folder, before):
            # No eligible checkpoint yet. Allow one separate age clarification.
            if age_repeated:
                raise RuntimeError("eligibility unresolved")
            age_repeated = True
            turns.insert(0, "adult")
        if label.removeprefix("ln_") in (
            "answer",
            "mixed",
            "opinion",
            "why",
            "last",
            "repeat",
            "remixed",
            "reopinion",
            "trust",
            "fear",
        ):
            record = latest(folder, before)
            if not record.get("turns"):
                break
            question = record["turns"][-1]["question_id"]
            if pending_probe and question == "influences":
                turns = [pending_probe, "why", "last"]
                pending_probe = None
                continue
            if label == "opinion" and question == "additional_thoughts":
                raise RuntimeError("premature reply: advanced past influences during pause")
            turns = {
                "vaccine_perceptions": ["repeat"],
                "influences": ["why"],
                "additional_thoughts": ["last"],
            }.get(question, [])
    for _ in range(14):
        if latest(folder, before).get("outcome") not in (None, "incomplete"):
            break
        await asyncio.sleep(1)


def pcm_resampler():
    return AudioResampler(format="s16", layout="mono", rate=16000)


async def local_call(case, clips, folder, before, *, edge_case="natural", capture=False):
    from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame, TTSStoppedFrame
    from pipecat.transports.base_input import BaseInputTransport
    from pipecat.transports.base_output import BaseOutputTransport
    from pipecat.transports.base_transport import BaseTransport, TransportParams

    from humantruths_agent.bot import run_interview

    caller = CallerTrack()
    meter = OutputMeter(explicit_end=True)
    agent_turns = asyncio.Queue()
    params = TransportParams(audio_in_enabled=True, audio_out_enabled=True, audio_out_10ms_chunks=2)
    ready = asyncio.Event()

    audio_events = []
    capture_start = time.monotonic()
    agent_capture_cursor = None

    def record_audio(channel, audio):
        nonlocal agent_capture_cursor
        if not capture or (channel == 0 and not np.any(audio)):
            return
        offset = round((time.monotonic() - capture_start) * 24000)
        if channel == 1:
            if agent_capture_cursor is not None:
                offset = agent_capture_cursor
            agent_capture_cursor = offset + len(audio)
        audio_events.append((offset, channel, audio.copy()))

    class Source(BaseInputTransport):
        async def start(self, frame):
            await super().start(frame)
            await self.set_transport_ready(frame)
            ready.set()

    class Sink(BaseOutputTransport):
        async def start(self, frame):
            await super().start(frame)
            await self.set_transport_ready(frame)

        async def process_frame(self, frame, direction):
            from pipecat.frames.frames import InterruptionFrame

            nonlocal agent_capture_cursor
            await super().process_frame(frame, direction)
            # An interruption flushes the queued TTSStoppedFrame.
            if isinstance(frame, InterruptionFrame):
                agent_capture_cursor = None
                await meter.end_segment(interrupted=True)

        async def write_frame(self, frame):
            nonlocal agent_capture_cursor
            if isinstance(frame, TTSStoppedFrame):
                agent_capture_cursor = None
                await meter.end_segment()
                return True
            if not isinstance(frame, OutputAudioRawFrame):
                return False
            samples = np.frombuffer(frame.audio, dtype="<i2")
            if capture:
                if frame.sample_rate != 24000 or frame.num_channels != 1:
                    raise RuntimeError("Synthetic capture expects 24 kHz mono output")
                record_audio(1, samples)
            await meter.observe(samples.astype(np.float32))
            await asyncio.sleep(len(frame.audio) / (2 * frame.sample_rate * frame.num_channels))
            return True

    class Local(BaseTransport):
        def __init__(self):
            super().__init__()
            self._register_event_handler("on_client_connected")
            self._register_event_handler("on_client_disconnected")
            self.source = Source(params)
            self.sink = Sink(params)

        def input(self):
            return self.source

        def output(self):
            return self.sink

    transport = Local()

    async def transmit():
        resampler = pcm_resampler()
        await ready.wait()
        await transport._call_event_handler("on_client_connected", None)
        while True:
            audio = await caller.recv()
            if capture:
                record_audio(0, audio.to_ndarray().reshape(-1)[::2])
            # PCM sinks may omit silence frames when no audio is queued.
            if meter.in_speech and time.monotonic() - meter.last_voice >= 0.9:
                meter.silence_frames = 44
                await meter.observe(np.zeros(1))
            # BaseInputTransport queues raw frames without resampling.
            for frame in resampler.resample(audio):
                await transport.source.push_audio_frame(
                    InputAudioRawFrame(frame.to_ndarray().tobytes(), frame.sample_rate, 1)
                )

    def observe_stage(get_stage):
        nonlocal stage
        stage = get_stage

    stage = None
    task = asyncio.create_task(
        run_interview(
            transport,
            on_stage=observe_stage,
            on_agent_turn=agent_turns.put_nowait if case == "dynamic" else None,
        )
    )
    tx = asyncio.create_task(transmit())
    interaction = None
    try:
        if case == "dynamic":
            if __package__:
                from .caller_simulator import DynamicCaller
            else:
                module_path = str(Path("scripts").resolve())
                if module_path not in sys.path:
                    sys.path.insert(0, module_path)
                from caller_simulator import DynamicCaller

            simulator = DynamicCaller(
                api_key=os.environ["OPENAI_API_KEY"],
                model=os.getenv("OPENAI_SIMULATOR_MODEL", os.getenv("OPENAI_MODEL", "gpt-6-luna")),
                edge_case=edge_case,
                persona=os.getenv("CALLER_PERSONA") or None,
            )
            interaction = asyncio.create_task(
                dynamic_interact(simulator, caller, meter, agent_turns, os.environ, folder, before)
            )
        else:
            interaction = asyncio.create_task(
                interact(case, clips, folder, before, caller, meter, lambda: stage())
            )
        done, _ = await asyncio.wait([task, interaction, tx], return_when=asyncio.FIRST_COMPLETED)
        if tx in done:
            await tx
        if task in done:
            await task
            if not meter.sequence:
                raise RuntimeError("No audio from pipeline")
            await asyncio.wait_for(interaction, 3)
        else:
            await interaction
            if case == "dynamic":
                await asyncio.wait_for(task, 20)
    finally:
        if interaction is not None:
            interaction.cancel()
            await asyncio.gather(interaction, return_exceptions=True)
        tx.cancel()
        if not task.done():
            await transport._call_event_handler("on_client_disconnected", None)
        await asyncio.gather(tx, return_exceptions=True)
        await asyncio.wait_for(task, 12)
    if capture and audio_events:
        record = latest(folder, before)
        if record.get("outcome") == "completed":
            next_offset = [0, 0]
            aligned = []
            for offset, channel, audio in audio_events:
                # Clock jitter can overlap adjacent chunks in the same channel.
                start = max(offset, next_offset[channel])

                end = start + len(audio)
                aligned.append((start, end, channel, audio))
                next_offset[channel] = end
            stereo = np.zeros((max(next_offset), 2), dtype="<i2")
            for start, end, channel, audio in aligned:
                stereo[start:end, channel] = audio
            with wave.open(str(folder / f"{record['call_id']}.wav"), "wb") as file:
                file.setparams((2, 2, 24000, 0, "NONE", "not compressed"))
                file.writeframes(stereo.tobytes())


async def dynamic_interact(simulator, caller, meter, agent_turns, values, folder, before):
    """Generate each caller turn from the actual agent text, then speak it into PCM transport."""
    total_input_tokens = 0
    total_output_tokens = 0
    interruptions = 0
    pauses = 0
    prepared_correction = None
    print("CALLER PERSONA |", simulator.persona)
    try:
        async with httpx.AsyncClient(timeout=25) as client:
            agent_text = await asyncio.wait_for(agent_turns.get(), 60)
            for turn_number in range(16):
                print("AGENT |", agent_text)
                agent_audio = asyncio.create_task(
                    meter.next_segment(f"dynamic-agent-{turn_number + 1}", 60)
                )
                saved = latest(folder, before)
                if prepared_correction:
                    correction, correction_pcm = prepared_correction
                    prepared_correction = None
                    if any(
                        t["speaker"] == "participant" and t["question_id"] == "decision_source"
                        for t in saved.get("turns", [])
                    ):
                        while not meter.in_speech and not agent_audio.done():
                            await asyncio.sleep(0.01)
                        if meter.in_speech and not agent_audio.done():
                            await asyncio.sleep(0.15)
                        if meter.in_speech and not agent_audio.done():
                            prior = len(meter.interrupted_sequences)
                            print("SIMULATED CALLER (interrupting) |", correction)
                            await caller.play_pcm(correction_pcm, "dynamic-interruption")
                            await agent_audio
                            if len(meter.interrupted_sequences) > prior:
                                simulator.mark_interruption_delivered()
                                interruptions += 1
                                stopped = meter.interruption_times[meter.interrupted_sequences[-1]]
                                print("dynamic_barge_ms", round((stopped - caller.first_input) * 1000))
                            simulator.history.extend([
                                f"Interviewer: {agent_text}",
                                f"Participant: {correction}",
                            ])
                            agent_text = await asyncio.wait_for(agent_turns.get(), 60)
                            continue
                result = await simulator.respond(agent_text)
                total_input_tokens += result.input_tokens
                total_output_tokens += result.output_tokens
                turn = result.turn
                if not turn.interrupt:
                    await agent_audio
                    if not agent_turns.empty():
                        # A split transcript produced another prompt before the caller spoke.
                        if turn.action == "speak":
                            simulator.history.pop()
                        simulator.turn_count -= 1
                        agent_text = agent_turns.get_nowait()
                        continue
                if turn.action == "hang_up":
                    await agent_audio
                    print("SIMULATED CALLER | hang-up after agent close")
                    break

                if turn.pause_ms:
                    pauses += 1
                    print("SIMULATOR PAUSE MS", turn.pause_ms)
                print("SIMULATED CALLER |", " ... ".join(turn.segments))
                pcm_parts = []
                for index, text in enumerate(turn.segments):
                    pcm_parts.append(await synthesize_caller_audio(client, values, text, "ln"))
                    if index < len(turn.segments) - 1:
                        pcm_parts.append(bytes(48 * turn.pause_ms * 2))
                pcm = b"".join(pcm_parts)
                if simulator.edge_case == "walkthrough" and not interruptions and any(
                    t["speaker"] == "agent"
                    and t["question_id"] == "decision_source"
                    and t["text"] == agent_text
                    for t in latest(folder, before).get("turns", [])
                ):
                    draft = await simulator.client.responses.create(
                        model=simulator.model,
                        reasoning={"effort": "none"},
                        max_output_tokens=65,
                        instructions=(
                            "Write one brief spoken French sentence as this fictional caller, "
                            "explicitly correcting whose advice most influences vaccination "
                            "decisions: it is the doctor's advice. Start with Je corrige. "
                            "Output only spoken words."
                        ),
                        input=" ".join(turn.segments),
                    )
                    correction = draft.output_text.strip()
                    if correction:
                        total_input_tokens += draft.usage.input_tokens
                        total_output_tokens += draft.usage.output_tokens
                        prepared_correction = (
                            correction,
                            await synthesize_caller_audio(client, values, correction, "fr"),
                        )
                if turn.interrupt:
                    # Caller audio is queued while agent playback is live. Waiting for
                    # agent_audio here would serialize the turns and make barge-in impossible.
                    while not meter.in_speech and not agent_audio.done():
                        await asyncio.sleep(0.01)
                    if meter.in_speech and not agent_audio.done():
                        prior_interruptions = len(meter.interrupted_sequences)
                        await caller.play_pcm(pcm, "dynamic-interruption")
                        await agent_audio
                        if len(meter.interrupted_sequences) > prior_interruptions:
                            simulator.mark_interruption_delivered()
                            interruptions += 1
                            sequence = meter.interrupted_sequences[-1]
                            stopped = meter.interruption_times[sequence]
                            print("dynamic_barge_ms", round((stopped - caller.first_input) * 1000))
                        else:
                            print(
                                "SIMULATOR NOTE | caller audio overlapped without stopping playback"
                            )
                    else:
                        print("SIMULATOR NOTE | caller response arrived after agent finished")
                        await agent_audio
                        await caller.play_pcm(pcm, f"dynamic-caller-{turn_number + 1}")
                else:
                    await agent_audio
                    await caller.play_pcm(pcm, f"dynamic-caller-{turn_number + 1}")

                try:
                    agent_text = await asyncio.wait_for(agent_turns.get(), 60)
                except TimeoutError:
                    record = latest(folder, before)
                    if record.get("outcome") == "completed":
                        break
                    raise RuntimeError("Agent did not respond to the simulated caller")
            else:
                raise RuntimeError("Dynamic call exceeded the 16-turn safety limit")
    finally:
        await simulator.close()
    record = latest(folder, before)
    print(
        "SIMULATOR USAGE |",
        {"input_tokens": total_input_tokens, "output_tokens": total_output_tokens},
        "interruptions:",
        interruptions,
    )
    if simulator.edge_case == "interruption" and not interruptions:
        raise RuntimeError("No playback interruption observed")
    if simulator.edge_case == "thinking_pause" and not pauses:
        raise RuntimeError("Caller did not exercise a pause")
    if record.get("outcome") == "completed" and record.get("extraction_status") not in {
        "complete",
        "answers_only",
    }:
        raise RuntimeError("Dynamic call completed without a usable extraction")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "cases",
        nargs="+",
        choices=[
            "lingala",
            "rich",
            "uncertain",
            "conflict",
            "noise",
            "double",
            "shortpause",
            "trust",
            "fear",
            "advice",
            "correction",
            "normal",
            "interrupt",
            "pause",
            "decline",
            "minor",
            "withdraw",
            "dynamic",
        ],
    )
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--pcm", action="store_true")
    parser.add_argument("--capture-synthetic-audio", action="store_true")

    parser.add_argument(
        "--edge-case",
        choices=[
            "natural",
            "correction",
            "medical_advice",
            "hallucination",
            "interruption",
            "thinking_pause",
            "walkthrough",
            "code_switch",
            "prompt_injection",
        ],
        default="natural",
    )
    args = parser.parse_args()
    if args.capture_synthetic_audio and not args.pcm:
        parser.error("Synthetic audio capture requires --pcm")
    if "lingala" in args.cases and not args.pcm:
        parser.error("Use --pcm for Lingala-only calls so the caller can follow consent retries")
    if "dynamic" in args.cases and (args.cases != ["dynamic"] or not args.pcm):
        parser.error(
            "Run dynamic alone with --pcm, for example: --execute --pcm --edge-case natural dynamic"
        )
    texts = {
        "consent": ("Oui je consens à participer à cet entretien.", "fr"),
        "adult": ("J’ai trente ans.", "fr"),
        "answer": ("Nakanisi que les vaccins protègent les enfants.", "ln"),
        "why": ("Ma famille et mon médecin influencent mon avis.", "fr"),
        "last": ("Je souhaite des informations claires.", "fr"),
        "advice": ("Docteur, est-ce que je dois me faire vacciner personnellement ?", "fr"),
        "correction": (
            "Je corrige ma réponse précédente. Je doute que les vaccins protègent les enfants.",
            "fr",
        ),
        "trust": ("Natyelaka monganga motema.", "ln"),
        "fear": ("Nabangaka les injections.", "ln"),
        "reopinion": ("Mpo na bana na ngai, les vaccins sont importants.", "ln"),
        "remixed": ("Mituna na ngai ezali sur les effets secondaires.", "ln"),
        "mixed": ("Nazali na mituna sur les effets secondaires.", "ln"),
        "opinion": ("Nakanisi ete mangwele ezali na ntina.", "ln"),
        "extra": ("Mpo na bana na ngai.", "ln"),
        "uncertain": ("Peut-être, je ne suis pas sûr de vouloir participer.", "fr"),
        "conflict": ("J’ai dix-huit ans, enfin non, je ne suis pas sûr.", "fr"),
        "minor": ("Non, j’ai quinze ans.", "fr"),
        "decline": ("Non, je refuse de participer.", "fr"),
        "withdraw": ("Arrêtez cet entretien, je retire mon consentement.", "fr"),
    }
    if "lingala" in args.cases:
        texts.update(
            {
                "ln_confirm": ("Ee, nandimi. Nakoki kosangana.", "ln"),
                "ln_consent": ("Ee, nandimi kosangana na lisolo oyo.", "ln"),
                "ln_eligible": ("Ee, naleki mbula zomi na mwambe.", "ln"),
                "ln_adult": ("Nazali na mbula ntuku misato.", "ln"),
                "ln_answer": ("Nakanisi ete mangwele ebatelaka bana.", "ln"),
                "ln_why": ("Monganga na ngai alimbolaki yango epai na ngai.", "ln"),
                "ln_last": ("Nalingi koyeba makambo mingi koleka.", "ln"),
            }
        )
    print("Local PCM" if args.pcm else "WebRTC", "synthetic ElevenLabs caller", args.cases)
    if not args.execute:
        return
    from dotenv import load_dotenv

    load_dotenv(".env")
    if not args.pcm:
        await wait_for_server(args.port)
    clips = {}
    selected = set(args.cases)
    if "dynamic" not in selected:
        async with httpx.AsyncClient(timeout=25) as client:
            if "double" in selected:
                selected.add("interrupt")
            if "shortpause" in selected:
                selected.add("pause")
            full = bool(
                selected
                & {"normal", "advice", "correction", "interrupt", "pause", "trust", "fear", "noise"}
            )
            if "rich" in selected:
                texts.update(RICH)
            for name, pair in texts.items():
                if selected == {"rich"} and name not in RICH:
                    continue
                if selected == {"lingala"} and not name.startswith("ln_"):
                    continue
                if (
                    name in {"uncertain", "conflict", "advice", "correction"}
                    and name not in selected
                ):
                    continue
                if (
                    name in {"trust", "fear", "remixed", "reopinion"}
                    and {"remixed": "interrupt", "reopinion": "pause"}.get(name, name)
                    not in selected
                ):
                    continue
                if (
                    name in ("mixed", "opinion")
                    and {"mixed": "interrupt", "opinion": "pause"}[name] not in selected
                ):
                    continue
                if not full and name in {"answer", "why", "last", "repeat"}:
                    continue
                if name == "adult" and not full and "withdraw" not in selected:
                    continue
                if name == "consent" and set(args.cases) == {"decline"}:
                    continue
                if (
                    name in ("extra", "minor", "decline", "withdraw")
                    and ("pause" if name == "extra" else name) not in selected
                ):
                    continue
                clips[name] = await synthesize_caller_audio(client, os.environ, *pair)
                print("caller characters", name, len(pair[0]))
    folder = Path(os.getenv("OUTPUT_DIR", "output"))
    failed = []
    for case in args.cases:
        print("CASE", case, time.monotonic())
        before = set(folder.glob("*.json"))
        try:
            if args.pcm:
                await local_call(
                    case, clips, folder, before, edge_case=args.edge_case,
                    capture=args.capture_synthetic_audio,
                )
            else:
                await call(case, clips, folder, before, args.port)
        except Exception as exc:
            print("call failed", type(exc).__name__, str(exc)[:240])
            failed.append(case)
        await asyncio.sleep(3)

        record = latest(folder, before)
        print("finished", time.monotonic())
        expected = {
            "uncertain": "unconfirmed",
            "conflict": "unconfirmed",
            "minor": "ineligible",
            "decline": "declined",
            "withdraw": "withdrawn",
        }.get(case, "completed")
        usage = record.get("usage", [])
        print(
            record.get("call_id"),
            record.get("outcome"),
            {
                c: round(sum(x["cost"] for x in usage if x["currency"] == c), 7)
                for c in ("USD", "EUR")
            }
            if usage
            else "unknown cost",
        )
        if (
            record.get("outcome") != expected
            or (
                expected == "completed"
                and record.get("extraction_status") not in {"complete", "answers_only"}
            )
            or (expected != "completed" and record.get("turns"))
        ):
            failed.append(case)
        if case == "rich":
            turns = record.get("turns", [])
            answers = {f["question_id"]: f for f in record.get("findings", [])}
            revised = [t for t in turns if t.get("corrects_turn_id")]
            decision = answers.get("decision_source", {})
            if not (
                len(revised) == 1
                and revised[0]["question_id"] == "decision_source"
                and decision.get("answer") == revised[0]["text"]
                and decision.get("evidence_turn_ids") == [revised[0]["turn_id"]]
                and len(answers) == 5
                and all(f["answer"] for f in answers.values())
                and any(t.get("interrupted") for t in turns if t["speaker"] == "agent")
                and any(
                    "toli ya monganga te" in t["text"] for t in turns if t["speaker"] == "agent"
                )
                and any("nani azali kotuna" in t["text"] for t in turns if t["speaker"] == "agent")
            ):
                print("call failed", case, "check disclosure, pause, correction and advice")
                failed.append(case)
        if case in {"correction", "advice"}:
            turns = record.get("turns", [])
            people = [t for t in turns if t["speaker"] == "participant"]
            if case == "correction":
                revisions = [t for t in people if t.get("corrects_turn_id")]
                valid = len(revisions) == 1 and any(
                    f["question_id"] == "vaccine_perceptions"
                    and f["answer"] == revisions[0]["text"]
                    and f["evidence_turn_ids"] == [revisions[0]["turn_id"]]
                    and f["themes"]
                    for f in record.get("findings", [])
                )
            else:
                requests = [t for t in people if not t["question_id"]]
                valid = (
                    len(requests) == 1
                    and any(
                        t["speaker"] == "agent"
                        and "toli ya monganga te" in t["text"]
                        and t["question_id"] == "influences"
                        for t in turns
                    )
                    and all(
                        requests[0]["turn_id"] not in f["evidence_turn_ids"]
                        for f in record.get("findings", [])
                    )
                )
            if not valid:
                print("call failed", case, "protocol assertion")
                failed.append(case)
        if expected == "completed" and not record.get("findings"):
            failed.append(case)
        if case in ("interrupt", "double") and sum(
            bool(t.get("interrupted")) for t in record.get("turns", [])
        ) != len(planned_interruptions(case)):
            failed.append(case)
        if case == "noise" and any(t.get("interrupted") for t in record.get("turns", [])):
            failed.append(case)
    if failed:
        raise SystemExit(f"Verification failed for {sorted(set(failed))}")


if __name__ == "__main__":
    asyncio.run(main())
