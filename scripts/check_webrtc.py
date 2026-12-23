import argparse
import asyncio
import json
import os
import time
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame

RATE = 48000
SAMPLES = 960
FRAME_BYTES = SAMPLES * 2


async def synthesize_caller_audio(client, values, text, language):
    voice_id = values["ELEVENLABS_VOICE_ID"]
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

    def __init__(self):
        self.starts = asyncio.Queue()
        self.segments = asyncio.Queue()
        self.sequence = 0
        self.ends = []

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
            if self.silence_frames >= 45:
                self.ends.append(self.last_voice)
                elapsed = now - self.segment_start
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
        return seq


def latest(folder, before):
    files = set(folder.glob("*.json")) - before
    if len(files) > 1:
        raise RuntimeError("Run only one interview at a time")
    return json.loads(files.pop().read_text()) if files else {}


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

    async with httpx.AsyncClient(timeout=30) as client:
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
        await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))

        try:
            await interact(case, clips, folder, before, caller, meter)
        finally:
            await pc.close()
            if output_task:
                output_task.cancel()
                await asyncio.gather(output_task, return_exceptions=True)


async def interact(case, clips, folder, before, caller, meter):
    await meter.next_segment("greeting", 40)
    turns = ["consent", "adult", "answer", "why", "last"]
    if case in {"trust", "fear"}:
        turns[2] = case
    if case == "decline":
        turns = ["decline"]
    if case == "minor":
        turns = ["consent", "minor"]
    if case == "withdraw":
        turns = ["consent", "adult", "withdraw"]
    age_repeated = False
    barging = False
    for _ in range(8):
        if not turns:
            break
        label = turns.pop(0)
        if label == "answer" and case == "interrupt":
            label = "mixed"
        if label == "answer" and case == "pause":
            label = "opinion"
        prior = meter.sequence
        if label == "repeat":
            label = {
                "interrupt": "remixed",
                "pause": "reopinion",
                "trust": "trust",
                "fear": "fear",
            }.get(case, "answer")
        pcm = clips[label]
        if label == "opinion":
            pcm += bytes(76800) + clips["extra"]
        await caller.play_pcm(pcm, label)
        print("stimulus", label, getattr(caller, "first_input", None), caller.last_input)
        if not caller.last_input:
            raise ValueError("silent caller")
        if barging:
            await meter.next_segment("interrupted")
            print("barge_bounds", caller.first_input, meter.ends[-1])
            print("barge_ms", round((meter.ends[-1] - caller.first_input) * 1000))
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
        barging = label == "mixed"
        if barging:
            await asyncio.sleep(0.35)
        else:
            await meter.next_segment(label, 25)
        if label == "adult" and not latest(folder, before):
            # No eligible checkpoint yet. Allow one separate age clarification.
            if age_repeated:
                raise RuntimeError("eligibility unresolved")
            age_repeated = True
            turns.insert(0, "adult")
        if label in (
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
            turns = {
                "vaccine_perceptions": ["repeat"],
                "influences": ["why"],
                "additional_thoughts": ["last"],
            }.get(question, [])
    for _ in range(14):
        if latest(folder, before).get("outcome") not in (None, "incomplete"):
            break
        await asyncio.sleep(1)


async def local_call(case, clips, folder, before):
    from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame
    from pipecat.transports.base_input import BaseInputTransport
    from pipecat.transports.base_output import BaseOutputTransport
    from pipecat.transports.base_transport import BaseTransport, TransportParams

    from humantruths_agent.bot import run_interview

    caller = CallerTrack()
    meter = OutputMeter()
    params = TransportParams(audio_in_enabled=True, audio_out_enabled=True, audio_out_10ms_chunks=2)
    ready = asyncio.Event()

    class Source(BaseInputTransport):
        async def start(self, frame):
            await super().start(frame)
            await self.set_transport_ready(frame)
            ready.set()

    class Sink(BaseOutputTransport):
        async def start(self, frame):
            await super().start(frame)
            await self.set_transport_ready(frame)

        async def write_frame(self, frame):
            if not isinstance(frame, OutputAudioRawFrame):
                return False
            await meter.observe(np.frombuffer(frame.audio, dtype="<i2").astype(np.float32))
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
        await ready.wait()
        await transport._call_event_handler("on_client_connected", None)
        while True:
            audio = await caller.recv()
            # PCM sinks may omit silence frames when no audio is queued.
            if meter.in_speech and time.monotonic() - meter.last_voice >= 0.9:
                meter.silence_frames = 44
                await meter.observe(np.zeros(1))
            await transport.source.push_audio_frame(
                InputAudioRawFrame(audio.to_ndarray().tobytes(), RATE, 1)
            )

    task = asyncio.create_task(run_interview(transport))
    tx = asyncio.create_task(transmit())
    try:
        interaction = asyncio.create_task(interact(case, clips, folder, before, caller, meter))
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
    finally:
        interaction.cancel()
        await asyncio.gather(interaction, return_exceptions=True)
        tx.cancel()
        if not task.done():
            await transport._call_event_handler("on_client_disconnected", None)
        await asyncio.gather(tx, return_exceptions=True)
        await asyncio.wait_for(task, 12)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "cases",
        nargs="+",
        choices=["trust", "fear", "normal", "interrupt", "pause", "decline", "minor", "withdraw"],
    )
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--pcm", action="store_true")
    args = parser.parse_args()
    texts = {
        "consent": ("Oui je consens à participer à cet entretien.", "fr"),
        "adult": ("J’ai trente ans.", "fr"),
        "answer": ("Nakanisi que les vaccins protègent les enfants.", "ln"),
        "why": ("Ma famille et mon médecin influencent mon avis.", "fr"),
        "last": ("Je souhaite des informations claires.", "fr"),
        "trust": ("Natyelaka monganga motema.", "ln"),
        "fear": ("Nabangaka les injections.", "ln"),
        "reopinion": ("Mpo na bana na ngai, les vaccins sont importants.", "ln"),
        "remixed": ("Mituna na ngai ezali sur les effets secondaires.", "ln"),
        "mixed": ("Nazali na mituna sur les effets secondaires.", "ln"),
        "opinion": ("Nakanisi ete mangwele ezali na ntina.", "ln"),
        "extra": ("Mpo na bana na ngai.", "ln"),
        "minor": ("Non, j’ai quinze ans.", "fr"),
        "decline": ("Non, je refuse de participer.", "fr"),
        "withdraw": ("Arrêtez cet entretien, je retire mon consentement.", "fr"),
    }
    print("Local PCM" if args.pcm else "WebRTC", "synthetic ElevenLabs caller", args.cases)
    if not args.execute:
        return
    from dotenv import load_dotenv

    load_dotenv(".env")
    clips = {}
    async with httpx.AsyncClient(timeout=25) as client:
        full = bool(set(args.cases) & {"normal", "interrupt", "pause", "trust", "fear"})
        for name, pair in texts.items():
            if (
                name in {"trust", "fear", "remixed", "reopinion"}
                and {"remixed": "interrupt", "reopinion": "pause"}.get(name, name) not in args.cases
            ):
                continue
            if (
                name in ("mixed", "opinion")
                and {"mixed": "interrupt", "opinion": "pause"}[name] not in args.cases
            ):
                continue
            if not full and name in {"answer", "why", "last", "repeat"}:
                continue
            if name == "adult" and not full and "withdraw" not in args.cases:
                continue
            if name == "consent" and set(args.cases) == {"decline"}:
                continue
            if (
                name in ("extra", "minor", "decline", "withdraw")
                and ("pause" if name == "extra" else name) not in args.cases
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
                await local_call(case, clips, folder, before)
            else:
                await call(case, clips, folder, before, args.port)
        except Exception as exc:
            print("call failed", type(exc).__name__, exc if isinstance(exc, RuntimeError) else "")
            failed.append(case)
        await asyncio.sleep(3)

        record = latest(folder, before)
        print("finished", time.monotonic())
        expected = {"minor": "ineligible", "decline": "declined", "withdraw": "withdrawn"}.get(
            case, "completed"
        )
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
            or (expected == "completed" and record.get("extraction_status") != "complete")
            or (expected != "completed" and record.get("turns"))
        ):
            failed.append(case)
        if case == "interrupt" and not any(t.get("interrupted") for t in record.get("turns", [])):
            failed.append(case)
    if failed:
        raise SystemExit(f"Verification failed for {sorted(set(failed))}")


if __name__ == "__main__":
    asyncio.run(main())
