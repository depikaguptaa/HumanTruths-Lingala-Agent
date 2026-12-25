"""Replay identical synthetic clips through Scribe and Gladia. Requires provider keys."""

import argparse
import asyncio
import base64
import json
import os
import time
import unicodedata
from contextlib import suppress
from urllib.parse import urlencode

import httpx
from av import AudioFrame, AudioResampler
from dotenv import load_dotenv
from websockets.asyncio.client import connect

from humantruths_agent.stt_config import DEFAULT_ELEVENLABS_KEYTERMS, append_scribe_live_options
from scripts.check_webrtc import synthesize_caller_audio
from scripts.evaluate import errors

CLIPS = [
    ("consent-ln", "Ee, nandimi kosangana na lisolo oyo.", "ln"),
    ("age-ln", "Nazali na mbula ntuku misato.", "ln"),
    ("concern-mixed", "Nazali na mituna sur les effets secondaires.", "ln"),
    ("skip-fr", "Je préfère passer cette question.", "fr"),
]


def characters(text):
    return [c for c in unicodedata.normalize("NFC", text).casefold() if c.isalnum()]


def pcm16(audio, narrowband=False):
    frame = AudioFrame(format="s16", layout="mono", samples=len(audio) // 2)
    frame.planes[0].update(audio)
    frame.sample_rate = 48000
    if narrowband:
        downsample = AudioResampler(format="s16", layout="mono", rate=8000)
        frames = downsample.resample(frame) + downsample.resample(None)
    else:
        frames = [frame]
    # Use identical request formats to isolate the bandwidth change.
    resample = AudioResampler(format="s16", layout="mono", rate=16000)
    output = [chunk for frame in frames for chunk in resample.resample(frame)]
    return b"".join(chunk.to_ndarray().tobytes() for chunk in output + resample.resample(None))


async def recognize(client, provider, audio):
    scribe = provider == "scribe"
    if scribe:
        query = {
            "model_id": "scribe_v3_live", "audio_format": "pcm_16000",
            "commit_strategy": "turn_prediction", "secondary_languages": "fra",
            "vad_silence_threshold_secs": "0.45", "end_of_turn_threshold": "0.9",
            "min_speech_duration_ms": "100", "include_language_detection": "true",
        }
        params = list(query.items()) + [("keyterms", term) for term in DEFAULT_ELEVENLABS_KEYTERMS.split(",")]
        url = append_scribe_live_options(
            "wss://api.elevenlabs.io/v1/speech-to-text/realtime?" + urlencode(params)
        )
        headers = {"xi-api-key": os.environ["ELEVENLABS_API_KEY"]}
    else:
        response = await client.post(
            os.getenv("GLADIA_URL", "https://eu.api.gladia.io/v2/live"),
            headers={"x-gladia-key": os.environ["GLADIA_API_KEY"]},
            json={
                "encoding": "wav/pcm", "bit_depth": 16, "sample_rate": 16000, "channels": 1,
                "model": "solaria-1", "endpointing": 0.2,
                "language_config": {"languages": ["ln", "fr"], "code_switching": True},
            },
        )
        response.raise_for_status()
        url, headers = response.json()["url"], None

    finals = []
    async with asyncio.timeout(18):
        async with connect(url, additional_headers=headers, open_timeout=8) as socket:
            async def receive():
                async for message in socket:
                    event = json.loads(message)
                    if scribe and event.get("message_type") == "committed_transcript":
                        finals.append((time.monotonic(), event.get("text", ""), event.get("language_code")))
                    elif not scribe and event.get("type") == "transcript":
                        data = event["data"]
                        if data.get("is_final"):
                            utterance = data["utterance"]
                            finals.append((time.monotonic(), utterance["text"], utterance.get("language")))

            listener = asyncio.create_task(receive())
            try:
                # Stream the same 20 ms PCM chunks in real time, then send silence for endpointing.
                for offset in range(0, len(audio), 640):
                    block = audio[offset:offset + 640]
                    await send(socket, scribe, block)
                    await asyncio.sleep(len(block) / 32000)
                end = time.monotonic()
                for _ in range(125):
                    await send(socket, scribe, bytes(640))
                    await asyncio.sleep(0.02)
                if listener.done():
                    listener.result()
            finally:
                listener.cancel()
                with suppress(asyncio.CancelledError):
                    await listener
    finals = [f for f in finals if f[1].strip()]
    return {
        "transcript": " ".join(f[1] for f in finals),
        "languages": [f[2] for f in finals if f[2]],
        "final_ms": round((finals[-1][0] - end) * 1000) if finals else None,
    }


async def send(socket, scribe, block):
    if scribe:
        await socket.send(json.dumps({
            "message_type": "input_audio_chunk",
            "audio_base_64": base64.b64encode(block).decode(),
            "commit": False, "sample_rate": 16000,
        }))
    else:
        await socket.send(block)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Make paid provider requests")
    parser.add_argument("--narrowband", action="store_true", help="Also replay each clip after 8 kHz resampling")
    args = parser.parse_args()
    if not args.execute:
        print("Four synthetic clips. Add --execute to run the paid comparison.")
        return
    load_dotenv(".env")
    async with httpx.AsyncClient(timeout=12) as client:
        for label, reference, language in CLIPS:
            source = await synthesize_caller_audio(client, os.environ, reference, language)
            for bandwidth in ([16, 8] if args.narrowband else [16]):
                audio = pcm16(source, narrowband=bandwidth == 8)
                results = await asyncio.gather(
                    *(recognize(client, provider, audio) for provider in ("scribe", "gladia")),
                    return_exceptions=True,
                )
                for provider, result in zip(("scribe", "gladia"), results):
                    row = {
                        "clip": label, "provider": provider, "reference": reference,
                        "source_khz": bandwidth,
                    }
                    if isinstance(result, Exception):
                        row["error"] = type(result).__name__
                        if isinstance(result, httpx.HTTPStatusError):
                            row["status"] = result.response.status_code
                    else:
                        ref = characters(reference)
                        row.update(
                            result, edits=errors(ref, characters(result["transcript"])), chars=len(ref)
                        )
                    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
