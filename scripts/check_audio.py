"""Offline Silero stress checks on supplied fictional mono PCM16 WAVs. No audio writes."""

import argparse
import asyncio
import wave
from pathlib import Path

import av
import numpy as np
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState


def resample_poly(x, up, down):
    frame = av.AudioFrame.from_ndarray(x.astype("<i2")[None, :], format="s16", layout="mono")
    frame.sample_rate = down
    converter = av.AudioResampler(format="s16", layout="mono", rate=up)
    frames = converter.resample(frame) + converter.resample(None)
    return np.concatenate([f.to_ndarray().ravel() for f in frames]).astype(float)


def variants(x):
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 500, x.size)
    yield "clean", x
    yield "silence", np.zeros_like(x)
    yield "noise_only", noise
    yield "noisy", x + noise
    yield "quiet", x * 0.08
    yield "clipped", x * 6
    yield "echo", x + 0.4 * np.pad(x, (3200, 0))[: len(x)]
    yield "echo_only", x * 0.3
    yield "narrowband", resample_poly(resample_poly(x, 8000, 16000), 16000, 8000)
    yield "gap_400ms", np.insert(x, len(x) // 2, np.zeros(6400))
    yield "gap_900ms", np.insert(x, len(x) // 2, np.zeros(14400))
    mask = np.repeat(rng.random((len(x) + 319) // 320) > 0.1, 320)
    yield "lost_frames", x * mask[: len(x)]


async def detect(x, start):
    vad = SileroVADAnalyzer(params=VADParams(start_secs=start, stop_secs=0.2))
    vad.set_sample_rate(16000)
    samples = np.pad(x.clip(-32768, 32767).astype("<i2"), (0, 16000))
    starts = []
    speaking = False
    try:
        for pos in range(0, len(samples) - 511, 512):
            state = await vad.analyze_audio(samples[pos : pos + 512].tobytes())
            if state == VADState.SPEAKING and not speaking:
                starts.append((pos + 512) // 16)
                speaking = True
            elif state == VADState.QUIET:
                speaking = False
    finally:
        await vad.cleanup()
    return starts


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        with wave.open(str(path), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                parser.error("Expected mono PCM16 WAV")
            raw = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(float)
            x = resample_poly(raw, 16000, wav.getframerate())
        print(path.name, "first detection ms / speech starts (160ms then 96ms)")
        for label, signal in variants(x):
            traces = [await detect(signal, start) for start in (0.16, 0.096)]
            print(label, [(t[0] if t else None, len(t)) for t in traces])


if __name__ == "__main__":
    asyncio.run(main())
