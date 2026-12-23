"""Reject close playback copies before VAD and STT. No persistent audio."""

import time

import numpy as np
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter


class PlaybackReference(BaseAudioFilter):
    async def start(self, sample_rate):
        self.stride = sample_rate // 8000 if sample_rate % 8000 == 0 else 0
        self.history = np.empty(0, dtype=np.float32)
        self.updated = 0

    async def stop(self):
        self.history = np.empty(0, dtype=np.float32)

    async def process_frame(self, frame):
        pass

    async def filter(self, audio):
        if self.stride:
            chunk = np.frombuffer(audio, "<i2")[:: self.stride].astype(np.float32)
            self.history = np.concatenate((self.history, chunk))[-4000:]
            self.updated = time.monotonic()
        return audio


class EchoGuard(PlaybackReference):
    def __init__(self, playback):
        self.playback = playback

    async def filter(self, audio):
        ref = self.playback
        if not self.stride or time.monotonic() - getattr(ref, "updated", 0) > 0.5:
            return audio
        x = np.frombuffer(audio, "<i2")[:: self.stride].astype(np.float32)
        n = len(x)
        y = ref.history
        if n < 80 or len(y) < n or not x.any() or not y.any():
            return audio
        # Search delay without waiting for another frame. Preserve unrelated double-talk.
        energy = np.cumsum(np.r_[0.0, y * y], dtype=np.float64)
        power = energy[n:] - energy[:-n]
        dot = np.correlate(y, x, "valid")
        if np.any((power > n * 100**2) & (dot**2 > 0.78**2 * (x @ x) * power)):
            return bytes(len(audio))
        return audio
