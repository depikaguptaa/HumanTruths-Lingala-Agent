import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_webrtc import OutputMeter


@pytest.mark.asyncio
async def test_local_meter_keeps_tts_pauses_inside_explicit_segment():
    meter = OutputMeter(explicit_end=True)

    await meter.observe(np.full(960, 1000, dtype=np.float32))
    for _ in range(50):
        await meter.observe(np.zeros(960, dtype=np.float32))
    assert meter.in_speech
    assert meter.segments.empty()

    await asyncio.sleep(0.01)
    await meter.observe(np.full(960, 1000, dtype=np.float32))
    await meter.end_segment()

    sequence, elapsed, voiced = await meter.segments.get()
    assert sequence == 1
    assert elapsed >= 0.01
    assert voiced == pytest.approx(0.04)
    assert not meter.in_speech
