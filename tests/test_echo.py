import numpy as np

from humantruths_agent.echo import EchoGuard, PlaybackReference


async def test_delayed_playback_and_double_talk():
    playback = PlaybackReference()
    guard = EchoGuard(playback)
    await playback.start(24000)
    await guard.start(16000)
    rng = np.random.default_rng(43)
    speech = rng.normal(0, 3000, 3200).astype("<i2")
    out = speech.repeat(3).tobytes()
    echo = (speech[880:1040].repeat(2) * 0.3).astype("<i2")
    assert await guard.filter(echo.tobytes()) == echo.tobytes()
    assert await playback.filter(out) == out
    assert await guard.filter(echo.tobytes()) == bytes(echo.nbytes)
    overlap = (echo + speech[:320]).tobytes()
    assert await guard.filter(overlap) == overlap
    playback.updated -= 1
    assert await guard.filter(echo.tobytes()) == echo.tobytes()
    await playback.stop()
    assert not playback.history.size
