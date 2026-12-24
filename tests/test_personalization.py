from types import SimpleNamespace

import pytest

from humantruths_agent.flow import Stage
from humantruths_agent.llm import LunaInterviewer


class Stream:
    def __init__(self, text):
        self.text = text

    async def __aiter__(self):
        yield SimpleNamespace(type="response.output_text.done", text=self.text)

    async def close(self):
        pass


class Responses:
    def __init__(self, text):
        self.text = text
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return Stream(self.text)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "text", "intent", "personalized"),
    [
        (Stage.OPENING, "C\nNini etungisaki yo?", "answer", True),
        (Stage.OPENING, "C\nOne? Two?", "answer", False),
        (Stage.OPENING, "H\nUnsafe question?", "unclear", False),
        (Stage.CONSENT, "Y\nUnsafe question?", "unclear", False),
    ],
)
async def test_single_request_personalization(stage, text, intent, personalized):
    luna = LunaInterviewer("test")
    responses = Responses(text)
    luna.client = SimpleNamespace(responses=responses)
    decision = await luna.turn(
        stage=stage, transcript="Nabangaka.", instruction="", history=[], unclear_count=0
    )
    assert decision.intent == intent
    assert (decision.reply == "Nini etungisaki yo?") is personalized
    assert len(responses.calls) == 1
    await luna.finish_usage()
