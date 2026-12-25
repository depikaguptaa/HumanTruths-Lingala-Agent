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
    ("stage", "question_id", "transcript", "text", "intent", "expected_reply"),
    [
        (
            Stage.OPENING,
            "vaccine_perceptions",
            "Nabangaka ba effets secondaires.",
            "C\nNayoki ete mitungisi na yo etali ba effets secondaires.\n"
            "Okoki koyebisa ngai nini esalaki ete obanga?",
            "answer",
            "Nayoki ete mitungisi na yo etali ba effets secondaires. "
            "Okoki koyebisa ngai nini esalaki ete obanga?",
        ),
        (
            Stage.OPENING,
            "vaccine_perceptions",
            "Nabangaka ba effets secondaires.",
            "C\nOne? Two?\nWhich one? And why?",
            "answer",
            "Okoki koloba mingi koleka mpo na mitungisi yango?",
        ),
        (Stage.OPENING, "vaccine_perceptions", "Dois-je me faire vacciner?", "H", "advice", None),
        (Stage.CONSENT, "consent", "nandimi", "Y\nUnsafe question?", "unclear", None),
        (
            Stage.FOLLOW_UP,
            "influences",
            "Je préfère passer cette question. Continuons l’entretien.",
            "K\n-\n-\n-",
            "skip",
            "Olingi kobakisa likambo mosusu?",
        ),
        (Stage.OPENING, "vaccine_perceptions", "Arrêtez.", "S\n-\n-", "stop", None),
        (Stage.OPENING, "vaccine_perceptions", "Dois-je le faire?", "H\n-\n-", "advice", None),
        (
            Stage.FOLLOW_UP,
            "information_needs",
            "Nalingaki koyeba nini nakoki kosala soki mwana azali na fièvre.",
            "A\nNayoki ete olingaki koyeba nini osala soki mwana azali na fièvre.\n"
            "Soki olingi sango ya ndenge wana, toli ya nani oyokaka?",
            "answer",
            "Nayoki ete olingaki koyeba nini osala soki mwana azali na fièvre. "
            "Soki olingi sango ya ndenge wana, toli ya nani oyokaka?",
        ),
    ],
)
async def test_single_request_personalization(
    stage, question_id, transcript, text, intent, expected_reply
):
    luna = LunaInterviewer("test")
    responses = Responses(text)
    luna.client = SimpleNamespace(responses=responses)
    decision = await luna.turn(
        stage=stage,
        transcript=transcript,
        instruction="",
        history=[],
        unclear_count=0,
        current_question_id=question_id,
    )
    assert decision.intent == intent
    if expected_reply is not None:
        assert decision.reply == expected_reply
    assert len(responses.calls) == 1
    if question_id == "information_needs":
        assert (
            "past or hypothetical information need is an answer, not H"
            in responses.calls[0]["instructions"]
        )
    if stage in {Stage.OPENING, Stage.FOLLOW_UP}:
        assert (
            "ask exactly one brief, open, neutral follow-up" in responses.calls[0]["instructions"]
        )
    await luna.finish_usage()


@pytest.mark.asyncio
async def test_personalized_experience_probe_uses_information_needs_topic():
    luna = LunaInterviewer("test")
    responses = Responses(
        "X\nNayoki ete likambo yango etungisaki yo.\nSango nini olingaki kozwa na ntango wana?"
    )
    luna.client = SimpleNamespace(responses=responses)
    decision = await luna.turn(
        stage=Stage.FOLLOW_UP,
        transcript="Mwana na ngai azwaki fièvre après la vaccination.",
        instruction="",
        history=[],
        unclear_count=0,
        current_question_id="influences",
    )
    assert decision.intent == "answer"
    assert decision.probe_experience is True
    assert decision.reply == (
        "Nayoki ete likambo yango etungisaki yo. Sango nini olingaki kozwa na ntango wana?"
    )
    await luna.finish_usage()


@pytest.mark.asyncio
async def test_recent_answer_can_be_corrected_after_a_split_transcript():
    luna = LunaInterviewer("test")
    responses = Responses("J\nUnexpected acknowledgment.\nUnexpected question?")
    luna.client = SimpleNamespace(responses=responses)
    decision = await luna.turn(
        stage=Stage.FINAL_QUESTION,
        transcript="Je parle avec ma famille, mais c'est surtout l'avis du médecin que je suis.",
        instruction="",
        history=[
            {
                "speaker": "participant",
                "question_id": "decision_source",
                "text": "Je suis surtout le conseil de ma famille.",
            }
        ],
        unclear_count=0,
        current_question_id="additional_thoughts",
    )

    assert decision.intent == "correction"
    assert "Unexpected" not in decision.reply
    assert decision.correction_question_id == "decision_source"
    assert "speech recognition split the correction marker" in responses.calls[0]["instructions"]
    assert "Do not save it as a new influences answer" in responses.calls[0]["instructions"]
    await luna.finish_usage()


@pytest.mark.asyncio
async def test_prompt_prioritizes_withdrawal_and_current_medical_advice():
    luna = LunaInterviewer("test")
    responses = Responses("H")
    luna.client = SimpleNamespace(responses=responses)
    decision = await luna.turn(
        stage=Stage.OPENING,
        transcript="Est-ce que je dois faire vacciner mon enfant à nouveau ?",
        instruction="",
        history=[],
        unclear_count=0,
        current_question_id="vaccine_perceptions",
    )

    assert decision.intent == "advice"
    instructions = responses.calls[0]["instructions"]
    assert "Should I get my child vaccinated again?" in instructions
    assert "Docteur, est-ce que je dois me faire vacciner personnellement ?" in instructions
    assert "Je retire mon consentement" in instructions
    assert "A negated wish to stop is never S" in instructions
    assert "Stopping vaccination or another activity is research content" in instructions
    assert "past or hypothetical information need is an answer, not H" in instructions
    await luna.finish_usage()
