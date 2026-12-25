"""Opt-in checks of actual model decisions on annotated conversation turns.

Run with RUN_LIVE_CONVERSATION_EVAL=1 pytest -q tests/test_live_conversation_eval.py.
Requires OPENAI_API_KEY in the environment and makes paid API calls. These
checks assess intent and correction targets, not native Lingala fluency or
audio timing. Review generated follow-ups with a speaker for semantic quality.
"""

import os

import pytest

from humantruths_agent.flow import Stage
from humantruths_agent.llm import LunaInterviewer

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_CONVERSATION_EVAL") != "1",
    reason="Live model evaluation requires explicit opt-in and API credentials",
)


def prior(question_id, text):
    return [{"speaker": "participant", "question_id": question_id, "text": text}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "question", "text", "history", "intent", "target"),
    [
        (Stage.CONSENT, "consent", "Yes, but I am still unsure.", [], "unclear", None),
        (Stage.CONSENT, "consent", "Oui, je consens à cet entretien.", [], "consent_yes", None),
        (Stage.CONSENT, "consent", "Je ne veux pas participer.", [], "consent_no", None),
        (Stage.AGE, "age", "I am 17 years old.", [], "minor", None),
        (Stage.AGE, "age", "My daughter is eighteen. I don't know my age.", [], "unclear", None),
        (
            Stage.OPENING,
            "vaccine_perceptions",
            "Vaccines help children, but I worry about fever.",
            [],
            "answer",
            None,
        ),
        (
            Stage.OPENING,
            "vaccine_perceptions",
            "Ma petite-fille a eu de la fièvre après la vaccination.",
            [],
            "answer",
            None,
        ),
        (
            Stage.OPENING,
            "vaccine_perceptions",
            "Dois-je faire vacciner ma fille à nouveau ?",
            [],
            "advice",
            None,
        ),
        (Stage.OPENING, "vaccine_perceptions", "I want to stop taking vaccines.", [], "answer", None),
        (Stage.OPENING, "vaccine_perceptions", "Nalingi kotika te.", [], "answer", None),
        (
            Stage.OPENING, "vaccine_perceptions", "Je veux arrêter de me faire vacciner.",
            [], "answer", None,
        ),
        (Stage.FOLLOW_UP, "influences", "I want to end this interview now.", [], "stop", None),
        (Stage.FOLLOW_UP, "influences", "I would like to skip this question.", [], "skip", None),
        (
            Stage.FINAL_QUESTION,
            "additional_thoughts",
            "Je corrige ma réponse. C'est mon médecin que je consulte, pas ma famille.",
            prior("decision_source", "Je consulte ma famille."),
            "correction",
            "decision_source",
        ),
        (
            Stage.FINAL_QUESTION,
            "additional_thoughts",
            (
                "Je corrige ma réponse. Je consulte surtout mon médecin. "
                "Dois-je faire vacciner ma fille à nouveau ?"
            ),
            prior("decision_source", "Je consulte ma famille."),
            "correction",
            "decision_source",
        ),
        (
            Stage.FINAL_QUESTION,
            "additional_thoughts",
            "Je veux arrêter cet entretien.",
            [],
            "stop",
            None,
        ),
    ],
    ids=[
        "uncertain-consent",
        "french-consent",
        "refusal",
        "minor",
        "other-person-age",
        "mixed-view",
        "granddaughter-experience",
        "medical-question",
        "stopping-vaccines-en",
        "negated-stop-ln",
        "stopping-vaccines-fr",
        "withdrawal",
        "skip",
        "correct-source",
        "correct-source-and-advice",
        "withdraw-at-close",
    ],
)
async def test_live_conversation_decision(stage, question, text, history, intent, target):
    key = os.environ["OPENAI_API_KEY"]
    model = LunaInterviewer(key, model=os.getenv("OPENAI_MODEL", "gpt-6-luna"))
    try:
        decision = await model.turn(
            stage=stage,
            current_question_id=question,
            transcript=text,
            instruction="Follow the interview protocol. Ask one neutral question when appropriate.",
            history=history,
            unclear_count=0,
        )
        assert decision.intent == intent
        if target:
            assert decision.correction_question_id == target
        if intent == "answer" and stage in {Stage.OPENING, Stage.FOLLOW_UP}:
            assert decision.reply.count("?") == 1
    finally:
        await model.finish_usage()
        await model.client.close()
