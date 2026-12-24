"""Conversation state and evidence regressions with controlled model decisions.

These tests exercise protocol and extraction invariants. They do not measure
whether a live model understands Lingala or produces a faithful paraphrase.
"""

import pytest

from humantruths_agent.flow import InterviewFlow, Stage
from humantruths_agent.llm import Extraction, Finding, LunaInterviewer


def research_flow():
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("consent_yes", "I agree to participate.")
    flow.transition("adult", "I am 30.")
    return flow


@pytest.mark.parametrize(
    ("gate", "intent", "text", "outcome"),
    [
        ("consent", "unclear", "Yes, but I am still unsure.", "unconfirmed"),
        ("consent", "unclear", "Oui, mais je ne suis pas sûr.", "unconfirmed"),
        ("consent", "consent_no", "Je ne consens pas.", "declined"),
        ("age", "minor", "I am 17, although I feel like an adult.", "ineligible"),
        ("age", "minor", "J’ai dix sept ans.", "ineligible"),
        ("age", "unclear", "My daughter is 18. I am not sure of my age.", "unconfirmed"),
    ],
)
def test_gate_decisions_cannot_persist_research(gate, intent, text, outcome):
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    if gate == "age":
        flow.transition("consent_yes", "I agree.")
    result = flow.transition(intent, text)
    if intent == "unclear":
        assert result.current == (Stage.CONSENT if gate == "consent" else Stage.AGE)
        assert not result.persist
        result = flow.transition("unclear", text)
    assert result.outcome == outcome
    assert result.current == Stage.CLOSED
    assert not result.persist
    assert flow.answers == {}


@pytest.mark.parametrize(
    ("target", "revision"),
    [
        ("vaccine_perceptions", "I meant I am uncertain about vaccines."),
        ("influences", "It was my neighbor's experience, not my granddaughter's."),
        ("information_needs", "I wanted an explanation in Lingala."),
        ("decision_source", "I meant my doctor, not my family."),
    ],
)
def test_late_correction_updates_only_its_original_question(target, revision):
    flow = research_flow()
    flow.transition("answer", "Vaccines protect children.")
    flow.transition("answer", "My granddaughter had a fever.", probe_experience=True)
    flow.transition("answer", "I wanted an explanation.")
    flow.transition("answer", "My family advises me.")
    assert flow.stage == Stage.FINAL_QUESTION
    before = dict(flow.answers)
    result = flow.transition("correction", revision, correction_question_id=target)
    assert result.current == Stage.FINAL_QUESTION
    assert result.question_id == "additional_thoughts"
    assert flow.answers == {**before, target: revision}
    assert flow.transition("skip", "Nothing else.").outcome == "completed"


@pytest.mark.parametrize(
    ("relationship", "replacement"),
    [
        ("my daughter", "my granddaughter"),
        ("my mother", "my mother-in-law"),
        ("my brother", "my neighbor"),
        ("my nurse", "my doctor"),
    ],
)
def test_corrected_relationship_cannot_cite_superseded_or_other_speakers(relationship, replacement):
    question = "influences"
    old = f"{relationship} had a fever."
    revised = f"I meant {replacement}, who had a fever."
    turns = [
        dict(turn_id="old", speaker="participant", question_id=question, text=old),
        dict(
            turn_id="other", speaker="participant", question_id="decision_source", text="My family."
        ),
        dict(
            turn_id="new",
            speaker="participant",
            question_id=question,
            text=revised,
            corrects_turn_id="old",
        ),
        dict(
            turn_id="agent", speaker="agent", question_id=question, text="Was that your daughter?"
        ),
    ]
    for invalid in ("old", "other", "agent"):
        finding = Finding(
            question_id=question,
            status="answered",
            answer=old,
            themes=["A fever after vaccination"],
            evidence_turn_ids=["new", invalid],
        )
        result = LunaInterviewer._normalize_extraction(
            Extraction(findings=[finding]), turns, {question: revised}, {question: "answered"}
        ).findings[0]
        assert result.answer == revised
        assert result.evidence_turn_ids == ["new"]
        assert result.themes == []
    valid = Finding(
        question_id=question,
        status="answered",
        answer=old,
        themes=["A fever after vaccination"],
        evidence_turn_ids=["new"],
    )
    result = LunaInterviewer._normalize_extraction(
        Extraction(findings=[valid]), turns, {question: revised}, {question: "answered"}
    ).findings[0]
    assert result.answer == revised
    assert result.evidence_turn_ids == ["new"]
    assert result.themes == ["A fever after vaccination"]


@pytest.mark.parametrize("stage", ["consent", "age", "opening", "follow_up", "final"])
def test_withdrawal_after_a_question_or_advice_never_records_an_answer(stage):
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    if stage != "consent":
        flow.transition("consent_yes", "Yes.")
    if stage not in {"consent", "age"}:
        flow.transition("adult", "I am 30.")
    if stage in {"follow_up", "final"}:
        flow.transition("answer", "I worry about fever.")
    if stage == "final":
        flow.transition("answer", "I trust my doctor.")
    before = dict(flow.answers)
    advice = flow.transition("advice", "Should I vaccinate my child again?")
    assert advice.current != Stage.CLOSED
    stopped = flow.transition("stop", "Please end the interview.")
    assert stopped.outcome == ("declined" if stage == "consent" else "withdrawn")
    assert flow.answers == before
    assert flow.stage == Stage.CLOSED
