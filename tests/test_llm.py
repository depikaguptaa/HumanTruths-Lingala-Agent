from types import SimpleNamespace

import pytest

from humantruths_agent.flow import Stage
from humantruths_agent.llm import Extraction, Finding, LunaInterviewer, TurnDecision


class FakeResponses:
    def __init__(self, parsed):
        self.parsed = parsed

    async def create(self, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def __aiter__(self):
        yield SimpleNamespace(type="response.output_text.delta", delta="Y")
        yield SimpleNamespace(type="response.output_text.done", text=self.parsed.intent)


class FakeClient:
    def __init__(self, parsed):
        self.responses = FakeResponses(parsed)


@pytest.mark.asyncio
async def test_stage_invalid_intent_becomes_unclear_without_validation_error() -> None:
    interviewer = LunaInterviewer(api_key="test")
    interviewer.client = FakeClient(
        TurnDecision(intent="adult", reply="Please clarify.", early_answer=True)
    )

    decision = await interviewer.turn(
        stage=Stage.CONSENT,
        transcript="yes",
        instruction="Ask for consent.",
        history=[],
        unclear_count=0,
    )

    assert decision.intent == "unclear"
    assert decision.early_answer is False


def test_extraction_uses_protocol_status_and_drops_unknown_questions() -> None:
    extraction = Extraction(
        findings=[
            Finding(
                question_id="vaccine_perceptions",
                status="answered",
                answer="model guessed this",
                themes=["unsupported theme"],
                evidence_turn_ids=["skip-turn"],
            ),
            Finding(
                question_id="unplanned_question",
                status="answered",
                answer="extra",
                themes=["extra"],
                evidence_turn_ids=["answer-turn"],
            ),
        ]
    )
    turns = [
        {
            "turn_id": "skip-turn",
            "question_id": "vaccine_perceptions",
            "speaker": "participant",
            "text": "Skip this question",
        },
        {
            "turn_id": "answer-turn",
            "question_id": "additional_thoughts",
            "speaker": "participant",
            "text": "My family shaped my view.",
        },
    ]

    normalized = LunaInterviewer._normalize_extraction(
        extraction,
        turns,
        answers={"vaccine_perceptions": None, "additional_thoughts": "My family shaped my view."},
        answer_status={"vaccine_perceptions": "skipped", "additional_thoughts": "answered"},
    )

    assert [finding.question_id for finding in normalized.findings] == [
        "vaccine_perceptions",
        "additional_thoughts",
    ]
    assert normalized.findings[0].status == "skipped"
    assert normalized.findings[0].answer is None
    assert normalized.findings[0].themes == []
    assert normalized.findings[1].answer == "My family shaped my view."
    assert normalized.findings[1].evidence_turn_ids == ["answer-turn"]
    assert normalized.findings[1].themes == []


def test_usage_reports_cached_and_uncached_tokens_separately() -> None:
    interviewer = LunaInterviewer(api_key="test")
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=120,
            output_tokens=20,
            input_tokens_details=SimpleNamespace(cached_tokens=20),
        )
    )

    interviewer._record_usage(response)

    assert [record["unit"] for record in interviewer.usage_records] == [
        "uncached_input_tokens",
        "cached_input_tokens",
        "output_tokens",
    ]
    assert [record["quantity"] for record in interviewer.usage_records] == [100, 20, 20]
    assert [record["cost"] for record in interviewer.usage_records] == [0.00001, 0.0000002, 0.00001]
    assert {record["request_kind"] for record in interviewer.usage_records} == {"classification"}
    assert all(
        record["basis"] == "openai_standard_short_context_list_price_estimate"
        for record in interviewer.usage_records
    )


@pytest.mark.asyncio
async def test_unknown_openai_model_is_reported_as_unpriced() -> None:
    interviewer = LunaInterviewer(api_key="test", model="unlisted-model")
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=12,
            output_tokens=3,
            input_tokens_details=SimpleNamespace(cached_tokens=2),
        )
    )

    interviewer._record_usage(response)

    assert all(record["cost"] is None for record in interviewer.usage_records)
    assert all(
        record["basis"] == "no_price_configured_for_model" for record in interviewer.usage_records
    )
    await interviewer.client.close()


@pytest.mark.asyncio
async def test_backup_only_for_slow_confirmed_open_turn(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    monkeypatch.setenv("OPENAI_HEDGE_AFTER_MS", "1000")
    interviewer = LunaInterviewer(api_key="test")
    release = asyncio.Event()

    async def classify(**kwargs):
        if classify_mock.await_count == 1 and kwargs["stage"] == Stage.OPENING:
            await release.wait()
            return "late"
        return "first"

    classify_mock = AsyncMock(side_effect=classify)
    monkeypatch.setattr(interviewer, "turn", classify_mock)
    try:
        assert await interviewer.confirmed_turn(stage=Stage.OPENING) == "first"
        assert classify_mock.await_count == 2
        release.set()
        await interviewer.finish_usage()
        assert not interviewer.pending_usage
        for stage in (Stage.CONSENT, Stage.AGE, Stage.FOLLOW_UP):
            assert await interviewer.confirmed_turn(stage=stage) == "first"
        assert classify_mock.await_count == 5
    finally:
        await interviewer.client.close()


@pytest.mark.asyncio
async def test_hedging_can_be_disabled_for_cost_first_runs(monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setenv("OPENAI_HEDGE_AFTER_MS", "0")
    interviewer = LunaInterviewer(api_key="test")
    classify = AsyncMock(return_value="single")
    monkeypatch.setattr(interviewer, "turn", classify)
    try:
        assert await interviewer.confirmed_turn(stage=Stage.OPENING) == "single"
        classify.assert_awaited_once_with(
            stage=Stage.OPENING,
            request_kind="classification",
        )
    finally:
        await interviewer.client.close()


@pytest.mark.asyncio
async def test_cancel_slow_turn_cancels_both_requests(monkeypatch):
    import asyncio

    interviewer = LunaInterviewer(api_key="test")
    both_running = asyncio.Event()
    active = set()

    async def classify(**kwargs):
        active.add(asyncio.current_task())
        if len(active) == 2:
            both_running.set()
        try:
            await asyncio.Event().wait()
        finally:
            active.remove(asyncio.current_task())

    monkeypatch.setattr(interviewer, "turn", classify)
    task = asyncio.create_task(interviewer.confirmed_turn(stage=Stage.OPENING))
    try:
        await asyncio.wait_for(both_running.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not active
    finally:
        await interviewer.client.close()


@pytest.mark.parametrize(
    "status,ids,expected",
    [
        ("answered", ["a", "b"], ["b"]),
        ("answered", ["foreign", "b"], ["b"]),
        ("unclear", ["b"], ["b"]),
    ],
)
def test_clarification_evidence(status, ids, expected):
    question = "vaccine_perceptions"
    turns = [
        {"turn_id": key, "speaker": "participant", "question_id": question, "text": text}
        for key, text in [("a", "My children"), ("b", "Vaccines matter for them")]
    ]
    extraction = Extraction(
        findings=[
            Finding(
                question_id=question,
                status=status,
                answer=None,
                themes=["children"],
                evidence_turn_ids=ids,
            )
        ]
    )
    finding = LunaInterviewer._normalize_extraction(
        extraction, turns, {question: turns[-1]["text"]}, {question: "answered"}
    ).findings[0]
    assert finding.evidence_turn_ids == expected
    assert finding.status == status
    assert not finding.themes
    assert (finding.answer is None) == (status == "unclear")


def test_extraction_keeps_grounded_theme_when_followup_turn_is_not_cited() -> None:
    question = "vaccine_perceptions"
    turns = [
        {
            "turn_id": "first",
            "question_id": question,
            "speaker": "participant",
            "text": "Nakanisi mangwele ebatelaka bana.",
        },
        {
            "turn_id": "followup",
            "question_id": question,
            "speaker": "participant",
            "text": "Nakanisi ete ezali na ntina.",
        },
    ]
    extraction = Extraction(
        findings=[
            Finding(
                question_id=question,
                status="answered",
                answer="invented",
                themes=["Protects children"],
                evidence_turn_ids=["first"],
            )
        ]
    )

    normalized = LunaInterviewer._normalize_extraction(
        extraction, turns, {question: "Nakanisi mangwele ebatelaka bana."}, {question: "answered"}
    )

    assert normalized.findings[0].themes == ["Protects children"]
    assert normalized.findings[0].evidence_turn_ids == ["first"]
    assert normalized.findings[0].answer == "Nakanisi mangwele ebatelaka bana."


async def test_confirmed_preview_uses_only_one_backup(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    monkeypatch.setenv("OPENAI_HEDGE_AFTER_MS", "5")
    interviewer = LunaInterviewer(api_key="test")
    interviewer.turn = AsyncMock(return_value="backup")
    preview = asyncio.get_running_loop().create_future()
    try:
        result = await interviewer.confirmed_turn(stage=Stage.OPENING, preview=preview)
        assert result == "backup"
        interviewer.turn.assert_awaited_once_with(
            stage=Stage.OPENING, request_kind="classification_hedge"
        )
        assert not preview.cancelled()
        preview.set_result("late")
        await interviewer.finish_usage()
    finally:
        await interviewer.client.close()


@pytest.mark.parametrize(
    "ids,status",
    [
        (["old"], "answered"),
        (["old", "new"], "answered"),
        (["middle"], "unclear"),
        (["other"], "answered"),
        (["new"], "answered"),
    ],
)
def test_corrections_replace_all_previous_evidence(ids, status):
    q = "vaccine_perceptions"
    turns = [
        dict(turn_id=i, speaker="participant", question_id=q, text=text, corrects_turn_id=prior)
        for i, text, prior in [
            ("fragment", "I think", ""),
            ("old", "I agree", ""),
            ("middle", "I am unsure", "old"),
            ("new", "I disagree", "middle"),
        ]
    ]
    turns.append(
        dict(turn_id="other", speaker="participant", question_id="influences", text="Family")
    )
    assert LunaInterviewer._current_evidence(turns) == turns[-2:]
    model = Finding(
        question_id=q, status=status, answer=None, themes=["theme"], evidence_turn_ids=ids
    )
    finding = LunaInterviewer._normalize_extraction(
        Extraction(findings=[model]), turns, {q: "I disagree"}, {q: "answered"}
    ).findings[0]
    assert finding.answer == "I disagree" and finding.status == "answered"
    assert finding.evidence_turn_ids == ["new"]
    assert finding.themes == (["theme"] if ids == ["new"] else [])


async def test_advice_boundary_and_disclosure():
    interviewer = LunaInterviewer(api_key="test")
    interviewer.client = FakeClient(SimpleNamespace(intent="H"))
    disclosure = await interviewer.opening()
    assert "libándá" in disclosure and "tokobomba makomi" in disclosure
    decision = await interviewer.turn(
        stage=Stage.OPENING,
        transcript="Dois-je me faire vacciner?",
        instruction="",
        history=[],
        unclear_count=0,
    )
    await interviewer.finish_usage()
    assert decision.intent == "advice"
    assert "toli ya monganga te" in decision.reply and "Makanisi na yo" in decision.reply


def test_extraction_rejects_unasked_questions_invented_quotes_and_wrong_sources():
    q = "influences"
    turns = [dict(turn_id="1", question_id=q, speaker="participant", text="my doctor")]
    finding = Finding(
        question_id=q,
        status="answered",
        answer="made up",
        themes=['"my family"'],
        evidence_turn_ids=["1"],
    )
    extract = LunaInterviewer._normalize_extraction
    data = Extraction(findings=[finding])
    assert not extract(data, turns, {}, {}).findings
    result = extract(data, turns, {q: "my doctor"}, {q: "answered"}).findings[0]
    assert result.answer == "my doctor" and not result.themes
    result = extract(data, turns, {q: "someone else"}, {q: "answered"}).findings[0]
    assert result.answer is None and result.status == "unclear"


@pytest.mark.parametrize(
    "text,code,expected",
    [
        ("Nazali na mbula 30.000.", "A", "unclear"),
        ("30,000", "E", "unclear"),
        ("Nazali na mbula 300.", "A", "unclear"),
        ("Nazali na mbula 300. Mangwele ezali na ntina.", "E", "unclear"),
        ("J’ai 120 ans.", "A", "adult"),
        ("J'ai 30 ans.", "A", "adult"),
        ("30.000, arrêtons.", "S", "stop"),
    ],
)
async def test_ambiguous_numeric_age_cannot_unlock_interview(text, code, expected):
    model = LunaInterviewer(api_key="test")
    model.client = FakeClient(SimpleNamespace(intent=code))
    result = await model.turn(
        stage=Stage.AGE, transcript=text, instruction="", history=[], unclear_count=0
    )
    await model.finish_usage()
    assert result.intent == expected and not result.early_answer


@pytest.mark.asyncio
async def test_trust_revision_with_advice_request_preserves_both_intents():
    interviewer = LunaInterviewer(api_key="test")
    interviewer.client = FakeClient(SimpleNamespace(intent="Z"))
    decision = await interviewer.turn(
        stage=Stage.FINAL_QUESTION,
        current_question_id="additional_thoughts",
        transcript="Je corrige, surtout le médecin. Dois-je la faire vacciner ?",
        instruction="Close warmly.",
        history=[{"speaker": "participant", "question_id": "decision_source", "text": "Ma famille"}],
        unclear_count=0,
    )
    assert decision.intent == "correction"
    assert decision.correction_question_id == "decision_source"
    assert "Nakoki kopesa toli ya monganga te" in decision.reply


@pytest.mark.parametrize("question", [None, "Whose advice do you follow?"])
async def test_backchannel_code_requires_an_interrupted_question(question):
    interviewer = LunaInterviewer(api_key="test")
    interviewer.client = FakeClient(SimpleNamespace(intent="G"))

    decision = await interviewer.turn(
        stage=Stage.FOLLOW_UP,
        transcript="Mm-hm",
        instruction="",
        history=[],
        unclear_count=0,
        interrupted_question=question,
    )

    assert decision.intent == ("backchannel" if question else "unclear")
    if question:
        assert decision.reply == question
