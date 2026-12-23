"""Enumerate protocol orders with at most one backward correction per call."""

from collections import Counter
from copy import deepcopy

from humantruths_agent.flow import Intent, InterviewFlow, Stage

QUESTIONS = {
    Stage.OPENING: "vaccine_perceptions",
    Stage.FOLLOW_UP: "influences",
    Stage.FINAL_QUESTION: "additional_thoughts",
}


def test_call_orders():
    outcomes = Counter()

    def walk(flow, path, corrected=False, clarified=False):
        if flow.stage == Stage.CLOSED:
            outcomes[flow.outcome] += 1
            for intent in Intent:
                frozen = deepcopy(flow)
                assert not frozen.transition(intent, "late").persist
                assert vars(frozen) == vars(flow)
            return
        assert len(path) < 15, path
        stage = flow.stage
        for intent in flow.allowed_intents():
            options = [{}]
            if intent == Intent.ADULT:
                options.append({"early_answer": True})
            if intent == Intent.CORRECTION:
                if corrected:
                    continue
                options = [{"correction_question_id": q} for q in flow.answers]
            for args in options:
                child = deepcopy(flow)
                trace = [*path, (stage, intent, args)]
                result = child.transition(intent, str(len(path)), **args)
                if result.persist or child.stage in QUESTIONS or child.answers:
                    assert child.consent_disclosure_delivered and child.consent_confirmed, trace
                    assert child.adult_confirmed, trace
                if intent == Intent.STOP:
                    assert child.outcome == ("withdrawn" if flow.consent_confirmed else "declined")
                if intent == Intent.MINOR:
                    assert child.outcome == "ineligible"
                if intent == Intent.CONSENT_NO:
                    assert child.outcome == "declined"
                if intent == Intent.ADVICE:
                    assert child.answers == flow.answers and not result.record_answer
                    if flow.advice_requests == 2:
                        assert child.outcome == "incomplete" and child.stage == Stage.CLOSED
                    else:
                        assert child.stage == stage and child.outcome is None
                if intent == Intent.UNCLEAR:
                    assert (child.stage == stage) == (not clarified), trace
                if intent == Intent.CORRECTION:
                    assert child.stage == stage and result.question_id == QUESTIONS[stage], trace
                    assert child.answers[args["correction_question_id"]] == str(len(path))
                if args.get("early_answer"):
                    assert child.stage == Stage.FOLLOW_UP
                walk(
                    child,
                    trace,
                    corrected or intent == Intent.CORRECTION,
                    child.stage == stage and (clarified or intent == Intent.UNCLEAR),
                )

    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    walk(flow, [])
    print("Terminal paths:", outcomes.total(), dict(outcomes))
    assert set(outcomes) == {
        "completed",
        "withdrawn",
        "declined",
        "ineligible",
        "unconfirmed",
        "incomplete",
    }


def test_unfinished_disclosure_blocks_every_intent():
    for intent in [*Intent, "invalid"]:
        flow = InterviewFlow()
        result = flow.transition(intent, "fictional", early_answer=True)
        assert result.outcome == "unconfirmed" and not result.persist
        assert not flow.consent_confirmed and not flow.answers


async def test_cold_start_before_offer(monkeypatch):
    import runpy
    from pathlib import Path

    import httpx

    harness = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_webrtc.py"))

    attempts = []

    async def get(self, url):
        attempts.append(url)
        if len(attempts) == 1:
            raise httpx.ReadError("startup")
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    await harness["wait_for_server"](7860)
    assert attempts == ["http://127.0.0.1:7860/client/"] * 2


def test_interruption_plan_is_per_call_and_does_not_repeat_on_clarification():
    import runpy
    from pathlib import Path

    plan = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_webrtc.py"))[
        "planned_interruptions"
    ]
    remaining = plan("double")
    assert remaining == {"mixed", "why"}
    remaining.discard("mixed")
    remaining.discard("why")
    assert "why" not in remaining
    assert plan("double") == {"mixed", "why"}
    assert plan("interrupt") == {"mixed"}
    assert not plan("normal")


async def test_pcm_preserves_duration_at_recognition_rate():
    import runpy
    from pathlib import Path

    harness = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_webrtc.py"))
    caller = harness["CallerTrack"]()
    resampler = harness["pcm_resampler"]()
    frames = resampler.resample(await caller.recv()) + resampler.resample(None)
    assert all(frame.sample_rate == 16000 for frame in frames)
    assert sum(frame.samples for frame in frames) == 320  # 20 ms
