import runpy
from pathlib import Path

ev = runpy.run_path(str(Path(__file__).parents[1] / "scripts/evaluate.py"))
q = "vaccine_perceptions"


def test_dropped_and_split_mixed():
    score = ev["score_words"]
    assert score(["mixed"], []) == (7, 7, [7, 7])
    turns = [
        dict(question_id=q, text=x) for x in ("Nazali na mituna", "sur les effets secondaires")
    ]
    assert score(["mixed"], turns) == (0, 7, [0, 7])
    assert score(["fear"], [])[2] == [3, 3]


def test_grounded_and_reviewed():
    t = dict(turn_id="a", speaker="participant", question_id=q, text="Makanisi")
    f = dict(
        question_id=q,
        answer=t["text"],
        themes=["Opinion"],
        status="answered",
        evidence_turn_ids=["a"],
    )
    d = dict(turns=[t], findings=[f])
    grade = ev["extraction"]
    assert grade(d, {})[q] is None
    assert grade(d, {q: True})[q]
    assert not grade(d, {q: False})[q]
    for field, value in [("answer", "invented"), ("themes", []), ("evidence_turn_ids", ["b"])]:
        assert not grade(dict(d, findings=[dict(f, **{field: value})]), {q: True})[q]


def test_tts_latency_excludes_zero_cost_cached_replies():
    metrics = [
        {"response_kind": "dynamic", "stage_offsets_ms": {"tts_first_audio_ms": 172}},
        {"response_kind": "prompt_cache", "stage_offsets_ms": {"tts_first_audio_ms": 0}},
    ]
    assert ev["stage_stats"](metrics, "tts_first_audio_ms", "dynamic") == [1, 172, 172]


def test_connection_report_counts_scribe_and_dialogue_tts_recovery():
    log = "\n".join(
        [
            "MultilingualScribeLiveSTTService#0 connection attempt 1 failed",
            "MultilingualScribeLiveSTTService#0 reconnected successfully on attempt 1",
            "ResilientDialogueTTSService#0 connection attempt 1 failed",
            "ElevenLabs session started",
        ]
    )
    report = ev["connection_stats"](log)
    assert report["scribe_stt"] == {
        "failed_connection_attempts": 1,
        "successful_reconnects": 1,
    }
    assert report["elevenlabs_tts"]["failed_connection_attempts"] == 1
    assert report["scribe_session_started_messages"] == 1


def test_lingala_only_reference_uses_correct_question_ids():
    labels = ["ln_consent", "ln_adult", "ln_answer", "ln_why", "ln_last"]
    questions = ["consent", "age", q, "influences", "additional_thoughts"]
    turns = [dict(question_id=k, text=ev["REF"][label]) for k, label in zip(questions, labels)]
    errors, total, mixed = ev["score_words"](labels, turns)
    assert errors == 0 and total > 0 and mixed is None


def test_review_cannot_validate_superseded_evidence():
    old = dict(turn_id="old", speaker="participant", question_id=q, text="Agree")
    new = dict(old, turn_id="new", text="Disagree", corrects_turn_id="old")
    finding = dict(
        question_id=q,
        status="answered",
        answer="Agree",
        themes=["agree"],
        evidence_turn_ids=["old"],
    )
    record = dict(turns=[old, new], findings=[finding])
    assert ev["extraction"](record, {q: True})[q] is False
    finding.update(answer="Disagree", themes=["disagree"], evidence_turn_ids=["new"])
    assert ev["extraction"](record, {q: True})[q] is True


def test_review_rejects_retained_refusal_transcript(tmp_path):
    import json

    uid = "a" * 36
    client = f"CASE decline 1\nfinished 2\n{uid} declined\n"
    path = tmp_path / f"{uid}.json"
    path.write_text(json.dumps(dict(outcome="declined", turns=[dict(speaker="participant")])))
    assert not ev["evaluate"](client, "", {}, tmp_path)
    path.write_text(json.dumps(dict(outcome="declined")))
    assert ev["evaluate"](client, "", {}, tmp_path)
