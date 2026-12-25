import json
import stat
import time

import pytest

from humantruths_agent.evidence import objective_coverage
from humantruths_agent.flow import InterviewFlow
from humantruths_agent.records import CallRecord


def test_pre_eligibility_record_has_no_transcript(tmp_path) -> None:
    record = CallRecord(tmp_path)
    record.add_turn("consent", "participant", "No")
    record.usage.append(
        {
            "provider": "elevenlabs",
            "model": "eleven_v4_turbo",
            "unit": "characters_submitted",
            "quantity": 42,
            "currency": "USD",
            "cost": 0.00168,
            "basis": "public_list_price_estimate",
        }
    )
    path = record.finish("declined", consent=False, adult_confirmed=False)
    payload = json.loads(path.read_text())
    assert payload == {
        "schema_version": 1,
        "objectives": objective_coverage([]),
        "call_id": record.call_id,
        "outcome": "declined",
        "usage": record.usage,
    }
    assert "turns" not in payload


def test_eligible_record_keeps_turns_and_model_ids(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6-luna")
    record = CallRecord(tmp_path)
    turn = record.add_turn("vaccine_perceptions", "participant", "Fictional answer")
    path = record.finish("completed", consent=True, adult_confirmed=True)
    payload = json.loads(path.read_text())
    assert payload["turns"][0]["turn_id"] == turn.turn_id
    assert payload["models"]["llm"] == "gpt-6-luna"
    assert payload["adult_confirmed"] is True
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o700


def test_withdrawal_discards_transcript_even_after_eligibility(tmp_path) -> None:
    record = CallRecord(tmp_path)
    record.add_turn("vaccine_perceptions", "participant", "Sensitive response")
    checkpoint = record.checkpoint()
    assert json.loads(checkpoint.read_text())["turns"]
    stale_temp = tmp_path / f".{checkpoint.name}.stale.tmp"
    stale_temp.write_text("Sensitive response")
    path = record.finish("withdrawn", consent=True, adult_confirmed=True)
    payload = json.loads(path.read_text())
    assert payload == {
        "schema_version": 1,
        "objectives": objective_coverage([]),
        "call_id": record.call_id,
        "outcome": "withdrawn",
    }
    assert record.turns == []
    assert not stale_temp.exists()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_declined_record_does_not_preserve_an_existing_checkpoint(tmp_path) -> None:
    record = CallRecord(tmp_path)
    record.add_turn("vaccine_perceptions", "participant", "Sensitive response")
    checkpoint = record.checkpoint()
    assert checkpoint is not None

    path = record.finish("declined", consent=False, adult_confirmed=False)

    assert json.loads(path.read_text())["outcome"] == "declined"
    assert "Sensitive response" not in path.read_text()
    assert record.turns == []


def test_turn_offsets_keep_supplied_speech_boundaries(tmp_path) -> None:
    origin = time.monotonic()
    record = CallRecord(tmp_path, clock_origin=origin)
    turn = record.add_turn(
        "vaccine_perceptions",
        "participant",
        "Fictional answer",
        start_monotonic=origin + 0.25,
        end_monotonic=origin + 1.75,
    )

    assert turn.start_ms == 250
    assert turn.end_ms == 1750


def test_finish_keeps_only_findings_grounded_in_current_participant_evidence(tmp_path):
    record = CallRecord(tmp_path)
    question = "decision_source"
    original = record.add_turn(question, "participant", "My family.")
    agent = record.add_turn(question, "agent", "My doctor.")
    correction = record.add_turn(question, "participant", "Actually, my doctor.")
    correction.corrects_turn_id = original.turn_id

    def finding(answer, ids):
        return {
            "question_id": question,
            "status": "answered",
            "answer": answer,
            "evidence_turn_ids": ids,
        }

    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("consent_yes", "I agree.")
    flow.transition("adult", "I am 30.")
    flow.transition("skip", "Please skip this question.")
    skipped = tuple(q for q, status in flow.answer_status.items() if status == "skipped")

    supported = finding("Actually, my doctor.", [correction.turn_id])
    record.findings = [
        finding("My family.", [original.turn_id]),
        finding("My doctor.", [agent.turn_id]),
        finding("Actually, my doctor.", [correction.turn_id, original.turn_id]),
        finding("Actually, my doctor.", [correction.turn_id, "missing"]),
        finding("My pharmacist.", [correction.turn_id]),
        finding("Actually, my doctor.", []),
        supported,
    ]
    path = record.finish(
        "completed", consent=True, adult_confirmed=True, skipped_question_ids=skipped
    )
    payload = json.loads(path.read_text())
    assert payload["findings"] == [supported]
    assert payload["skipped_question_ids"] == ["vaccine_perceptions"]
    assert payload["objectives"] == {
        "perceptions": "skipped",
        "experiences": "not_touched",
        "trust_influence": "covered",
        "barriers": "not_touched",
    }


def test_grounded_sample_coverage_matches_all_four_research_objectives():
    from pathlib import Path

    from scripts.verify_sample import verify

    sample = Path(__file__).resolve().parents[1] / "output" / "sample-call.json"
    record = json.loads(sample.read_text())
    result = verify(record)
    assert record["objectives"] == {
        "perceptions": "covered",
        "experiences": "touched",
        "trust_influence": "covered",
        "barriers": "touched",
    }
    revision = next(turn for turn in record["turns"] if turn.get("corrects_turn_id"))
    assert result["finding_evidence"] == [revision["turn_id"]]


@pytest.mark.parametrize("invalid_citation", ["missing", "agent", "wrong-text", "wrong-question"])
def test_one_invalid_citation_drops_otherwise_grounded_finding(tmp_path, invalid_citation):
    record = CallRecord(tmp_path)
    question = "decision_source"
    answer = "My doctor."
    valid = record.add_turn(question, "participant", answer)
    invalid_ids = {
        "missing": "unknown-id",
        "agent": record.add_turn(question, "agent", answer).turn_id,
        "wrong-text": record.add_turn(question, "participant", "My family.").turn_id,
        "wrong-question": record.add_turn("influences", "participant", answer).turn_id,
    }
    record.findings = [{
        "question_id": question,
        "status": "answered",
        "answer": answer,
        "evidence_turn_ids": [valid.turn_id, invalid_ids[invalid_citation]],
    }]
    path = record.finish("completed", consent=True, adult_confirmed=True)
    payload = json.loads(path.read_text())
    assert payload["findings"] == []
    assert set(payload["objectives"].values()) == {"not_touched"}


def test_sample_verifier_runs_from_checkout_without_installing_package():
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-S", "scripts/verify_sample.py", "output/sample-call.json"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["finding_evidence"]
