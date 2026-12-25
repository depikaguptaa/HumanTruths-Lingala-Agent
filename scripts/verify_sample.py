"""Verify the interrupted correction in the saved synthetic interview."""

import argparse
import json
import sys
from pathlib import Path


# Allow running directly from a fresh checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from humantruths_agent.evidence import grounded_findings, objective_coverage


def verify(record):
    if record.get("outcome") != "completed" or not (
        record.get("consent") is True and record.get("adult_confirmed") is True
    ):
        raise ValueError("Expected a completed interview with both gates confirmed")

    turns = record["turns"]
    positions = {turn["turn_id"]: index for index, turn in enumerate(turns)}
    if len(positions) != len(turns):
        raise ValueError("Turn IDs must be unique")

    if grounded_findings(record["findings"], turns) != record["findings"]:
        raise ValueError("Every finding must cite participant transcript text containing its answer")

    if record.get("objectives") != objective_coverage(
        record["findings"], record.get("skipped_question_ids", ())
    ):
        raise ValueError("Objective coverage must match grounded findings")

    question = "decision_source"
    revisions = [
        (index, turn)
        for index, turn in enumerate(turns)
        if turn.get("question_id") == question and turn.get("corrects_turn_id")
    ]
    if len(revisions) != 1:
        raise ValueError("Expected one decision-source correction")
    index, correction = revisions[0]
    prior_index = positions.get(correction["corrects_turn_id"], -1)
    if not 0 <= prior_index < index - 1:
        raise ValueError("Original answer must precede the interrupted prompt")
    original = turns[prior_index]
    interrupted = turns[index - 1]
    if (
        original["speaker"] != "participant"
        or original["question_id"] != question
        or correction["speaker"] != "participant"
    ):
        raise ValueError("Correction must link to a participant answer on the same question")
    if (
        interrupted["speaker"] != "agent"
        or interrupted.get("interrupted") is not True
        or interrupted.get("delivery") != "partial"
    ):
        raise ValueError("Expected an interrupted prompt immediately before the correction")

    findings = [f for f in record["findings"] if f["question_id"] == question]
    if len(findings) != 1 or (
        findings[0].get("status") != "answered"
        or findings[0].get("answer") != correction["text"]
        or findings[0].get("evidence_turn_ids") != [correction["turn_id"]]
    ):
        raise ValueError("Final finding must cite only the corrected answer")
    return {
        "original_answer": original["text"],
        "interrupted_turn_id": interrupted["turn_id"],
        "correction": correction["text"],
        "finding_evidence": findings[0]["evidence_turn_ids"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(json.loads(args.record.read_text())), ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Sample verification failed: {error}\n")
