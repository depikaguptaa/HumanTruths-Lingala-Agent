"""Evidence rules shared by call records and the standalone sample verifier."""


def grounded_findings(findings, turns):
    by_id = {}
    latest_correction = {}
    for turn in turns:
        turn_id = turn["turn_id"]
        if turn_id in by_id:
            return []
        by_id[turn_id] = turn
        if turn["speaker"] == "participant" and turn.get("corrects_turn_id"):
            latest_correction[turn.get("question_id")] = turn_id

    grounded = []
    for finding in findings:
        question = finding.get("question_id")
        answer = finding.get("answer")
        ids = finding.get("evidence_turn_ids")
        if (
            finding.get("status") != "answered"
            or not question
            or not isinstance(answer, str)
            or not answer.strip()
            or not isinstance(ids, list)
            or not ids
            or (question in latest_correction and ids != [latest_correction[question]])
        ):
            continue

        # Every cited turn must independently contain the answer verbatim.
        if all(
            isinstance(turn_id, str)
            and (turn := by_id.get(turn_id)) is not None
            and turn["speaker"] == "participant"
            and turn.get("question_id") == question
            and answer in turn["text"]
            for turn_id in ids
        ):
            grounded.append(finding)
    return grounded


def objective_coverage(findings, skipped_question_ids=()):
    """Summarize validated findings and explicit skips."""
    coverage = dict.fromkeys(
        ("perceptions", "experiences", "trust_influence", "barriers"), "not_touched"
    )
    # Open follow-ups can touch an objective without directly asking about it.
    by_question = {
        "vaccine_perceptions": ("perceptions", "covered"),
        "influences": ("experiences", "touched"),
        "decision_source": ("trust_influence", "covered"),
        "information_needs": ("barriers", "touched"),
    }
    for question in skipped_question_ids:
        if question in by_question:
            coverage[by_question[question][0]] = "skipped"
    for finding in findings:
        match = by_question.get(finding["question_id"])
        if match:
            objective, status = match
            coverage[objective] = status
    return coverage
