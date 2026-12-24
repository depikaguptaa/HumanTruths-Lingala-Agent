from humantruths_agent.flow import InterviewFlow, Stage


def test_consent_must_precede_age_and_interview() -> None:
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    transition = flow.transition("adult", "I am an adult")
    assert transition.current == Stage.CONSENT
    assert not transition.persist

    consent = flow.transition("consent_yes", "Yes, I agree")
    assert consent.current == Stage.AGE

    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    transition = flow.transition("consent_yes", "Yes, I agree")
    assert transition.current == Stage.AGE
    assert not transition.persist

    transition = flow.transition("adult", "I am 18")
    assert transition.current == Stage.OPENING
    assert transition.persist
    assert flow.adult_confirmed is True


def test_consent_cannot_advance_before_disclosure_delivery() -> None:
    flow = InterviewFlow()

    transition = flow.transition("consent_yes", "Yes")

    assert transition.current == Stage.CLOSED
    assert transition.outcome == "unconfirmed"
    assert flow.consent_confirmed is False


def test_decline_and_underage_do_not_persist_transcript() -> None:
    declined = InterviewFlow()
    declined.mark_consent_disclosure_delivered()
    declined.transition("consent_no", "No")
    assert declined.outcome == "declined"

    ineligible = InterviewFlow()
    ineligible.mark_consent_disclosure_delivered()
    ineligible.transition("consent_yes", "Yes")
    transition = ineligible.transition("minor", "I am 17")
    assert transition.outcome == "ineligible"
    assert not transition.persist


def test_unclear_gate_closes_after_one_clarification() -> None:
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    first = flow.transition("unclear", "Maybe")
    assert first.current == Stage.CONSENT
    assert first.question_id == "consent"
    second = flow.transition("unclear", "I do not know")
    assert second.current == Stage.CLOSED
    assert second.outcome == "unconfirmed"


def test_unclear_follow_up_keeps_question_id_for_final_answer() -> None:
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("consent_yes", "Yes")
    flow.transition("adult", "I am 24")

    first = flow.transition("unclear", "I am not sure what you mean")

    assert first.current == Stage.OPENING
    assert first.question_id == "vaccine_perceptions"
    flow.transition("unclear", "Still unclear")
    assert flow.stage == Stage.FINAL_QUESTION
    assert flow.answer_status["vaccine_perceptions"] == "unclear"


def test_interview_allows_one_followup_and_warm_close() -> None:
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("consent_yes", "Yes")
    flow.transition("adult", "I am 24")
    flow.transition("answer", "My family told me about vaccines")
    assert flow.stage == Stage.FOLLOW_UP
    assert flow.answer_status["vaccine_perceptions"] == "answered"
    flow.transition("answer", "I trust my family")
    assert flow.stage == Stage.FINAL_QUESTION
    final = flow.transition("skip", "Skip")
    assert final.outcome == "completed"
    assert flow.stage == Stage.CLOSED
    assert flow.answer_status["additional_thoughts"] == "skipped"


def test_stop_is_immediate() -> None:
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("consent_yes", "Yes")
    flow.transition("adult", "I am 25")
    transition = flow.transition("stop", "Please stop")
    assert transition.outcome == "withdrawn"
    assert transition.current == Stage.CLOSED


def test_stop_after_consent_is_recorded_as_withdrawal() -> None:
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("consent_yes", "Yes")
    transition = flow.transition("stop", "I changed my mind")
    assert transition.outcome == "withdrawn"


def test_adult_gate_can_capture_a_clear_early_answer() -> None:
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("consent_yes", "Yes")
    transition = flow.transition(
        "adult",
        "I am 24 and my family experience shaped my view of vaccines.",
        early_answer=True,
    )
    assert transition.current == Stage.FOLLOW_UP
    assert transition.question_id == "influences"
    assert flow.answers["vaccine_perceptions"].startswith("I am 24")


def test_correction_to_an_earlier_answer_keeps_the_current_question_open() -> None:
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("consent_yes", "Yes")
    flow.transition("adult", "I am 24")
    flow.transition("answer", "My family shaped my view.")

    transition = flow.transition(
        "correction",
        "Actually, my neighbors shaped my view.",
        correction_question_id="vaccine_perceptions",
    )

    assert transition.current == Stage.FOLLOW_UP
    assert transition.question_id == "influences"
    assert flow.answers["vaccine_perceptions"] == "Actually, my neighbors shaped my view."
    assert flow.answer_status["vaccine_perceptions"] == "answered"


def test_correction_loop_terminates_without_claiming_completion():
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    for intent in ("consent_yes", "adult", "answer"):
        flow.transition(intent, "example")
    for i in range(3):
        flow.transition("correction", str(i), correction_question_id="vaccine_perceptions")
    assert flow.stage == Stage.CLOSED and flow.outcome == "incomplete"


def test_teach_back_cannot_replace_separate_consent():
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("identity", "Is this a hospital?")
    assert flow.checking_identity and not flow.consent_confirmed
    flow.transition("understood", "It's an AI")
    assert flow.stage == Stage.CONSENT and not flow.consent_confirmed
    flow.transition("consent_yes", "I consent")
    assert flow.stage == Stage.AGE and not flow.adult_confirmed


def test_unresolved_identity_closes_even_if_caller_says_yes():
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("identity", "Is this a hospital?")
    result = flow.transition("consent_yes", "Yes")
    assert result.outcome == "unconfirmed" and not result.persist


def test_context_probe_is_bounded_and_keeps_answers_separate():
    flow = InterviewFlow()
    flow.mark_consent_disclosure_delivered()
    flow.transition("consent_yes", "yes")
    flow.transition("adult", "30")
    flow.transition("answer", "concerns")
    for answer, question in [
        ("fever", "information_needs"),
        ("guidance", "decision_source"),
        ("family", "additional_thoughts"),
    ]:
        assert flow.transition("answer", answer, probe_experience=True).question_id == question
    flow.transition("correction", "doctor", correction_question_id="decision_source")
    assert flow.answers == {
        "vaccine_perceptions": "concerns",
        "influences": "fever",
        "information_needs": "guidance",
        "decision_source": "doctor",
    }
    assert flow.transition("advice", "medical?").question_id == "additional_thoughts"
    assert flow.transition("answer", "nothing else").outcome == "completed"
