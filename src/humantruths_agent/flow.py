"""Deterministic interview protocol. The model can classify and phrase, but never choose state."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Stage(StrEnum):
    CONSENT = "consent"
    AGE = "age"
    OPENING = "opening"
    FOLLOW_UP = "follow_up"
    FINAL_QUESTION = "final_question"
    CLOSED = "closed"


class Intent(StrEnum):
    IDENTITY = "identity"
    UNDERSTOOD = "understood"
    CONSENT_YES = "consent_yes"
    CONSENT_NO = "consent_no"
    ADULT = "adult"
    MINOR = "minor"
    ANSWER = "answer"
    CORRECTION = "correction"
    SKIP = "skip"
    ADVICE = "advice"
    STOP = "stop"
    UNCLEAR = "unclear"


@dataclass(frozen=True)
class Transition:
    previous: Stage
    current: Stage
    outcome: str | None
    question_id: str | None
    persist: bool
    speak_instruction: str
    record_answer: bool = False


class InterviewFlow:
    """Owns consent, eligibility and question progression without model-controlled states."""

    def __init__(self) -> None:
        self.stage = Stage.CONSENT
        self.outcome: str | None = None
        self.consent_confirmed = False
        self.consent_disclosure_delivered = False
        self.adult_confirmed = False
        self.clarifications = 0
        self.advice_requests = 0
        self.corrections = 0
        self.follow_up = "influences"
        self.checking_identity = False
        self.identity_explained = False
        self.answers: dict[str, str | None] = {}
        self.answer_status: dict[str, str] = {}

    def mark_consent_disclosure_delivered(self) -> None:
        """Allow the consent gate only after the disclosure finishes playing."""
        self.consent_disclosure_delivered = True

    def allowed_intents(self) -> set[Intent]:
        if self.stage == Stage.CONSENT:
            return {
                Intent.CONSENT_YES,
                Intent.CONSENT_NO,
                Intent.UNCLEAR,
                Intent.ADVICE,
                Intent.STOP,
            }
        if self.stage == Stage.AGE:
            return {Intent.ADULT, Intent.MINOR, Intent.ADVICE, Intent.UNCLEAR, Intent.STOP}
        if self.stage in {
            Stage.OPENING,
            Stage.FOLLOW_UP,
            Stage.FINAL_QUESTION,
        }:
            return {
                Intent.ANSWER,
                Intent.CORRECTION,
                Intent.SKIP,
                Intent.UNCLEAR,
                Intent.ADVICE,
                Intent.STOP,
            }
        return set()

    def transition(
        self,
        raw_intent: str,
        transcript: str,
        *,
        early_answer: bool = False,
        correction_question_id: str | None = None,
        probe_experience: bool = False,
    ) -> Transition:
        previous = self.stage
        try:
            intent = Intent(raw_intent)
        except ValueError:
            intent = Intent.UNCLEAR

        if self.stage == Stage.CLOSED:
            return Transition(previous, self.stage, self.outcome, None, False, "")

        if self.stage == Stage.CONSENT and not self.consent_disclosure_delivered:
            self.stage = Stage.CLOSED
            self.outcome = "unconfirmed"
            return Transition(
                previous,
                self.stage,
                self.outcome,
                None,
                False,
                "End because the consent disclosure was not fully delivered.",
            )

        if intent == Intent.ADVICE:
            self.advice_requests += 1
            if self.advice_requests > 2:
                self.stage = Stage.CLOSED
                self.outcome = "incomplete"
                return Transition(
                    previous, self.stage, self.outcome, None, self.adult_confirmed, "Close warmly."
                )
            question = {
                Stage.CONSENT: "consent",
                Stage.AGE: "age",
                Stage.OPENING: "vaccine_perceptions",
                Stage.FOLLOW_UP: self.follow_up,
                Stage.FINAL_QUESTION: "additional_thoughts",
            }[previous]
            return Transition(
                previous,
                previous,
                None,
                question,
                self.adult_confirmed,
                "Decline medical advice and repeat the question.",
            )

        if intent == Intent.STOP:
            self.stage = Stage.CLOSED
            self.outcome = "withdrawn" if self.consent_confirmed else "declined"
            return Transition(
                previous,
                self.stage,
                self.outcome,
                None,
                self.adult_confirmed,
                "Thank the participant warmly and confirm the interview has stopped.",
            )

        if self.stage == Stage.CONSENT:
            if intent == Intent.IDENTITY and not self.identity_explained:
                self.identity_explained = self.checking_identity = True
                return Transition(
                    previous, previous, None, "consent", False, "Check understanding."
                )
            if self.checking_identity and intent not in {Intent.CONSENT_NO, Intent.STOP}:
                if intent == Intent.UNDERSTOOD:
                    self.checking_identity = False
                    return Transition(
                        previous, previous, None, "consent", False, "Request consent separately."
                    )
                self.stage = Stage.CLOSED
                self.outcome = "unconfirmed"
                return Transition(
                    previous, self.stage, self.outcome, None, False, "Close without consent."
                )
            if intent == Intent.CONSENT_YES:
                self.consent_confirmed = True
                self.clarifications = 0
                self.stage = Stage.AGE
                return Transition(
                    previous,
                    self.stage,
                    None,
                    None,
                    False,
                    "Acknowledge consent and ask whether the participant is at least 18 years old.",
                )
            if intent == Intent.CONSENT_NO:
                self.stage = Stage.CLOSED
                self.outcome = "declined"
                return Transition(
                    previous,
                    self.stage,
                    self.outcome,
                    None,
                    False,
                    "Thank the participant and end immediately.",
                )
            return self._unclear(previous, "Ask once whether they agree to participate.")

        if self.stage == Stage.AGE:
            if intent == Intent.ADULT:
                self.adult_confirmed = True
                self.clarifications = 0
                if early_answer:
                    self.answers["vaccine_perceptions"] = transcript
                    self.answer_status["vaccine_perceptions"] = "answered"
                    self.stage = Stage.FOLLOW_UP
                    return Transition(
                        previous,
                        self.stage,
                        None,
                        "influences",
                        True,
                        "Ask what shaped that view.",
                    )
                self.stage = Stage.OPENING
                return Transition(
                    previous,
                    self.stage,
                    None,
                    "vaccine_perceptions",
                    True,
                    "Welcome them, then ask what comes to mind when they hear about vaccines.",
                )
            if intent == Intent.MINOR:
                self.stage = Stage.CLOSED
                self.outcome = "ineligible"
                return Transition(
                    previous,
                    self.stage,
                    self.outcome,
                    None,
                    False,
                    "Thank them and explain kindly that this interview is for adults. End now.",
                )
            return self._unclear(previous, "Clarify once whether they are 18 or older.")

        if intent in {Intent.ANSWER, Intent.CORRECTION}:
            current_question = {
                Stage.OPENING: "vaccine_perceptions",
                Stage.FOLLOW_UP: self.follow_up,
                Stage.FINAL_QUESTION: "additional_thoughts",
            }[self.stage]
            if (
                intent == Intent.CORRECTION
                and correction_question_id in self.answer_status
                and correction_question_id != current_question
            ):
                self.corrections += 1
                if self.corrections > 2:
                    self.stage = Stage.CLOSED
                    self.outcome = "incomplete"
                    return Transition(
                        previous, self.stage, self.outcome, None, True, "Close warmly."
                    )
                self.answers[correction_question_id] = transcript
                self.answer_status[correction_question_id] = "answered"
                return Transition(
                    previous,
                    self.stage,
                    None,
                    current_question,
                    True,
                    "Confirm the correction and repeat the current question neutrally.",
                )
            self.answers[current_question] = transcript
            self.answer_status[current_question] = "answered"
            self.clarifications = 0
            if self.stage == Stage.OPENING:
                self.stage = Stage.FOLLOW_UP
                return Transition(
                    previous,
                    self.stage,
                    None,
                    "influences",
                    True,
                    "Ask one brief, neutral follow-up grounded in the participant's last answer.",
                )
            if self.stage == Stage.FOLLOW_UP:
                if self.follow_up == "influences" and probe_experience:
                    self.follow_up = "information_needs"
                    return Transition(
                        previous, previous, None, self.follow_up, True, "Probe the experience."
                    )
                if self.follow_up == "information_needs":
                    self.follow_up = "decision_source"
                    return Transition(
                        previous, previous, None, self.follow_up, True, "Ask who shapes decisions."
                    )
                self.stage = Stage.FINAL_QUESTION
                return Transition(
                    previous,
                    self.stage,
                    None,
                    "additional_thoughts",
                    True,
                    "Ask whether they have anything else to add about their views or experience.",
                )
            self.stage = Stage.CLOSED
            self.outcome = "completed"
            return Transition(
                previous,
                self.stage,
                self.outcome,
                None,
                True,
                "Thank them warmly and close the interview.",
            )

        if intent == Intent.SKIP:
            question = {
                Stage.OPENING: "vaccine_perceptions",
                Stage.FOLLOW_UP: self.follow_up,
                Stage.FINAL_QUESTION: "additional_thoughts",
            }[self.stage]
            self.answers[question] = None
            self.answer_status[question] = "skipped"
            self.clarifications = 0
            if self.stage == Stage.OPENING:
                self.stage = Stage.FINAL_QUESTION
                return Transition(
                    previous,
                    self.stage,
                    None,
                    "additional_thoughts",
                    True,
                    "Respect the skip and ask whether they would like to add anything else.",
                )
            if self.stage == Stage.FOLLOW_UP:
                self.stage = Stage.FINAL_QUESTION
                return Transition(
                    previous,
                    self.stage,
                    None,
                    "additional_thoughts",
                    True,
                    "Respect the skip and ask whether they would like to add anything else.",
                )
            self.stage = Stage.CLOSED
            self.outcome = "completed"
            return Transition(
                previous,
                self.stage,
                self.outcome,
                None,
                True,
                "Respect the skip and thank them warmly.",
            )

        return self._unclear(previous, "Ask once for clarification or offer to skip.")

    def _unclear(self, previous: Stage, instruction: str) -> Transition:
        self.clarifications += 1
        if self.clarifications <= 1:
            question_id = {
                Stage.CONSENT: "consent",
                Stage.AGE: "age",
                Stage.OPENING: "vaccine_perceptions",
                Stage.FOLLOW_UP: self.follow_up,
                Stage.FINAL_QUESTION: "additional_thoughts",
            }[self.stage]
            return Transition(
                previous,
                self.stage,
                None,
                question_id,
                self.adult_confirmed,
                instruction,
            )
        if self.stage == Stage.CONSENT:
            self.stage = Stage.CLOSED
            self.outcome = "unconfirmed"
            return Transition(
                previous,
                self.stage,
                self.outcome,
                None,
                False,
                "Thank them and end because consent was not clear.",
            )
        if self.stage == Stage.AGE:
            self.stage = Stage.CLOSED
            self.outcome = "unconfirmed"
            return Transition(
                previous,
                self.stage,
                self.outcome,
                None,
                False,
                "Thank them and end because adult eligibility was not confirmed.",
            )
        question = {
            Stage.OPENING: "vaccine_perceptions",
            Stage.FOLLOW_UP: self.follow_up,
            Stage.FINAL_QUESTION: "additional_thoughts",
        }[self.stage]
        self.answers[question] = None
        self.answer_status[question] = "unclear"
        self.clarifications = 0
        if self.stage == Stage.FINAL_QUESTION:
            self.stage = Stage.CLOSED
            self.outcome = "completed"
            return Transition(
                previous,
                self.stage,
                self.outcome,
                None,
                True,
                "Thank them warmly and close the interview.",
            )
        self.stage = Stage.FINAL_QUESTION
        return Transition(
            previous,
            self.stage,
            None,
            "additional_thoughts",
            True,
            "Respect the uncertainty and ask whether they would like to add anything else.",
        )
