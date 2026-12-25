# Research evaluation

## Protocol rules

The model classifies participant speech. Python applies the following rules to the resulting decisions and the saved record.

- Research questions open only after verbal consent and confirmation that the participant is at least 18. Unresolved or ambiguous replies keep the gates closed. If either gate remains unconfirmed, the final record contains no participant content.
- Explicit withdrawal ends the call. A statement about stopping vaccines or vaccination is research content when it does not request an end to participation.
- At the gates, silence triggers one reminder. Continued silence closes the call as `unconfirmed`.
- After a correction, only the latest correcting turn can support the finding for that question.
- Objective coverage comes from findings that pass verbatim evidence validation and explicit skips recorded by Python.

- Before speech, Python checks that a generated question is labeled for the next open protocol topic.
- Drafts targeting answered or skipped topics, missing a valid topic label, or containing multiple question marks fall back to an approved fixed reply.
- The saved turn metric records the fallback reason. Topic labels come from the model.

## Evidence and findings

A finding is retained only when every `evidence_turn_id` resolves to a participant turn for the same question and the answer appears verbatim in each cited turn. After a correction, the finding may cite only the latest correcting turn for that question. The original answer remains in the transcript, linked by `corrects_turn_id`. Themes are interpretations. Reviewers should check them against the cited participant turns.

The [sample verifier](../scripts/verify_sample.py) checks the saved record against these rules. [Offline tests](../tests/test_records.py) cover missing citations, agent turns, mismatched text or questions, and superseded answers. In the [sample call](../output/sample-call.json), the participant interrupts in French to revise whose advice they follow. The `decision_source` finding cites only the corrected turn about following their doctor’s advice.

## Objective coverage

The final record reports `covered`, `touched`, `not_touched`, or `skipped` for each objective. Grounded findings take precedence over explicit skips. The optional `skipped_question_ids` field records which questions were skipped.

| Objective | Research focus | Sample status |
| --- | --- | --- |
| `perceptions` | Views of vaccines and what shapes them | `covered` |
| `experiences` | Personal or family experiences | `touched` |
| `trust_influence` | Whose advice guides decisions | `covered` |
| `barriers` | Concerns, information gaps, or support needs | `touched` |

`touched` indicates indirect evidence from a related question. These statuses describe which objectives received evidence in one interview. See the [research design](../README.md#research-design).

## Measured interruption and turn-taking behavior

**108 ms for a backchannel and 131 ms for an interrupted correction** in one live local PCM interview with synthetic caller audio. The corrected harness measured from caller audio onset to the interruption event. Earlier readings span **99–144 ms** across the previous sample and an earlier Docker run. These are two historical observations. The 144 ms Docker run used the last voiced frame as a stop proxy, which differs from the corrected meter. See [measurement details](../README.md#design-and-limitations).

- **Interrupted correction.** The interrupted prompt is marked `partial` and `interrupted` in the record. The final finding cites the correction.
- **Thinking pause.** Offline tests check fragment joining after a 900 ms pause. In a live PCM test with an inserted one-second pause, the agent waited and kept both clauses in one turn. Scribe misheard the second clause, so the agent asked for clarification.
- **Backchannel.** Playback stops on detected speech. When the final transcript is classified as a standalone acknowledgment, the agent repeats the interrupted prompt without saving an answer or advancing. The combined PCM run verified that recovery.

See the [conversation checks](../README.md#conversation-checks) for the distinction between offline regressions and live observations.

## Testing

The suite has 182 offline tests and requires no API keys. It covers protocol enforcement, invalid citations and corrections, saved interruption markers, and conversation edge cases including silence, pauses, and backchannels. Controller tests use mocked model classifications for cases such as ambiguous consent and withdrawal. Run the [sample verifier](../scripts/verify_sample.py) with `python3 scripts/verify_sample.py output/sample-call.json` to check the saved evidence, correction link, and objective coverage.

## Limitations

The calls use synthetic audio, and no native Lingala speaker reviewed language quality. Verbatim evidence refers to the recorded transcript, which can contain transcription errors. Generated themes can introduce assumptions even when the answer itself is grounded, so reviewers should check them against the cited turns.

1. Set up a native speaker review loop for consent wording, code-switching, interview tone, and whether themes reflect the cited answers. Turn disagreements into regression cases.
2. Build a human-transcribed reference set and continuously track word error rate (WER) for Lingala, French, and mixed turns. Review consent, age, and corrections separately so aggregate WER cannot hide consequential errors.
3. For a future phone deployment, validate consent, withdrawal, and interruption over SIP. Telephony is outside the take-home scope.
