# Research evaluation

## Evidence integrity

A finding is retained only when every `evidence_turn_id` resolves to a participant turn for the same question and the answer appears verbatim in each cited turn. After a correction, the finding may cite only the latest correcting turn for that question. The original answer remains in the transcript, linked by `corrects_turn_id`.

The [sample verifier](../scripts/verify_sample.py) checks the saved record against these rules. [Offline tests](../tests/test_records.py) cover missing citations, agent turns, mismatched text or questions, and superseded answers. In the [sample call](../output/sample-call.json), the participant interrupts in French to revise whose advice they follow. The `decision_source` finding cites only the corrected turn about following their doctor’s advice.

## Objective coverage

The final record reports `covered`, `touched`, or `not_touched` for each objective. Coverage is derived only from grounded findings, using the question each finding answers.

| Objective | Research focus | Sample status |
| --- | --- | --- |
| `perceptions` | Views of vaccines and what shapes them | `covered` |
| `experiences` | Personal or family experiences | `touched` |
| `trust_influence` | Whose advice guides decisions | `covered` |
| `barriers` | Concerns, information gaps, or support needs | `touched` |

`touched` indicates indirect evidence from a related question. These statuses describe which objectives received evidence in one interview. See the [research design](../README.md#research-design).

## Measured interruption and turn-taking behavior

**108 ms for a backchannel and 131 ms for an interrupted correction** in one live local PCM interview with synthetic caller audio. The corrected harness measured from caller audio onset to the interruption event. Earlier readings span **99–144 ms** across the checked-in sample and Docker run. These are two historical observations. The 144 ms Docker run used the last voiced frame as a stop proxy, which differs from the corrected meter. See [measurement details](../README.md#design-and-limitations).

- **Interrupted correction.** The interrupted prompt is marked `partial` and `interrupted` in the record. The final finding cites the correction.
- **Thinking pause.** Offline tests check fragment joining after a 900 ms pause. In a live PCM test with an inserted one-second pause, the agent waited and kept both clauses in one turn. Scribe misheard the second clause, so the agent asked for clarification.
- **Backchannel.** Playback stops on detected speech. When the final transcript is classified as a standalone acknowledgment, the agent repeats the interrupted prompt without saving an answer or advancing. The combined PCM run verified that recovery.

See the [conversation checks](../README.md#conversation-checks) for the distinction between offline regressions and live observations.

## Limitations and next steps

The calls use synthetic audio, and no native Lingala speaker reviewed language quality. Verbatim evidence refers to the recorded transcript, which can contain transcription errors. Generated themes can introduce assumptions even when the answer itself is grounded, so reviewers should check them against the cited turns.

1. Set up a native speaker review loop for consent wording, code-switching, interview tone, and whether themes reflect the cited answers. Turn disagreements into regression cases.
2. Build a human-transcribed reference set and continuously track word error rate (WER) for Lingala, French, and mixed turns. Review consent, age, and corrections separately so aggregate WER cannot hide consequential errors.
3. For a future phone deployment, validate consent, withdrawal, and interruption over SIP. Telephony is outside the take-home scope.
