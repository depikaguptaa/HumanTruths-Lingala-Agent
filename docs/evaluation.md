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

The suite has 185 offline tests and requires no API keys. It covers protocol enforcement, invalid citations and corrections, saved interruption markers, and conversation edge cases including silence, pauses, and backchannels. Controller tests use mocked model classifications for cases such as ambiguous consent and withdrawal. Run the [sample verifier](../scripts/verify_sample.py) with `python3 scripts/verify_sample.py output/sample-call.json` to check the saved evidence, correction link, and objective coverage.

The [stereo synthetic recording](../output/sample-audio-call.wav) and [matching record](../output/sample-audio-call.json) come from one completed local PCM call. The left channel is the caller, and the right is the interviewer. The agent waited through the inserted one-second pause, and the final finding cites the interrupted correction. Scribe transcribed the caller’s fear of side effects as a question. That changed the vaccine-perceptions finding: its theme says “Question about vaccine side effects” and misses the fear the caller expressed. The saved transcript and finding are unchanged.

The sample recordings and records use the earlier consent wording. The current opening explicitly says the participant can skip a question or stop the interview at any time (`ntango nyonso`).

The same call tried an opt-in 180 ms confirmation window for research playback. Its one acknowledgment caused no audible cutoff, but VAD did not fire for that acknowledgment and Scribe merged its text into the next answer. The correction stopped playback in 283 ms, including about 183 ms after VAD onset. The earlier combined call measured 131 ms on its correction. The audio was generated separately, so the two clips are not a controlled latency comparison. The confirmation window stays disabled by default.

Offline resilience tests hold back media events for two seconds during an active turn and reset the Pipecat queue as a final transcript arrives. They verify evidence attribution and exactly-once recording at those boundaries. They do not simulate a provider socket disconnect.

## Small STT comparison

Four synthetic clips: Lingala consent, Lingala age, a mixed Lingala/French concern, and a French skip. Each clip was synthesized once and streamed as identical 16 kHz mono PCM to both providers, with one session per clip. Character error rate compares case-folded letters and digits against the scripted text. Finalization is the time from the end of the clip to the last final transcript, with no manual commit.

| Provider | Finals | Character errors | Median finalization |
| --- | ---: | ---: | ---: |
| ElevenLabs Scribe v3 Live | 4/4 | 1/118 (0.8%) | 479 ms |
| Gladia Solaria-1 | 4/4 | 10/118 (8.5%) | 943 ms |

Gladia labeled both Lingala-only clips as French and distorted the consent phrase. Both providers preserved the French skip exactly. Scribe returned no language labels in this run, so its language labeling was unscored. Removing spaces for character scoring also hides some segmentation errors, such as Gladia merging words in the age response.

Replay with `uv run --frozen python -m scripts.benchmark_stt --execute` from the repository root. This uses paid APIs and regenerates the synthetic clips. The comparison covers these configurations and four scripted clips. It does not establish native-speaker accuracy or end-to-end call latency.

### Narrowband replay

For a paired replay, each newly synthesized clip was sent at its baseline bandwidth and after 8 kHz downsampling. The narrowband clips were then resampled to each session's 16 kHz input format. This isolates bandwidth without simulating a phone codec or network loss. The replay used Scribe's updated default hints, with `nandimi` removed so the hint list does not explicitly bias transcription toward that consent word.

| Audio bandwidth | Scribe finals / CER / median | Gladia finals / CER / median |
| --- | --- | --- |
| 16 kHz baseline | 4/4 · 0.8% · 436 ms | 3/4 · 26.3% · 676 ms |
| 8 kHz narrowband | 4/4 · 0.8% · 381 ms | 3/4 · 25.4% · 688 ms |

Gladia returned no final for Lingala consent in either condition within the 2.5-second silence window. Missing text counts as deleted characters for CER and is excluded from the latency median. Use `uv run --frozen python -m scripts.benchmark_stt --execute --narrowband` to replay both conditions. Four clips are too few to establish a bandwidth effect.

An offline Smart Turn v3.2 spot check on the recorded Lingala opening answer predicted a completed turn both at the inserted pause and after resumed speech. The pause was a false endpoint for this script. Smart Turn stays off. RNNoise was not run because its optional `pyrnnoise` dependency is absent from the current environment.

## Limitations

The calls use synthetic audio, and no native Lingala speaker reviewed language quality. Verbatim evidence refers to the recorded transcript, which can contain transcription errors. Generated themes can introduce assumptions even when the answer itself is grounded, so reviewers should check them against the cited turns.

1. Set up a native speaker review loop for consent wording, code-switching, interview tone, and whether themes reflect the cited answers. Turn disagreements into regression cases.
2. Build a human-transcribed reference set and continuously track word error rate (WER) for Lingala, French, and mixed turns. Review consent, age, and corrections separately so aggregate WER cannot hide consequential errors.
3. For a future phone deployment, validate consent, withdrawal, and interruption over SIP. Telephony is outside the take-home scope.
