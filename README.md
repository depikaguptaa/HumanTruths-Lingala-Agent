# Lingala voice interview

A local Python and Pipecat agent conducts a short interview about vaccine perceptions in Lingala. It asks for verbal consent, checks that the participant is at least 18, asks an open question and a follow-up, then closes the interview. Participants can switch to French, interrupt, skip a question or stop.

In the [sample interview](output/sample-call.json), the caller first names their family as the main influence on their vaccination decisions. They interrupt the next question in French to clarify that they mainly follow their doctor’s advice. The record preserves the first answer, marks the interrupted prompt, and cites the correction in the final finding.

Check those links without credentials or a microphone.

```sh
python3 scripts/verify_sample.py output/sample-call.json
```

This checks the saved record’s structure. It does not replay the audio or assess Lingala fluency.

## Run locally

You need Docker with Compose and API access to OpenAI Responses and ElevenLabs live transcription and text-to-dialogue. The app runs locally. Both the browser and synthetic calls use paid APIs.

1. From the repository root, run `cp .env.example .env`.
2. Set `OPENAI_API_KEY` and `ELEVENLABS_API_KEY` in `.env`. Enable Speech to Text and Text to Speech for ElevenLabs. Scribe v3 Live is the default. For Gladia, set `STT_PROVIDER=gladia` and `GLADIA_API_KEY`. The app also uses `gpt-6-luna` and `eleven_v4_turbo`. Check that your accounts have access to the selected models and configured `ELEVENLABS_VOICE_ID`.
3. Run `docker compose up --build` and wait for the server to start.
4. Choose the [synthetic check](#verify-without-a-microphone) below or open [the Pipecat client](http://localhost:7860/client/). For a browser call, allow microphone access and connect. Use headphones. If the browser connects without audio, use the synthetic check inside Docker. To test interruption, speak while the agent is asking a follow-up.

Use fictional answers. The selected transcription provider receives microphone audio, OpenAI processes participant text and ElevenLabs synthesizes the agent's prompts. The app saves no audio locally.

## Verify without a microphone

The example configuration gives the synthetic caller a separate voice. In an existing setup, copy `ELEVENLABS_CALLER_VOICE_ID` from `.env.example` into `.env` and run `docker compose up -d`. Leave it blank to reuse the interviewer voice. This setting only affects the synthetic caller.

With the server running, open a second terminal in the repository root. This command uses paid APIs and sends synthetic caller audio through WebRTC inside the container.

```sh
docker compose exec -T agent python -u - --execute interrupt < scripts/check_webrtc.py
```

If WebRTC audio is unavailable, run the same scenario through local PCM with ElevenLabs Scribe v3 Live. Replace `interrupt` with `lingala` for a Lingala-only caller or `rich` for a bilingual interview with an interruption, correction and medical advice request.

```sh
docker compose exec -T agent python -u - --execute --pcm interrupt < scripts/check_webrtc.py
```

The interruption check expects a completed interview, extracted answers and an interrupted agent turn. The Lingala-only check runs without an intentional interruption. It prints the call ID and timing measurements.

For a turn-by-turn synthetic caller, run `dynamic` through the local PCM harness. The caller model receives each actual agent turn, answers from a fictional participant persona, and sends the generated speech back through the same interview pipeline.

```sh
docker compose exec -T agent python -u - --execute --pcm --edge-case natural dynamic < scripts/check_webrtc.py
```

Use `--edge-case correction`, `medical_advice`, `hallucination`, `interruption`, `thinking_pause`, `code_switch` or `prompt_injection` to run one focused behavior at a time. These calls make extra paid model and caller TTS requests. Caller simulator usage is printed separately and is not included in the agent call's cost estimate. Fixed scenarios remain available for repeatable protocol and audio regression checks.
The simulator varies between a parent, shift worker and grandparent. Set `CALLER_PERSONA` to `parent`, `worker` or `grandparent` for a specific profile. Correction, medical advice and hallucination scenarios require the parent. Review the transcript to verify the intended behavior occurred.

To verify the correction in the [sample record](output/sample-call.json), run the controlled PCM scenario. It injects a pause in the first research answer and starts the correction during agent playback. The harness checks for an interrupted agent turn and checks that the decision-source finding cites the correction.

```sh
docker compose exec -T agent python -u - --execute --pcm rich < scripts/check_webrtc.py
```

For a separate, model-driven conversation, use the same command with `--edge-case walkthrough dynamic` in place of `rich`. Inspect the resulting record and console output to see which behaviors occurred.

The caller simulator uses `OPENAI_MODEL` unless `OPENAI_SIMULATOR_MODEL` is set.

For protocol tests with mocked providers, run `uv run --frozen python -m pytest -q` with [uv](https://docs.astral.sh/uv/) installed. These tests require no API keys.

## Output

[Sample call](output/sample-call.json) uses Scribe v3 Live with a synthetic caller switching between Lingala and French in the `rich` scenario. The caller interrupts to correct whose advice they follow. The `decision_source` finding cites the correction. It shows the transcript, answers, themes, supporting turn IDs and timings. Each call writes `output/<call_id>.json`. Refusal, unresolved eligibility, underage status and withdrawal produce a minimal record without a transcript.

The JSON measures time from detected speech end to first agent audio on the server. The WebRTC check measures the gap from the caller's last voiced frame to the first audible reply at the receiving peer. It excludes physical speaker delay.

Cost fields are estimates at public list prices, not the plan-credit amount charged to your account. A slow classification can trigger one backup request after `OPENAI_HEDGE_AFTER_MS`, which may increase model cost.

If theme extraction fails, `answers_only` preserves the original answers and evidence without inferred themes.

## Design and limitations

```mermaid
flowchart TD
    A["Caller audio"] --> B["Pipecat speech detection"]
    B --> C["Scribe streaming transcript"]
    C --> D["Luna proposes intent and follow-up"]
    D --> E["Python waits for the turn to finish<br/>and applies interview rules"]
    E --> F["ElevenLabs voices the reply"]
    F --> G["Pipecat plays the reply"]
    B -->|"Caller speaks over the reply"| H["Stop playback and cancel pending reply work"]
    H -->|"Mark the interrupted prompt partial"| I["Call record"]
    E -->|"Save turns and link corrections"| I
    I --> J["Findings cite the current answer"]
```

Python controls consent and adult eligibility. It gives the caller time to finish a thought and uses an approved question if a generated follow-up is invalid.

In Docker, the scripted Lingala/French interview completed with five findings that matched the scripted answers. Across its 11 replies, the median gap from the caller’s last voiced frame to first reply audio was 1,657 ms and p95 was 2,150 ms. The harness measured a 144 ms interruption stop. The separate checked-in sample measured 99 ms. Browser timing can differ.

The consent retest used a rebuilt Docker image. Both ambiguous replies were classified as unclear and the call ended unconfirmed. A clear refusal ended as declined. Neither call stored participant turns. Combining these two retests with the earlier rich, minor, conflicting-age and withdrawal cases gave six expected outcomes in six cases.

### Conversation checks

| Behavior | Verified evidence |
| --- | --- |
| Silence | Controller tests verify one reminder before consent, then closure as unconfirmed. No reminder is sent while the participant is speaking. |
| Unfinished answers | Controller tests verify that fragments are joined after a 900 ms pause and that a first opinion survives a pause of about one second. The scripted Docker call also completed with both parts of the opinion and no premature reply detected. |
| Replies interrupted by new speech | Controller tests verify cancellation at five interview stages, WebRTC buffer flushing, and speculative transcript matching. The controlled Docker call also stopped playback and preserved the correction. Controller regression tests with a mocked Luna verify that a late reply or error from a cancelled request leaves the interview active and produces no speech. |
| Backchannels | Playback stops at voice onset. If Luna classifies the finalized speech as a standalone acknowledgment, the agent repeats the interrupted interview question without saving an answer or advancing. Local tests with mocked provider responses verify the stop, repeat, short answer, and correction paths. In the combined live PCM run, the agent repeated the interrupted clarification and saved no acknowledgment as an answer. The interruption stopped playback in 108 ms. |

In a separate live local PCM correction run, the caller waited for the decision-source prompt before saying “Ma famille.” The interview completed. The correction linked to that answer, and the final decision-source finding cited only the corrected turn about following the doctor’s advice. A rerun of the focused variant completed and again cited only the corrected turn. The local PCM harness measured 112 ms from caller audio onset to the interruption event: about 104 ms to detect speech and 8 ms to stop. Earlier readings of 262 ms locally and 144 ms in Docker used the last voiced frame as a stop proxy, so they are not direct comparisons. The focused variant omitted the planned thinking pause.

One combined live PCM interview also completed with a one-second inserted thinking pause, a backchannel, and an interrupted correction. The agent waited for resumed speech and kept both clauses in one turn. Scribe misheard the second clause, so the agent asked for clarification. The corrected meter measured 108 ms to stop on the backchannel and 131 ms on the correction. The decision-source finding cited only the corrected answer about following the doctor’s advice.

The measured calls and checked-in sample used the same voice for both sides. No native Lingala speaker reviewed the language quality. Scribe sometimes misheard spoken ages, so the agent asks for a yes or no and ends the interview if eligibility remains unclear. Generated themes can introduce assumptions, such as gender in the sample. Check them against the cited turns. Provider failures can leave a call incomplete.
