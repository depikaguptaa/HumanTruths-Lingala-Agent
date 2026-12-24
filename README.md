# Lingala voice interview

A local Python and Pipecat agent conducts a short interview about vaccine perceptions in Lingala. It asks for verbal consent, checks that the participant is at least 18, asks an open question and a follow-up, then closes the interview. Participants can switch to French, interrupt, skip a question or stop.

## Run locally

You need Docker with Compose and API access to OpenAI Responses and ElevenLabs live transcription and text-to-dialogue. The app runs locally. Both the browser and synthetic calls use paid APIs.

1. From the repository root, run `cp .env.example .env`.
2. Set `OPENAI_API_KEY` and `ELEVENLABS_API_KEY` in `.env`. Enable Speech to Text and Text to Speech for ElevenLabs. Scribe v3 Live is the default. For Gladia, set `STT_PROVIDER=gladia` and `GLADIA_API_KEY`. The app also uses `gpt-6-luna` and `eleven_v4_turbo`. Check that your accounts have access to the selected models and configured `ELEVENLABS_VOICE_ID`.
3. Run `docker compose up --build` and wait for the server to start.
4. Choose the [synthetic check](#verify-without-a-microphone) below or open [the Pipecat client](http://localhost:7860/client/). For a browser call, allow microphone access and connect. Use headphones. If the browser connects without audio, use the synthetic check inside Docker. To test interruption, speak while the agent is asking a follow-up.

Use fictional answers. The selected transcription provider receives microphone audio, OpenAI processes participant text and ElevenLabs synthesizes the agent's prompts. The app saves no audio locally.

## Verify without a microphone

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

The caller simulator uses `OPENAI_MODEL` unless `OPENAI_SIMULATOR_MODEL` is set.

For protocol tests with mocked providers, run `uv run --frozen pytest -q` with [uv](https://docs.astral.sh/uv/) installed. These tests require no API keys.

## Output

[Sample call](output/sample-call.json) uses Scribe v3 Live with a synthetic caller switching between Lingala and French in the `rich` scenario. The caller interrupts to correct whose advice they follow. The `decision_source` finding cites the correction. It shows the transcript, answers, themes, supporting turn IDs and timings. Each call writes `output/<call_id>.json`. Refusal, unresolved eligibility, underage status and withdrawal produce a minimal record without a transcript.

The JSON measures time from detected speech end to first agent audio on the server. The WebRTC check measures the gap from the caller's last voiced frame to the first audible reply at the receiving peer. It excludes physical speaker delay.

Cost fields are estimates at public list prices, not the plan-credit amount charged to your account. A slow classification can trigger one backup request after `OPENAI_HEDGE_AFTER_MS`, which may increase model cost.

If theme extraction fails, `answers_only` preserves the original answers and evidence without inferred themes.

## Design and limitations

Pipecat streams audio between the caller, Scribe and ElevenLabs speech synthesis. Luna classifies each answer and generates a brief acknowledgment and a grounded research follow-up in the same request. Python keeps the interview stage and finding IDs, controls consent and adult eligibility, and falls back to an approved question if the generated follow-up is invalid. The agent allows extra time for a pause in the first opinion and stops playback when the caller interrupts.

I ran the scripted `rich` and `advice` interviews over local PCM and compared the transcripts and findings with the caller scripts. Both completed. Across 17 replies, the median gap from the caller’s last voiced frame to the first audible reply was 1,627 ms and p95 was 1,825 ms. Playback stopped 128 ms after the interruption in the sample. Browser timing can differ.

The caller and agent used the same synthetic voice. No native Lingala speaker reviewed the language quality. Scribe sometimes misheard spoken ages, so the agent asks for a yes or no and ends the interview if eligibility remains unclear. Generated themes can introduce assumptions, such as gender in the sample. Check them against the cited turns. Provider failures can leave a call incomplete.
