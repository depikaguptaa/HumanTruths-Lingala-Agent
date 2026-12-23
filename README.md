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

If WebRTC audio is unavailable, run the same scenario through local PCM with ElevenLabs Scribe v3 Live. Replace `interrupt` with `lingala` for a Lingala-only caller.

```sh
docker compose exec -T -e STT_PROVIDER=elevenlabs -e ELEVENLABS_STT_END_OF_TURN_SILENCE_MS=250 -e OPENAI_HEDGE_AFTER_MS=400 agent python -u - --execute --pcm interrupt < scripts/check_webrtc.py
```

The check expects a completed interview, extracted answers and an interrupted agent turn. It prints the call ID and timing measurements.

For protocol tests with mocked providers, run `uv run --frozen pytest -q` with [uv](https://docs.astral.sh/uv/) installed. These tests require no API keys.

## Output

[Sample call](output/sample-call.json) uses Scribe v3 Live with a synthetic caller speaking Lingala. It shows the transcript, answers, themes, supporting turn IDs and timings. Each call writes `output/<call_id>.json`. Refusal, unresolved eligibility, underage status and withdrawal produce a minimal record without a transcript.

The JSON measures time from detected speech end to first agent audio on the server. The WebRTC check measures the gap from the caller's last voiced frame to the first audible reply at the receiving peer. It excludes physical speaker delay.

Cost fields are estimates at public list prices, not the plan-credit amount charged to your account. A slow classification can trigger one backup request after `OPENAI_HEDGE_AFTER_MS`, which may increase model cost.

If theme extraction fails, `answers_only` preserves the original answers and evidence without inferred themes.

## Design and limitations

Pipecat streams audio between the caller, Scribe and ElevenLabs speech synthesis. Luna interprets each answer and selects a follow-up. Python controls question order and requires explicit consent and adult confirmation before the interview. The agent allows extra time for a pause in the first opinion and stops playback when the caller interrupts.

I compared synthetic transcripts and findings with the scripted answers, including mixed French and Lingala, pauses and interruptions. All 14 scenarios reached their expected outcomes. The local PCM harness measured 1,290 ms median and 2,300 ms p95 across 56 replies, including cached prompts. Playback stopped in 90 to 126 ms across three interruptions.

These results come from one run with a 400 ms backup request delay. Caller audio varies between runs. No native Lingala speaker reviewed pronunciation or transcription. Persistent provider failures can leave a call incomplete.
