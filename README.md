# Lingala voice interview

A local Python and Pipecat agent conducts a short interview about vaccine perceptions in Lingala. It asks for verbal consent, checks that the participant is at least 18, asks an open question and a follow-up, then closes the interview. Participants can switch to French, interrupt, skip a question or stop.

## Run locally

You need Docker with Compose and API access to Gladia live transcription, OpenAI Responses and ElevenLabs text-to-dialogue. The app runs locally. Both the browser and synthetic calls use paid APIs.

1. From the repository root, run `cp .env.example .env`.
2. Set `GLADIA_API_KEY`, `OPENAI_API_KEY` and `ELEVENLABS_API_KEY` in `.env`. The defaults use `solaria-1`, `gpt-6-luna` and `eleven_v4_turbo`. Check that your accounts have access to these models and the configured `ELEVENLABS_VOICE_ID`. Replace the voice ID if needed.
3. Run `docker compose up --build` and wait for the server to start.
4. Choose the [synthetic check](#verify-without-a-microphone) below or open [the Pipecat client](http://localhost:7860/client/). For a browser call, allow microphone access and connect. Use headphones. If the browser connects without audio, use the synthetic check inside Docker. To test interruption, speak while the agent is asking a follow-up.

Use fictional answers. Gladia receives microphone audio, OpenAI processes participant text and ElevenLabs synthesizes the agent's prompts. The app saves no audio locally.

## Verify without a microphone

With the server running, open a second terminal in the repository root. This command uses paid APIs and sends synthetic caller audio through WebRTC inside the container.

```sh
docker compose exec -T agent python -u - --execute interrupt < scripts/check_webrtc.py
```

The check expects a completed interview, successful extraction and an interrupted agent turn. It prints the call ID and timing measurements.

For protocol tests with mocked providers, run `uv run --frozen pytest -q` with [uv](https://docs.astral.sh/uv/) installed. These tests require no API keys.

## Output

[Sample call](output/sample-call.json) shows the transcript, answers, themes, supporting turn IDs and timings. Each call writes `output/<call_id>.json`. Refusal, unresolved eligibility, underage status and withdrawal produce a minimal record without a transcript.

The JSON measures time from detected speech end to first agent audio on the server. The WebRTC check measures the gap from the caller's last voiced frame to the first audible reply at the receiving peer. It excludes physical speaker delay.

## Design and limitations

Python enforces consent, age and interview order. Gladia transcribes Lingala and French. GPT-6 Luna classifies replies and selects from predefined Lingala probes to keep wording consistent. ElevenLabs streams speech. Silero detects speech onset so Pipecat can cancel playback when the participant interrupts.

The synthetic caller uses ElevenLabs speech with scripted French consent and age answers, then Lingala/French interview answers. The harness synthesizes caller audio again on each run, so word-error comparisons across runs are directional rather than controlled. In the latest 13-scenario run, 12 calls reached their expected outcome. The declined-consent call ended incomplete after a provider connection failure. A separate interruption rerun extracted the recognizable French topic “effets secondaires”, while Gladia still mistranscribed the surrounding Lingala words. A small manual review of the full run found 21 of 24 answer fields acceptable. These results are preliminary, not native-speaker validation. Henri confirmed synthetic Lingala is acceptable for this demo and asked that evaluation assumptions and limitations be documented. No native speaker reviewed pronunciation or meaning. Provider timeouts and rate limits can interrupt a call.

The latest synthetic run measured a 1,274 ms median and 2,423 ms p95 from the caller’s last voiced frame to the first audible agent reply across 52 response turns. These are local synthetic-call results and do not predict production performance. A separate matched three-call run measured interruption stop times of 241 to 262 ms. Automated tests passed 68/68. The current extraction fix and prompt change were verified with one additional interruption replay. The full scenario suite has not been rerun after that final prompt change.
