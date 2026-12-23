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

The synthetic caller uses the same voice as the agent, with French consent and age answers. I compared transcripts and extracted themes with scripted answers. In one six-scenario run, eight of nine findings preserved the intended meaning. A mixed-language answer about side effects was mistranscribed and its theme was left empty. No native speaker reviewed pronunciation or meaning. Provider timeouts and rate limits can interrupt a call.
