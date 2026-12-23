# Lingala voice interview

A local Python and Pipecat agent conducts a short interview about vaccine perceptions in Lingala. It asks for verbal consent, checks that the participant is at least 18, asks an open question and a follow-up, then closes the interview. Participants can switch to French, interrupt, skip a question or stop.

## Run locally

You need Docker with Compose and API access to Gladia or ElevenLabs live transcription, OpenAI Responses and ElevenLabs text-to-dialogue. The app runs locally. Both the browser and synthetic calls use paid APIs.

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

If WebRTC audio is unavailable, run the same scenario through local PCM with ElevenLabs Scribe v3 Live. This requires Speech to Text access.

```sh
docker compose exec -T -e STT_PROVIDER=elevenlabs -e ELEVENLABS_STT_END_OF_TURN_SILENCE_MS=250 -e OPENAI_HEDGE_AFTER_MS=400 agent python -u - --execute --pcm interrupt < scripts/check_webrtc.py
```

The check expects a completed interview, successful extraction and an interrupted agent turn. It prints the call ID and timing measurements.

For protocol tests with mocked providers, run `uv run --frozen pytest -q` with [uv](https://docs.astral.sh/uv/) installed. These tests require no API keys.

## Output

[Sample call](output/sample-call.json) uses Scribe v3 Live with a mostly French synthetic caller and one mixed Lingala/French answer. It shows the transcript, answers, themes, supporting turn IDs and timings. Each call writes `output/<call_id>.json`. Refusal, unresolved eligibility, underage status and withdrawal produce a minimal record without a transcript.

The JSON measures time from detected speech end to first agent audio on the server. The WebRTC check measures the gap from the caller's last voiced frame to the first audible reply at the receiving peer. It excludes physical speaker delay.

Cost fields are estimates at public list prices, not the plan-credit amount charged to your account. A slow classification can trigger one backup request after `OPENAI_HEDGE_AFTER_MS`, which may increase model cost.

If theme extraction fails, `answers_only` preserves the original answers and evidence without inferred themes.

For a Lingala-only caller, run `docker compose exec -T -e STT_PROVIDER=gladia -e GLADIA_LINGALA_ONLY=1 agent python -u - --execute --pcm lingala < scripts/check_webrtc.py`. This local audio check disables French recognition and uses the interview stage to repeat unclear gate answers. Use the default WebRTC check for code-switching and interruption.

## Design and limitations

Python enforces consent, adult eligibility, interview order and withdrawal. Pipecat connects the selected real-time STT provider, GPT-6 Luna turn decisions and ElevenLabs speech output. Silero VAD detects speech onset. Calls write a structured JSON record and do not save audio.

The synthetic 14-scenario Scribe run measured a 1,483 ms median and 2,669 ms p95 across 59 response turns, with 107 ms interruption stop and about $0.089 total estimated API cost. Six of nine completed interviews produced themes; three recovered answers without themes. The caller audio is regenerated per run and has not been reviewed by a Lingala speaker, so these results do not establish Lingala accuracy. Scribe and ElevenLabs dialogue TTS retry transient TLS handshake failures up to three times, but persistent provider or network outages can still leave calls incomplete.
