# HumanTruths Lingala voice agent

Local Stage 2 take-home for a short qualitative interview about vaccine perceptions. The app is a Dockerized Python Pipecat pipeline using local SmallWebRTC, Silero VAD, Gladia Solaria-1, GPT-6 Luna, and ElevenLabs v4 Turbo.

## Sample and limitations

[Sample call](output/sample-call.json) contains a synthetic WebRTC interview with French consent and age responses, a mixed Lingala/French opinion, a follow-up and a close. It contains no audio. Synthetic callers let me check state transitions and compare the transcript with known prompts. A native speaker has not reviewed pronunciation or meaning.

Across six local WebRTC scenarios, the three eligible interviews completed. The others ended in refusal, ineligibility and withdrawal. Median response time across 21 turns was 1,441 ms and nearest-rank p95 was 2,381 ms. One interruption took 281 ms to stop at the receiving peer. Eight of nine reviewed findings preserved the intended meaning. The side-effects answer lost meaning in transcription and produced no theme. These results are from one small run. Separate trials encountered Gladia connection timeouts and rate limits.

The agent uses fixed Lingala questions and a small set of probes. Luna selects an action and Python enforces the interview protocol. A stable partial transcript can start classification on open questions. The final transcript must match, allowing a terminal period. A slow confirmed open answer can trigger a second billed classification after one second. Consent and age always require final transcripts. Complete synthesized prompts can be reused in memory across calls with the same model and voice.

## Participant disclosure

Before microphone activation, disclose: “This is an AI voice interview about vaccine perceptions. If you proceed, your speech is sent to Gladia for transcription, the transcript may be processed by OpenAI GPT-6 Luna, and the agent wording is sent to ElevenLabs for speech. Participation is voluntary. You may skip a question or stop at any time. This demo uses fictional answers and saves no audio file locally.” Then open the local Pipecat browser client at http://localhost:7860/client/. Before connecting a fictional participant, read the local disclosure aloud or show it to them. Speech is sent to Gladia for consent, age, and interview transcription. The consent and age response transcripts, along with eligible interview responses, are sent to GPT-6 Luna for classification. Agent speech is sent to ElevenLabs. No pre-gate transcript is written to disk. Provider-side retention is governed by provider account settings and policies.

## Requirements

- Docker Desktop
- OpenAI, Gladia, and ElevenLabs API credentials
- An ElevenLabs voice ID available to the account and suitable for Lingala

Copy .env.example to .env and fill in the credentials. The .env file is ignored by Git.

Run locally with Docker:

    docker compose up --build

Open http://localhost:7860/client/ and allow microphone access. After consent and eligibility are confirmed, the original transcript and structured record are written to `output/`. The app does not translate turns or save raw audio files. If you need English during review, copy the transcript text into ChatGPT manually. To run without Docker, install uv, then run:

    uv sync
    uv run python -m humantruths_agent.bot

The Pipecat runner uses port 7860 and its bundled SmallWebRTC client. Docker publishes the port on loopback only and the runner allows the localhost origins. Full call transcripts are written only after the participant has confirmed consent and adulthood. Refusal, ineligibility, unclear gates, and withdrawal produce a minimal outcome plus provider usage estimates, without transcript text.

## Checks

    uv run pytest
    uv run ruff check .
    uv run ruff format --check .

The tests cover gate order, disclosure delivery, refusal, ineligibility, unclear turns, question progression, skip, stop, correction links, extraction normalization, private record permissions, and withdrawal cleanup. Unit tests use fictional text. The end-to-end call used synthetic audio, and a separate synthetic Lingala-input attempt remained inconclusive. No native-speaker review was done; this is disclosed as a language-quality limitation. Use fictional callers only.

### Scenario checks

Run `uv run pytest -qs tests/test_scenarios.py` for protocol paths with at most one backward correction per call. These are simulated decisions. The separate controller tests inject Pipecat frames and mock provider failures.

Run `uv run python scripts/check_language.py --execute` to send 15 fictional text cases to the configured OpenAI model. This incurs API usage. Expected labels are authored examples without independent language review. The timer covers classification only.

Run `uv run python scripts/check_audio.py path/to/fictional.wav` on a supplied mono PCM16 WAV. The script perturbs audio in memory and compares two Silero settings. Detection offsets include leading silence. Muted frames approximate loss without simulating a network. This check cannot establish WebRTC playback latency or speech recognition accuracy.

### Paid synthetic call checks

Run one interview at a time with fictional inputs. Each command uses real providers and consumes credits. The caller reuses the configured ElevenLabs voice, which limits speaker diversity. It uses explicit French gate answers followed by a Lingala opinion and French follow-ups. Earlier trials with synthetic Lingala consent sometimes resulted in refusal or an unresolved gate. The complete test set also includes French refusal and age responses. No caller or interviewer audio is saved.

With Compose running, run the peer inside the container so the ICE candidates are reachable.

    docker compose exec -T agent python -u - --execute normal interrupt pause decline minor withdraw < scripts/check_webrtc.py

For direct PCM through the same Pipecat pipeline without ICE, add `--pcm` before `--execute`. With a host server running instead, use `uv run python scripts/check_webrtc.py --execute normal interrupt pause`. Omit `--execute` for a dry run.

The harness measures the last voiced caller frame to the first received reply above the energy threshold. Segments end after 900 ms of quiet. The pause case inserts 800 ms of silence. The interruption starts 350 ms into a reply and measures caller onset to the last voiced agent frame. Check the transcript for question alignment and a partial interrupted turn. A failed gate or an early disconnect means later test actions were never exercised. Timing is approximate and excludes sound hardware. PCM timings measure sink writes. The harness checks outcomes, completion of extraction, interruption flags and transcript suppression. Manual semantic review is still necessary.

The caller's text character counts are printed separately. Costs in JSON cover the agent only. Gladia seconds are elapsed-time estimates including setup, so failed opens can show positive estimates without a confirmed charge. Keep EUR and USD separate unless an exchange rate is specified.

## Architecture notes

- Python controls consent, eligibility, skip, stop, question order, and closure. The consent gate stays closed until the output transport signals that the bot stopped speaking. Pre-greeting speech is ignored. An interrupted disclosure cannot grant consent. This signal does not confirm physical playback at the browser speaker.
- Luna selects a stage-specific action from final transcript fragments. Unknown actions trigger clarification. Answer text and skipped or unclear status come from Python state. Findings are limited to known question IDs and participant evidence.
- Gladia's official Python SDK carries the live Lingala (ln) and French (fr) stream. Its acknowledgement buffer and WebSocket retry path preserve unacknowledged audio across transient disconnects. Silero VAD feeds interruption and endpoint events, while Gladia endpointing produces final transcripts.
- The Pipecat InterruptionFrame cancels queued TTS on new speech. Interrupted prompts are marked partial, and corrections can link to an earlier question while the current question remains active.
- After the final spoken line, the controller queues an EndFrame so Pipecat closes the provider pipeline instead of continuing to forward microphone audio after the interview. Provider errors also request pipeline shutdown.
- Luna is also used once after close to extract themes. Every finding must cite participant turn IDs. Failed extraction does not block the transcript record.
- Local output is atomic JSON keyed by a random call ID. The output directory is restricted to mode 0700 and record files to 0600. Withdrawal removes transcript checkpoints before writing the minimal outcome. No raw audio is written.
- OpenAI requests have one bounded retry. A speech provider error closes the call as incomplete and keeps extraction status separate from the provider failure.

## Timing and cost

The runtime records speech-end to first TTS audio as a server-side proxy and records component timing when available. This proxy does not include the browser speaker's physical output delay. Report sample count, p50, nearest-rank p95, maximum, and every miss. Do not claim the target from a tiny demo sample.

Aggregate recorded samples across call files with `uv run python scripts/report_latency.py output/*.json`. Empty or failed samples are reported separately, and the output remains labeled as a server proxy.

The call JSON records OpenAI token counts and estimated cost, ElevenLabs submitted characters and estimated cost, and Gladia session seconds and estimated cost. Refusal, eligibility, and withdrawal records keep only the outcome and usage estimates, without transcript text. Run `uv run python scripts/report_costs.py output/*.json` to see estimates for each call and totals grouped by provider, model, and currency. These estimates can differ from provider billing, especially if interrupted audio is billed differently. Compare them with provider usage before reporting actual spend.

## Reviewing synthetic calls

Run the paid Docker command above with output redirected to a local log. Collect server timings from the same run with `docker compose logs --no-log-prefix agent`. Pass those files to `python scripts/evaluate.py client.log server.log`. Use one sequential run and keep logs private. Timing triples show sample count, median and nearest-rank p95. A missing measurement is not a zero. For semantic scoring supply the optional review JSON described in the script. Review all three findings against the caller script and verify the cited participant turns. The optional trust and fear cases probe trust in a doctor and fear of injections.

## References checked

- Pipecat local runner: https://docs.pipecat.ai/pipecat/deployment/running-bots-locally
- Pipecat SmallWebRTC: https://docs.pipecat.ai/client/concepts/choosing-a-transport
- Pipecat Gladia: https://reference-server.pipecat.ai/en/latest/api/pipecat.services.gladia.stt.html
- Pipecat ElevenLabs Text-to-Dialogue: https://reference-server.pipecat.ai/en/latest/api/pipecat.services.elevenlabs.dialogue.tts.html
- ElevenLabs model and language list: https://elevenlabs.io/docs/overview/models
- ElevenLabs Text to Dialogue WebSocket: https://elevenlabs.io/docs/api-reference/text-to-dialogue/ttd-websocket
- Gladia live language support: https://eu.docs.gladia.io/languages/supported-languages/
- Gladia Python SDK: https://eu.docs.gladia.io/introduction/sdks/
- Gladia live reconnect behavior: https://eu.docs.gladia.io/live/reconnections/
- ElevenLabs API pricing: https://elevenlabs.io/pricing/api
- ElevenLabs account voice search: https://elevenlabs.io/docs/api-reference/voices/search
- OpenAI GPT-6 Luna: https://developers.openai.com/api/docs/models/gpt-6-luna
- OpenAI structured outputs: https://developers.openai.com/api/docs/guides/structured-outputs

The Gladia adapter uses the locked SDK 0.4.0 private socket factory to retry a first handshake timeout once on the same session URL. Each handshake has a six-second timeout. The SDK owns unacknowledged audio. A second timeout ends the call as incomplete. Recheck this adapter before upgrading the SDK.

### Explicit endpoint and classifier evaluation

With GLADIA_FINALIZE=1 (default), local VAD stop asks Gladia to finalize the open utterance. Set GLADIA_FINALIZE=0 to compare server endpointing alone. The SDK 0.4 adapter filters finalize acknowledgments separately. Only transcript events can advance the interview. A reconnect skips the control frame and leaves server endpointing in effect.

Run the fictional text benchmark with OPENAI_MODEL=gpt-6-luna uv run python scripts/check_language.py --execute. For comparison, use OPENAI_MODEL=gpt-5.4-nano on that command only. The latter missed a stop request and accepted a third party's age in the evaluation. Keep Luna for the interview. The model override also changes post-call extraction when running the full app. Text intent accuracy does not establish spoken Lingala accuracy.

### Local playback and pauses

SmallWebRTC sends 10 ms chunks. On detected speech during playback, the agent clears unsent audio and releases pending track writers before signaling interruption. In-flight RTP and remote playback buffers cannot be recalled. The local agent sets the extra complete-frame hold to zero in the pinned aiortc jitter buffer. This trades jitter tolerance for responsiveness. Recheck private track and jitter fields on dependency updates. These settings are intended for localhost, with no packet-loss guarantee.

For open questions, a pause followed by resumed speech extends the per-call wait, which decays after each completed turn. Opening opinions get at least 1.15 s after VAD stop and unclear answers get 1.25 s. This is a timing heuristic. It does not infer semantic completeness or distinguish every cough from speech. Consent and eligibility use their separate gates.
