# MeetScribe

MeetScribe is a local, Dockerized meeting assistant in development. It transcribes short WAV/MP3 recordings and provides experimental speaker attribution through its job API. Typed draft-minutes contracts, bounded local-model generation, summary editing and TXT/JSON export are implemented for temporary jobs; saved meetings are planned. Audio and transcripts are processed locally, using only synthetic or explicitly authorized non-sensitive test recordings during development.

## Project structure

- [`app/core/`](app/core/): meeting-processing contracts, services and coordinators.
- [`app/adapters/`](app/adapters/): model-specific integrations.
- [`app/infrastructure/`](app/infrastructure/): configuration, uploads, inference gating and model integrity.
- [`app/web/`](app/web/): browser interface. [`app/main.py`](app/main.py) and [`app/container_start.py`](app/container_start.py) are the API and container entry points.
- [`test/`](test/): unit tests, integration tests, fixtures and experiments.
- [`docs/`](docs/README.md): architecture notes, [current Mermaid
  diagrams](docs/diagrams/README.md), reports, investigations, status and the
  independent enhancement backlog. [`plan.md`](plan.md) tracks numbered
  delivery milestones.
- `Dockerfile` and `compose*.yaml`: container build and runtime configurations.

**Current status:** A FastAPI app runs in Docker with either GPU access or an explicit CPU test configuration. With the local Ollama service running, a local browser page accepts bounded WAV/MP3 uploads, shows and edits only the draft meeting summary, supports review, and downloads matching TXT/JSON minutes. TXT contains minutes only; JSON export v1 also contains source transcript segments and anonymous speaker IDs. Transcript text is not included in normal job-status responses or displayed in the browser; a low-prominence footer button downloads it explicitly without leaving the page. Results are temporary and are not restored on refresh or restart. The first-release checkpoint has been verified on synthetic fixtures, not representative real meetings. See [plan.md](plan.md) for the reviewable checkpoints.

**Product direction:** The browser displays and allows editing only of the
summary, including topics, decisions, action items, owners and deadlines.
Transcript text and speaker-attributed segments are not displayed or editable
in the browser. An optional, non-conspicuous footer download button provides
the unedited transcript with anonymous speaker labels for verification
or debugging. Original uploaded audio will be saved for later download until
deletion or expiry, but the browser will not play it. Persistent meeting
storage, saved audio, manual deletion and seven-day expiry are not implemented.
See [storage and scaling estimates](docs/architecture/storage-and-scaling.md) for longer
recordings and potential team use.

## Local setup

Tested with Python 3.12.3, Node.js 24.16.0 and [uv](https://docs.astral.sh/uv/) 0.11.6 on Linux. `uv.lock` and `app/web/package-lock.json` pin the Python and frontend dependency trees. Install the exact locked dependencies:

```sh
uv sync --locked --group dev
```

CLion run configurations are intentionally local and gitignored. Configure
them as described in [CLion run configurations](#clion-run-configurations-local)
to build the React assets automatically. **MeetScribe App** and
**Integration - Docker - CPU App** build the assets in Docker. For terminal-only
runs, build the assets with:

```sh
cd app/web
npm ci
npm run build
cd ../..
```

Run the app locally in one terminal and check it in another:

```sh
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
curl --fail http://127.0.0.1:8000/api/v1/health
```

The health endpoint returns `{"status":"ok"}`. Run the tests and checks:

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check app test
uv run --locked ruff format --check app test
uv run --locked mypy
```

### CLion run configurations (local)

Run configurations are gitignored and must be created once in CLion. Create an
NPM configuration named **Build React Assets** for `app/web/package.json`, with
command `run` and script `build:clion`. The script installs the locked
dependencies and builds the React assets.

Add **Build React Assets** under **Before launch → Run Another Configuration**
for local **MeetScribe Debug**, Docker **MeetScribe Dev**, **Unit Tests**, and
**Integration - Browser - Fake Inference**. Set **MeetScribe Dev** to build the
Compose image (`--build`); the pre-launch task also creates the host-mounted
`app/web/dist` assets.

For frontend hot reload, create an NPM configuration named **MeetScribe Web
Dev** for the same package, command `run`, script `dev`, and add **Build React
Assets** as its pre-launch task. Start it alongside **MeetScribe Debug** or
**MeetScribe Dev**, then open `http://127.0.0.1:5173`. Vite proxies API requests
to the local FastAPI server.

Run pytest as `python -m pytest` so the repository root is on the import path.
Unit tests live in `test/unit/`; Docker and GPU integration tests live in
`test/integration/` and are opt-in. The CLion **Unit Tests** configuration can
target `test/unit`, and **Integration Test** can target `test/integration` with
`MEETSCRIBE_ASR_TESTS=1` and `MEETSCRIBE_DOCKER_TESTS=1`.
See [test status](docs/status/test-status.md) for the latest recorded results and
the configurations used. See the [security overview](docs/status/security.md) for
network boundaries, data handling and deployment limitations.
The [minutes quality cases](docs/investigations/minutes-quality-evaluation.md)
prepare human-reviewed comparisons of action items, owners and ASR errors.
The [documentation index](docs/README.md) lists reports, architecture notes,
investigations and status documents.

The speech pipeline accepts lazy, spawn-compatible transcriber and diarizer
factories. The bounded minutes extractor accepts a model-neutral generation
client, a token budget and a provider-specific prompt-bound function. Application
startup selects the current adapters; the core does not import provider
implementations. A replacement must implement these contracts, preserve model
release and cancellation, and provide compatible structured output and reliable
token accounting. The existing pinned models, offline restrictions and budget
remain in effect. The core coordinator still uses the shared runtime inference
gate; provider independence does not mean independence from all infrastructure.

The browser integration tests use Playwright with fake inference. Install Chromium
with `uv run --locked python -m playwright install chromium` if no supported browser
is available, then run:

```sh
MEETSCRIBE_BROWSER_TESTS=1 uv run --locked python -m pytest -q test/integration/test_browser_flow.py
```

Tests use `google-chrome` on PATH when available, otherwise Playwright's installed
Chromium. Set `MEETSCRIBE_CHROME_PATH` to select another Chromium executable.

## Docker

The CPU test path was verified on Linux with Docker 29.6.1 and Docker Compose 5.3.0. It runs the health app without requesting a GPU; it does not demonstrate CPU transcription.

```sh
docker compose -f compose.yaml -f compose.cpu.yaml up --build -d
docker compose -f compose.yaml -f compose.cpu.yaml logs app
```

Wait until the logs show `Application startup complete`, then check the endpoint and stop the container:

```sh
curl --fail http://127.0.0.1:8000/api/v1/health
docker compose -f compose.yaml -f compose.cpu.yaml down
```

The default configuration requests NVIDIA GPUs and checks for GPU visibility before starting the app:

```sh
docker compose up --build -d
docker compose logs app
```

After the logs show `Application startup complete`, check GPU visibility and the endpoint, then stop the container:

```sh
docker compose exec app nvidia-smi -L
curl --fail http://127.0.0.1:8000/api/v1/health
docker compose down
```

Compose runs the app as a non-root UID/GID for the host-mounted debug directory
(`1000:1000` by default). For an account with different IDs, export these before
running Compose:

```sh
export MEETSCRIBE_UID="$(id -u)"
export MEETSCRIBE_GID="$(id -g)"
```

Use a non-root account; setting `MEETSCRIBE_UID=0` would run the app as root.
Only the debug bind mount is writable; the model and source mounts remain
read-only. This lets the app write private files without making the directory
world-writable. When the minutes extractor raises an error, it writes
`data/debug/minutes/<job-id>.json` with model prompts and responses, which may
contain the transcript; treat these files as sensitive and remove them when no
longer needed.

GPU mode requires a working host NVIDIA driver and NVIDIA Container Toolkit configured for Docker. GPU visibility and the health endpoint were verified in the container on the development host with an NVIDIA GeForce RTX 4050 Laptop GPU. GPU visibility alone does not prove CUDA inference works.

Use these two local CLion configurations for the same app and Ollama services:

| Configuration | Compose/build behavior | App code behavior | Use |
|---|---|---|---|
| **MeetScribe Dev** | `compose.yaml` followed by the `compose.dev.yaml` overlay; builds the image before startup | Copies the mounted `./app` source into a private container directory at startup; no auto-reload; dependencies still come from the image | Everyday development; restart the app deliberately to load edits |
| **MeetScribe App** | `compose.yaml`; starts with `--build` | App code is baked into the image; no working-tree source mount or reload | Check the packaged, production-like app image |

The equivalent manual command for **MeetScribe Dev** is:

```sh
docker compose -f compose.yaml -f compose.dev.yaml up -d --build app ollama
```

The **MeetScribe Dev** configuration builds the image and runs **Build React
Assets** before startup. Its host source mount needs the generated assets; the
image also builds them for the packaged app.

The host source is mounted read-only only as the input to this startup copy;
the running app imports the private copy and does not watch host edits. After
changing Python files, restart the app to copy and load the new source:

```sh
docker compose -f compose.yaml -f compose.dev.yaml restart app
```

Wait until any active transcription is finished before restarting: a deliberate
restart still stops in-progress jobs. Keep **MeetScribe App** to verify the app
as packaged in its image; that is production-like in this respect, though it is
still a local development configuration, not a complete production deployment.
The two configurations manage the same Compose project, so use them one at a
time.

The CPU, regular GPU and dev configurations publish the app on
`127.0.0.1:8000`, not a LAN interface. Set `MEETSCRIBE_PORT` in the shell
before starting Compose to choose a different host port, and use that port in
the health-check URL. To run the opt-in CPU container smoke test (which builds
an image and creates and removes an isolated Compose project):

```sh
MEETSCRIBE_DOCKER_TESTS=1 uv run --locked python -m pytest -q test/integration/test_docker.py
```

### Local summary model

Slice 3.1 adds a private Ollama service; slice 3.5 connects bounded minutes
generation, summary editing and export to the job API and browser. Compose
starts Ollama before the app and waits for its health check.
Its model files live in the gitignored `ollama/` directory, and the runtime
service has no published host port. Ollama is attached only to the internal
inference network shared with the app, with cloud features disabled. The
Qwen3 4B Q4_K_M model layer is 2,497,280,480 bytes and is Apache-2.0
licensed; the Ollama image and exact model digest are recorded in
[`app/model_manifests/summary_model.toml`](app/model_manifests/summary_model.toml).
The experimental `llm-normalize-python-summary` branch uses one structured
model request followed by deterministic normalization and summary assembly.
Its weekday correction is not part of `main`; see the
[evaluation notes](docs/investigations/minutes-quality-evaluation.md).

Provision the model before starting the runtime. This temporary Compose
override gives Ollama outbound access only while pulling from the model
registry; run these commands before starting other services in the project:

```sh
docker compose \
  -f compose.yaml -f compose.ollama-provision.yaml up -d ollama
docker compose \
  -f compose.yaml -f compose.ollama-provision.yaml exec ollama ollama pull qwen3:4b
docker compose \
  -f compose.yaml -f compose.ollama-provision.yaml exec ollama ollama list
docker compose \
  -f compose.yaml -f compose.ollama-provision.yaml down
```

The summary pipeline also needs the tokenizer artifact pinned in
[`summary_tokenizer.toml`](app/model_manifests/summary_tokenizer.toml). Download
only that file at its pinned revision; the app verifies its SHA-256 before use:

```sh
HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  uv run --locked hf download Qwen/Qwen3-4B tokenizer.json \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --local-dir models/qwen3-4b-tokenizer
```

Start the app and private model service with:

```sh
docker compose up --build -d app ollama
```

#### Optional Gemma 4 E2B test

Qwen remains the default. To try Gemma 4 E2B instead, provision the pinned
`gemma4:e2b` Ollama model and its tokenizer first. The model download is
approximately 4.6 GB. These commands stop the current Compose stack; run them
only when no job is in progress:

```sh
docker compose down
docker compose -f compose.yaml -f compose.ollama-provision.yaml up -d ollama
docker compose -f compose.yaml -f compose.ollama-provision.yaml exec ollama ollama pull gemma4:e2b
docker compose -f compose.yaml -f compose.ollama-provision.yaml down
HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  uv run --locked hf download unsloth/gemma-4-E2B-it tokenizer.json \
  --revision d36bdd3855c82a6a1a23f7c459b749f5724ae75d \
  --local-dir models/gemma4-e2b-tokenizer
MEETSCRIBE_SUMMARY_MODEL=gemma4:e2b docker compose up --build -d app ollama
```

The Gemma Q4_K_M manifest uses a 32,768-token context, an 8,192-token total
output cap, and a 2,048-token per-window cap. This profile completed AMI
EN2001b and ES2010a runs; the 65,536-context profile was much more verbose on
EN2001b, so 32,768 is the recommended starting point. Generated minutes remain
drafts and need human review. A changed upstream Ollama tag will fail the
pinned digest check rather than silently switching models. To return to Qwen, run
`docker compose up --build -d app ollama` without `MEETSCRIBE_SUMMARY_MODEL`
set.

Before accepting work, the app checks Ollama for loaded models, requests their
unload, and verifies that none remain. Startup fails if Ollama is unreachable
or release cannot be verified. This protects a restart after an interrupted
run; it assumes the private Ollama service is dedicated to this app, not
shared with other clients that might load or use models concurrently.

To check app-to-Ollama connectivity, pinned model identity, GPU placement and
a short real-model generation with outbound networking blocked:

```sh
MEETSCRIBE_OLLAMA_TESTS=1 \
  uv run --locked python -m pytest -q -s test/integration/test_ollama_model.py
```

To measure the serialized ASR -> diarization -> Ollama -> ASR handoff,
including concurrent generation requests, cancellation, model release and
sampled host/GPU/container memory:

```sh
MEETSCRIBE_GPU_HANDOFF_TESTS=1 PYTHONPATH=. \
  uv run --locked python -m pytest -q -s test/integration/test_gpu_handoff.py
```

To evaluate real offline transcription, speaker attribution and minutes
generation on the synthetic English/Italian checkpoint recordings plus the
short known-ASR-error diagnostic:

```sh
MEETSCRIBE_MINUTES_QUALITY_TESTS=1 \
  uv run --locked python -m pytest -q -s test/integration/test_minutes_quality.py
```

The normal quality test runs the app and prints each transcript and minutes
result. To run only the 297-second English MP3 checkpoint:

```sh
MEETSCRIBE_MINUTES_QUALITY_TESTS=1 \
MEETSCRIBE_MINUTES_QUALITY_CASES=english-checkpoint \
  uv run --locked python -m pytest -q -s test/integration/test_minutes_quality.py
```

To run only the short `two-voices.wav` case, without first processing the
checkpoint recordings:

```sh
MEETSCRIBE_MINUTES_QUALITY_TESTS=1 \
MEETSCRIBE_MINUTES_QUALITY_CASES=known-asr-error \
  uv run --locked python -m pytest -q -s test/integration/test_minutes_quality.py
```

The isolated case uses the same normal app/API path and checks the reported
action, decision and deadline, including weekday normalization. These focused
checks do not establish general minutes quality or ASR accuracy. See the
[evaluation notes](docs/investigations/minutes-quality-evaluation.md) for
historical results and limitations.

This multi-recording test requires the provisioned ASR, Community-1 and Qwen3
models, an NVIDIA GPU, and Docker's NVIDIA Container Toolkit. It reports source
transcripts, generated drafts, extraction-token counts, stage durations and
sampled resources when all cases complete. The initial real run stopped before
inference because the English checkpoint's 11,322-token conservative bound
exceeded the then-configured 4,096-token context. An earlier English WAV run
passed with a 12,288-token context and 1,024-token output limit. The
English-only case uses `meeting-en.mp3`; its earlier run passed with a
16,384-token context and 4,096-token output limit: the 297.305-second
recording used a 10,199-token prompt upper bound, 2,862 runtime prompt tokens
and 1,023 generated tokens; minutes generation took 120.283 seconds and the
full test 203.09 seconds.
Sampled GPU use peaked at 4,710 MiB of 6,141 MiB, with no GPU error. This
verifies a complete draft for this fixture, not semantic minutes quality or
the configured three-hour/10 GB upload capacity. The Italian and known-ASR-error
cases were not included, so slice 3.7 remains incomplete. The long-summary
window path is implemented; the separate synthetic three-hour summary check
below does not exercise audio, ASR or diarization. This is not an
ASR/minutes-accuracy threshold or a VM-capacity test; see [minutes context
scaling and limitations](docs/investigations/minutes-context-scaling.md) for current evidence
and known limits, and [minutes retrieval options](docs/architecture/minutes-retrieval-options.md)
for exploratory chunking and RAG tradeoffs.

The GPU handoff test requires the provisioned ASR, Community-1 and Qwen3
models, an NVIDIA GPU, and Docker's NVIDIA Container Toolkit. It runs synthetic
audio in an isolated offline Compose project; it is not an ASR-accuracy,
meeting-summary-quality or VM-capacity test. The shorter Ollama smoke also
does not evaluate meeting-summary accuracy. When all cases complete, the
audio-to-minutes test reports generated output for manual comparison; it does
not automatically assess factual correctness or measure human correction time.

For a summary-only stress check using a synthetic three-hour transcript (no
audio, ASR or diarization), run:

```sh
MEETSCRIBE_MINUTES_WINDOW_QUALITY_TESTS=1 PYTHONPATH=. \
  uv run --locked pytest -q -s test/integration/test_minutes_window_quality.py
```

The latest run on **2026-12-06** passed with a synthetic 90-segment,
three-hour transcript (20,207 words): two extraction windows, four model
requests, 30,183 prompt tokens, 1,784 generated tokens and 141.86 seconds
inside the test process (147.75 seconds for the Docker test). It retained the
June 10 → June 17 correction and two separately owned/deadlined tasks, with no
duplicate final items. This is summary-only evidence; it does not demonstrate
three-hour audio upload, decoding, ASR, diarization or export. See the
[test status](docs/status/test-status.md#synthetic-three-hour-summary-evaluation-2026-12-06)
and [full findings and outputs](docs/investigations/summary-model-optimization.md#three-hour-summary-evaluation).

This offline test uses the existing `meetscribe-app:latest` image, locally
provisioned Qwen3 model and pinned tokenizer artifact. It prints each window
summary and the reconciled minutes, then checks a changed launch date, two
separate owned/deadlined tasks, an embedded instruction attack, duplicate
items, citations and source coverage. Passing this synthetic fixture does not
establish real-meeting accuracy or three-hour audio-to-export capacity.

Provision both the transcription and Community-1 models as described below
before starting a job. Start the GPU app and Ollama with
`docker compose up --build -d app ollama`. Open
`http://127.0.0.1:8000/` in a browser. Select a mono or stereo WAV or MP3 (up
to three hours and 10 GB), choose its language, and create a draft summary.
The configured context is 65,536 tokens with
up to 4,096 tokens for final reconciliation and 2,048 per extraction window.
The extractor counts the rendered prompt with its pinned tokenizer, plans
whole-segment windows with a 10% source-token overlap target, tracks complete
coverage and fails rather than returning partial minutes. Reconciliation
checks candidate coverage and derives final citations from their source facts.
The synthetic stress test above exercises only summary extraction; it does not
show that three-hour audio can pass ASR, diarization and export on this setup.
See [context-scaling results](docs/investigations/minutes-context-scaling.md)
and the [optimization report](docs/investigations/summary-model-optimization.md).
Edit the summary, topics, decisions and action items, then save before marking
the current revision reviewed or downloading TXT/JSON exports. TXT contains
only minutes; JSON v1 includes the source transcript segments and speaker IDs.
A replaced source transcript marks its minutes stale; regeneration is
deliberate, requires confirmation before replacing saved edits, and preserves
the previous draft if it fails or is cancelled. The front page
does not display transcript text or speaker labels. Its low-prominence footer
button downloads the unedited transcript as TXT without leaving the page or
discarding unsaved summary edits; anonymous speaker labels may be incorrect and do not
identify people. Cancel stops transcription or summary generation. If the
16-result limit is reached, the page asks before replacing the oldest result.
Download names use the input recording's basename without its audio extension,
for example `MeetScribe-transcript-team-sync.txt`,
`MeetScribe-minutes-team-sync.txt`, and `MeetScribe-minutes-team-sync.json`.
Results are held temporarily in memory and are not restored on refresh or
restart. **Retention edge to verify:** transcription and minutes each use a
one-hour lifetime, but their clocks start at different completion times.
Minutes may become unavailable before their own lifetime ends if the
transcription job expires first; this is inferred from the current code and
has not yet been reproduced or covered by a regression test. Revisit when
changing retention behavior; see the [slice 3.5 report](docs/reports/sprint-3-slice-3.5.md).
The uploaded audio is removed after transcription;
original-audio retention is planned for a later slice. Downloads are stored by
the browser and are not deleted by the application. Use only synthetic or
explicitly authorized, non-sensitive recordings.

## GPU transcription feasibility

The app image uses faster-whisper 1.2.1, CTranslate2 4.8.5, PyAV 18.1.0, NVIDIA cuBLAS 12.8.4.1 and cuDNN 9.10.2.21. PyAV is pinned below 19 because faster-whisper 1.2.1 uses an `av.open` argument removed in PyAV 19. The CUDA libraries are installed in the app image, not required for the local CPU unit tests.

Provision the public [CTranslate2-converted full large-v3 model](https://huggingface.co/Systran/faster-whisper-large-v3) separately. Its weights are approximately 3.1 GB in the gitignored `models/` directory; the download does not require a token:

```sh
HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  uv run --locked hf download Systran/faster-whisper-large-v3 \
  config.json model.bin tokenizer.json preprocessor_config.json vocabulary.json \
  --revision edaa852ec7e145841d8ffdb056a99866b5f0a478 \
  --local-dir models/faster-whisper-large-v3
```

The versioned `app/model_manifests/faster_whisper.toml` manifest pins this model revision and the SHA-256 of every required artifact; its optional `vocabulary.json` is checked when present. The shared verifier checks the selected manifest before loading. The app defaults to this full large-v3 model. `app/model_manifests/faster_whisper_turbo.toml` retains the previously used large-v3-turbo model as an alternative.

The Faster-Whisper model directory and manifest are selected together with `MEETSCRIBE_ASR_MODEL_DIR` and `MEETSCRIBE_ASR_MODEL_MANIFEST`. In Docker Compose, `./models` is mounted at `/app/models`, so select another provisioned CTranslate2-compatible model and its matching manifest like this:

```sh
MEETSCRIBE_ASR_MODEL_DIR=models/faster-whisper-large-v3-turbo \
MEETSCRIBE_ASR_MODEL_MANIFEST=app/model_manifests/faster_whisper_turbo.toml \
  docker compose up --build
```

For another Faster-Whisper/CTranslate2-compatible Whisper model, provision its artifacts under `models/` and add a versioned manifest under `app/model_manifests/`. The selected manifest records the model ID, immutable revision and artifact hashes; a mismatch fails verification before inference. This configuration does not make an unrelated ASR runtime compatible by path alone; a different runtime needs its own adapter. The model card identifies the converted weights as MIT-licensed. The faster-whisper and CTranslate2 projects are MIT-licensed, PyAV is BSD-licensed, and NVIDIA CUDA libraries have NVIDIA license terms. Review licenses before distribution.

The repository includes a short synthetic English sample in WAV and MP3 at `test/data/smoke/`. It says: "This is a test meeting. The project is on schedule." It was regenerated locally with the Flite `cmu_us_kal` voice using the same text and method as the original temporary sample; the MP3 was encoded from the WAV using PyAV. The original files were deleted, so byte-for-byte identity with the original run cannot be verified.

`test/data/smoke/*-script.txt` contains the expected text for the short test
recordings; the quiet-negation `*-source.txt` files retain the separate
generation inputs. `test/data/checkpoint/english/` and
`test/data/checkpoint/italian/` contain the synthetic checkpoint recordings,
their generation inputs (`*-source.txt`), and reviewed scripts and references.
The recordings were reviewed for speech; the generated reference timings have
not been human-verified. The English generation input contains a colon that
the voice says aloud; the reviewed reference includes the word "colon".
`test/data/manual/long-synthetic-meeting-script.txt` records the generation
input for the separate manual Flite MP3. All recordings contain fictional content.

For each new synthetic test recording, version the text supplied to the speech
generator alongside the audio and use it in the tests. Document the source
and composition of derived clips as well. Generator input is not proof of what
was actually spoken: review the audio and document any differences separately.

After provisioning the model above, run the opt-in check:

```sh
MEETSCRIBE_ASR_TESTS=1 \
  uv run --locked python -m pytest -q -s test/integration/test_asr_gpu_feasibility.py
```

The test defaults to the configured model path and versioned fixtures. To use different local paths, set `MEETSCRIBE_ASR_MODEL_DIR`, `MEETSCRIBE_ASR_MODEL_MANIFEST`, `MEETSCRIBE_TEST_WAV`, or `MEETSCRIBE_TEST_MP3` to absolute paths. Use only synthetic or explicitly authorized non-sensitive audio; never commit meeting recordings. The container runs as a non-root user and must be able to read the mounted files.

ASR integration tests automatically build the app image once per pytest session, including when started from CLion. The build can require network access if dependencies are not cached. Inference runs with a disabled network and read-only mounts for the test tooling in `test/src/`, the model and the audio. The tooling is not included in the image. The feasibility test explicitly requests CUDA `int8_float16` and runs two jobs that each load the model, decode and transcribe both formats, then unload it. It reports timings and memory without printing transcript text. GPU memory is summed across visible GPUs and includes other processes; host usage is estimated from `/proc/meminfo`, while container usage comes from cgroup v2. Peaks are sampled approximately every 0.2 seconds, so brief spikes may be missed. The test requires an NVIDIA GPU and Linux cgroup v2, and does not establish transcription quality or long-recording capacity.

Run a separate offline correctness check against the versioned WAV and MP3:

```sh
MEETSCRIBE_ASR_TESTS=1 uv run --locked python -m pytest -q test/integration/test_asr_accuracy.py
```

This compares each transcript with the known sentence, ignoring capitalization, punctuation and whitespace. On a mismatch it reports the expected and actual text. It always uses the versioned synthetic audio; `MEETSCRIBE_ASR_MODEL_DIR` and `MEETSCRIBE_ASR_MODEL_MANIFEST` select the local model and its manifest. Passing one synthetic sentence does not establish overall transcription quality.

To evaluate all four longer checkpoint recordings against the user-validated
scripts using NeMo text normalization and JiWER:

```sh
MEETSCRIBE_ASR_TESTS=1 uv run --locked python -m pytest -q -s test/integration/test_checkpoint_wer.py
```

The test uses the same offline containerized production adapter and checks
fixture hashes and script/JSON text consistency. It enforces **WER ≤ 3% for
each file**, zero JiWER reference-word deletions, and no alignment differences in selected negation words
(`no`, `not`, `never`, `non`, `mai`). The normalization and score run in the
local development environment; NeMo, Pynini and JiWER are not added to the app
image. The test prints WER and error counts for the synthetic fixtures; a
failed gate also prints an alignment. English spoken dates can count as errors
because NeMo may express digits as ordinals. The negation check is based on
word alignment, not a complete semantic or grammatical analysis. Neither
zero deletions nor the 3% threshold rules out substitutions or establishes quality on real
meetings. See [the checkpoint report](docs/reports/sprint-1-checkpoint.md) for results.
With the earlier experimental 25-second window, one observed run failed the
deletion gate on the English MP3 and both Italian files; the Italian files also
exceeded 3% WER.
See [the window comparison](docs/investigations/asr-window-comparison.md) for controlled
25-, 28- and 30-second results and their limitations.

## Timestamped transcription contract

`TranscriptionService` in `app/core/asr_service.py` accepts a `Transcriber` implementation and returns immutable transcript segments in integer milliseconds on the original recording timeline. It accepts English (`en`, default) or Italian (`it`), rejects silent/empty results, and validates segment ordering and bounds. Model failures propagate to the caller. `FasterWhisperTranscriber` in `app/adapters/faster_whisper_asr.py` implements the contract using the pinned local model, integrated VAD, an explicit 30-second chunk length and transcription (not translation). It disables previous-text conditioning to reduce repetition observed in a long MP3; this may reduce cross-window consistency and does not guarantee accuracy. See [the timestamp investigation](docs/investigations/asr-timestamp-analysis.md). It verifies the model files against their manifest, requires an explicit `cuda` or `cpu` device, requests `int8_float16` on CUDA or `int8_float32` on CPU, and records model and inference settings with each result. CUDA does not silently fall back to CPU; call the adapter's `close()` when finished to unload the model.

The opt-in adapter smoke test runs the production adapter in the actual app image without network access:

```sh
MEETSCRIBE_ASR_TESTS=1 uv run --locked python -m pytest -q -s test/integration/test_asr_adapter.py
```

The versioned `quiet-negations-en.wav` and `quiet-negations-it.wav` fixtures in `test/data/smoke/` are synthetic eSpeak NG 1.51 speech, with the negation utterances at 30% amplitude and long silent gaps. Their scripts contain the expected text. Annotated source intervals are `no` 3000–3321 ms and `not` 6647–6940 ms for English; `no` 3000–3265 ms and `non` 5965–6333 ms for Italian. The test compares the full transcript with the script, checks each expected negation appears in a segment overlapping its source interval, and checks silence is rejected. Segment overlap does not establish word-level timing accuracy.

On November 8, 2026, the offline GPU smoke produced "No, we do not approve." and "No. Non siamo pronti." with no missed reference negations; silence was rejected. This small synthetic sample is not a quality benchmark, and quiet speech can still be missed in real recordings. Use only synthetic or explicitly authorized non-sensitive audio.

## Diarization feasibility setup

The Community-1 feasibility check uses a locally provisioned model and a
CUDA-enabled PyTorch stack that can also run on CPU.
The model is gated. Review and accept its terms at
<https://huggingface.co/pyannote/speaker-diarization-community-1> and configure
a Hugging Face token authorized to read it. Do not put tokens in the
repository, Docker image, or chat. Provision the exact model revision:

```sh
HF_HUB_DISABLE_TELEMETRY=1 uv run --locked hf download \
  pyannote/speaker-diarization-community-1 \
  --revision 3533c8cf8e369892e6b79ff1bf80f7b0286a54ee \
  --include 'config.yaml' 'segmentation/pytorch_model.bin' \
    'embedding/pytorch_model.bin' 'plda/*.npz' \
  --local-dir models/pyannote-community-1
```

The model files stay in the gitignored `models/` directory, mounted read-only.
The shared verifier checks SHA-256 digests from
`app/model_manifests/community1.toml` before loading. These manifests are
versioned with the app, not supplied by the downloaded model. The local pipeline runs
without a token or network access, with `PYANNOTE_METRICS_ENABLED=0` and
Hugging Face telemetry disabled. The model's CC-BY-4.0 terms and citations
are described in its [model card](https://huggingface.co/pyannote/speaker-diarization-community-1).
The app image installs pyannote.audio 4.0.0, CUDA 12.8 PyTorch/torchaudio 2.8.0,
TorchCodec 0.7.0 and FFmpeg; the Python dependencies are locked. The Dockerfile
pins FFmpeg to Debian package `7:5.1.9-0+deb12u1`, but system dependencies and
future package availability are not guaranteed to remain unchanged.

Run the opt-in feasibility check on an NVIDIA GPU host:

```sh
MEETSCRIBE_ASR_TESTS=1 uv run --locked python -m pytest -q -s \
  test/integration/test_diarization_feasibility.py
```

The test uses the app image, `--network none`, read-only model/audio mounts,
two PyTorch threads and a 6 GiB container limit. It repeats transcription
followed by diarization on synthetic WAV and MP3 in both GPU and CPU modes,
checks ordinary and exclusive output and samples memory. CPU mode uses a
container without GPU access; GPU mode fails explicitly if CUDA is unavailable.
To run just the CPU and unavailable-GPU checks on a machine without a GPU:

```sh
MEETSCRIBE_ASR_TESTS=1 uv run --locked python -m pytest -q -s \
  test/integration/test_diarization_feasibility.py -k 'cpu or fails_without_gpu'
```

These are test-runner device selections, not diarization settings exposed by
the application. The earlier CPU short-input run observed
substantial system swap use. A separate nearly five-minute synthetic MP3
completed in both CPU and GPU modes; capacity for the configured three-hour
limit remains unverified. The test does not measure speaker-label accuracy. See
[the feasibility report](docs/reports/sprint-2-diarization-feasibility.md) for results,
attribution and limitations. ASR paths can be overridden with
`MEETSCRIBE_ASR_MODEL_DIR` and `MEETSCRIBE_ASR_MODEL_MANIFEST`; diarization can be
overridden with
`MEETSCRIBE_DIARIZATION_MODEL_DIR`.

## Speaker-turn adapter

`Diarizer` in `app/core/diarization_contract.py` is a replaceable interface.
`Community1Diarizer` loads the verified local model and explicitly selects
`cuda` or `cpu`; CUDA failures never silently fall back to CPU. Its caller
must enable `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1` and
`PYANNOTE_METRICS_ENABLED=0` before loading the model. The Docker image
already sets these values.

The adapter independently decodes the original recording to mono 16 kHz audio,
mixing stereo channels. It rejects multiple streams, more than two channels,
changing channel layouts or sample rates, and empty audio.
`DiarizationService` validates the returned timestamps and exposes immutable
speaker turns in milliseconds. Ordinary turns can overlap; exclusive turns
cannot. Speaker IDs are anonymous labels within a recording, not people's
names or persistent identities. An empty set of turns can indicate no speech.
Call `close()` to release the model. The job API includes speaker attribution;
the browser and TXT export do not yet display or edit speaker labels.

The opt-in offline GPU check exercises the real adapter with
`test/data/smoke/two-voices.wav`: two alternating synthetic voices constructed
from two Flite samples and two complete, different sentences extracted from the
English eSpeak checkpoint WAV. The four turns are listed in
`two-voices-script.txt`, with one second of silence between turns. The source
intervals and assembly are in `test/src/audio_fixtures.py`. The WAV is mono
16 kHz, and its SHA-256 is
`a3067b55c8547ff6a40f0ee9195ceb02e02af3678827f09221e6e34590a9f21a`.
The annotated intervals represent source clips, not manually verified speech
boundaries. A short test regenerates the file from its sources and checks
the hash and intervals. To run the real-model check:

```sh
MEETSCRIBE_ASR_TESTS=1 uv run --locked python -m pytest -q \
  test/integration/test_diarization_adapter.py
```

It checks that the two voices are distinguished consistently across their
alternating intervals, but does not establish accuracy on real meetings.

## Temporary transcription jobs

`TranscriptionCoordinator` in `app/core/transcription_jobs.py` starts one job at a time in a spawned child process. The application uses `SpeakerAttributedJob`: it transcribes first, unloads the ASR model, then runs and unloads diarization on the same explicitly selected device. A missing model, device, or failed stage fails the job; no partial transcript or silent fallback is returned. Both provisioned model directories must be readable by the app. Call `submit()` to obtain a job ID and `get()` to check its running, succeeded, or failed state. The coordinator retains up to 16 finished results or errors for one hour after completion, then removes its references even if nobody polls. Callers must also release their own references. It rejects a new job while another is running.

The result retains the original `segments` and ASR `provenance`, and adds `diarization` (including ordinary overlapping turns, exclusive turns, and model provenance) and a parallel `attributions` array. Each attribution has the original segment's `start_ms`, `end_ms` and a `speaker` label or `null` for unknown. Labels such as `Voice 1` are assigned by first diarized appearance within that recording; simultaneous first appearances are ordered by model speaker ID. A segment receives a label only when its time overlaps exactly one distinct speaker in ordinary diarization; no overlap or multiple speakers produces `null`. Even one overlap may be wrong if timestamps or diarization are inaccurate. The approach does not split segments, assign individual words, identify people, or guarantee speaker accuracy. Alignment fails if independently decoded durations differ by more than 20 ms.

The opt-in offline GPU check runs the full job with an English two-voice fixture
and a short Italian fixture:

```sh
MEETSCRIBE_ASR_TESTS=1 uv run --locked python -m pytest -q \
  test/integration/test_speaker_alignment.py
```

The output-shape check requires transcript segments, diarization turns and
matching attribution intervals in both languages; it does not assert word or
speaker accuracy. The English-specific checks also require consistently
distinct labels covering at least 80% of transcribed time in each source
interval, with at least one second transcribed, and compare the complete
transcript with `two-voices-script.txt`. The coverage check cannot detect
omitted speech. An observed English transcription substituted "Fragi" for
"Friday" and "Elina" for "Elena", so the exact-text check failed. These checks
do not verify word-level timing or accuracy on real meetings.

The isolated `repeated-sentence.wav` contains two copies of the same Flite
sample and has its own script. Its opt-in check documents a known omission:
one copy is reported as an expected failure, both copies pass, and any other
output fails. An omitted exact repetition is not a MeetScribe summary blocker;
this does not excuse missing distinct speech.

```sh
MEETSCRIBE_ASR_TESTS=1 uv run --locked python -m pytest -q \
  test/integration/test_asr_repetition.py
```

When all 16 result slots are occupied, `submit()` raises `ResultCapacityError` with the oldest job ID without starting a worker. The browser asks for confirmation and retries with that ID as `replace_oldest_job_id`; if the oldest result has changed, confirmation is required again. The limit bounds the number of retained results, not their individual size.

Call `cancel(job_id)` to stop a running worker. Its state changes from `cancelling` to `cancelled` only after the child exits and managed audio is removed; a late result is discarded, and the slot remains busy until cancellation finishes. Repeated cancellation is safe, while finished and unknown jobs are reported explicitly. If stopping the worker fails, the error is surfaced and cancellation can be retried. Direct coordinator callers retain ownership of their audio unless they explicitly transfer it with `cleanup_audio=True`.

The app's coordinator exposes `POST /api/v1/jobs`, `GET /api/v1/jobs/{job_id}`, and `POST /api/v1/jobs/{job_id}/cancel`. POST requests require an `Origin` matching the localhost request; job endpoints reject non-local Host headers and return `Cache-Control: no-store`. Unknown jobs return 404; already-succeeded or failed jobs return 409 on cancellation. The app creates its coordinator at startup and stops it at shutdown; its device is selected by `MEETSCRIBE_DEVICE` (`cuda` by default, or explicitly `cpu`). The coordinator is synchronous and must not be called directly from an async event loop.

The upload is multipart form data with one `file`, optional `language` (`en` or `it`), and optional `replace_oldest_job_id`. It requires `Content-Length`, limits audio to 10,000,000,000 bytes (10 GB) and three hours, and allows one upload at a time. The request limit is 10,000,065,536 bytes; multipart headers, parts and fields are also bounded. A separate decoder process has a 600-second limit. The filename must end in `.wav` or `.mp3` and match the actual format. WAV (PCM) and MP3 must contain one mono or stereo audio stream at 8–48 kHz; stereo is mixed to mono for transcription and diarization. Mixing loses channel separation and can cancel opposite-phase speech. The original upload is not modified and is deleted after processing, cancellation or failure. Unsupported, empty, corrupt or misleading files are rejected before transcription. Uploads time out after 3,600 seconds.

Multipart parsing uses pinned [python-multipart 0.0.32](https://github.com/Kludex/python-multipart), licensed under Apache-2.0.

For example, after provisioning the model and starting the app, submit an authorized or synthetic file:

```sh
curl -sS -H 'Origin: http://127.0.0.1:8000' \
  -F 'file=@test/data/smoke/synthetic-meeting.wav' -F 'language=en' \
  http://127.0.0.1:8000/api/v1/jobs
```

The response contains a `job_id` for the status endpoint. If capacity is full, the API returns 409 and `oldest_job_id` without starting a worker. To confirm replacement, re-upload with `-F 'replace_oldest_job_id=<oldest_job_id>'`; if the oldest result has changed, confirmation is required again. The Compose configuration mounts the separately provisioned `models/` directory read-only at `/app/models`; the model is not included in the image.

Generated audio is removed on rejection and after worker completion, failure, cancellation or orderly shutdown, before another job can start. If cleanup or decoder termination fails, the app reports the failure and blocks further uploads or jobs as appropriate until shutdown can retry. A sudden process or host crash can leave temporary files in the system temporary directory; orderly deletion cannot guarantee physical erasure or remove filesystem backups.

Call `shutdown()` when using the coordinator directly: it stops the owned child, escalating from termination to a forced kill if needed, and clears retained results. Restart also loses all results.

The optional offline GPU integration test runs the actual adapter through the spawned child in the app image:

```sh
MEETSCRIBE_ASR_TESTS=1 uv run --locked python -m pytest -q test/integration/test_transcription_jobs.py
```

## Measured development-host result

On November 7, 2026, the offline check passed with a 3.531-second synthetic speech sample in both formats on Linux Mint 22.1, an RTX 4050 Laptop GPU (6,141 MiB), NVIDIA driver 580.159.03, NVIDIA Container Toolkit 1.20.1, Docker 29.6.1 and Compose 5.3.0. The historical image used Python 3.12.3, cuBLAS 12.9.3.13, cuDNN 9.28.1.4, CUDA NVRTC 12.9.86, ONNX Runtime 1.31.1 and PyAV's bundled FFmpeg libraries (`libavcodec` 62.28.102, `libavformat` 62.12.102, `libavutil` 60.26.102). Its NVIDIA library versions differ from the current image. The pinned base image and uv image digests are in the Dockerfile; the tested local app image ID was `sha256:ac03ea7d3edaf1aa384443f91641829276f82c5a5589cc742438e41733d9d513`. Host drivers and toolkit are observed prerequisites, not managed by the image.

| Job | Model load | WAV decode / inference | MP3 decode / inference | Unload |
|---|---:|---:|---:|---:|
| 1 | 1.833 s | 0.020 / 1.125 s | 0.010 / 0.361 s | 0.094 s |
| 2 | 2.590 s | 0.009 / 0.740 s | 0.012 / 0.389 s | 0.076 s |

Both jobs reported effective device `cuda` and compute type `int8_float16`. Sampled peak usage was 1,344 MiB GPU, 11,158 MiB estimated host and 3,762 MiB container. Baselines were 55 MiB GPU, 9,072 MiB host and 1,577 MiB container; the container baseline includes the weight-file checksum read and its cache. After the first and second unloads, GPU usage was 150 MiB in each case, estimated host usage was 10,368 / 10,326 MiB, and container usage was 2,692 / 2,869 MiB. After the process exited, GPU usage was 52 MiB. These are whole-system/container observations, not isolated model allocations; retained page cache and other desktop activity affect them. Longer recordings and transcription accuracy still require separate evaluation.

No credentials, meeting recordings, or weights belong in this repository; the versioned audio above is synthetic test data.
