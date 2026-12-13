# Model loading and unloading

This diagram follows app startup and one successful recording through
transcription, speaker labeling, and automatic minutes generation. Loading
means bringing a model into memory for inference; unloading does **not** delete
its files from disk.

```mermaid
sequenceDiagram
    participant Compose as Docker Compose
    participant App as App startup
    participant Browser
    participant Tx as Transcription coordinator
    participant Gate as Shared inference gate
    participant Worker as Transcription child process
    participant ASR as Faster Whisper
    participant Diar as Community-1
    participant Client as Minutes task + Ollama client
    participant Ollama as Ollama service

    Compose->>Ollama: Start service and wait for health check
    Compose->>App: Start app
    App->>Client: Create client and check for stale models
    Client->>Ollama: Request loaded models (api/ps)
    Ollama-->>Client: Loaded model names
    loop For each model initially loaded
        Client->>Ollama: Request unload with keep_alive set to zero
    end
    loop Until no models remain
        Client->>Ollama: Check loaded models (api/ps)
        Ollama-->>Client: Loaded model list
    end
    Client-->>App: All models unloaded
    Note over App: Ready to accept work

    Browser->>Tx: Submit recording
    Tx->>Gate: Acquire gate
    Gate-->>Tx: Acquired
    Tx->>Worker: Start child process

    Worker->>ASR: Create adapter and load local model
    Worker->>ASR: Transcribe audio
    ASR-->>Worker: Transcript
    Worker->>ASR: Close and unload model
    Worker->>Diar: Create adapter and load local pipeline
    Worker->>Diar: Identify speaker turns
    Diar-->>Worker: Speaker turns
    Worker->>Diar: Close and release pipeline
    Worker->>Worker: Align transcript with speaker turns
    Worker-->>Tx: Send result and exit
    Tx->>Tx: Join child process
    Tx->>Gate: Release gate

    Browser->>Client: Automatically start minutes after transcription succeeds
    Client->>Gate: Wait for and acquire gate
    Client->>Ollama: Request installed model list
    Ollama-->>Client: Model names and digests
    Client->>Client: Verify pinned model and digest
    Client->>Ollama: Render prompt and generate minutes
    Note over Client,Ollama: Ollama loads the model as needed and may handle multiple requests in one session
    Ollama-->>Client: Generated output
    Client->>Ollama: Request unload with keep_alive set to zero
    Client->>Ollama: Check loaded models until model is absent
    Ollama-->>Client: Unload confirmed
    Client->>Gate: Release gate
    Browser->>Client: Poll minutes job status
    Client-->>Browser: Completed minutes
```

## What happens at each handoff

- **Startup:** Compose waits for Ollama to be healthy before starting the app.
  Before accepting work, the app checks Ollama's loaded-model list, requests
  unload for every model found, and polls until the list is empty. This also
  handles a model left loaded after an earlier app crash. The Ollama service
  must be dedicated to MeetScribe: this check unloads all its models, not only
  the pinned summary model, and does not prevent other clients loading models
  concurrently.
- **Transcription:** The coordinator acquires the shared gate before starting a
  child process. The child lazily creates the Faster Whisper adapter, which
  verifies and loads the local model. Its `close()` unloads the model before
  the Community-1 diarization pipeline is created.
- **Speaker labeling:** Community-1 loads its local pipeline and runs on the
  configured device. Closing it drops the pipeline reference, runs garbage
  collection, and, on CUDA, empties the PyTorch CUDA cache. The child aligns
  the results, sends them to the parent, and exits. The parent joins the child
  before releasing the gate.
- **Minutes:** After successful transcription, the browser automatically
  starts minutes generation. The app waits for the same gate, checks that the
  pinned Ollama model is installed with the expected digest, and uses the
  separate Ollama service for prompt rendering and generation. A session can
  make multiple requests; the configured `5m` keep-alive allows reuse between
  them. On session exit the app explicitly requests unload and polls Ollama's
  loaded-model list before releasing the gate; it does not wait five minutes.

The **gate is a lock; it does not load or unload models**. The transcription
worker closes the speech models, and the transcription coordinator releases
the gate after the child exits. The Ollama client requests and verifies the
summary model's unload before releasing the gate.

The gate serializes these inference paths within the MeetScribe app to avoid
overlapping model use. If it is busy, a transcription submission is rejected
as busy, while the Ollama client waits. The gate is not a system-wide lock
against other applications.

## Failures and cancellation

If Ollama is unreachable, returns invalid data, or model release cannot be
confirmed during startup, the app fails to start and does not accept work.
Startup checks that no models are loaded; the pinned model and digest are
checked separately when a minutes session starts.

The worker closes a successfully created ASR or diarization adapter in a
`finally` block even if its inference fails. Cancellation can instead
terminate the child process, so those cleanup blocks are not guaranteed to
run; the parent waits for the child to stop. If the worker cannot be confirmed
stopped, the gate is marked unavailable.

Ollama session cleanup is protected against cancellation. If a session
touched the model but the app cannot verify its release, the gate is marked
unavailable rather than allowing another inference job to proceed. If the
model was never touched, no unload request is needed.

Model files remain on disk for future jobs: the speech adapters use local model
directories, and Ollama keeps its model files in its persistent model volume.
The next job loads the required model again.

Implementation references: [Compose configuration](../../compose.yaml),
[app startup](../../app/main.py),
[transcription coordinator](../../app/core/transcription_jobs.py),
[worker](../../app/core/transcription_worker.py),
[model factories](../../app/adapters/model_factories.py),
[Faster Whisper adapter](../../app/adapters/faster_whisper_asr.py),
[Community-1 adapter](../../app/adapters/community1_diarizer.py),
[minutes adapter](../../app/adapters/ollama_minutes.py),
[Ollama client](../../app/adapters/ollama_client.py),
[inference gate](../../app/infrastructure/inference_gate.py), and
[summary model settings](../../app/model_manifests/summary_model.toml).
