# Docker and uv structure

The Python dependency set is locked in `uv.lock`. For development, `uv` creates
a `.venv` on your computer. The Dockerfile creates a separate runtime
environment inside the app image.

```mermaid
flowchart TB
    project["pyproject.toml<br/>Python 3.12<br/>dependencies + groups"]
    lock["uv.lock<br/>locked resolution"]
    hostSync["On your computer<br/>uv sync --locked --group dev"]
    hostEnv["Development .venv<br/>outside Docker"]

    uvImage["Pinned uv tool image"]
    pythonImage["Pinned Python 3.12.3 slim image"]
    dockerfile["Dockerfile<br/>installs FFmpeg"]
    dockerSync["uv sync --locked<br/>--no-dev --group cuda<br/>--group diarization<br/>--no-install-project"]
    appSource["app/ source"]
    appImage["MeetScribe app image<br/>runtime .venv + app/"]

    project --> hostSync
    lock --> hostSync
    hostSync --> hostEnv
    uvImage -->|copy uv executable| dockerfile
    pythonImage -->|base image| dockerfile
    project --> dockerSync
    lock --> dockerSync
    dockerfile --> dockerSync
    dockerSync --> appImage
    appSource -->|copied after dependency install| appImage

    subgraph compose["compose.yaml runtime"]
        app["app service<br/>GPU by default<br/>127.0.0.1:8000"]
        ollama["ollama service<br/>required at startup<br/>no published port"]
        inference["internal inference network"]
        defaultNet["Compose default network"]
        app --> inference
        app --> defaultNet
        ollama --> inference
    end

    appImage -->|python -m app.container_start<br/>CUDA preflight; exec uvicorn| app
    models["./models + app/model_manifests<br/>read-only mounts"] --> app
    ollamaModels["./ollama<br/>model-data volume"] --> ollama

    cpu["compose.cpu.yaml<br/>app device=cpu; removes GPU requests"]
    dev["compose.dev.yaml<br/>mounts app source read-only;<br/>startup copies it before import"]
    offline["compose.ollama-offline.yaml<br/>app only on internal network;<br/>no published app port"]
    provision["compose.ollama-provision.yaml<br/>temporarily adds default network to Ollama"]

    cpu -. overlay .-> app
    dev -. overlay .-> app
    offline -. overlay .-> app
    provision -. overlay .-> ollama
```

## Simplified view

```mermaid
flowchart LR
    project["pyproject.toml + uv.lock"] -->|uv sync for development| dev[".venv on your computer<br/>outside Docker"]
    project -->|uv sync in Docker build| image["MeetScribe app image<br/>own runtime .venv"]
    source["app/ source"] --> image
    image --> app["Compose app container"]
    models["Speech models on your computer"] -->|read-only mount| app
    app -->|internal network| ollama["Ollama container"]
```

## Component view

The same dependency files feed two separate environments: a development
`.venv` on your computer and a runtime `.venv` inside the Docker image that
Compose runs. Ollama is a separate prebuilt image; the TOML manifests are
app-side files, not Ollama configuration.

```mermaid
flowchart TB
    project["pyproject.toml + uv.lock"]
    project -->|uv sync with dev group| dev[".venv on your computer<br/>outside Docker"]

    project -->|Docker: uv sync locked runtime deps| image["MeetScribe app image<br/>runtime .venv + app"]
    dockerfile["Dockerfile<br/>Pinned Python + uv; installs FFmpeg"] --> image
    source["app/ source"] -->|copied after dependencies| image

    image -->|Compose runs image| app["MeetScribe app container"]
    models["Read-only app mounts<br/>./models + app/model_manifests"] --> app
    app -->|HTTP over internal network| ollama["Ollama container<br/>required at startup"]
    ollamaImage["Pinned image<br/>ollama/ollama:0.40.17"] --> ollama
    ollamaData["Persistent ./ollama volume"] --> ollama
```

## CLion run configurations

`MeetScribe Debug` runs the Python app on your computer, so CLion selects the
project's `.venv` as its interpreter. This keeps the app's dependencies
separate from system Python; the debugger does not require a virtual
environment, it is simply the interpreter chosen for this local run.
`MeetScribe Dev` instead starts the Compose app and uses the Python environment
inside the Docker image, not the host `.venv`.

## Ollama container setup

Ollama uses a pinned prebuilt image. Its model is downloaded once into the
persistent `./ollama` volume, then the service runs on the private network.

```mermaid
sequenceDiagram
    participant Compose as Docker Compose
    participant Ollama as Pinned Ollama container
    participant Registry as Ollama model registry
    participant Data as Ollama data volume
    participant App as MeetScribe app container

    Note over Compose,Data: One-time provisioning
    Compose->>Ollama: Start with provision override
    Ollama->>Registry: ollama pull qwen3:4b
    Registry-->>Ollama: Model files
    Ollama->>Data: Persist model files in ./ollama
    Compose->>Ollama: Stop provisioning stack

    Note over Compose,App: Normal runtime
    Compose->>Ollama: Start Ollama and wait for health check
    Compose->>App: Start app service
    Note over Ollama,App: Internal network only, no published host port
    App->>Ollama: Unload and verify any stale models
    App->>Ollama: HTTP request to ollama:11434
    Ollama-->>App: Stream generated response
```

The app's pinned summary tokenizer is provisioned separately under `./models`
and mounted read-only; it is not part of the Ollama volume.

The local developer command is `uv sync --locked --group dev`. In Docker,
`uv sync` installs the locked application dependencies and the `cuda` and
`diarization` groups; the app source is copied afterward. The image does not
contain speech-model weights: Compose mounts `models/` and manifests read-only.
Ollama's model data lives separately under `ollama/`.

The CPU overlay changes the app service only; it is a health/smoke-test path,
not proof of CPU transcription, and does not make the optional Ollama service
CPU-only. The dev overlay still uses the image's dependencies, but copies the
mounted source into a private temporary directory at startup. The
offline/provision overlays change network exposure for their specific
workflows. `compose.gpu-handoff.yaml` and `compose.minutes-quality.yaml`
provide test audio mounts; `compose.minutes-window-quality.yaml` uses a
test-specific image/source setup. These are test overrides, not extra default
runtime services.

Configuration references: [Dockerfile](../../Dockerfile),
[Python project and dependency groups](../../pyproject.toml),
[uv lockfile](../../uv.lock),
[base Compose file](../../compose.yaml),
[CPU overlay](../../compose.cpu.yaml),
[dev overlay](../../compose.dev.yaml),
[offline overlay](../../compose.ollama-offline.yaml), and
[provisioning overlay](../../compose.ollama-provision.yaml). Test-specific
[GPU handoff](../../compose.gpu-handoff.yaml),
[minutes quality](../../compose.minutes-quality.yaml), and
[minutes-window quality](../../compose.minutes-window-quality.yaml) overlays
are also available.
