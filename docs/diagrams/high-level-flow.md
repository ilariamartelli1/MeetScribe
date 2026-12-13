# High-level MeetScribe flow

This view covers the local application flow. Transcription starts after an
upload is validated; after it succeeds, the browser automatically starts
minutes generation.

```mermaid
flowchart LR
    user["User / browser"]
    api["FastAPI app<br/>browser UI + /api/v1"]
    upload["Stream multipart upload<br/>write temporary audio"]
    validate["Validate audio<br/>spawned decoder process"]
    tx["TranscriptionCoordinator<br/>one active job; in-memory state"]
    txWorker["Spawned Python worker<br/>Whisper -> diarization -> alignment"]
    transcript["Attributed transcript<br/>temporary in-memory result"]
    minutes["Meeting-minutes job<br/>in-process asyncio task"]
    extractor["Bounded extraction"]
    client["Ollama HTTP client"]
    ollama["Local Ollama container<br/>pinned summary model"]
    draft["Minutes draft<br/>edit, review, TXT/JSON export"]
    gate["Shared inference gate<br/>serialize GPU model use"]

    user -->|upload and actions| api
    api --> upload --> validate -->|valid audio path| tx
    tx -->|spawn| txWorker
    txWorker -->|result over process pipe| tx
    tx -->|successful result| transcript
    tx -->|job ID and status| api
    api -->|poll or cancel| tx
    api -->|browser auto-starts after transcription succeeds| minutes
    transcript -->|source transcript| minutes
    minutes --> extractor --> client
    client -->|HTTP on internal Docker network| ollama
    ollama -->|generated response stream| client
    extractor --> minutes
    minutes -->|draft state and exports| api
    api --> user
    tx -. holds until worker exit and cleanup .-> gate
    client -. waits; holds through verified unload .-> gate
```

## Simplified view

```mermaid
flowchart LR
    user["User"] -->|upload audio| app["MeetScribe app"]
    app -->|validates and transcribes| transcript["Transcript"]
    transcript -->|auto-start after success| minutes["Meeting minutes"]
    transcript -->|view or download| user
    minutes -->|review or export| user
```

## Sequence view

```mermaid
sequenceDiagram
    participant Browser
    participant API as FastAPI app
    participant Validator as Spawned audio validator
    participant TX as TranscriptionCoordinator
    participant Worker as Spawned Python worker
    participant Minutes as Minutes coordinator
    participant MinutesTask as In-process asyncio task
    participant Ollama as Local Ollama service

    Browser->>API: Upload audio
    API->>Validator: Validate and decode audio
    Validator-->>API: Valid temporary audio path
    API->>TX: Start transcription
    TX->>Worker: Spawn worker
    TX-->>API: Return job ID
    API-->>Browser: Job ID

    par Worker processes audio
        Worker->>Worker: Transcribe, diarize, and align
        Worker-->>TX: Result over process pipe
    and Browser checks progress
        loop Until transcription completes
            Browser->>API: Poll job status
            API->>TX: Read job state
            TX-->>API: Current state
            API-->>Browser: State
        end
    end

    Browser->>API: Auto-start minutes after transcription succeeds
    API->>Minutes: Submit transcript
    Minutes->>MinutesTask: Create task
    Minutes-->>API: Running snapshot
    API-->>Browser: Running snapshot

    par Minutes task runs
        MinutesTask->>Ollama: Request generation over HTTP
        Ollama-->>MinutesTask: Stream response
        MinutesTask->>Minutes: Store draft and completion state
    and Browser checks minutes
        loop Until minutes complete
            Browser->>API: Poll minutes status
            API->>Minutes: Read snapshot
            Minutes-->>API: Current state and draft
            API-->>Browser: State and draft
        end
    end
```

The browser polls job state; transcript text is not included in the ordinary
status response and is available only through the explicit transcript
download. Audio, transcript results and minutes are temporary, in-memory or
temporary-file state; they are not restored after an app restart.

The base Compose configuration starts Ollama and waits for its health check
before starting the app. Ollama has no published host port and is reachable by
the app on the internal inference network. At startup, the app unloads any
remaining Ollama models and verifies their release before accepting work.
The application and model processing stay local to the deployment.

Implementation references: [API routes and lifespan](../../app/main.py),
[upload validation](../../app/infrastructure/uploads.py),
[transcription jobs](../../app/core/transcription_jobs.py),
[minutes jobs](../../app/core/meeting_minutes.py),
[Compose services](../../compose.yaml), and the
[temporary-job contract](../../README.md#temporary-transcription-jobs).
