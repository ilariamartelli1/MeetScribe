# Python module interactions

The arrows show the main call, data, and control relationships. A spawned
process is an execution boundary; the minutes `asyncio.Task` remains in the
FastAPI process. Neither coordinator is a persistent queue.

```mermaid
flowchart LR
    main["app.main<br/>FastAPI routes + lifespan"]

    subgraph uploadPath["Upload and validation"]
        upload["app.infrastructure.uploads<br/>UploadParser + validate_audio"]
        decoder["Spawned decoder process"]
        upload -->|validate_audio spawns| decoder
    end

    subgraph transcriptionPath["Transcription job"]
        coordinator["app.core.transcription_jobs<br/>TranscriptionCoordinator"]
        child["Spawned child<br/>_run_job"]
        speakerJob["app.core.transcription_worker<br/>SpeakerAttributedJob"]
        factories["app.adapters.model_factories<br/>lazy constructors"]
        asrService["app.core.asr_service<br/>TranscriptionService"]
        asrAdapter["FasterWhisperTranscriber"]
        diarService["app.core.diarization_service<br/>DiarizationService"]
        diarAdapter["Community1Diarizer"]
        alignment["app.core.speaker_alignment<br/>align_speakers"]

        coordinator -->|spawn + result pipe| child
        child -->|invoke job callable| speakerJob
        factories -->|factories passed into job| speakerJob
        speakerJob -->|1. transcribe| asrService
        asrService -->|uses| asrAdapter
        speakerJob -->|2. diarize after transcription| diarService
        diarService -->|uses| diarAdapter
        asrService -->|transcript| alignment
        diarService -->|speaker turns| alignment
        alignment -->|attributed transcript| child
        child -->|outcome over pipe| coordinator
    end

    subgraph minutesPath["Minutes job"]
        minutesCoordinator["app.core.meeting_minutes<br/>MeetingMinutesCoordinator"]
        task["asyncio.Task<br/>_run"]
        bounded["app.core.minutes_extractor<br/>BoundedMinutesExtractor"]
        minutesAdapter["app.adapters.ollama_minutes<br/>OllamaMinutesModel + tokenizer"]
        ollamaClient["app.adapters.ollama_client<br/>OllamaClient"]
        ollama["Ollama service<br/>separate local container"]

        minutesCoordinator -->|create_task| task
        task -->|await extract| bounded
        bounded -->|model session| minutesAdapter
        minutesAdapter --> ollamaClient
        ollamaClient -->|HTTP generation request| ollama
        ollama -->|streamed response| ollamaClient
    end

    gate["app.infrastructure.inference_gate<br/>shared GPU lock"]

    main -->|parse, validate, submit| upload
    main -->|uses partial factories| factories
    main -->|injects job + gate| coordinator
    main -->|passes completed transcript| minutesCoordinator
    main -->|creates bounded Ollama extractor| bounded
    coordinator -->|status / result| main
    minutesCoordinator -->|snapshot / export| main
    coordinator -. holds through child exit .-> gate
    ollamaClient -. waits; releases after unload check .-> gate
```

## Simplified view

```mermaid
flowchart LR
    api["FastAPI app"] --> tx["Transcription coordinator"]
    tx -->|starts| worker["Child process<br/>transcription + speaker labels"]
    worker -->|result| tx

    api --> minutes["Minutes coordinator"]
    minutes -->|starts| task["Async task + Ollama client"]
    task -->|HTTP request| ollama["Separate Ollama service"]

    gate["Shared GPU gate<br/>one inference job at a time"]
    gate -. controls<br/>access for ...-> worker
    gate -. controls<br/>access for ...-> task
```

## Sequence view

```mermaid
sequenceDiagram
    participant Main as app.main
    participant Uploads as Upload validation
    participant Tx as TranscriptionCoordinator
    participant Child as Spawned child
    participant Job as SpeakerAttributedJob
    participant Pipeline as ASR, diarization, and alignment
    participant Minutes as MeetingMinutesCoordinator
    participant Task as asyncio task + bounded extractor
    participant Model as Ollama adapter + client
    participant Ollama as Ollama service

    Main->>Uploads: Parse upload and validate audio
    Uploads-->>Main: Valid temporary audio path
    Main->>Tx: Submit job and model factories
    Tx->>Child: Spawn child with job
    Child->>Job: Invoke job callable
    Job->>Pipeline: Transcribe, diarize, and align
    Pipeline-->>Job: Attributed transcript
    Job-->>Child: Return outcome
    Child-->>Tx: Send result through process pipe
    Tx->>Tx: Store result and job state
    Main->>Tx: Read completed job
    Tx-->>Main: Return attributed transcript

    Main->>Minutes: Start with completed transcript
    Minutes->>Task: Create asyncio.Task
    Task->>Model: Extract bounded minutes
    Model->>Ollama: HTTP generation request
    Ollama-->>Model: Stream generated response
    Model-->>Task: Return generated text
    Task->>Minutes: Store draft and completion state
    Main->>Minutes: Read snapshot or export
    Minutes-->>Main: Current state or export data
```

`SpeakerAttributedJob` runs synchronously in the spawned child. Its factories
construct the ASR and diarization adapters there; the parent coordinator
monitors the process and receives its outcome through a pipe. Audio validation
also uses a spawned child, but it is a separate, bounded decode check before
transcription.

`MeetingMinutesCoordinator` creates an `asyncio.Task` in the app process. The
task uses the core bounded extractor and the Ollama adapter; model inference
itself runs in the separate Ollama service. The shared gate is owned by the
app and prevents the transcription worker and Ollama from using the GPU at the
same time.

Implementation references: [application wiring](../../app/main.py),
[upload/parser and decoder](../../app/infrastructure/uploads.py),
[transcription coordinator](../../app/core/transcription_jobs.py),
[transcription worker](../../app/core/transcription_worker.py),
[model factories](../../app/adapters/model_factories.py),
[minutes coordinator](../../app/core/meeting_minutes.py),
[bounded extractor](../../app/core/minutes_extractor.py),
[Ollama adapter](../../app/adapters/ollama_minutes.py),
[Ollama client](../../app/adapters/ollama_client.py), and
[inference gate](../../app/infrastructure/inference_gate.py).
