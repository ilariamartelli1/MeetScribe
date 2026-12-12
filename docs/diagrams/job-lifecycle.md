# Job lifecycle

MeetScribe has two separate in-memory job coordinators. Transcription work is
run in a child process; minutes extraction is an async task in the app process.
The states below cover initial generation. Minutes regeneration uses separate
flags while the existing minutes job remains `succeeded`.

## Transcription

```mermaid
stateDiagram-v2
    [*] --> Running: submit accepted and child starts
    Running --> Succeeded: valid result and cleanup succeeds
    Running --> Failed: worker error, invalid result, or cleanup error
    Running --> Cancelling: cancel requested
    Cancelling --> Cancelled: child exited and cleanup succeeds
    Cancelling --> Failed: audio cleanup error
```

`TranscriptionCoordinator` marks the job `cancelling`, terminates the child,
and escalates to a kill if needed. The job becomes `cancelled` only after the
child exits and managed-audio cleanup succeeds. If stopping is not confirmed,
the state stays `cancelling`; the request reports an error, and cancellation
can be retried. The active slot remains occupied.

## Minutes extraction

```mermaid
stateDiagram-v2
    [*] --> Running: start and create asyncio task
    Running --> Succeeded: extraction and result checks pass
    Running --> Failed: extraction, validation, or source-revision error
    Running --> Cancelling: cancel requested
    Cancelling --> Cancelled: task cancellation completes
    Cancelling --> Failed: extraction or model-release error
```

The coordinator cancels the task and waits for it to finish. The Ollama client
closes the generation request and verifies model unload before releasing the
shared inference gate. If that cleanup fails, the operation fails rather than
reporting a clean cancellation.

## Retention

- Both coordinators keep results in memory, default to at most 16 records, and
  use a one-hour lifetime after completion. App shutdown/restart clears them.
- When transcription capacity is full, a new upload is rejected until the user
  confirms replacing the oldest retained result.
- Transcription expiration runs in a background thread. Minutes expiration is
  checked during coordinator operations; minutes are also removed when their
  corresponding transcription result is no longer retained.
- A minutes regeneration is not a new job state: it keeps the base state
  `succeeded` and reports progress, cancellation and errors in regeneration
  fields.

Implementation references:
[transcription state and cancellation](../../app/core/transcription_jobs.py),
[minutes state and cancellation](../../app/core/meeting_minutes.py),
[HTTP cancellation routes](../../app/main.py),
[Ollama release verification](../../app/adapters/ollama_client.py), and the
[temporary-job contract](../../README.md#temporary-transcription-jobs).
