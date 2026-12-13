# Architecture diagrams

These Mermaid diagrams describe the implemented system and deployment, not
planned features. Keep diagram sources in this directory and update them when
the corresponding code or configuration changes.

- [High-level system flow](high-level-flow.md): upload, transcription, minutes,
  model handoff and user-facing results.
- [Python module interactions](python-modules.md): API wiring, upload
  validation, job coordinators, spawned workers and model adapters.
- [Docker and uv structure](docker-and-uv.md): locked dependencies, image build,
  Compose services, mounts, networks and development overlays.
- [Job lifecycle](job-lifecycle.md): transcription/minutes states, cancellation
  and temporary-result retention.
- [Model loading and unloading](model-loading.md): speech model handoffs,
  Ollama sessions and the shared inference gate.
