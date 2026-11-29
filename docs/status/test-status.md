# Test status

Observed results, not a live dashboard. Latest full minutes evaluation and
default-suite run: **2026-11-25**; ES2010a failure reported **2026-11-26**.
Results are specific to their models, fixtures and environment. Synthetic tests
do not establish real-meeting accuracy or hardware capacity.

## Latest results

| Check | Result | Time | Scope / limitation |
|---|---|---:|---|
| Default suite | **301 passed, 31 skipped** | 15.02 s | Opt-in integration tests skipped. |
| Focused minutes tests | **34 passed** | 0.13 s | Unit-level checks; not real-model quality. |
| [Three-case minutes quality](#full-three-case-minutes-quality-evaluation-2026-11-25) | **FAIL** | 230.05 s | All drafts generated; known-error decision/action assertion failed. |
| Real-model ASR and speaker batch, full large-v3 | **8 passed, 1 XFAIL** | 201.74 s | Four checkpoint recordings met WER ≤ 3%, zero-deletion and selected-negation gates; repeated-sentence omission remains XFAIL. |
| Browser, fake inference | Updated direct-download case **PASS** | 4.88 s | Full browser configuration last ran earlier: 10 passed with the previous separate-page case. |
| Ollama smoke | **PASS**, 26,112-token context | 59.65 s | 75% GPU / 25% CPU model placement; not a minutes-quality test. |
| GPU handoff | **PASS** | 86.73 s | One offline synthetic run; [resource details](../reports/sprint-3-slice-3.2.md). |

Ruff, `mypy app`, and whitespace checks passed in the latest minutes worktree.
See [historical snapshot](../reports/test-status-2026-11-25.md) for run commands,
older checks, individual cases and caveats.

## Full three-case minutes-quality evaluation (2026-11-25)

The [opt-in audio-to-minutes test](../../test/integration/test_minutes_quality.py)
generated all three unreviewed drafts at **26,112** context. No GPU error or OOM
occurred; sampled peak GPU use was **4,635/6,141 MiB**, host memory **10,285
MiB**, and swap **5,536 MiB** from a **5,013 MiB** baseline.

| Case | ASR / minutes | Runtime prompt / generated | Observed quality |
|---|---:|---:|---|
| English MP3, 297.305 s | 53.869 / 91.425 s | 3,100 / 776 | Captured 14 April demo and €2,400 budget; omitted follow-ups and speaker-label delay decision. Marco's memory task had no structured owner. ASR rendered `Elena` as `Elina` twice. |
| Italian, 73.318 s | 29.680 / 17.120 s | 1,238 / 375 | Captured release decision and two tasks; Marco and Anna's structured owners were null, demo date/budget omitted, and 27 May meeting listed as an action. |
| Known ASR error, 20.183 s | 22.100 / 9.070 s | 764 / 178 | Kept review action and `"on Friday"` deadline without an inferred date; duplicated the action as a decision. |

| Known-error output | Initial run | Latest run |
|---|---|---|
| In-meeting activities | “Take notes” and “Describe latest changes to the service” listed as actions | Neither listed as an action |
| Project status | “Project is on schedule” listed as a decision | Not listed as a decision |
| Results review | Action present; deadline missing | Deadline `"on Friday"` retained; action duplicated as a decision |

Prompt/schema guidance did not fix the duplicated decision. These are individual
outputs, not evidence of reliable improvements across meetings. Full findings
and prompt bounds: [slice 3.7 report](../reports/sprint-3-slice-3.7.md).

## Context capacity

| Recording / run | Context limit | Conservative total bound | Result |
|---|---:|---:|---|
| ES2010a, previous run | 26,112 | 25,857 | Minutes generated; quality not assessed. |
| ES2010a, user-reported later run | 26,112 | 27,003 | Rejected before inference, 891 over limit. |
| EN2001b, previous run | 16,384 | 108,378 | Transcribed; minutes rejected before inference. |

The expanded prompt template grew by **1,146 UTF-8 bytes**, matching the
difference between ES2010a bounds if serialized transcripts were unchanged;
the later transcript was not compared. Bounds use prompt bytes plus reserves,
not actual model token counts. The configured context itself did not increase.
No chunking or partial draft is used; upload limits do not guarantee minutes
fit. See [context scaling](../investigations/minutes-context-scaling.md).

## ASR model comparison

| One 20.2-second synthetic clip | large-v3-turbo | full large-v3 |
|---|---:|---:|
| Basic normalized word errors | 2/42: `Fragi`, `Elina` | 0/42: `Friday`, `Elena` |
| Transcription time | 0.774 s | 1.435 s (+85.4%) |
| Sampled peak GPU | 1,238 MiB | 2,294 MiB |

Full large-v3 is the current default; turbo remains selectable. The older
two-voice exact-text run failed with turbo; the subsequent full-large-v3
exact-text run passed. Full large-v3 still rendered `Elena` as `Elina` twice
in the English checkpoint. These are single-fixture observations, not general
accuracy or performance claims. Earlier normalized WER results and full
timing comparisons: [historical snapshot](../reports/test-status-2026-11-25.md#large-v3-model-and-quality-rerun-2026-11-23).

## CLion configurations

Inventory checked 2026-11-22. Results below are historical observations, not a
fresh run of each configuration. `test/setup` maps CLion configurations to
pytest targets. Shared fixture times are not total configuration runtimes.

| Configuration | Last reported result | Test |
|---|---|---|
| Unit Tests | 285 passed, 14.48 s (unit-only run) | [`test/unit/`](../../test/unit/) |
| Integration - Minutes Quality | **FAIL**, 230.05 s (latest three-case run) | [`test_minutes_quality.py`](../../test/integration/test_minutes_quality.py) |
| Integration - Ollama Model | PASS, 59.65 s | [`test_ollama_model.py`](../../test/integration/test_ollama_model.py) |
| Integration - GPU Handoff | PASS, 86.73 s | [`test_gpu_handoff.py`](../../test/integration/test_gpu_handoff.py) |
| Integration - Browser - Fake Inference | Direct-download case PASS, 4.88 s; full configuration previously 10 passed | [`test_browser_flow.py`](../../test/integration/test_browser_flow.py) |
| Integration - CPU - ASR and Diarization Feasibility (long) | Both CPU cases PASS, 60.07 s and 24.12 s | [`test_diarization_feasibility.py`](../../test/integration/test_diarization_feasibility.py) |
| Integration - CPU - Text Normalization (long) | PASS, 39.79 s | [`test_wetextprocessing.py`](../../test/integration/test_wetextprocessing.py) |
| Integration - Docker - CPU App | PASS, 3.60 s | [`test_docker.py`](../../test/integration/test_docker.py) |
| Integration - Docker - Diarization Device and Arguments | Both checks PASS, 10.23 s and 10.19 s | [`test_diarization_feasibility.py`](../../test/integration/test_diarization_feasibility.py) |
| Integration - GPU - ASR Checkpoint WER (long) | Historical PASS, 60.07 s | [`test_checkpoint_wer.py`](../../test/integration/test_checkpoint_wer.py) |
| Integration - GPU - ASR Feasibility | Historical PASS, 8.04 s | [`test_asr_gpu_feasibility.py`](../../test/integration/test_asr_gpu_feasibility.py) |
| Integration - GPU - ASR Quiet Negations | Historical PASS, 5.18 s | [`test_asr_adapter.py`](../../test/integration/test_asr_adapter.py) |
| Integration - GPU - ASR Synthetic Accuracy | Historical PASS, 5.16 s | [`test_asr_accuracy.py`](../../test/integration/test_asr_accuracy.py) |
| Integration - GPU - ASR Worker | Historical PASS, 5.06 s | [`test_transcription_jobs.py`](../../test/integration/test_transcription_jobs.py) |
| Integration - GPU - ASR and Diarization Feasibility | Historical PASS, 30.28 s | [`test_diarization_feasibility.py`](../../test/integration/test_diarization_feasibility.py) |
| Integration - GPU - Community-1 Adapter | Historical PASS, 14.32 s | [`test_diarization_adapter.py`](../../test/integration/test_diarization_adapter.py) |
| Integration - GPU - Speaker Alignment | Historical exact-text FAIL with turbo; subsequent full-large-v3 exact-text PASS, 43.62 s including build | [`test_speaker_alignment.py`](../../test/integration/test_speaker_alignment.py) |
| Integration - Synthetic Two-Voice Fixture | No tests selected: configured `-k versioned` matches no test in target file | [`test_diarization_adapter.py`](../../test/integration/test_diarization_adapter.py) |
| Integration - GPU - ASR Five-minute MP3 (long) | Historical PASS, 10.95 s | [`test_asr_long_recording.py`](../../test/integration/test_asr_long_recording.py) |

Real-model tests require provisioned local models and appropriate hardware.
ASR/diarization, browser, Docker, text normalization and minutes tests have
separate opt-in environment flags; commands and historical all-opt-in results
are in the [archive](../reports/test-status-2026-11-25.md).

## Experimental weekday normalization

Branch `llm-normalize-python-summary`, **not main**, normalizes uniquely matched
weekday typos in derived minutes without modifying the transcript or inferring
a calendar date. Its 2026-11-22 unit run passed **308 tests**; the filtered
real two-voice test passed with transcript `Fragi` and deadline `on Friday`.
This does not establish improved ASR accuracy. See
[evaluation notes](../investigations/minutes-quality-evaluation.md).
