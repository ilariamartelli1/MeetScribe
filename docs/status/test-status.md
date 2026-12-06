# Test status

Observed results, not a live dashboard. The latest default suite ran
**2026-11-30** and the latest long-summary evaluation ran **2026-12-06**; the
earlier audio-to-minutes evaluation and ES2010a failure are dated below.
Results are specific to their models, fixtures and environment. Synthetic
transcript tests do not establish real-meeting accuracy or three-hour
audio-pipeline capacity.

## Latest results

| Check | Result | Time | Scope / limitation |
|---|---|---:|---|
| Default suite | **316 passed, 32 skipped** | 14.66 s | Opt-in integration tests skipped. |
| Focused minutes tests | **35 passed** | 0.13 s | Unit-level checks; not real-model quality. |
| [Synthetic three-hour summary](#synthetic-three-hour-summary-evaluation-2026-12-06) | **PASS** | 147.75 s | Real Qwen3 inference over synthetic transcript text; no audio/ASR/diarization. |
| [Three-case audio-to-minutes quality](#full-three-case-minutes-quality-evaluation-2026-11-25) | **FAIL** | 230.05 s | Historical run; all drafts generated, but known-error decision/action assertion failed. |
| Real-model ASR and speaker batch, full large-v3 | **8 passed, 1 XFAIL** | 201.74 s | Four checkpoint recordings met WER ≤ 3%, zero-deletion and selected-negation gates; repeated-sentence omission remains XFAIL. |
| Browser, fake inference | Updated direct-download case **PASS** | 4.88 s | Full browser configuration last ran earlier: 10 passed with the previous separate-page case. |
| Ollama smoke | **PASS**, 26,112-token context | 59.65 s | 75% GPU / 25% CPU model placement; not a minutes-quality test. |
| GPU handoff | **PASS** | 86.73 s | One offline synthetic run; [resource details](../reports/sprint-3-slice-3.2.md). |

Ruff check/format, `mypy`, and `git diff --check` passed on 2026-11-30.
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

## Synthetic three-hour summary evaluation (2026-11-30)

The opt-in [`test_minutes_window_quality.py`](../../test/integration/test_minutes_window_quality.py)
ran the pinned Qwen3-4B Q4_K_M model against a synthetic three-hour English
transcript (90 two-minute segments, 20,207 words). It completed two
token-budgeted extraction windows, duplicate reconciliation and final summary
generation.

| Metric | Result |
|---|---:|
| Test result / duration | **1 passed**, 142.53 s (136.42 s inside the model test process) |
| Requests | 2 extraction windows + reconciliation + final narrative |
| Prompt / generated tokens, aggregate | 30,183 / 1,784 |
| Window 1 | Context `segment-1..segment-84`; new coverage `segment-1..segment-84`; 23,742 / 916 tokens |
| Window 2 | Context `segment-76..segment-90`; new coverage `segment-85..segment-90`; 4,459 / 459 tokens |
| Quality checks | Corrected June 10 → June 17; two separate owners/deadlines; injection ignored; citations and coverage valid; no final duplicate tasks/dates |

This evaluates transcript summarization only. The fixture is synthetic and
repeats status text to stress windowing; it does not exercise audio upload,
decoding, ASR, speaker diarization or exports, and does not establish
real-meeting recall or three-hour audio capacity. The window summaries and
manually reviewed final output are recorded in the
[optimization report](../investigations/summary-model-optimization.md#three-hour-summary-evaluation).

## Synthetic three-hour summary evaluation (2026-12-06)

The opt-in [`test_minutes_window_quality.py`](../../test/integration/test_minutes_window_quality.py)
ran the pinned Qwen3-4B Q4_K_M model against the same synthetic three-hour
English transcript (90 two-minute segments, 20,207 words). It completed two
token-budgeted extraction windows, duplicate reconciliation and final summary
generation.

| Metric | Result |
|---|---:|
| Test result / duration | **1 passed**, 147.75 s (141.86 s inside the model test process) |
| Requests | 2 extraction windows + reconciliation + final narrative |
| Prompt / generated tokens, aggregate | 30,183 / 1,784 |
| New-source coverage | All 90 segments, exactly once |
| Quality checks | All 24 fixture-specific checks passed |
| Layer placement | **100% GPU** at 26,112 context (`ollama ps` during inference) |
| Runtime flags | Q8_0 K/V cache and Flash Attention on |

During active generation, sampled GPU use was 4,737–4,739 MiB, with
98–100% utilization and temperatures of 58–65 C. The Ollama container used
about 3.28 GiB RAM; host-available memory was about 5.6 GiB, with 0.75 GiB
swap in use. These are point samples, not measured peaks. The model was fully
GPU-resident for this run, unlike the earlier partial-offload smoke result;
the runs were not a controlled comparison.

This evaluates transcript summarization only. The fixture is synthetic and
repeats status text to stress windowing; it does not exercise audio upload,
decoding, ASR, speaker diarization or exports, and does not establish
real-meeting recall or three-hour audio capacity. The window summaries and
manually reviewed final output are recorded in the
[optimization report](../investigations/summary-model-optimization.md#three-hour-summary-evaluation).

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
Those historical runs used no chunking or partial draft; upload limits still do
not guarantee minutes fit or complete. See
[context scaling](../investigations/minutes-context-scaling.md).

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
imcomp| Integration - GPU - ASR Synthetic Accuracy | Historical PASS, 5.16 s | [`test_asr_accuracy.py`](../../test/integration/test_asr_accuracy.py) |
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
