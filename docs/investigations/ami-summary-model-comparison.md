# AMI summary-model comparison

Results from local EN2001b and ES2010a runs through December 2026. Runtime is
wall time; accuracy is a qualitative review against draft transcripts, not a
measured accuracy percentage or an audio-ground-truth evaluation.

**Result:** Qwen3 4B at 262,144/8,192 gave the strongest reviewed EN2001b
summary, but overstated a possible meeting as a decision. Gemma 4 E2B at
32,768/8,192 was fastest, but invented a deadline and missed key details.

## Completed audio-to-minutes runs

Context/output values are token limits per request. Gemma 4 at 32,768/8,192
also limits extraction-window output to 2,048 tokens. Full runs include
upload, transcription, diarization and minutes generation.

| Recording | Model; context/output | Total / minutes | Accuracy or outcome | CPU/GPU placement | Avg host CPU / GPU load |
|---|---|---:|---|---:|---:|
| EN2001b | Qwen3 4B; 262,144/8,192 | 19m32s / 12m34s | Best coverage; overstated decision, omissions | 67% / 33% | - |
| EN2001b | Qwen3 4B; 65,536/4,096, repeat | 12m12s / 5m25s | Concise; misses key design details | 38% / 62% | - |
| EN2001b | Qwen3 4B; 65,536/4,096, earlier | 11m43s / 4m51s | Completed; output not separately reviewed | 38% / 62% | - |
| EN2001b | Qwen3 4B; 26,112/4,096 | 16m02s / ~9m19s | Completed; accuracy not reviewed | - | - |
| EN2001b | Gemma 3 4B; 131,072/32,768 | 23m54s / 17m16s | Noisy; unsupported decision | 23% / 77% | - |
| EN2001b | Gemma 3 4B; 65,536/32,768 | 15m51s / 9m02s | Unsupported decision; duplicate action | 0% / 100% | - |
| EN2001b | Gemma 4 E2B; 65,536/32,768 | 9m15s / 2m41s | 191 topics; too verbose | 0% / 100% | 12.6% / 82.1% |
| EN2001b | Gemma 4 E2B; 32,768/8,192 | 7m15s / 34s | False deadline; misses important details | 0% / 100% | 8.7% / 83.9% |
| ES2010a | Qwen3 4B; 26,112/4,096 | 3m57s / 2m25s | Completed; accuracy not reviewed | - | - |
| ES2010a | Gemma 4 E2B; 65,536/32,768 | 1m47s / 15s | Coherent draft | 0% / 100% | 12.2% / 71.0% |
| ES2010a | Gemma 4 E2B; 32,768/8,192 | 1m46s / 16s | Identical draft to 65,536 run | 0% / 100% | 9.9% / 68.3% |

## Failed and summary-only attempts

Full-run failure times include transcription. Summary-only attempts used the
saved EN2001b transcript and exclude upload, ASR and diarization. Their times
are runner wall times, not end-to-end times.

| Recording | Model; context/output | Runtime to result/failure | Outcome | CPU/GPU placement | Avg host CPU / GPU load |
|---|---|---:|---|---:|---:|
| EN2001b | Qwen3 4B; 262,144/4,096 | 17m49s, full | Output limit | 67% / 33% | - |
| EN2001b | Qwen3 4B; 16,384/4,096 | 6m59s, full | Rejected before inference | - | - |
| ES2010a | Qwen3 4B; 16,384/4,096 | 1m33s, full | Rejected before inference | - | - |
| EN2001b | Gemma 3 4B; 65,536/4,096 | 9m27s, full | Output limit | 0% / 100% | - |
| EN2001b | Gemma 3 4B; 65,536/16,384 | 14m35s, full | Output limit | 0% / 100% | - |
| EN2001b | Gemma 3 4B; 32,768/8,192 | 20m46s, full | Unsupported owner citation | 0% / 100% | - |
| EN2001b | Gemma 3 4B; 16,384/8,192 | 16m48s, full | Missing citation | 0% / 100% | - |
| EN2001b | Gemma 4 E2B Q4_K_M; 65,536/8,192 | 1m46s, summary-only | Output limit | 0% / 100% | 21.9% / 60.9% |
| EN2001b | Gemma 4 E2B QAT Q4_0; 65,536/8,192 | 2m45s, summary-only | Output limit | 0% / 100% | 24.7% / 83.7% |
| EN2001b | Gemma 4 E2B QAT Q4_0; 65,536/32,768 | 6m40s, summary-only | 697 topics; unusable | 0% / 100% | 23.8% / 89.6% |
| EN2001b | Gemma 4 E2B QAT Q4_0; 32,768/8,192 | - | Duplicate citations; validation failed | - | - |

## Measurement notes

- Placement is Ollama's reported model allocation, **not** processor load.
  Load is sampled host CPU and GPU utilization; Gemma full-run averages include
  transcription. `-` means unavailable, not zero.
- EN2001b's older 26,112-context timing spans upload acceptance to TXT
  download; its ~9m19s spans minutes request to TXT download. These boundaries
  differ from the other benchmark timers.
- QAT 65,536/32,768 took 6m32s for extraction within 6m40s runner wall time.
  The first QAT failure did not retain resource samples. Gemma Q8_0 weights
  were not tested because of limited GPU headroom.
- All weights were Q4_K_M except QAT Q4_0. The successful and failed Qwen
  262,144-context runs used Q4_0 KV cache; other recorded cache settings used
  Q8_0. The system had an RTX 4050 laptop GPU with 6,141 MiB VRAM.
- Different settings, generated lengths, sampling and CPU/GPU placements make
  these observed timings, not a controlled comparison. GPU power samples were
  unreliable and are excluded. Citations and Python validation do not guarantee
  semantic accuracy; generated minutes still require human review.

Historical methods and detailed results: [EN2001b model comparison](en2001b-summary-model-comparison.md)
and [context scaling](minutes-context-scaling.md). Gemma 4 outputs and raw
resource samples were saved locally under
`~/Downloads/MeetScribe-Gemma4-E2B-AMI-2026-12-13/`; recordings, transcripts
and raw minutes are not versioned here.
