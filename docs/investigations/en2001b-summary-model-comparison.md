# EN2001b end-to-end summary-model comparison

This investigation compares the same AMI recording through MeetScribe's
audio-to-minutes path while varying the minutes model and its context/output
configuration.

## Input and scope

- **Audio:** `data/ami/audio/EN2001b.Mix-Headset.wav`
- **Size and duration:** 110,460,290 bytes; 3,451.883 seconds (about 57m32s).
- **Path measured:** upload, transcription and speaker attribution, minutes
  extraction, then export when extraction succeeded.

The Qwen runs at 65,536 and 262,144 context and Gemma 3 4B runs at 65,536 and
131,072 context completed and exported minutes. The first Qwen maximum-context
attempt stopped at its 4,096-token output cap; retrying with an 8,192-token cap
succeeded. Four earlier Gemma configurations failed output or evidence
validation before the successful 65,536-context run used a larger output
allowance. The four preserved `minutes.txt` outputs are compared below for
coverage, coherence, and transcript-level grounding. This is not audio-level
verification: the shared transcript is marked DRAFT / UNREVIEWED, and its
speaker labels may be incorrect. The earlier original Qwen 65,536 run and
failed attempts have no separate `minutes.txt` among the preserved outputs.
Successful transcript and minutes exports are saved in Downloads; their
contents are not copied into this report. This report retains concise timings,
token counts, outcomes, and selected resource peaks; detailed runner data remain
in the saved JSON and log files.

## Shared setup and measurement notes

The following are shared runtime settings, not Gemma-specific TOML parameters.
All runs used Ollama 0.40.17, Q4_K_M model weights, Flash Attention, and the
same local audio pipeline on an NVIDIA GeForce RTX 4050 Laptop GPU with
6,141 MiB VRAM. The 65,536-context Qwen runs and Gemma runs used Q8_0 KV cache;
the Qwen maximum-context run used Q4_0 KV cache after a Q8_0 preflight was
killed during model initialization (the exact cause is unconfirmed). Context
values below are per-request allocations that include both prompt and
generated output; neither model needed YaRN at the tested sizes. The
model-specific tokenizers were used for prompt accounting: the pinned Qwen
tokenizer, and the Gemma tokenizer pinned in
[`gemma_tokenizer.toml`](../../app/model_manifests/gemma_tokenizer.toml):
`unsloth/gemma-3-4b-it`, revision
`bf46152c47f5dd20b896357cb51abc4c03b8ee8c`, with a `tokenizer.json` SHA-256
of `4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795`.

GPU/CPU placement below comes from `ollama ps`; host memory and swap are
system-wide samples, not model-specific CPU offload. GPU memory was sampled
once per second and can miss brief peaks. Prompt-token counts are tokenizer-
and template-specific, so they are not direct cross-model measures of the
audio transcript's size.

## Qwen3-4B-Thinking-2507

The installed `qwen3:4b` tag resolved to Qwen3-4B-Thinking-2507, Q4_K_M,
with a reported native context of 262,144 tokens. In the earlier run both
`smoke.context_size` and `extraction.context_size` were set to 65,536; the
extraction output cap was 4,096. The model weights stayed Q4_K_M and no YaRN
was used.

| Stage or metric | Result |
|---|---:|
| Upload request | 1.02 s |
| Transcription, including upload | 411.59 s |
| Minutes generation | 291.04 s |
| Total run | 702.7 s (about 11m43s) |
| Actual prompt / generated tokens | 23,049 / 1,727 |
| Summary requests | 1 |
| Minutes export | HTTP 200 |

During minutes generation, `ollama ps` reported 7.5 GB loaded at 65,536
context, with **38% CPU / 62% GPU** placement. GPU memory peaked at
4,643 MiB; transcription peaked at 2,369 MiB. System-wide used memory peaked
at about 11,477 MiB during minutes and 13,000 MiB during transcription;
swap peaked at about 4,731 MiB during minutes.

### Repeated 65,536-context run (2026-12-12)

This rerun used the same 65,536 context, 4,096-token extraction cap, Q4_K_M
weights, Q8_0 KV cache, Flash Attention, temperature 0, and 5-minute
keep-alive as the original run; no YaRN was used. The run started at
`2026-12-12T17:39:15+01:00` (job
`d8fe542a1e2542ad9c52433853471194`).

| Metric | Result |
|---|---:|
| Upload | 1.00 s |
| Transcription, including upload | 407.53 s (6m48s) |
| Minutes generation | 324.87 s (5m25s) |
| End-to-end benchmark runtime | 732.45 s (12m12s) |
| Context / generation cap | 65,536 / 4,096 tokens |
| Prompt tokens / prompt upper bound | 23,049 / 23,177 |
| Generated tokens / summary requests | 1,727 / 1 |
| Transcription / minutes status | succeeded / succeeded |
| Minutes export | HTTP 200 |
| Ollama placement while loaded | 38% CPU / 62% GPU; 7.5 GB reported resident |
| GPU memory during transcription | 2,466 MiB peak |
| GPU memory during minutes | 4,638.0 MiB average; 4,810 MiB peak |
| System-wide host memory during minutes | 11,866.8 MiB peak |
| System-wide swap during minutes | 4,231 MiB peak |
| Resource samples | 533 total |

During loaded-model samples, GPU memory averaged 4,736.1 MiB and peaked at
4,805 MiB; system-wide host and swap peaks were 11,736.8 MiB and 4,231 MiB.
This rerun took 29.75 seconds longer than the original 65,536-context run;
both completed with the same prompt and generated-token counts. Detailed runner
data remain in the saved `benchmark-run.json` and `benchmark-run.log`.

The rerun's transcript and minutes are saved with mode `0600` under
`~/Downloads/MeetScribe-EN2001b-Qwen3-4B-65536-2026-12-12/`:

- `EN2001b.Qwen3-4B-65536.transcript.txt` — 72,290 bytes
- `EN2001b.Qwen3-4B-65536.minutes.json` — 144,062 bytes
- `EN2001b.Qwen3-4B-65536.minutes.txt` — 1,010 bytes
- `benchmark-run.json` and `benchmark-run.log` — successful-run metrics.

### Maximum-context run (262,144)

For the maximum-context benchmark, both smoke and extraction context settings
were 262,144. The Q8_0 KV-cache preflight was killed while Ollama initialized
the runner; its logs show `signal: killed` but do not establish the underlying
cause. The retry used Q4_0 KV cache, with Q4_K_M model weights unchanged.
That preflight loaded a 262,144-token runner and completed a short generation,
but the smoke harness rejected the valid JSON because it did not match the
exact expected `{"ready": true}` value. The harness unloaded the model
afterward; `ollama ps` confirmed it was no longer loaded before the full job.

The first full job used the 4,096-token extraction cap and failed because the
model generated exactly 4,096 tokens without completing its minutes response
(`reason='length'`). Transcription succeeded; the failure was the output cap,
not context exhaustion or CUDA OOM. Its elapsed time was 1,069.35 s
(17m49s), and the transcript was retained. The successful retry raised the
cap to 8,192 while keeping context at 262,144. It started at
`2026-12-12T17:11:44+01:00` (job
`8227d06ac4994b9ca165c1577756ac7d`).
Other extraction settings stayed unchanged: 2,048-token window output cap,
10% overlap target, 512-token summary output, 128-token tokenizer safety
margin, temperature 0, and a 5-minute session keep-alive. The full model
response used one request, so windowing was not needed.

| Metric | Result |
|---|---:|
| Upload | 1.02 s |
| Transcription, including upload | 417.58 s (6m58s) |
| Minutes generation | 753.97 s (12m34s) |
| End-to-end benchmark runtime | 1,171.61 s (19m32s) |
| Context / generation cap | 262,144 / 8,192 tokens |
| Prompt tokens / prompt upper bound | 23,049 / 23,177 |
| Generated tokens / summary requests | 4,541 / 1 |
| Transcription / minutes status | succeeded / succeeded |
| Minutes export | HTTP 200 |
| Ollama placement while loaded | 67% CPU / 33% GPU; 13 GB reported resident |
| GPU memory during transcription | 2,382 MiB peak |
| GPU memory during minutes | 4,537.3 MiB average; 4,576 MiB peak |
| System-wide host memory during minutes | 13,261.9 MiB peak |
| System-wide swap during minutes | 7,204.7 MiB peak |
| Resource samples | 840 total |

The benchmark runtime starts before the health check and upload and ends after
the minutes JSON export; it excludes preflights and subsequent downloads.
Ollama placement and host memory are separate measurements: 67%/33% is the
model's placement from `ollama ps`, while host RAM and swap are system-wide.
During loaded-model samples, GPU memory averaged 4,575.8 MiB and peaked at
4,576 MiB; host and swap peaks were 13,261.9 MiB and 7,099.5 MiB. GPU
sampling was once per second and can miss brief peaks. Detailed data for both
attempts remain in the saved runner JSON files.

The successful transcript and minutes exports are saved with mode `0600`
under
`~/Downloads/MeetScribe-EN2001b-Qwen3-4B-262144-2026-12-12/`:

- `EN2001b.Qwen3-4B-262144.transcript.txt` — 72,290 bytes
- `EN2001b.Qwen3-4B-262144.minutes.json` — 153,304 bytes
- `EN2001b.Qwen3-4B-262144.minutes.txt` — 1,460 bytes
- `benchmark-run.json` and `benchmark-run.log` — successful-run metrics.
- `benchmark-run-4096-cap-failed.json` and
  `benchmark-run-4096-cap-failed.log` — first full attempt and its resource
  metrics; `minutes-failure-status.json` records the exact output-cap error.
- `EN2001b.Qwen3-4B-262144.attempt-4096-cap.transcript.txt` — transcript from
  the first attempt.
- `q8-preflight-ollama.log`, `q4-preflight.log`,
  `q4-preflight-ollama.log`, and `smoke-preflight.log` — preflight records.

## Gemma 3 4B

The temporary Gemma model TOML pinned `model = "gemma3:4b"`,
`model_digest = "sha256:68ceab7e468a31c988b44d5a4984a0e21f58c4f7158c6ce29c1804babac38df7"`,
and `quantization = "Q4_K_M"`. The table lists the TOML-configured context and
generation cap for each attempt; the timing, token, and resource columns are
measured results.

| TOML context / generation cap | ASR, including upload | Total elapsed | Minutes result |
|---|---:|---:|---|
| 65,536 / 4,096 | 397.56 s | 566.56 s (9m27s) | Stopped at the output limit: 24,687 prompt tokens and 4,096 generated tokens. |
| 65,536 / 16,384 | 415.66 s | 875.08 s (14m35s) | Still stopped at the output limit: 24,687 prompt tokens and 16,384 generated tokens. |
| 32,768 / 8,192 | 433.69 s | 1,246.02 s (20m46s) | Evidence validation rejected an action-item owner not supported by its cited transcript segments. |
| 16,384 / 8,192 | 415.60 s | 1,008.27 s (16m48s) | Completeness validation rejected an action item with no source-segment citation. |
| 131,072 / 32,768 | 397.55 s | 1,433.77 s (23m54s) | Succeeded; 24,687 prompt tokens, 19,595 generated tokens, export HTTP 200. |
| 65,536 / 32,768 | 409.52 s | 951.12 s (15m51s) | Succeeded; 24,687 prompt tokens, 19,166 generated tokens, export HTTP 200. |

Transcription succeeded in the four earlier attempts, but none produced
exportable minutes; those four timings are wall time to failure. At 65,536
context Ollama reported 3.1 GB loaded and 100% GPU placement; at 32,768 it
reported 2.9 GB, and at 16,384 it reported 2.8 GB, each still 100% GPU.
Sampled GPU peaks were 4,565, 4,067, and 3,817 MiB respectively. Across those
four attempts, system-wide used memory peaked at about 13,590 MiB and swap at
about 6,412 MiB; these do not indicate CPU model offload.
The successful 65,536 / 32,768 rerun also used 100% GPU placement and reported
3.1 GB loaded. GPU memory peaked at 2,578 MiB during transcription and
4,800 MiB during minutes; system-wide used memory and swap peaked at
13,607.2 MiB and 4,244.8 MiB, respectively.

### Successful maximum-context rerun

The temporary Gemma TOML set `smoke.context_size` and
`extraction.context_size` to 131,072, `extraction.max_generated_tokens` to
32,768, `extraction.temperature` to 0, and
`extraction.session_keep_alive` to `5m`. The smoke configuration used
`smoke.keep_alive = "5m"`. The run started at `2026-12-12T15:52:38+01:00` (job
`dd958de30f484f3eb204a57f9ad25094`).

| Metric | Result |
|---|---:|
| Upload | 1.02 s |
| Transcription, including upload | 397.55 s (6m38s) |
| Minutes generation | 1,036.16 s (17m16s) |
| End-to-end total | 1,433.77 s (23m54s) |
| Context / generation cap | 131,072 / 32,768 tokens |
| Prompt tokens / prompt upper bound | 24,687 / 24,813 |
| Generated tokens / summary requests | 19,595 / 1 |
| Transcription / minutes status | succeeded / succeeded |
| Minutes export | HTTP 200 |
| Ollama placement while loaded | 23% CPU / 77% GPU; 3.9 GB reported resident |
| GPU memory during transcription | 2,423 MiB peak |
| GPU memory during minutes | 4,656.3 MiB average; 4,681 MiB peak |
| System-wide host memory during minutes | 9,681.1 MiB peak |
| System-wide swap during minutes | 3,202.5 MiB peak |
| Resource samples | 1,035 total |

Ollama placement and host memory are different measurements: the 23%/77%
value is the model's CPU/GPU placement from `ollama ps`; host RAM and swap
peaks are system-wide and are not estimates of model offload. During the
loaded-model samples, GPU memory averaged and peaked at 4,681 MiB; host and
swap peaks were 9,673.1 MiB and 3,197.2 MiB. The runner's stage-level
averages, peaks, sample counts, and container observations remain in the
saved `benchmark-run.json`.

The first maximum-context smoke call returned `READY`, but it was sent directly
to Ollama with `smoke.keep_alive = "5m"`, outside the app's normal generation
cleanup. Gemma therefore remained loaded when the first full attempt started
and transcription failed with CUDA out-of-memory after 11.06 s (0.98 s upload).
After explicitly unloading Gemma, GPU use returned to a 75 MiB baseline and
the clean retry above succeeded. This was a test-setup VRAM conflict, not a
minutes-quality failure.

The transcript and minutes JSON/TXT are saved with mode `0600` under
`~/Downloads/MeetScribe-EN2001b-Gemma3-4B-131072-2026-12-12/`:

- `EN2001b.Gemma3-4B-131072.transcript.txt` — 72,290 bytes
- `EN2001b.Gemma3-4B-131072.minutes.json` — 194,256 bytes
- `EN2001b.Gemma3-4B-131072.minutes.txt` — 2,241 bytes
- `benchmark-run.json` — structured successful-run statistics.
- `benchmark-run.log` and `preflight-gpu-oom.log` — run and failed-attempt
  logs.

### Successful 65,536-context rerun

The temporary Gemma TOML set `smoke.context_size` and
`extraction.context_size` to 65,536, `extraction.max_generated_tokens` to
32,768, `extraction.temperature` to 0, and
`extraction.session_keep_alive` to `5m`. Its `smoke.keep_alive` was set to
`5s`, but no standalone smoke request was issued. The app's normal generation
session unloaded the model after extraction. The run started at
`2026-12-12T18:02:33+01:00` (job
`b8e47b46a9ed4e7c93c28287b81fe2a7`).

| Metric | Result |
|---|---:|
| Upload | 1.01 s |
| Transcription, including upload | 409.52 s (6m50s) |
| Minutes generation | 541.54 s (9m02s) |
| End-to-end benchmark runtime | 951.12 s (15m51s) |
| Context / generation cap | 65,536 / 32,768 tokens |
| Prompt tokens / prompt upper bound | 24,687 / 24,813 |
| Generated tokens / summary requests | 19,166 / 1 |
| Transcription / minutes status | succeeded / succeeded |
| Minutes export | HTTP 200 |
| Ollama placement while loaded | 100% GPU; 3.1 GB reported resident |
| GPU memory during transcription | 2,578 MiB peak |
| GPU memory during minutes | 4,738.3 MiB average; 4,800 MiB peak |
| System-wide host memory during minutes | 10,934.5 MiB peak |
| System-wide swap during minutes | 4,244.8 MiB peak |
| Resource samples | 697 total |

During transcription, system-wide host memory and swap peaked at
13,607.2 MiB and 3,823.4 MiB. Across the 195 loaded-model resource samples,
GPU memory averaged 4,784.4 MiB and peaked at 4,800 MiB; host and swap peaked
at 10,934.5 MiB and 4,244.8 MiB. After the run, `ollama ps` was empty and GPU
memory was 239 MiB, confirming that the model had been unloaded.

The transcript, minutes, and runner artifacts are saved with mode `0600` under
`~/Downloads/MeetScribe-EN2001b-Gemma3-4B-65536-2026-12-12/`:

- `EN2001b.Gemma3-4B-65536.transcript.txt` — 72,290 bytes
- `EN2001b.Gemma3-4B-65536.minutes.json` — 192,500 bytes
- `EN2001b.Gemma3-4B-65536.minutes.txt` — 1,067 bytes
- `benchmark-run.json` — 3,342 bytes; structured successful-run statistics.
- `benchmark-run.log` — 4,680 bytes; runner progress and final metrics.

Four earlier Gemma configurations did not satisfy the current minutes output
and evidence checks on this audio. The 65,536-context rerun with 32,768 output
cap and the 131,072-context rerun both succeeded; these results do not
establish that Gemma will always succeed or fail with a different prompt,
windowing strategy, or validation-compatible output.

## Output summary review

The table covers every `minutes.txt` file found in the preserved EN2001b
benchmark output folders. I read
`~/Downloads/MeetScribe-EN2001b-Qwen3-4B-65536-2026-12-12/EN2001b.Qwen3-4B-65536.transcript.txt`;
all saved transcript copies have identical SHA-256. The transcript is marked
DRAFT / UNREVIEWED and speaker labels may be wrong, so this is a text-level
review, not verification against the original audio.

### Independent summary from the transcript

The meeting explores how to attach different research measures to NITE XML
meeting segments: word-level information-density scores, including an
LSA-derived entropy measure, alongside speaker/time measures such as F0 and
overlap. They question whether Rainbow's category-based text-classification
scores fit this task and discuss entropy as a simpler starting measure. The
main challenge is mapping word, speaker, and segment granularities into the
existing data structure. The working prototype direction is one separate
numeric attribute per contributor on each segment, leaving measures separate
initially so the software can visualize, compare, and later tune how they
combine. Participants discuss understanding NITE/XML first, using an existing
word-timing file to help map values, and targeting a Monday prototype;
ownership and timing remain tentative.

| Run / saved TXT | End-to-end runtime | What it captures | What it misses or gets wrong; relative quality |
|---|---:|---|---|
| Qwen3-4B repeat, 65,536 / 4,096; `EN2001b.Qwen3-4B-65536.minutes.txt` (1,010 B) | 732.45 s (12m12s) | The XML/segment integration goal, word- vs segment-level scoring, entropy/F0 examples, and a prototype. | Misses the separate-per-contributor design, Rainbow question, mapping difficulty, and follow-up. No clear fabricated decision; its speaker attributions differ from the draft transcript's uncertain labels. Concise but incomplete. |
| Qwen3-4B, 262,144 / 8,192; `EN2001b.Qwen3-4B-262144.minutes.txt` (1,460 B) | 1,171.61 s (19m32s) | Captures time alignment, one score per contributor/segment, keeping inputs separate, entropy/LSA, F0, and the prototype. | Overstates “maybe meet at the weekend” as decided, misses the Monday demo target and Rainbow question, and uses speaker attributions that differ from the draft transcript. Still the closest to the working design. |
| Gemma3-4B, 65,536 / 32,768; `EN2001b.Gemma3-4B-65536.minutes.txt` (1,067 B) | 951.12 s (15m51s) | Broadly captures combining word and segment data and visualizing scores. | Misses separate measures and mapping detail; invents “We will not release until tests finish.” It duplicates an action and treats a file already described as made as a new task. Unreliable without correction. |
| Gemma3-4B, 131,072 / 32,768; `EN2001b.Gemma3-4B-131072.minutes.txt` (2,241 B) | 1,433.77 s (23m54s) | Mentions XML/data integration, entropy, time, and scoring segments. | Misses the separate-score prototype direction; repeats the unsupported release decision and has duplicate tasks and conversational fragments in its action list. Longest, but noisier and not more reliable than Gemma at 65,536. |

Runtime is end-to-end benchmark time from health check/upload through minutes
JSON export, not minutes-generation time alone.

Overall, Qwen at 262,144 produced the strongest final summary; Qwen at 65,536
was cleaner but left out important design details. Both Gemma summaries
misstate a decision and extract actions less reliably. Neither Qwen summary
assigns owners or firm deadlines. This ranking is limited to the shared draft
transcript and is not an audio-verified quality judgment.

## Earlier EN2001b runs

An earlier API-log run on 2026-12-09 used Qwen at a 26,112-token context and
completed with transcript and minutes TXT downloads returning HTTP 200. The
API log recorded upload acceptance at 00:28:55, minutes generation requested
at 00:35:38, the last minutes-status poll at 00:44:19, transcript download at
00:44:53, and minutes download at 00:44:57 (local CET). The 16m02s
upload-to-minutes-download interval is not an isolated ASR or inference time.
It is about 4m19s longer than the later 65,536-context Qwen run's 11m43s
reported total. The intervals are broadly comparable end-to-end, but their
boundaries differ: the API-log interval starts at upload acceptance and ends
with a TXT download; the benchmark timer starts before health check/upload
and ends after JSON export. In the earlier run, upload acceptance to minutes
request took 6m43s, and minutes request to TXT download took 9m19s. The later
benchmark reports 6m52s for transcription including upload and 4m51s for
minutes generation. This suggests similar transcription time and a shorter
minutes stage in the later run. Diagnostics list four extraction-window
ranges for the earlier run, while the later run completed minutes in one
summary request; avoiding multi-window extraction and reconciliation likely
contributed to the difference. These single runs show an observed time
reduction, not proof that context size alone caused it. At the time, the Dev
container was running the updated extractor with owner-cleanup diagnostics
enabled.
The run used the profile in the [summary-model optimization
investigation](summary-model-optimization.md): Qwen3-4B with Q4_K_M weights,
26,112-token context, Q8_0 KV cache, Flash Attention, temperature 0 and a
5-minute keep-alive. Its window/reconciliation/final output caps were
2,048/4,096/512 tokens, with a 10% overlap target and 128-token safety margin.

Safe diagnostics from that run recorded anonymous owner labels cleared in
windows `0:176`, `175:353`, `352:530`, and `529:707`; unsupported deadline-text
citations were also detected in windows `0:176`, `175:353`, and `529:707`. No
post-repair validation failure was logged. The access log contained 397
transcription-status polls and 500 minutes-status polls. The model setup is
known, but token counts and GPU/CPU placement were not recorded; the API
timestamps provide coarse intervals, not stage timings measured on the same
basis as the later benchmark.

The earlier 2026-11-23 EN2001b run used a 16,384 context in the former
single-request path. It transcribed in 418.042 s (419.244 s total) but was
rejected before model inference by a conservative 108,378-token prompt bound.
See [minutes context scaling](minutes-context-scaling.md) for that and other
historical measurements.

## Conclusion and current repository state

On this recording, Qwen at 65,536 context completed in about 11m43s in the
original run and 12m12s in the repeat; the native 262,144-context run took
about 19m32s. The maximum-context run needed an 8,192-token output cap and
used Q4_0 KV cache; its first 4,096-token attempt stopped incomplete. Gemma 3
4B completed at 65,536 context and a 32,768-token output cap in about 15m51s,
and at 131,072 context with the same cap in about 23m54s.
The lower-context run had 482.65 seconds (about 8m03s, or 33.7%) less wall
time, while generating 429 fewer tokens. Earlier Gemma output-cap/evidence
configurations failed, but the 65,536-context run shows that the larger output
allowance can succeed at a lower configured context. This single-recording
comparison does not isolate context as the cause of the timing difference;
output length and run-to-run variation also differ. Across models, context,
output caps, and the Qwen maximum-context KV-cache type also differ, so timings
do not isolate model choice or context size as the cause. These are
single-recording results, not a general model-quality ranking; see the broader
[summary-model optimization investigation](summary-model-optimization.md)
for synthetic transcript tests and design tradeoffs.

The configured summary model remains Qwen with its 65,536 context and 4,096-token
output cap; Qwen tokenizer wiring is unchanged. A separate pinned Gemma
tokenizer adapter and local `models/gemma3-4b-tokenizer/tokenizer.json` are
available for explicit injection into `create_ollama_minutes_extractor`.
Gemma model weights remain provisioned in the local Ollama store.
