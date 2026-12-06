# Minutes context scaling and limitations

This note records the active bounded summary pipeline and historical
single-request measurements. Neither synthetic summary evaluation nor older
audio runs establish three-hour audio-to-export capacity.

## Current long-transcript path

The extractor first tries the complete transcript when its fully rendered
request fits. Otherwise, it plans consecutive whole-segment windows using the
integrity-pinned Qwen tokenizer, global segment IDs and a 10% source-token
overlap target. Each window has a fresh prompt, a 2,048-token output ceiling
and complete source citations. An output-length stop triggers bounded
subdivision; an unprocessable segment fails clearly.

Window facts and summaries are held temporarily in memory. Exact repeated
facts with shared overlap evidence are merged deterministically. A bounded
4,096-token reconciliation request sees candidate facts, their cited source
segments and window summaries; it returns duplicate/supersession groups, not
the final narrative. The application preserves ungrouped facts, derives merged
citations and conservatively merges high-confidence repeated actions and
same-current-date decisions even when model groups overlap. Topics that
substantially restate a cited decision or action are removed. A separate
512-token request writes the concise narrative from the reconciled facts.
Conflicting owners, deadlines and decisions remain separate. Each request's
rendered-prompt token count must match Ollama's runtime count. Model weights
are reused within the summary stage, then explicitly unloaded and verified.

Coverage accounting confirms each source segment was processed as new source
exactly once; it is not a guarantee of semantic recall. Reconciliation is not
hierarchical: if the candidate set and evidence exceed the final context
budget, the operation fails rather than returning incomplete minutes. Temporary
state is not persisted across restart.

The opt-in synthetic three-hour test runs only minutes extraction over a
90-segment fixture. Its measured window count, quality result, output and
runtime are recorded in [test status](../status/test-status.md) and the
[optimization report](summary-model-optimization.md). It does not exercise
audio upload, ASR, diarization or export.

The following describes the **historical** one-request implementation used
for earlier measurements; it is not the current over-budget path.

## Historical extraction path

ASR and diarization produce attributed transcript segments. The extractor
serializes **every segment** as JSON with its ID, timestamps, speaker ID and
text, then sends the complete transcript in one request. It does not truncate
or chunk the transcript. The output schema constrains the response fields; it
does not hide input segments. JSON formatting adds some prompt overhead.

That historical path used a **26,112-token** context, a maximum of **4,096
generated tokens** and a **128-token** chat-template reserve. Its preflight
prompt bound was UTF-8 byte length plus the template reserve; that bound and
the generation reserve had to fit within 26,112. This was a conservative
estimate, not tokenizer output. The 10-minute AMI run that passed at this
setting reported a 21,761-unit prompt upper bound plus 4,096 reserved output
tokens, for a conservative total of 25,857.

If the bound exceeds the context size, extraction fails before model
inference with `MinutesContextBudgetError`. No partial draft or silent
segment-dropping fallback is produced.

## Why the budget exists and how it relates to the GPU

The context window covers the prompt and generated response, not just
transcript text. Instructions, the output-shape example and serialized segment
metadata use context too. The current pipeline reserves 2,048 generated
tokens per extraction window, 4,096 for reconciliation and 512 for the final
narrative; it rejects length-stopped responses rather than exporting partial
JSON. Full-transcript inference remains available only when the complete
request fits. Otherwise, the window planner preserves source coverage instead
of silently dropping early or late segments.

The limit also bounds inference cost. With other settings fixed, a larger
context generally needs a larger KV cache, increasing GPU or host memory use
and potentially latency. The exact cost depends on the model, quantization and
runtime. **26,112 tokens is not an all-GPU capacity guarantee for the RTX
4050's 6 GB VRAM.** An Ollama smoke at this context placed 75% of model layers
on the GPU and 25% on the CPU according to `ollama ps`; the load log reports
26/37 layers on GPU, a 1,122 MiB CPU KV buffer and a 2,550 MiB CUDA KV buffer.
The smoke sampled 4,612 MiB GPU use (1,160 MiB free). At 28,672 the reported
split was 27% CPU / 73% GPU, and at 32,768 it was 32% CPU / 68% GPU. Each
smoke produced a response. The original smoke test required 100% GPU and
therefore failed at these larger contexts; it now verifies GPU participation
and records the CPU/GPU split. The 10-minute app run at 26,112 sampled a
4,630 MiB GPU peak out of 6,141 MiB. These are sampled measurements; brief
spikes may be missed. CPU and future VM deployments need their own resource
measurements.

In the first 3.7 run at the former 4,096-token setting, the **11,322-token**
figure was a preflight upper bound, and inference never started. It does
**not** prove that the GPU ran out of memory or that the tokenizer would count
the prompt as 11,322 tokens. The byte-based bound may exceed the runtime
tokenizer count.

## Observed limit

In the first approved slice 3.7 run, a **297.305-second English recording**
transcribed successfully, but its conservative total context estimate was
**11,322 tokens**, above the **4,096-token** budget. The model was not called;
this is evidence of a context-budget rejection, not an LLM quality failure.
The Italian and two-voice diagnostic recordings were not reached. No actual
generation token counts, draft-quality result, correction-time measurement
or minutes-stage resource report came from that run.

On **2026-11-23**, the English WAV checkpoint completed with a 12,288-token
context and 1,024-token output limit. A first retry with the old 768-token
output limit stopped at exactly 768 generated tokens (`reason=length`), not
at the context preflight. The final WAV run used **2,901 prompt tokens** and
**812 generated tokens** against a **10,290-token prompt upper bound**;
transcription took **53.767 s** and minutes generation **67.259 s**. It passed
in **126.09 s** overall, with a sampled GPU peak of **4,444 MiB** during
minutes generation and **2,294 MiB** during transcription, out of **6,141
MiB** total.

The later English MP3 run completed with a 16,384-token context and a
4,096-token output limit. The **297.305-second** recording used **2,862 prompt
tokens** and **1,023 generated tokens** against a **10,199-token prompt upper
bound**; transcription took **72.659 s**, minutes generation **120.283 s**,
and the test passed in **203.09 s** overall. Sampled GPU use peaked at
**4,710 MiB** during minutes generation and **2,294 MiB** during
transcription, out of **6,141 MiB** total. This is one sampled run; brief
resource spikes may be missed. The MP3 test verifies a complete response and
export shape, not semantic minutes quality. Italian and known-ASR-error cases
were not run with the current settings.

On **2026-11-23**, two AMI English meetings were run at the then-current
16,384-token context. The **644.288-second ES2010a** recording transcribed in
**92.231 s** (**92.909 s** total); its conservative total bound was
**25,857 tokens**, so minutes were rejected before model inference. The
**3,451.883-second EN2001b** recording transcribed in **418.042 s**
(**419.244 s** total); its bound was **108,378 tokens**, also rejected before
inference. Both runs sampled **2,294 MiB** GPU use out of 6,141 MiB, from a
42 MiB baseline. These figures are conservative prompt-plus-output bounds,
not actual model token counts; no summary inference or GPU use occurred on
either run.

On **2026-11-24**, ES2010a was rerun with a **26,112-token** context. Upload
and validation took **0.648 s**, transcription and diarization **91.223 s**,
and minutes generation **145.463 s**, for **237.378 s** total. The preflight
bound was **21,761 prompt tokens + 4,096 output tokens = 25,857**, leaving
255 tokens of conservative budget headroom. Actual runtime counts were
**7,549 prompt** and **1,302 generated tokens**. The complete draft succeeded;
this run checked capacity and completion, not semantic minutes quality.
Sampled GPU use peaked at **4,630 MiB** from the same **42 MiB** baseline.

These historical runs do not establish a fixed maximum meeting duration.
Transcript token
count varies with language, speaking rate, vocabulary and transcript content;
segment metadata and prompt instructions also consume budget. A successful
upload or transcription therefore does not guarantee that minutes extraction
fits. The three-hour/10 GB upload ceiling is separate from the summary-context
limit. The 58-minute AMI transcript required a 108,378-token conservative
bound, already above the model's tested context on this hardware. A
straight-line extrapolation of the two AMI bounds to three hours is roughly
339,000–433,000 tokens, above Qwen3 4B's advertised 262,144-token context and
not a hardware-safe estimate. The historical single-request path fit the
tested 10-minute AMI recording only. The current multi-window summary path has
been exercised with synthetic text, but no three-hour audio-to-export run has
been demonstrated.

## Other failure points

- **Transcript quality:** The extractor receives ASR text and speaker
  attribution as produced. It cannot recover omitted or misrecognized speech.
  Adjacent turns from one voice are grouped in prompt blocks while global
  segment IDs remain available for citations. Awkward boundaries or
  attribution errors can still make relationships harder to interpret. Known
  ASR failures remain documented in
  [test status](../status/test-status.md).
- **Model reasoning:** If the full transcript fits, the LLM can still miss a
  long-distance reference, contradiction or later correction. The prompt asks
  for supported claims and citations, but reasoning quality is not guaranteed.
- **Evidence validation:** Citation checks confirm cited segment IDs exist;
  they do not prove that a paraphrased claim is semantically entailed by those
  segments. Owner and deadline checks cover specific evidence rules, not all
  factual meaning. Human review remains necessary.
- **Host resources:** Slice 3.2 measured system-wide swap use of 4.28 GiB at
  baseline and 5.12 GiB at peak during a short synthetic handoff test. Most
  swap was already in use before that run. These figures are not attributed
  solely to MeetScribe and do not predict memory use for longer recordings;
  see the [GPU handoff report](../reports/sprint-3-slice-3.2.md).

## Current conclusion and remaining limits

The summary-only synthetic stress test is the current evidence for the
windowed extraction path; its exact output and quality checks are reported in
the [test status](../status/test-status.md) and
[optimization report](summary-model-optimization.md). It says nothing about
ASR, speaker diarization, upload duration, full-pipeline runtime or export at
three hours. The old three-hour/10 GB upload ceiling is not a processing
guarantee.

The final reconciliation is one bounded request, not a hierarchy; very large
candidate sets can still exceed context. Coverage cannot prove semantic
recall, and human review is still necessary. Any duration or throughput
observation must remain specific to its fixture and environment.

For audio storage and processing-capacity estimates, see
[storage and scaling](../architecture/storage-and-scaling.md).

The tradeoffs of chunking, conventional RAG and GraphRAG are documented in
[minutes retrieval options](../architecture/minutes-retrieval-options.md).
Bounded windows are selected for the present implementation; persistent
retrieval, embeddings and GraphRAG remain out of scope unless measured
cross-window omissions justify them.
