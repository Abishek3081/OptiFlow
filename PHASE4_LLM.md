# OptiFlow Phase 4 — Local LLM serving and inference benchmarking

Additive to Phases 1–3. Extract into the existing OptiFlow directory.
No new model download, server installation, model re-quantization, or
StartSense source/index changes are required. The existing local Ollama
Qwen3 4B model is Q4_K_M (already quantized). This phase compares inference
and context strategies, not different weight precisions.

## Run from the OptiFlow virtual environment (Windows PowerShell)

```powershell
$env:OPTIFLOW_INSPECTIQ_ROOT = "W:\ABI\InspectIQ"
$env:OPTIFLOW_STARTSENSE_ROOT = "W:\ABI\StartSense"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m unittest discover -s tests -v
```

Expect 31 tests in the complete current release with the two source roots specified. New LLM tests use
mocked responses, not a real model. The adapter's actual retrieval preparation
is exercised using the demo index in lexical mode for the mock integration.

Keep the Ollama app running, but close other Ollama chats and applications
using the local model. The benchmark unloads and warms the selected model
before each configuration, so a concurrent session could be interrupted.
It does not stop the server, delete models, or automatically unload other
models. If another model is resident it pauses instead of unloading it.

```powershell
python -m optiflow.llm_benchmark --startsense-root "W:\ABI\StartSense" --output runs/qwen-inference --model qwen3:4b-instruct
```

The command uses the cached semantic model and existing semantic StartSense
index to freeze top-three evidence hits once in a separate process. The
generation benchmark's Python process does not keep the embedding model
resident. It checks model identity in the local Ollama API and runs 18
generation requests (six authored cases × three variants), plus warmups.
Depending on local CPU speed, this may take several minutes or longer.
Each scored request has a 900-second HTTP timeout.

If paused, repeat the exact command to resume. Completed requests remain
saved; failed requests are retried. If configuration, source files, model
or cases change, choose a fresh output folder. A resumed block can have a
different prompt-cache state from the original continuous run.

## Configurations

- baseline: use the actual literal generation options found in StartSense's
  ollama_generate function and hybrid top-three evidence. The controlled
  comparison caps the generation budget at 384 tokens for all variants.
- cpu_threads: same prompt and options, with num_thread set to the detected
  physical CPU core count (or explicit --threads).
- compact_evidence: use the same CPU thread setting, top-two rather than
  top-three evidence and the same capped generation budget.

The context window capacity is unchanged. All variants use a common seed
42 as a reproducibility control, same model digest, system instructions and
JSON schema. The baseline is this controlled workload, not necessarily the
historical project's default top-k or previous unseeded run. Explicit thread
allocation need not outperform Ollama's own defaults. Reducing evidence
can remove needed knowledge; the comparison includes a two-source question
specifically to expose this risk.

## Measurements and quality

Each variant gets one chronological pass over six cases with distinct topics.
The tool checks response shape, expected answer/abstention status, required
source IDs via the project's quote validator, expected patterns in the claims,
normal stop and reported context headroom. It keeps full raw and validated
answers. Matching quotes and regex patterns are only quality proxies, not
proof that an answer is factually correct or that a citation entails a claim.
Unanswerable cases must be genuine valid model abstentions, not transport
or parser failures.

Per-case wall time, server timing components, prefill and decode tokens per
second, generated and prompt token counts (including separately reported
cached count if available), and runner-reported size/context/VRAM are saved.
Runner size is not an independent process RSS measurement; reported prompt
counts cannot guarantee the absence of context truncation. Wall time covers
only local generation API calls, not semantic retrieval or client rendering.
Prompt caching may affect prefill timing, and the compact variant changes
the evidence input budget, not the neural architecture.

A candidate is eligible for the exploratory ranking only if it passes all
six proxy checks, and no winner is shown until all variants finish. This
does not select a production model. Human semantic review and new independent
questions are required before deploying any optimized settings.

## Outputs

runs/qwen-inference/plan.json (frozen prompts, evidence, schema, cases,
source hashes and fixed configurations) and report.json (atomic checkpoint,
individual timing/quality results, and summary). These local files contain
project content; publish only reviewed aggregate results. Source hashes
and model digest protect the benchmark from accidental cross-run changes.

## References

- https://docs.ollama.com/api/chat
- https://docs.ollama.com/api/ps
- https://docs.ollama.com/faq
