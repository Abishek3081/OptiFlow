# OptiFlow Phase 3 — StartSense retrieval optimization

Additive upgrade to Phases 1 and 2. Extract into the same OptiFlow directory.
No StartSense documents, original index vectors, model files or source code
are overwritten.

## Setup (Windows PowerShell)

Activate OptiFlow's existing virtual environment first.

```powershell
python -m pip install -r requirements-startsense.txt
$env:OPTIFLOW_INSPECTIQ_ROOT = "W:\ABI\InspectIQ"
$env:OPTIFLOW_STARTSENSE_ROOT = "W:\ABI\StartSense"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m unittest discover -s tests -v
```

Expect 15 tests including both optional source-compatible integration tests
when both environment variables are set. The new integration test uses a
tiny randomly initialized BERT model generated locally; it tests export,
quantization, index rebuild, evaluation and report integrity, not retrieval
quality. Real benchmark results are obtained only with the pretrained model.

## Real benchmark

StartSense must have its existing .index/index.json manifest and
evaluation/questions.json. The semantic MiniLM model must be cached locally.
The benchmark loads the model from the manifest; for a lexical-only manifest,
it uses sentence-transformers/all-MiniLM-L6-v2. If the model was not cached,
first populate the cache by running StartSense's original semantic build
with internet access (in its own environment). The benchmark itself is
offline and preserves the existing index.

```powershell
python -m optiflow.startsense_benchmark --startsense-root "W:\ABI\StartSense" --output runs/startsense-minilm
```

Default: two CPU threads, two fresh-process trials per variant, top three
retrieved chunks. For a rerun choose a new output directory; existing
outputs are never overwritten. If a worker fails, inspect its .log file.

## Method

- PyTorch FP32: original SentenceTransformer encoder and its preprocessing.
- ONNX FP32: same MiniLM/BERT weights, token inputs with dynamic batch and
  sequence lengths, attention-mask mean pooling and L2-normalized embeddings.
  Audit FP32 numerical parity on corpus text before evaluation.
- ONNX dynamic INT8: per-channel signed INT8 weights for supported MatMul/Gemm
  operators, dynamically quantized activations. This is not a claim that all
  operators or the entire artifact are INT8. Float operators remain.
- Each variant independently rebuilds the dense document embedding index
  and evaluates queries using the same StartSense dense and hybrid BM25/RRF
  retrieval implementation. Never mix embeddings from different variants.
- All conversion candidates are fixed before evaluating labeled queries.
  No selection or parameter tuning is performed on these benchmark labels.
- Same authored source-relevance questions and top-k for all three variants.

## Measurements

Artifact encoder size, dynamic quantization graph audit, session initialization,
document encoding/index rebuild time, document embedding cosine agreement,
query p50 and p95 for dense and hybrid retrieval, embedding p50/p95, source
recall@k, hit-rate@k, MRR@k and sampled peak process RSS. The original
StartSense manifest, stored vectors (if present) and question file are hashed
and checked for modifications. Each worker runs in its own process.

PyTorch size is a serialized sentence model state_dict rather than a complete
application package. ONNX encoder sizes exclude the shared tokenizer.
RSS includes runtime imports, tokenizer and other dependencies; model file
compression does not establish lower process memory. Document index build
timing covers embedding and normalization, not document ingestion or the
BM25 index construction. Query timings cover retrieval, not generated answers.

Outputs include report.json, pre_eval_manifest.json, model variants, tokenizer,
per-trial scores and embedding arrays, worker configs and logs. These local
artifacts can contain absolute paths and project text; do not commit raw runs
or confidential corpus material.

## Scope

This is a retrospective retrieval benchmark on the existing small corpus and
authored relevance questions, not independent production validation. Preserving
retrieval metrics does not prove preserved answer factuality. It optimizes
the embedding component, not the separate local Qwen generation model.
The Phase 1 classifier adapter and Phase 2 InspectIQ adapter remain unchanged.
