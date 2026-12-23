# StartSense MiniLM optimization — Windows benchmark

Developer's Windows terminal output. Same 15 authored questions, 15 chunks,
top-three retrieval, two worker trials per variant, two CPU inference
threads. Existing StartSense semantic corpus; not independent production
validation or answer-level correctness.

| Variant | Encoder size (MiB) | Dense recall@3 | Dense MRR@3 | Hybrid recall@3 | Hybrid MRR@3 | Hybrid query p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 86.69 | 0.9667 | 0.8222 | 1.0000 | 0.9333 | 24.22 |
| ONNX FP32 | 86.21 | 0.9667 | 0.8222 | 1.0000 | 0.9333 | 8.53 |
| ONNX dynamic INT8 | 56.04 | 0.9667 | 0.8556 | 1.0000 | 0.9333 | 7.44 |

ONNX FP32: 2.63355x dense query speedup, 2.83991x hybrid query speedup,
0.89171x index-build speedup, sampled peak process RSS 72,613,888 bytes lower
(69.25 MiB). No observed retrieval metric change.

ONNX dynamic INT8: 35.3559% encoder artifact reduction, 3.50935x dense query
speedup, 3.25294x hybrid query speedup, 1.03984x index-build speedup, sampled
peak process RSS 113,774,592 bytes lower (108.50 MiB). Hybrid retrieval metrics
and dense recall unchanged; dense MRR increased by 0.03333 on these cases only.

The benchmark isolates retrieval, not final LLM generation or full application
response time. Quantization is partial (supported matrix operators); size
excludes shared tokenizer and is not a full application package. All values
are observed on the developer's tested CPU, not general performance guarantees.
Original report: runs/startsense-minilm/report.json.

The separately installed Qwen3 4B model was reported by ollama show as Q4_K_M.
It was not newly quantized by OptiFlow.
