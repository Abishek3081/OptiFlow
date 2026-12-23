# InspectIQ metal-nut optimization — Windows benchmark

Source: developer's Windows terminal output from the Phase 2 benchmark.
2 fresh worker trials per variant, 2 CPU threads (benchmark defaults).
Same 115 previously evaluated MVTec metal-nut test images (22 normal, 93
defective), with fixed normal-only reference and calibration splits.

| Variant | Encoder artifact (MiB) | Pipeline p50 (ms) | ROC-AUC | Defect recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 10.66 | 82.41 | 0.9712 | 92.47% | 9.09% |
| ONNX FP32 | 10.61 | 72.55 | 0.9712 | 92.47% | 9.09% |
| ONNX static INT8 | 2.72 | 78.33 | 0.9712 | 91.40% | 9.09% |

ONNX FP32: 1.2025x encoder-only speedup; 1.13585x pipeline speedup
(approximately 11.96% lower median latency). No observed accuracy, AUROC,
recall or FPR change for this split.

ONNX static INT8: 74.513% smaller encoder artifact, 1.07047x encoder-only
speedup, 1.05199x pipeline speedup (approximately 4.94% lower median
latency). Accuracy fell 0.87 percentage points, recall fell 1.075 percentage
points; one additional defective example missed. AUROC and FPR unchanged.

Sampled peak process RSS increased by 4,677,632 bytes for ONNX FP32 and
5,275,648 bytes for ONNX INT8 relative to original PyTorch. No measured
RAM reduction on this workload; ONNX workers retain Torch for patch scoring.

Pipeline timings include preprocessing, encoder and patch scoring, excluding
decoding and heatmap rendering. This is a retrospective benchmark, not
a production validation or independently held-out deployment selection.
Raw report: runs/inspectiq-metal-nut/report.json on the developer's machine.
