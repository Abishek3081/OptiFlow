# OptiFlow Phase 2 — InspectIQ encoder optimization

This is an additive upgrade to Phase 1. Extract into the same OptiFlow folder.
No original InspectIQ source, profile, model or dataset is overwritten.

## Setup

With OptiFlow's Python 3.13 virtual environment activated:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
$env:OPTIFLOW_INSPECTIQ_ROOT = "W:\ABI\InspectIQ"
python -m unittest discover -s tests -v
```

13 tests should pass, including the synthetic source-compatible integration test.
The optional integration test is skipped if OPTIFLOW_INSPECTIQ_ROOT is not set.
It generates a random-weight encoder and synthetic inputs only to verify
integration, not to establish anomaly-detection quality.

## Actual benchmark: metal-nut

This uses the existing calibrated product and the same MVTec metal-nut data.
Profile filenames and RGB hashes must match the supplied normal folder exactly.

```powershell
python -m optiflow.inspectiq_benchmark --inspectiq-root "W:\ABI\InspectIQ" --product metal-nut --normal-dir "W:\ABI\InspectIQ\data\mvtec\metal_nut\train\good" --test-dir "W:\ABI\InspectIQ\data\mvtec\metal_nut\test" --output runs/inspectiq-metal-nut
```

Default: two fresh-process trials per variant, two CPU inference threads,
five warmups, 32 reference images for INT8 activation-range calibration.
First-run model export and bank rebuild can take time; progress is printed.
If interrupted, rerun using a different output directory. Existing outputs
are never overwritten.

## Experimental design

Three variants:
1. Original trained/frozen PyTorch FP32 encoder and saved patch profile.
2. ONNX FP32 export (same weights; export and rebuilt profile parity checks).
3. ONNX static INT8 QDQ convolution quantization (per-channel weights).

ONNX Runtime quantization preprocessing is applied before INT8 conversion.
Quantization ranges use only a reproducibly chosen subset of the normal
reference images. Each ONNX variant independently builds its bank using the
existing reference records and calibrates its anomaly score threshold using
the existing normal calibration split. The source profile's original split,
seed, bank size, and patch scoring rule are preserved. Nothing is fitted on
defective test images. Candidate variants and thresholds are recorded in
pre_test_manifest.json before test inference.

All variants evaluate the same known test labels, using independent worker
processes. Compare encoder-only timing, end-to-end pipeline timing (resize,
normalization, encoder and patch scoring, without decoding or heatmap rendering),
encoder artifact size and encoder-plus-patch-profile size, sampled worker
RSS, accuracy, ROC-AUC, defect recall and false-positive rate.

The ONNX variants still use Torch for patch scoring; process memory includes
Torch, torchvision, Python, model and runtime dependencies. File size reduction
is not equivalent to RAM reduction. Faster feature extraction is not equivalent
to faster overall inspection. Fixed threads and warmed model timings facilitate
comparison; numbers can differ from historical InspectIQ reports.

## Files produced

runs/inspectiq-metal-nut/
- encoder_fp32.onnx, encoder_int8_static.onnx (if conversion succeeds)
- separate patch bank / threshold files for each encoder
- encoder_preprocessed.onnx is an intermediate used for quantization
- pre_test_manifest.json, individual trial JSON/logs, report.json

The report states original model/profile hash integrity. The benchmark is
retrospective using previously evaluated MVTec groups. It is not a statistically
independent confirmation of the project's original model development. Do not
tune the variants against this test set or claim production validation.
Any deployment choice must be verified using fresh independent data.

## Important scope

Phase 1 still supports single-input classifiers. This adds a dedicated task
adapter for feature-extraction anomaly detectors. It does not yet support
arbitrary model families, auto-selection across every workload, physical
edge hardware, or StartSense's LLM. INT8 can fail or regress on a given CPU;
failed candidates are retained in reports rather than fabricated or hidden.
