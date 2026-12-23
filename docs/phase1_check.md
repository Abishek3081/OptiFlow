# Phase 1 implementation check

Verified on the assistant's Linux execution environment, Python 3.12.16,
ONNX Runtime 1.32.0, CPU, 2 intra-op threads.
These are small-demo results, not the user's Windows hardware measurements.

- 9/9 unit and integration tests passed.
- Offline digits MLP: 898 training / 269 calibration / 270 validation / 360 test.
- With the size objective, the validation-selected variant was int8_dynamic.
- Held-out FP32 accuracy: 95.8333%.
- Held-out selected accuracy: 95.8333%.
- FP32 artifact: 67.8 KiB; selected: 19.8 KiB.
- Size reduction: 70.84%.
- Held-out median-latency ratio (baseline / selected): 0.801x.
- Held-out quality gate: True.

This candidate reduced model size without an accuracy change on this split, but
was slower. The latency-first demonstration retained FP32. This is exactly why
selection is based on the target objective, not precision alone. These
measurements should not appear as general OptiFlow performance claims.
