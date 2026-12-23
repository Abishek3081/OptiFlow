# OptiFlow

**Hardware-aware AI model optimization and benchmarking**

OptiFlow helps developers compare model optimization strategies on their
actual CPU and workload instead of assuming that lower precision always
means faster inference. It builds candidate ONNX models where supported,
benchmarks latency, artifact size, sampled process memory and task quality,
then exposes quality-aware recommendations in a local dashboard.

## Benchmark results

Observed on the developer's Windows CPU using the included experimental
workflows. Results are hardware- and workload-specific, not guarantees.

| Workload | Optimization | Observed outcome |
| --- | --- | --- |
| Digits MLP classifier | ONNX dynamic INT8, size objective | 70.84% smaller artifact; held-out quality gate passed; latency regressed |
| InspectIQ metal-nut | ONNX FP32 | 82.41 → 72.55 ms pipeline p50 (11.96% lower); measured AUROC, recall and FPR unchanged |
| InspectIQ metal-nut | ONNX static INT8 | 10.66 → 2.72 MiB encoder (74.51% smaller); recall 92.47% → 91.40%; no RAM saving measured |
| StartSense MiniLM | ONNX dynamic INT8 | 86.69 → 56.04 MiB encoder (35.36% smaller); hybrid retrieval 24.22 → 7.44 ms (3.25x); unchanged measured hybrid quality; sampled peak RSS 108.50 MiB lower |
| Qwen3 4B Q4_K_M | Runtime and evidence profiling | All three configurations failed quality gates, so no candidate was recommended |

The image and retrieval comparisons use existing retrospective test sets
and authored questions; they do not approve production deployment. Full
scope, trade-offs and limitations are recorded in [docs](docs/).

## Architecture

```mermaid
flowchart TD
    A[Supported local workload] --> B[Build optimization candidates]
    B --> C[Isolated benchmark trials]
    C --> D[Task-specific quality and resource metrics]
    D --> E{Quality gate}
    E -->|Pass| F[Rank by objective]
    E -->|Fail| G[Block candidate]
    F --> H[Report and dashboard]
    G --> H
```

Classification candidates use calibration/validation/test partitions and
select on validation before held-out evaluation. Vision and retrieval use
specialized read-only adapters with separately rebuilt feature banks or
indexes. The Ollama adapter compares existing-model serving configurations
with resumable per-case quality checks. Report review is separate from model
execution. The recommendation engine never selects again on held-out labels.

## Quick start (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m optiflow demo --output runs/latency-first
python -m optiflow demo --output runs/size-first --objective size
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app.py --server.port 8502
```

Open http://127.0.0.1:8502. The small digits demonstration is offline and
does not require PyTorch, Ollama, InspectIQ or StartSense. Use a new output
folder for each run. Existing reports can be viewed without running models.

## Supported custom classifier contract

Provide a trusted, self-contained, unquantized ONNX classifier with one
float32 input tensor and one finite [batch, classes] logits output; batch
one must work. Supply separate NPZ calibration, validation and test data.
NPZ arrays: x (float32 with batch axis), y (integer zero-based class ID).
Calibration needs only x. The developer must prepare the exact preprocessing
required by the model. Keep training, calibration, validation and test
samples separate. External tensor data and unsupported graph signatures
are outside current scope.

```powershell
python -m optiflow run --model model.onnx --calibration calibration.npz --validation validation.npz --test test.npz --output runs/custom --objective size
python -m optiflow.recommend --runs runs --objective size
```

The classifier supports latency and size objectives; memory is measured
but isn't a classifier-selection objective. Use --threads, --repeats,
--warmups, --trials and --max-drop to define the experimental policy.
The default quality tolerance is one absolute percentage point in both
accuracy and macro F1.

## Specialized workloads

- [InspectIQ adapter](PHASE2_INSPECTIQ.md): frozen convolutional encoder, FP32
  ONNX and static INT8 QDQ, unchanged original normal-only profile splits,
  recalibrated candidate banks, anomaly metrics.
- [StartSense retrieval adapter](PHASE3_STARTSENSE.md): sentence embeddings,
  dynamic INT8 matrix-operator quantization, separately rebuilt indexes,
  dense and hybrid retrieval quality.
- [Ollama LLM serving benchmark](PHASE4_LLM.md): fixed model digest,
  structured response quality proxies, context and CPU configuration,
  resumable results. Controlled token cap is 384 for all configurations.
- [Recommendation engine and dashboard](PHASE5_DASHBOARD.md): compare
  reports, prioritize resource objectives and explain blocked candidates.

For the adapters install the optional dependencies, use trusted local
model files and the original projects, and follow the respective guide.
Integration tests requiring the original source roots are skipped unless
their environment variables are set. Run `python -m unittest discover -s
tests -v` for the test suite after dependencies are installed.

## Limitations and safe use

- Only supported graph operators are quantized; not every model or operator
  will convert or benefit. No universal speedup, full INT8 execution,
  GPU optimization, pruning, distillation or production deployment claim.
- Model artifact bytes and worker RSS are distinct measurements. Pipeline
  times omit components described in individual reports, and vary with
  hardware, CPU settings, cache state, power and system load.
- Quality gates use sampled test evidence and are not proof of statistical
  equivalence. Retrospective results are shortlists for fresh independent
  validation. LLM citation and pattern checks are proxies, not entailment.
- Do not upload proprietary or personal data, untrusted models, cached
  project text, raw logs or credentials. The dashboard runs locally,
  does not execute input models, and reads JSON report files only.

## References

- https://onnxruntime.ai/docs/performance/quantization.html
- https://onnxruntime.ai/docs/performance/tune-performance/threading.html
- https://docs.ollama.com/api/chat
