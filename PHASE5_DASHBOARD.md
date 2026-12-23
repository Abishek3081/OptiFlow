# OptiFlow — recommendation engine and dashboard

Extract this update into the same OptiFlow directory. It adds a read-only
report analyzer, CLI recommendations and Streamlit dashboard. It also records
the controlled 384-token LLM budget and updates the associated unit test
to match the change already made during the Windows benchmark.

## Run locally

```powershell
python -m pip install -r requirements-dashboard.txt
$env:OPTIFLOW_INSPECTIQ_ROOT = "W:\ABI\InspectIQ"
$env:OPTIFLOW_STARTSENSE_ROOT = "W:\ABI\StartSense"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m unittest discover -s tests -v
python -m optiflow.recommend --runs runs --objective latency
python -m optiflow.recommend --runs runs --objective size
python -m streamlit run app.py --server.port 8502
```

Open http://127.0.0.1:8502. The dashboard reads existing report.json files.
No model downloads, inference, re-export, or rerunning any benchmark are
required. The server is bound to localhost by default. Select a run and
optimization objective on the left. Examine the comparison charts and
quality gates, including failed LLM checks. Report paths and SHA-256 hashes
are included in exports. Do not share private raw benchmark reports.

The combined test suite has 31 tests when both source roots are configured;
the 10 new reporting tests use synthetic report fixtures (not benchmark
claims). The changed LLM tests use mocks. Earlier integrations are unchanged.

## Recommendation policy

- Classification: the original candidate was selected on validation only;
  the held-out gate confirms or blocks that recorded choice. Selecting a
  different objective in the report viewer asks for a new validation-driven
  experiment rather than picking again on held-out outcomes. The original
  classifier tool supports latency and size; memory is a profiling metric
  rather than an implemented classifier-selection objective.
- Anomaly detection: compare accuracy, defect recall, AUROC and false-positive
  rate against the original model. Default requires no measured deterioration
  on any of these metrics. Adjustable limits are absolute percentage points.
  The size objective uses encoder artifact bytes; encoder-plus-profile bytes
  are shown separately.
- Retrieval: require non-decreasing dense and hybrid recall and MRR by default.
  The latency objective uses hybrid query p50. Size compares the encoder,
  memory compares sampled worker process RSS.
- LLM: all authored cases must complete and pass automated quality proxies.
  The only comparable objective is latency; all settings use the same model
  artifact and runner-reported allocation is not process RSS. Per-case failed
  checks are exposed without presenting them as semantic ground truth.

Vision/retrieval/LLM candidates are exploratory shortlists only. Existing
test and authored query sets are retrospective and cannot be used to approve
deployment. Independent evaluation and human review are required. The viewer
never changes source projects, benchmark outputs, model weights or profiles.
Raw measured differences can be noisy; a ranking does not prove statistical
significance. A baseline can win, and no candidate may be eligible.

## CLI export

```powershell
python -m optiflow.recommend --runs runs --objective size --output reports/size-recommendations.json
```

Use a new export filename if one already exists. For example, to explore
an alternative recall/accuracy tolerance of 2 percentage points, add
`--max-recall-drop 0.02`. This exploration is not a newly validated result.
The dashboard applies the same policies as the CLI.

## Known limitations

This is a report viewer, not a remote model management or deployment service.
It recognizes the four current OptiFlow report schemas. Unsupported,
incomplete, inconsistent and failed results are shown or skipped with a
reason. Phase 1 supports a specific single-input classifier contract;
InspectIQ and StartSense adapters target their actual supported architectures.
No universal model support or general speedup is claimed.
