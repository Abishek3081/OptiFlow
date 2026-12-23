# Qwen3 local inference benchmark — controlled Windows run

Source: developer's pasted terminal output, 18 completed requests,
six authored questions per variant, fixed 4,096-token context, temperature
0, seed 42, 384 maximum output tokens. All variants use the same locally
installed Qwen3 4B Q4_K_M model. This is not a new weight quantization run.

| Configuration | Median API wall time (s) | Decode tokens/s | Median prompt tokens | Proxy passes | Runner allocation (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (runtime default threads, k=3) | 141.17 | 3.971 | 602.5 | 2/6 | 3186108660 |
| Explicit 2 threads, k=3 | 174.59 | 3.200 | 602.5 | 2/6 | 3186108660 |
| Explicit 2 threads, k=2 | 158.03 | 3.194 | 466.0 | 1/6 | 3186108660 |

All variants failed the all-cases proxy gate. No LLM candidate is recommended.
Explicit two-thread inference was 23.67% slower in median wall time. The
compact configuration reduced reported median prompt tokens but increased median
wall time by 11.94% versus baseline and passed fewer proxy checks. Median
generated token count reached the 384-token limit in all three configurations;
inspect per-case stop reasons and failed checks before interpreting why a
specific response failed. We have not independently reviewed the raw answers.

A previous uncapped baseline was interrupted after long responses; it is
not merged into the controlled comparison. The completed controlled run is
at runs/qwen-inference-capped/report.json. The reported runner allocation is
not a sampled process memory measurement. This result demonstrates the need
for quality gates and hardware-specific measurement, rather than a successful
LLM speedup. No production quality claim.
