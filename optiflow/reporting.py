"""Read-only comparison of OptiFlow reports; never execute models or select on held-out outcomes."""
from pathlib import Path
import hashlib
import json
import math

OBJECTIVES = {"latency":"latency_ms", "size":"artifact_bytes", "memory":"rss_bytes"}
MAX_REPORT_BYTES = 50 * 1024 * 1024
EPS = 1e-9

def number(v, label, low=0, high=None):
    if isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v):
        raise ValueError(f"Missing or invalid {label}")
    if v < low or (high is not None and v > high):
        raise ValueError(f"Out of range: {label}")
    return v

def ratio(v, label):
    return number(v,label,0,1)

def positive(v,label):
    v=number(v,label)
    if v<=0: raise ValueError(f"Expected positive {label}")
    return v

def maybe(v,label):
    return None if v is None else number(v,label)

def fraction_metrics(source, mapping):
    return {key:ratio(source[value],value) for key,value in mapping.items()}

def variant(name, latency=None, artifact=None, rss=None, metrics=None, state="ok", error=None, extras=None):
    if not isinstance(name,str) or not name: raise ValueError("Invalid variant name")
    return {"variant":name,"status":state,"error":error,
            "latency_ms":None if latency is None else positive(latency,"latency"),
            "artifact_bytes":maybe(artifact,"artifact bytes"),
            "rss_bytes":maybe(rss,"RSS bytes"),
            "quality":metrics or {},"extras":extras or {}}

def normalize(report):
    if not isinstance(report,dict): raise ValueError("Report must contain a JSON object")
    notes=report.get("notes",report.get("warnings",[]))
    if not isinstance(notes,list): notes=[]
    info={"notes":[str(x) for x in notes],"settings":report.get("settings",{}),"device":report.get("device",{})}
    rows=[]
    if "validation" in report and "held_out" in report and "selected_variant" in report:
        base_name="fp32"
        kind="classifier"
        labels={"accuracy":"accuracy","macro_f1":"macro_f1"}
        for v in report["validation"]:
            if v["status"]!="ok":
                rows.append(variant(v["variant"],state="failed",error=str(v.get("error","Failed")))); continue
            rows.append(variant(v["variant"],v["median_latency_ms"],v["model_bytes"],v["sampled_peak_process_rss_bytes"],
                                fraction_metrics(v,labels),
                                extras={"validation_eligible":v.get("validation_eligible") is True,
                                        "p95_ms":v.get("p95_latency_ms")}))
        test=report["held_out"]
        selected=report["selected_variant"]
        info.update(kind=kind,title="ONNX classifier",baseline=base_name,rows=rows,
                    scope="Validation comparison; only the preselected candidate and baseline were evaluated on held-out data.",
                    latency_label="Batch-one validation inference p50",artifact_label="Serialized model",
                    source_objective=report["settings"]["objective"],selected_variant=selected,
                    held_out={key:variant(base_name if key=="fp32" else selected,
                        test[key]["median_latency_ms"],test[key]["model_bytes"],test[key]["sampled_peak_process_rss_bytes"],
                        fraction_metrics(test[key],labels)) for key in ("fp32","selected")},
                    held_out_gate=test["quality_gate_passed"] is True, sample_count=report["data"]["test_count"])
    elif "product" in report and "original_profile_unchanged" in report and "results" in report:
        kind="vision"
        info.update(kind=kind,title="InspectIQ / "+str(report["product"]),baseline="pytorch_fp32",
                    scope="Retrospective anomaly-detection comparison. Shortlist for new validation, not deployment.",
                    latency_label="Inspection pipeline p50",artifact_label="Encoder artifact",
                    sample_count=report["test_count"],source_integrity=report["original_profile_unchanged"] is True)
        labels={"accuracy":"accuracy","auroc":"roc_auc","defect_recall":"recall","false_positive_rate":"false_positive_rate"}
        for v in report["results"]:
            if v["status"]!="ok":
                rows.append(variant(v["variant"],state="failed",error=str(v.get("error","Failed")))); continue
            m=v["metrics"]
            rows.append(variant(v["variant"],m["median_inference_ms"],v["encoder_bytes"],
                         m["sampled_peak_process_rss_bytes"],fraction_metrics(m,labels),
                         extras={"encoder_and_profile_bytes":v.get("encoder_and_patch_profile_bytes"),
                                 "encoder_p50_ms":m.get("median_encoder_ms"),"p95_ms":m.get("p95_inference_ms")}))
        info["rows"]=rows
    elif "model_id" in report and "query_count" in report and "original_index_unchanged" in report:
        kind="retrieval"
        info.update(kind=kind,title="StartSense / semantic retrieval",baseline="pytorch_fp32",
                    scope="Authored source-relevance queries. Shortlist for new validation, not answer-level correctness.",
                    latency_label="Hybrid retrieval p50",artifact_label="Encoder artifact",sample_count=report["query_count"],
                    source_integrity=report["original_index_unchanged"] is True,k=report["k"],model_id=report["model_id"])
        for v in report["results"]:
            if v["status"]!="ok":
                rows.append(variant(v["variant"],state="failed",error=str(v.get("error","Failed")))); continue
            m=v["metrics"]
            q={}
            for mode in ("dense","hybrid"):
                q.update(fraction_metrics(m[mode],{mode+"_recall":"recall_at_k",mode+"_mrr":"mrr_at_k"}))
            rows.append(variant(v["variant"],m["hybrid"]["median_query_ms"],v["encoder_bytes"],
                         m["sampled_peak_process_rss_bytes"],q,extras={
                             "dense_p50_ms":m["dense"].get("median_query_ms"),"index_build_ms":m.get("index_build_ms"),
                             "p95_ms":m["hybrid"].get("p95_query_ms")}))
        info["rows"]=rows
    elif "configurations" in report and "summary" in report and "identity" in report:
        kind="llm"
        info.update(kind=kind,title="StartSense / local LLM",baseline="baseline",
                    scope="Authored structured-answer cases; proxy checks are not factual correctness.",
                    latency_label="Generation API wall-time p50",artifact_label="Not compared (same installed model)",
                    settings=report["configurations"],model_id=report.get("model"),sample_count=None)
        variants=report["summary"]["variants"]
        expected=set(report["configurations"])
        if set(variants)!=expected: raise ValueError("LLM variants do not match configurations")
        info["complete"]=all(v.get("complete") is True for v in variants.values())
        for name,v in variants.items():
            total=positive(v["total_cases"],"LLM total cases")
            passes=number(v["proxy_passes"],"proxy passes",0,total)
            completed=number(v["completed_cases"],"completed cases",0,total)
            if passes>completed: raise ValueError("Proxy passes exceed completed cases")
            done=v["complete"] is True and completed==total
            # Reconcile actual saved results rather than trusting an inconsistent summary.
            saved=[r for r in report["results"] if r["variant"]==name and not r.get("error")]
            if len(saved)!=completed or len({r["id"] for r in saved})!=len(saved):
                raise ValueError("LLM completed-case counts inconsistent")
            actual=sum(r.get("quality",{}).get("passed_proxy") is True for r in saved)
            if actual!=passes: raise ValueError("LLM proxy counts inconsistent")
            rows.append(variant(name,v.get("median_wall_ms"),metrics={"proxy_pass_rate":passes/total},
                         state="ok" if done else "incomplete",extras={"proxy_passes":passes,"total_cases":total,
                         "completed_cases":completed,"proxy_gate":done and passes==total and v["quality_proxy_gate"] is True,
                         "decode_tokens_per_s":v.get("median_decode_tokens_per_s"),
                         "prompt_tokens":v.get("median_prompt_eval_count"),"generated_tokens":v.get("median_eval_count"),
                         "runner_bytes":v.get("max_reported_runner_bytes")}))
        info["rows"]=rows
        info["complete"]=all(r["status"]=="ok" for r in rows)
        info["case_checks"]=[{"variant":r["variant"],"id":r["id"],"error":r.get("error"),
               "passed_proxy":r.get("quality",{}).get("passed_proxy"),
               "failed_checks":[str(k) for k,p in r.get("quality",{}).get("checks",{}).items() if p is not True],
               "done_reason":r.get("timings",{}).get("done_reason"),
               "generated_tokens":r.get("timings",{}).get("eval_count"),
               "wall_ms":r.get("timings",{}).get("wall_ms")} for r in report["results"]]
    else:
        raise ValueError("Not a recognized OptiFlow report")
    names=[r["variant"] for r in info["rows"]]
    if len(set(names))!=len(names) or info["baseline"] not in names:
        raise ValueError("Missing baseline or duplicate variants")
    return info

def recommend(info, objective="latency", recall_drop=0.0, fpr_increase=0.0, auroc_drop=0.0, retrieval_drop=0.0):
    if objective not in OBJECTIVES: raise ValueError("Unsupported optimization objective")
    for key,value in {"recall_drop":recall_drop,"fpr_increase":fpr_increase,
                     "auroc_drop":auroc_drop,"retrieval_drop":retrieval_drop}.items():
        ratio(value,key)
    candidates=[]
    kind=info["kind"]
    base=next(r for r in info["rows"] if r["variant"]==info["baseline"])
    key=OBJECTIVES[objective]
    integrity_ok=info.get("source_integrity", True) is True
    for row in info["rows"]:
        reasons=[]
        if row["status"]!="ok": reasons.append(row["error"] or row["status"])
        if base["status"]!="ok": reasons.append("Baseline unavailable")
        if not integrity_ok: reasons.append("Source integrity check failed")
        if row["status"]==base["status"]=="ok":
            q,b=row["quality"],base["quality"]
            if kind=="classifier":
                if not row["extras"]["validation_eligible"]:
                    reasons.append("Failed original validation gate")
            elif kind=="vision":
                for metric,limit in (("accuracy",recall_drop),("defect_recall",recall_drop),("auroc",auroc_drop)):
                    if q[metric]+limit+EPS<b[metric]:
                        reasons.append(f"{metric}: drop exceeds {limit*100:.2f} pp")
                if q["false_positive_rate"]>b["false_positive_rate"]+fpr_increase+EPS:
                    reasons.append(f"False positive rate: increase exceeds {fpr_increase*100:.2f} pp")
            elif kind=="retrieval":
                for metric,value in q.items():
                    if value+retrieval_drop+EPS<b[metric]:
                        reasons.append(f"{metric}: drop exceeds {retrieval_drop*100:.2f} pp")
            elif kind=="llm":
                if not row["extras"]["proxy_gate"]: reasons.append("All cases must pass quality proxies")
                if not info["complete"]: reasons.append("Benchmark incomplete")
        if row.get(key) is None: reasons.append("Objective metric unavailable")
        deltas={}
        for m in OBJECTIVES.values():
            if row.get(m) is not None and base.get(m) is not None and base[m]>0:
                deltas[m+"_reduction_fraction"]=1-row[m]/base[m]
        candidates.append({**row,"eligible":not reasons,"reasons":reasons,"deltas":deltas})
    out={"kind":kind,"title":info["title"],"objective":objective,"baseline":info["baseline"],"rows":candidates,
         "candidate":None,"status":"no_candidate","scope":info["scope"],
         "deployment_approved":False,"constraints":{"vision_recall_and_accuracy_drop":recall_drop,
         "vision_fpr_increase":fpr_increase,"vision_auroc_drop":auroc_drop,"retrieval_drop":retrieval_drop},
         "message":"No candidate passed the applicable quality and objective checks."}
    if kind=="classifier":
        # Preserve original validation-driven selection; never change it using held-out labels.
        if objective!=info["source_objective"]:
            out.update(status="rerun_required",message="Original selection used "+info["source_objective"]+
                       ". Rerun with the requested objective; do not reselect using held-out outcomes.")
            return out
        pick=next((r for r in candidates if r["variant"]==info["selected_variant"]),None)
        if not pick or not pick["eligible"] or not info["held_out_gate"]:
            out.update(message="Preselected candidate did not pass all recorded validation and held-out gates.")
            return out
        out.update(candidate=pick["variant"],status="validated_benchmark_choice",
                   message="Original validation-selected candidate passed the recorded held-out quality gate. No production approval.")
        return out
    eligible=[r for r in candidates if r["eligible"]]
    if not eligible: return out
    pick=min(eligible,key=lambda r:(r[key],r["variant"]!=info["baseline"],r["variant"]))
    if pick["variant"]==info["baseline"]:
        out.update(candidate=pick["variant"],status="retain_baseline",
                   message="Baseline is best among eligible candidates for this objective; no justified optimization under these constraints.")
    else:
        out.update(candidate=pick["variant"],status="shortlist_for_validation",
                   message="Best measured eligible candidate for the requested objective. Validate on independent data before deployment.")
    return out

def load_report(path):
    path=Path(path)
    if path.stat().st_size>MAX_REPORT_BYTES: raise ValueError("Report exceeds 50 MiB limit")
    raw=path.read_bytes()
    result=normalize(json.loads(raw.decode("utf-8-sig")))
    result["source_sha256"]=hashlib.sha256(raw).hexdigest()
    return result

def scan_runs(folder):
    folder=Path(folder).resolve()
    reports,errors={},{}
    if not folder.is_dir(): return reports,{"runs":"Directory does not exist"}
    for path in sorted(folder.rglob("report.json")):
        label=path.relative_to(folder).as_posix()
        try: reports[label]=load_report(path)
        except (OSError,ValueError,TypeError,KeyError,OverflowError,AttributeError) as exc:
            errors[label]=str(exc)
    return reports,errors
