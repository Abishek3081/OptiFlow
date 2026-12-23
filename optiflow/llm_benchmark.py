"""Local Ollama inference benchmark with frozen prompts, quality proxies and resumable reports."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from urllib.request import Request,build_opener,ProxyHandler
import psutil
from .data import file_hash

BASE="http://127.0.0.1:11434"
TIMEOUT=900

def atomic_write(path,doc):
    path=Path(path)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    temp.replace(path)

def api(route,payload=None,timeout=TIMEOUT):
    req=Request(BASE+route,data=None if payload is None else json.dumps(payload,ensure_ascii=False).encode(),
                headers={"Content-Type":"application/json"})
    with build_opener(ProxyHandler({})).open(req,timeout=timeout) as res:
        data=json.loads(res.read())
    if not isinstance(data,dict) or data.get("error"):
        raise RuntimeError(str(data))
    return data

def installed_model(model):
    models=api("/api/tags",timeout=30).get("models",[])
    hit=next((m for m in models if model in {m.get("name"),m.get("model")}),None)
    if not hit or not hit.get("digest"):
        raise ValueError("Model not found locally; check ollama list. This tool never pulls a model.")
    return {k:hit.get(k) for k in ("name","model","digest","size","details")}

def matching_runner(model,identity):
    rows=api("/api/ps",timeout=30).get("models",[])
    current=[m for m in rows if model in {m.get("name"),m.get("model")} and m.get("digest")==identity["digest"]]
    other=[m for m in rows if m not in current]
    if other:
        raise RuntimeError("Another Ollama model is loaded (or model changed). Close other local model workloads before benchmarking.")
    return current[0] if current else None

def runner_stats(row):
    if not row: return {}
    return {k:row.get(k) for k in ("size","size_vram","context_length","digest")}

def chat(model,schema,options,prompt,call=api):
    payload={"model":model,"stream":False,"format":schema,"keep_alive":"10m",
             "messages":[{"role":"system","content":prompt["system"]},{"role":"user","content":prompt["prompt"]}],
             "options":options}
    start=perf_counter()
    result=call("/api/chat",payload)
    wall=(perf_counter()-start)*1000
    return result,wall

def assess(result,case,evidence,validator,options):
    raw=None
    try: raw=json.loads(result["message"]["content"])
    except (ValueError,KeyError,TypeError): pass
    # Structural failures must not be mistaken for correct abstentions.
    structure=(isinstance(raw,dict) and set(raw)=={"status","claims","missing"} and
               raw.get("status") in ("answered","insufficient_evidence") and
               isinstance(raw.get("claims"),list) and isinstance(raw.get("missing"),str) and
               all(isinstance(v,dict) and set(v)=={"claim","quote","evidence_id"} and
                   all(isinstance(x,str) for x in v.values()) for v in raw["claims"]))
    validated=validator(raw if structure else None,evidence)
    status_ok=structure and raw["status"]==case["status"] and validated["status"]==case["status"]
    if case["status"]=="answered":
        citations_ok=bool(validated["claims"]) and validated["status"]=="answered"
        sources={c["source"] for c in validated["claims"]}
        source_ok=set(case["sources"])<=sources
        claims=" ".join(c["claim"] for c in validated["claims"])
        patterns_ok=all(re.search(p,claims,re.I) for p in case["patterns"])
    else:
        citations_ok=bool(structure and raw["claims"]==[] and raw["missing"].strip())
        source_ok=patterns_ok=True
    clean_stop=(result.get("done") is True and result.get("done_reason")=="stop")
    # Token counts are server reports; flag a full context for review, not proof of no truncation.
    tokens=result.get("prompt_eval_count")
    generated=result.get("eval_count")
    context_ok=(isinstance(tokens,int) and isinstance(generated,int) and
                tokens>=0 and generated>=0 and tokens+generated<options["num_ctx"])
    checks={k:bool(v) for k,v in {"structure":structure,"expected_status":status_ok,
             "citations":citations_ok,"required_sources":source_ok,"claim_patterns":patterns_ok,
             "completed_without_length_limit":clean_stop,"reported_context_headroom":context_ok}.items()}
    return {"passed_proxy":all(checks.values()),"checks":checks,"validated":validated,
            "raw":raw,"raw_content":result.get("message",{}).get("content",""),
            "human_correct":None,"human_citations_support":None}

def timings(response,wall):
    out={"wall_ms":wall,"done_reason":response.get("done_reason")}
    for key in ("total_duration","load_duration","prompt_eval_duration","eval_duration"):
        value=response.get(key)
        out[key+"_ms"]=value/1e6 if isinstance(value,(int,float)) and value>=0 else None
    for key in ("prompt_eval_count","prompt_eval_cached_count","eval_count"):
        out[key]=response.get(key)
    for label,count,duration in (("prefill","prompt_eval_count","prompt_eval_duration_ms"),
                                  ("decode","eval_count","eval_duration_ms")):
        a,b=out[count],out[duration]
        out[label+"_tokens_per_s"]=1000*a/b if isinstance(a,int) and b and b>0 else None
    return out

def summarize(rows,cases):
    result={}
    baseline=None
    for name in ("baseline","cpu_threads","compact_evidence"):
        subset=[r for r in rows if r["variant"]==name]
        complete=len(subset)==len(cases) and all(r.get("error") is None for r in subset)
        good=[r for r in subset if r.get("error") is None]
        passed=sum(r.get("quality",{}).get("passed_proxy",False) for r in good)
        item={"complete":complete,"completed_cases":len(good),"proxy_passes":passed,
              "total_cases":len(cases),"quality_proxy_gate":complete and passed==len(cases)}
        for key in ("wall_ms","prefill_tokens_per_s","decode_tokens_per_s","eval_count","prompt_eval_count","load_duration_ms"):
            values=[r["timings"][key] for r in good if r["timings"][key] is not None]
            item["median_"+key]=median(values) if values else None
        sizes=[r["runner"].get("size") for r in good if isinstance(r["runner"].get("size"),int)]
        item["max_reported_runner_bytes"]=max(sizes) if sizes else None
        if name=="baseline": baseline=item
        if complete and baseline and baseline["complete"] and item["median_wall_ms"]:
            item["median_wall_speedup"]=baseline["median_wall_ms"]/item["median_wall_ms"]
        else: item["median_wall_speedup"]=None
        result[name]=item
    eligible=[(name,item) for name,item in result.items() if item["quality_proxy_gate"]]
    fastest=min(eligible,key=lambda pair:pair[1]["median_wall_ms"])[0] if eligible and all(x["complete"] for x in result.values()) else None
    return {"variants":result,"fastest_passing_proxy":fastest,
            "deployment_recommendation":None,
            "note":"Exploratory comparison on authored demo cases. Proxy checks are not semantic entailment; human review and independent evaluation required."}

def verify_plan(plan,root,cases,mode,threads):
    if (Path(plan["root"])!=root or plan["case_sha256"]!=file_hash(cases) or
        plan["mode"]!=mode or (threads is not None and plan["variants"]["cpu_threads"]["options"]["num_thread"]!=threads)):
        raise ValueError("Saved plan differs from requested workload; use a new output path")
    for name,digest in plan["source_hashes"].items():
        if file_hash(root/name)!=digest:
            raise ValueError("StartSense inputs changed; use a new output path")

def run(root,output,cases,model,threads=None,mode="hybrid"):
    root,output,cases=map(lambda p:Path(p).resolve(),(root,output,cases))
    if output==root or root in output.parents:
        raise ValueError("Output must be outside StartSense")
    if threads is not None and threads<1:
        raise ValueError("threads must be positive")
    output.mkdir(parents=True,exist_ok=True)
    identity=installed_model(model)
    plan_path=output/"plan.json"; report_path=output/"report.json"
    if not plan_path.exists():
        print("Freezing StartSense retrieval and generator inputs in separate process...",flush=True)
        cmd=[sys.executable,"-m","optiflow.llm_prepare","--startsense-root",str(root),
             "--cases",str(cases),"--output",str(plan_path),"--mode",mode]
        if threads: cmd+=["--threads",str(threads)]
        subprocess.run(cmd,check=True)
    plan=json.loads(plan_path.read_text(encoding="utf-8"))
    verify_plan(plan,root,cases,mode,threads)
    signature=file_hash(plan_path)
    sys.path.insert(0,str(root))
    from startsense import grounding
    if report_path.exists():
        report=json.loads(report_path.read_text(encoding="utf-8"))
        if report["plan_sha256"]!=signature or report["model"]!=model or report["identity"]!=identity:
            raise ValueError("Saved report uses different model or plan")
    else:
        report={"model":model,"identity":identity,"plan_sha256":signature,"configurations":plan["variants"],
                "cpu":{"logical":psutil.cpu_count(),"physical":psutil.cpu_count(logical=False)},
                "results":[],"warnings":["Only one installed model is tested; no new quantization.",
                "Runner bytes are Ollama-reported size, not measured RSS.",
                "Prior prompt cache can affect prefill; warm cache is reset between configurations.",
                "Prefix caching can vary with resumed runs. Reported token counts are not a guarantee against truncation. No absolute deployment-quality claim."]}
    def checkpoint():
        report["summary"]=summarize(report["results"],plan["cases"])
        atomic_write(report_path,report)
    checkpoint()
    for variant,settings in plan["variants"].items():
        pending=[c for c in plan["cases"] if not any(r["variant"]==variant and r["id"]==c["id"] and not r.get("error") for r in report["results"])]
        if not pending: continue
        print("Preparing",variant,settings,flush=True)
        if matching_runner(model,identity):
            api("/api/generate",{"model":model,"keep_alive":0,"stream":False})
        # Warm the same installed model with a fixed unrelated tiny prompt; not scored.
        api("/api/chat",{"model":model,"messages":[{"role":"user","content":"Say OK."}],
              "stream":False,"keep_alive":"10m","options":dict(settings["options"],num_predict=8)})
        for case in pending:
            print(f"{variant}: {case['id']} — {case['question']}",flush=True)
            prompt=plan["prompts"][case["id"]][str(settings["k"])]
            evidence={label:SimpleNamespace(**chunk) for label,chunk in prompt["evidence"].items()}
            row={"variant":variant,"id":case["id"],"question":case["question"]}
            try:
                response,wall=chat(model,plan["schema"],settings["options"],prompt)
                row.update(timings=timings(response,wall),
                           quality=assess(response,case,evidence,grounding.validate,settings["options"]),
                           runner=runner_stats(matching_runner(model,identity)))
                print(f"  {wall/1000:.2f}s | proxy={row['quality']['passed_proxy']}",flush=True)
            except Exception as exc:
                row["error"]=f"{type(exc).__name__}: {exc}"
                print("Paused:",row["error"],flush=True)
            report["results"]=[r for r in report["results"] if (r["variant"],r["id"])!=(variant,case["id"])]
            report["results"].append(row)
            checkpoint()
            if row.get("error"):
                raise RuntimeError("Partial results saved. Rerun identical command to resume.")
    verify_plan(plan,root,cases,mode,threads)
    if installed_model(model)!=identity:
        raise RuntimeError("Installed model changed during run")
    print(json.dumps(report["summary"],indent=2))
    print("Saved:",report_path)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--startsense-root",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--cases",default="evaluation/llm_cases.json")
    p.add_argument("--model",default="qwen3:4b-instruct")
    p.add_argument("--threads",type=int)
    p.add_argument("--mode",choices=["hybrid","bm25"],default="hybrid")
    args=p.parse_args()
    try: run(args.startsense_root,args.output,args.cases,args.model,args.threads,args.mode)
    except (ValueError,RuntimeError,OSError,subprocess.CalledProcessError) as exc:
        p.exit(1,f"OptiFlow LLM: {exc}\n")

if __name__=="__main__":
    main()
