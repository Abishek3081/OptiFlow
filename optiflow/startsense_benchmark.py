"""Compare StartSense semantic retrieval with CPU FP32 and INT8 encoders."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
import psutil
from .data import file_hash
from .optimize import inspect_quantized
from .startsense_adapter import workload,torch_model,export_minilm

def write(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")

def trial(config,path):
    peak=0
    log=path.with_suffix(".log")
    command=[sys.executable,"-m","optiflow.startsense_worker",str(config),str(path)]
    with log.open("wb") as stream:
        with subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT) as p:
            try: child=psutil.Process(p.pid)
            except psutil.Error: child=None
            deadline=time.monotonic()+900
            while p.poll() is None:
                try:
                    if child: peak=max(peak,child.memory_info().rss)
                except psutil.Error: pass
                if time.monotonic()>deadline:
                    p.kill(); p.wait()
                    raise RuntimeError("StartSense worker timeout")
                time.sleep(.01)
            if p.returncode:
                raise RuntimeError(f"worker failed; see {log}")
    r=json.loads(path.read_text(encoding="utf-8"))
    r["sampled_peak_process_rss_bytes"]=max(peak,r["final_rss_bytes"])
    return r

def aggregate(trials):
    first=trials[0]
    result={}
    for mode in ("dense","hybrid"):
        a=first["modes"][mode]
        # Retrieval metrics should be identical for each trial; fail on drift.
        for other in trials[1:]:
            b=other["modes"][mode]
            if [r["retrieved_sources"] for r in a["results"]]!=[r["retrieved_sources"] for r in b["results"]]:
                raise RuntimeError("retrieved source ordering changed between trials")
        summary={key:a[key] for key in ("recall_at_k","hit_rate_at_k","mrr_at_k")}
        for key in ("median_query_ms","p95_query_ms","median_embedding_ms","p95_embedding_ms"):
            summary[key]=float(np.median([t["modes"][mode][key] for t in trials]))
        result[mode]=summary
    for key in ("index_build_ms","session_init_ms","final_rss_bytes"):
        result[key]=float(np.median([t[key] for t in trials]))
    result["index_bytes"]=first["index_bytes"]
    result["sampled_peak_process_rss_bytes"]=max(t["sampled_peak_process_rss_bytes"] for t in trials)
    return result

def run(startsense_root,output,index_path=None,questions_path=None,threads=2,trials=2,k=3,model_path=None):
    import torch
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic,QuantType
    from onnxruntime.quantization.shape_inference import quant_pre_process
    root=Path(startsense_root).resolve()
    output=Path(output).resolve()
    if root==output or root in output.parents:
        raise ValueError("output must be outside StartSense")
    if min(threads,trials,k)<1:
        raise ValueError("threads, trials, and k must be positive")
    index_path=Path(index_path or root/".index"/"index.json").resolve()
    questions_path=Path(questions_path or root/"evaluation"/"questions.json").resolve()
    manifest,chunks,cases=workload(root,index_path,questions_path)
    model_id=str(model_path or manifest.get("model") or "sentence-transformers/all-MiniLM-L6-v2")
    index_hash,questions_hash=file_hash(index_path),file_hash(questions_path)
    source_vectors=index_path.with_name("vectors.npy")
    vectors_hash=file_hash(source_vectors) if source_vectors.is_file() else None
    output.mkdir(parents=True,exist_ok=False)
    print("Loading locally cached sentence encoder:",model_id,flush=True)
    model=torch_model(model_id,threads)
    baseline_path=output/"pytorch_encoder_state.pt"
    torch.save(model.state_dict(),baseline_path)
    print("Exporting sentence embeddings (including pooling and normalization) to ONNX...",flush=True)
    onnx_path,tokenizer_path,settings,audit=export_minilm(model,output,[c.text for c in chunks],threads)
    del model
    # Preserve graph structure for transformer MatMul quantization; shape inference only.
    prepared=output/"minilm_preprocessed.onnx"
    int8=output/"minilm_int8_dynamic.onnx"
    variants={"pytorch_fp32":{"encoder":baseline_path},"onnx_fp32":{"encoder":onnx_path},
              "onnx_int8_dynamic":{"encoder":int8}}
    try:
        print("Building dynamic INT8 MatMul candidate...",flush=True)
        quant_pre_process(str(onnx_path),str(prepared),skip_optimization=True,skip_symbolic_shape=True)
        quantize_dynamic(str(prepared),str(int8),weight_type=QuantType.QInt8,
                         per_channel=True,op_types_to_quantize=["MatMul","Gemm"])
        variants["onnx_int8_dynamic"]["graph"]=inspect_quantized(int8)
    except Exception as e:
        print("INT8 conversion failed:",e,flush=True)
        variants["onnx_int8_dynamic"]["error"]=str(e)
    write(output/"pre_eval_manifest.json",{"model_id":model_id,"original_index_model":manifest.get("model"),
            "index_sha256":index_hash,"questions_sha256":questions_hash,"source_vectors_sha256":vectors_hash,
            "export_audit":audit,"settings":settings,"chunk_count":len(chunks),"query_count":len(cases),
            "variants":{n:{"encoder":str(v["encoder"]),"error":v.get("error")} for n,v in variants.items()},
            "policy":"All candidates fixed before evaluating labeled queries; no selection using the evaluation labels."})
    results=[]
    for name,v in variants.items():
        if "error" in v:
            results.append({"variant":name,"status":"failed","error":v["error"]}); continue
        config=output/f"{name}_config.json"
        write(config,{"variant":name,"startsense_root":str(root),"index_path":str(index_path),
                      "questions_path":str(questions_path),"model_id":model_id,"encoder":str(v["encoder"]),
                      "tokenizer":str(tokenizer_path),"embedding_settings":settings,"threads":threads,"k":k})
        try:
            measured=[]
            for i in range(trials):
                print(f"Retrieval: {name} trial {i+1}/{trials}",flush=True)
                measured.append(trial(config,output/f"{name}_trial_{i+1}.json"))
            results.append({"variant":name,"status":"ok","encoder_bytes":v["encoder"].stat().st_size,
                            "metrics":aggregate(measured),**({"graph":v["graph"]} if "graph" in v else {})})
        except Exception as e:
            if name=="pytorch_fp32": raise
            results.append({"variant":name,"status":"failed","error":str(e)})
    if file_hash(index_path)!=index_hash or file_hash(questions_path)!=questions_hash or (
       (file_hash(source_vectors) if source_vectors.is_file() else None)!=vectors_hash):
        raise RuntimeError("original StartSense index or evaluation changed")
    base=results[0]
    b=base["metrics"]
    for v in results:
        if v["status"]!="ok": continue
        m=v["metrics"]
        v["vs_pytorch_fp32"]={"encoder_size_reduction":1-v["encoder_bytes"]/base["encoder_bytes"],
           "dense_query_speedup":b["dense"]["median_query_ms"]/m["dense"]["median_query_ms"],
           "hybrid_query_speedup":b["hybrid"]["median_query_ms"]/m["hybrid"]["median_query_ms"],
           "index_build_speedup":b["index_build_ms"]/m["index_build_ms"],
           "dense_recall_change":m["dense"]["recall_at_k"]-b["dense"]["recall_at_k"],
           "dense_mrr_change":m["dense"]["mrr_at_k"]-b["dense"]["mrr_at_k"],
           "hybrid_recall_change":m["hybrid"]["recall_at_k"]-b["hybrid"]["recall_at_k"],
           "hybrid_mrr_change":m["hybrid"]["mrr_at_k"]-b["hybrid"]["mrr_at_k"],
           "peak_process_rss_change_bytes":m["sampled_peak_process_rss_bytes"]-b["sampled_peak_process_rss_bytes"]}
    # Compare same-document embedding drift, never mix precision-specific indexes.
    fp=np.load(output/"pytorch_fp32_trial_1.npy",allow_pickle=False)
    for v in results:
        if v["status"]!="ok": continue
        other=np.load(output/f'{v["variant"]}_trial_1.npy',allow_pickle=False)
        sim=np.sum(fp*other,axis=1)
        v["document_embedding_cosine"]={"mean":float(sim.mean()),"min":float(sim.min())}
    report={"schema_version":1,"model_id":model_id,"query_count":len(cases),"chunk_count":len(chunks),
        "k":k,"original_index_unchanged":True,"index_sha256":index_hash,"questions_sha256":questions_hash,
        "settings":{"threads":threads,"trials":trials,"document_batch_size":16,"query_batch_size":1},
        "device":{"os":platform.platform(),"python":platform.python_version(),"torch":torch.__version__,
                  "onnxruntime":ort.__version__,"cpu_count":os.cpu_count()},
        "results":results,"notes":[
          "Existing authored source-relevance questions; not independent answer correctness evaluation.",
          "No generation or Ollama benchmarks in this run. Query timings include tokenization and retrieval, not LLM answers.",
          "Each variant rebuilds its own dense index. Same BM25 and RRF from StartSense.",
          "FP32 size is serialized sentence-transformer state_dict, ONNX size excludes tokenizer shared by variants.",
          "Process peak RSS is sampled and includes all runtime dependencies. Model size is not RAM.",
          "No final deployment selection is made using these existing benchmark labels."]}
    write(output/"report.json",report)
    print("\nRetrieval comparison:")
    for v in results:
        if v["status"]!="ok":
            print(v["variant"],"FAILED:",v["error"]); continue
        m=v["metrics"]
        print(f'{v["variant"]:20s} size={v["encoder_bytes"]/1048576:.2f} MiB '
              f'dense R@{k}={m["dense"]["recall_at_k"]:.4f} MRR={m["dense"]["mrr_at_k"]:.4f} '
              f'hybrid R@{k}={m["hybrid"]["recall_at_k"]:.4f} MRR={m["hybrid"]["mrr_at_k"]:.4f} '
              f'hybrid p50={m["hybrid"]["median_query_ms"]:.2f} ms')
        print(json.dumps(v["vs_pytorch_fp32"],indent=2))
    print("Saved:",output/"report.json")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--startsense-root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--index-path",type=Path)
    p.add_argument("--questions-path",type=Path)
    p.add_argument("--model-path",help="optional trusted local SentenceTransformer path")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--trials",type=int,default=2)
    p.add_argument("--k",type=int,default=3)
    a=p.parse_args()
    try: run(**vars(a))
    except (ValueError,RuntimeError,OSError,KeyError) as e: p.exit(1,f"OptiFlow StartSense: {e}\n")

if __name__=="__main__":
    main()
