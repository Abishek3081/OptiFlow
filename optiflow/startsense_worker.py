"""Fresh process: build one dense index; assess existing queries and timings."""
from pathlib import Path
import argparse
import json
from time import perf_counter
import numpy as np
import psutil
from .startsense_adapter import connect,workload,torch_model,torch_embed,make_ort_embed

def run(config,output):
    cfg=json.loads(Path(config).read_text(encoding="utf-8"))
    retrieval,evaluation,_=connect(cfg["startsense_root"])
    _,chunks,cases=workload(cfg["startsense_root"],cfg["index_path"],cfg["questions_path"])
    start=perf_counter()
    if cfg["variant"]=="pytorch_fp32":
        model=torch_model(cfg["model_id"],cfg["threads"])
        embed=lambda texts:torch_embed(model,texts)
    else:
        embed=make_ort_embed(cfg["encoder"],cfg["tokenizer"],cfg["embedding_settings"],cfg["threads"])
    load_ms=(perf_counter()-start)*1000
    embed(["A warm-up query."])
    start=perf_counter()
    vectors=retrieval.normalize(embed([c.text for c in chunks]))
    rebuild_ms=(perf_counter()-start)*1000
    times=[]
    def timed_embed(texts):
        t=perf_counter()
        result=embed(texts)
        times.append((perf_counter()-t)*1000)
        return result
    searcher=retrieval.Searcher(chunks,vectors,timed_embed)
    report=evaluation.evaluate(searcher,cases,["dense","hybrid"],k=cfg["k"])
    for mode,i in (("dense",0),("hybrid",1)):
        rows=report["modes"][mode]["results"]
        elapsed=[r["latency_ms"] for r in rows]
        et=times[i*len(cases):(i+1)*len(cases)]
        report["modes"][mode].update(median_query_ms=float(np.median(elapsed)),
           p95_query_ms=float(np.percentile(elapsed,95)),median_embedding_ms=float(np.median(et)),
           p95_embedding_ms=float(np.percentile(et,95)))
    report.update(index_build_ms=rebuild_ms,index_bytes=int(vectors.nbytes),session_init_ms=load_ms,
                  final_rss_bytes=psutil.Process().memory_info().rss)
    np.save(Path(output).with_suffix(".npy"),vectors,allow_pickle=False)
    Path(output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("output")
    args=p.parse_args()
    run(args.config,args.output)
