"""Fresh-process benchmark for one encoder variant on fixed test records."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import psutil
from .inspectiq_adapter import (connect,configure_threads,preprocess,ort_encoder,score_map,
                                read_variant_profile,json_write)

def run_worker(config,output):
    import torch
    cfg=json.loads(Path(config).read_text(encoding="utf-8"))
    configure_threads(cfg["threads"])
    profiles,evaluation=connect(cfg["inspectiq_root"])
    from inspectiq.engine import InspectionEngine
    start=perf_counter()
    if cfg["variant"]=="pytorch_fp32":
        engine=InspectionEngine(cfg["original_bundle"])
        encode,bank,threshold,transform=engine.encoder,engine.bank,engine.threshold,engine.preprocess
    else:
        encode=ort_encoder(cfg["encoder"],cfg["threads"])
        bank,threshold=read_variant_profile(cfg["bank"])
        transform=preprocess()
    init_ms=(perf_counter()-start)*1000
    records=cfg["test_records"]
    root=Path(cfg["test_dir"])
    rows=[]
    enc_times=[]
    def evaluate(image):
        start=perf_counter()
        tensor=transform(image.convert("RGB")).unsqueeze(0)
        before_encode=perf_counter()
        fmap=encode(tensor)
        after_encode=perf_counter()
        score=score_map(fmap,bank)
        return score,(perf_counter()-start)*1000,(after_encode-before_encode)*1000
    with torch.inference_mode():
        # Same first image and warmup count for all runtimes.
        for _ in range(cfg["warmups"]):
            evaluate(profiles.load_image(root/records[0]["file"]))
        for i,r in enumerate(records,1):
            image=profiles.load_image(root/r["file"])
            if profiles.image_hash(image)!=r["rgb_sha256"]:
                raise RuntimeError(f"test file changed: {r['file']}")
            score,lat,enc=evaluate(image)
            enc_times.append(enc)
            rows.append({**r,"score":score,"decision":"ANOMALY" if score>threshold else "NORMAL",
                         "latency_ms":lat,"encoder_ms":enc})
    metrics=evaluation.summarize(rows)
    metrics.update(median_encoder_ms=float(np.median(enc_times)),
                   p95_encoder_ms=float(np.quantile(enc_times,.95)),
                   session_init_ms=init_ms,threshold=threshold,
                   final_rss_bytes=psutil.Process().memory_info().rss)
    json_write(output,{"metrics":metrics,"predictions":rows})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("output")
    a=p.parse_args()
    run_worker(a.config,a.output)
