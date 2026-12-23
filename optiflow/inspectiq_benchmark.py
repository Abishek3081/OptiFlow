"""Read-only integration with InspectIQ v2; no test-based variant selection."""
import argparse
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import numpy as np
import psutil
from .data import file_hash
from .inspectiq_adapter import (connect,dataset,configure_threads,ort_encoder,fit_variant,save_profile,
                                check_export,json_write)
from .optimize import Reader,inspect_quantized

def worker_trial(config,output):
    command=[sys.executable,"-m","optiflow.inspectiq_worker",str(config),str(output)]
    log=output.with_suffix(".log")
    peak=0
    with log.open("wb") as f:
        with subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT) as p:
            try:
                child=psutil.Process(p.pid)
            except psutil.Error:
                child=None
            limit=time.monotonic()+1800
            while p.poll() is None:
                try:
                    if child: peak=max(peak,child.memory_info().rss)
                except psutil.Error: pass
                if time.monotonic()>limit:
                    p.kill(); p.wait()
                    raise RuntimeError("benchmark worker timed out")
                time.sleep(.01)
            if p.returncode:
                raise RuntimeError(f"benchmark failed; inspect {log}")
    result=json.loads(output.read_text(encoding="utf-8"))
    result["metrics"]["sampled_peak_process_rss_bytes"]=max(peak,result["metrics"]["final_rss_bytes"])
    return result

def combine_trials(rows):
    first=rows[0]["metrics"]
    if any(r["metrics"]["confusion"]!=first["confusion"] for r in rows):
        raise RuntimeError("variant decisions changed between trials")
    result=dict(first)
    for k in ["median_inference_ms","p95_inference_ms","median_encoder_ms","p95_encoder_ms","session_init_ms","final_rss_bytes"]:
        result[k]=float(np.median([r["metrics"][k] for r in rows]))
    result["sampled_peak_process_rss_bytes"]=max(r["metrics"]["sampled_peak_process_rss_bytes"] for r in rows)
    return result

def run(inspectiq_root,product,normal_dir,test_dir,output,threads=2,trials=2,warmups=5,quant_samples=32):
    import torch
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_static,QuantFormat,QuantType,CalibrationMethod
    from onnxruntime.quantization.shape_inference import quant_pre_process
    if min(threads,trials,warmups,quant_samples)<1:
        raise ValueError("settings must be positive")
    root,normal_dir,test_dir,output=map(lambda p:Path(p).resolve(),(inspectiq_root,normal_dir,test_dir,output))
    if output==root or root in output.parents:
        raise ValueError("use an OptiFlow output folder outside InspectIQ")
    if output.exists():
        raise FileExistsError(f"output exists: {output}")
    configure_threads(threads)
    print("Verifying exact image identities and fixed profile splits...",flush=True)
    profile,folder,splits,test_records=dataset(root,product,normal_dir,test_dir)
    profiles,_=connect(root)
    from inspectiq.engine import InspectionEngine
    original=folder/"model_bundle.pt"
    profile_path=folder/"profile.json"
    original_hash,profile_hash=file_hash(original),file_hash(profile_path)
    engine=InspectionEngine(original)
    if engine.threshold!=float(profile["thresholds"]["patch"]):
        raise ValueError("InspectIQ profile threshold mismatch")
    output.mkdir(parents=True,exist_ok=False)
    reference,calibration=splits["reference"],splits["calibration"]
    seed,bank_size=int(profile["seed"]),int(profile["patch_bank_size"])
    example=engine.preprocess(profiles.load_image(reference[0])).unsqueeze(0)
    # Save encoder-only checkpoint to compare serialized encoder artifacts, separately
    # from the bank. Do not claim this is the size of the original whole bundle.
    torch_encoder=output/"pytorch_encoder_state.pt"
    torch.save(engine.encoder.state_dict(),torch_encoder)
    fp32=output/"encoder_fp32.onnx"
    print("Exporting original frozen encoder to ONNX...",flush=True)
    with torch.inference_mode():
        torch.onnx.export(engine.encoder,example,str(fp32),input_names=["image"],
                          output_names=["features"],opset_version=17,dynamo=False)
        check_export(engine.encoder(example),ort_encoder(fp32,threads)(example))
    onnx.checker.check_model(str(fp32))
    # Preprocessing is done only for the quantization input (not for baseline inference).
    prepared=output/"encoder_preprocessed.onnx"
    quant_pre_process(str(fp32),str(prepared),skip_symbolic_shape=True)
    qpath=output/"encoder_int8_static.onnx"
    count=min(quant_samples,len(reference))
    q_paths=random.Random(seed).sample(reference,count)
    q_data=np.concatenate([engine.preprocess(profiles.load_image(p)).unsqueeze(0).numpy() for p in q_paths])
    variants={"pytorch_fp32":{"encoder":torch_encoder,"bank":None,
                              "threshold":engine.threshold,"encoder_bytes":torch_encoder.stat().st_size},
              "onnx_fp32":{"encoder":fp32},
              "onnx_int8_static":{"encoder":qpath}}
    print(f"Calibrating convolution quantization on {count} reference images only...",flush=True)
    try:
        quantize_static(str(prepared),str(qpath),Reader("image",q_data),
                        quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8,per_channel=True,
                        calibrate_method=CalibrationMethod.MinMax,op_types_to_quantize=["Conv","MatMul","Gemm"])
        variants["onnx_int8_static"]["graph"]=inspect_quantized(qpath)
    except Exception as exc:
        variants["onnx_int8_static"]["error"]=f"{type(exc).__name__}: {exc}"
        print("INT8 candidate failed:",exc,flush=True)
    for name in ("onnx_fp32","onnx_int8_static"):
        v=variants[name]
        if "error" in v: continue
        print(f"Rebuilding normal-only profile: {name}",flush=True)
        try:
            encode=ort_encoder(v["encoder"],threads)
            bank,threshold,scores=fit_variant(encode,reference,calibration,profiles.load_image,
                                      engine.preprocess,seed,bank_size,print)
            path=output/f"{name}_profile.npz"
            save_profile(path,bank,threshold)
            v.update(bank=path,threshold=threshold,calibration_scores=scores,
                     encoder_bytes=v["encoder"].stat().st_size,profile_bytes=path.stat().st_size)
            if name=="onnx_fp32":
                # The FP32 export should preserve calibration and sampled patch map.
                bank_delta=float((bank-engine.bank).abs().max())
                threshold_delta=abs(threshold-engine.threshold)
                v["original_profile_parity"]={"max_abs_bank_delta":bank_delta,"abs_threshold_delta":threshold_delta}
                if bank_delta>.002 or threshold_delta>.002:
                    raise RuntimeError("FP32 rebuilt profile differs unexpectedly; verify matching InspectIQ data/versions")
        except Exception as exc:
            if name=="onnx_fp32": raise
            v["error"]=f"{type(exc).__name__}: {exc}"
    # Baseline bank saved separately with SAME patch-only format for fair deploy size comparison.
    base_profile=output/"pytorch_fp32_profile.npz"
    save_profile(base_profile,engine.bank,engine.threshold)
    variants["pytorch_fp32"]["profile_bytes"]=base_profile.stat().st_size
    del engine,example,q_data
    frozen={k:{a:str(b) if isinstance(b,Path) else b for a,b in v.items()} for k,v in variants.items()}
    json_write(output/"pre_test_manifest.json",{"product":product,"original_model_sha256":original_hash,
                "original_profile_sha256":profile_hash,"reference_count":len(reference),
                "calibration_count":len(calibration),"quantization_reference_count":count,
                "test_count":len(test_records),"quantization_reference_filenames":[p.name for p in q_paths],
                "variants":frozen,"test_labels_used_for_selection":False,
                "policy":"benchmark all predeclared variants; no final model selection on test"})
    results=[]
    for name,v in variants.items():
        if "error" in v:
            results.append({"variant":name,"status":"failed","error":v["error"]})
            continue
        cfg={"variant":name,"inspectiq_root":str(root),"original_bundle":str(original),
             "encoder":str(v["encoder"]),"bank":str(v["bank"]),"test_dir":str(test_dir),
             "test_records":test_records,"threads":threads,"warmups":warmups}
        config=output/f"{name}_config.json"
        json_write(config,cfg)
        try:
            measured=[]
            for i in range(trials):
                print(f"Held-out: {name} trial {i+1}/{trials}",flush=True)
                measured.append(worker_trial(config,output/f"{name}_trial_{i+1}.json"))
            m=combine_trials(measured)
            results.append({"variant":name,"status":"ok","encoder_bytes":v["encoder_bytes"],
                            "patch_profile_bytes":v["profile_bytes"],
                            "encoder_and_patch_profile_bytes":v["encoder_bytes"]+v["profile_bytes"],
                            "metrics":m})
        except Exception as exc:
            if name=="pytorch_fp32": raise
            results.append({"variant":name,"status":"failed","error":str(exc)})
    if original_hash!=file_hash(original) or profile_hash!=file_hash(profile_path):
        raise RuntimeError("original InspectIQ profile changed!")
    baseline=results[0]
    for v in results:
        if v["status"]!="ok": continue
        m,b=v["metrics"],baseline["metrics"]
        v["vs_pytorch_fp32"]={"encoder_size_reduction":1-v["encoder_bytes"]/baseline["encoder_bytes"],
            "encoder_speedup":b["median_encoder_ms"]/m["median_encoder_ms"],
            "end_to_end_speedup":b["median_inference_ms"]/m["median_inference_ms"],
            "accuracy_change":m["accuracy"]-b["accuracy"],"auroc_change":m["roc_auc"]-b["roc_auc"],
            "recall_change":m["recall"]-b["recall"],"fpr_change":m["false_positive_rate"]-b["false_positive_rate"],
            "peak_process_rss_change_bytes":m["sampled_peak_process_rss_bytes"]-b["sampled_peak_process_rss_bytes"]}
    report={"schema_version":1,"product":product,"test_count":len(test_records),
            "original_profile_unchanged":True,"original_model_sha256":original_hash,
            "original_profile_sha256":profile_hash,"device":{"os":platform.platform(),"python":platform.python_version(),
                "torch":torch.__version__,"onnxruntime":ort.__version__,"cpu_count":os.cpu_count(),
                "system_ram_bytes":psutil.virtual_memory().total},
            "settings":{"threads":threads,"trials":trials,"warmups":warmups,"batch_size":1,
                         "quantization_reference_count":count},
            "results":results,"notes":[
              "Existing MVTec test data is a retrospective benchmark, not new production validation.",
              "All variants fixed before test inference; results are comparative, not a test-selected deployment recommendation.",
              "Rebuilt candidate patch banks and 95th-percentile thresholds use original normal reference/calibration data only.",
              "End-to-end time includes resize, normalize, encoder and patch score, excludes decoding/file IO and initialization.",
              "Same Torch patch-scoring code for all candidates, including ONNX; RSS includes Python, Torch and runtime. RSS is sampled.",
              "Encoder artifact size excludes profile; patch-profile size includes patch bank and threshold, excludes unused global bank.",
              "Latency summaries are medians of per-trial medians and p95s, not hardware-independent guarantees."]}
    json_write(output/"report.json",report)
    print("\nHeld-out comparison:")
    for v in results:
        if v["status"]!="ok":
            print(v["variant"],"FAILED:",v["error"]); continue
        m=v["metrics"]
        print(f'{v["variant"]:20s} AUC={m["roc_auc"]:.4f} recall={m["recall"]:.4f} '
              f'FPR={m["false_positive_rate"]:.4f} p50={m["median_inference_ms"]:.2f} ms '
              f'encoder={v["encoder_bytes"]/1048576:.2f} MiB')
        print(json.dumps(v["vs_pytorch_fp32"],indent=2))
    print("Saved:",output/"report.json")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inspectiq-root",required=True,type=Path)
    p.add_argument("--product",required=True)
    p.add_argument("--normal-dir",required=True,type=Path)
    p.add_argument("--test-dir",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--trials",type=int,default=2)
    p.add_argument("--warmups",type=int,default=5)
    p.add_argument("--quant-samples",type=int,default=32)
    args=p.parse_args()
    try: run(**vars(args))
    except (ValueError,RuntimeError,OSError,KeyError) as exc: p.exit(1,f"OptiFlow InspectIQ: {exc}\n")

if __name__=="__main__":
    main()
