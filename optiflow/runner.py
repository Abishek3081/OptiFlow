"""Reproducible validation-driven optimization and held-out test reporting."""
from pathlib import Path
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
import onnx
import onnxruntime as ort
import psutil
from .data import read_partition, check_partitions, file_hash
from .metrics import choose_candidate, quality_gate
from .optimize import make_variants, validate_model

def benchmark_trial(model, partition, threads, repeats, warmups, timeout=300):
    args=[sys.executable,"-m","optiflow.worker",str(model),str(partition),
          str(threads),str(repeats),str(warmups)]
    peak=0
    # Temp files avoid full PIPE buffers while the parent samples RSS.
    with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
        with subprocess.Popen(args,stdout=out,stderr=err) as proc:
            child=psutil.Process(proc.pid)
            deadline=time.monotonic()+timeout
            while proc.poll() is None:
                try: peak=max(peak,child.memory_info().rss)
                except psutil.Error: pass
                if time.monotonic()>deadline:
                    proc.kill()
                    proc.wait()
                    raise RuntimeError("benchmark worker timed out")
                time.sleep(.005)
            out.seek(0)
            err.seek(0)
            if proc.returncode:
                raise RuntimeError(err.read().decode("utf-8",errors="replace")[-2000:])
            result=json.loads(out.read())
    result["sampled_peak_process_rss_bytes"]=max(peak,result["rss_before_session_bytes"],result["rss_after_evaluation_bytes"])
    return result

def benchmark(model, partition, threads, repeats, warmups, trials):
    rows=[benchmark_trial(model,partition,threads,repeats,warmups) for _ in range(trials)]
    if any(r["confusion"]!=rows[0]["confusion"] for r in rows):
        raise RuntimeError("inconsistent predictions across benchmark trials")
    summary={k:rows[0][k] for k in ("accuracy","macro_f1","sample_count","confusion")}
    for k in ("median_latency_ms","p95_latency_ms","mean_latency_ms","serial_samples_per_second","session_load_ms",
              "rss_before_session_bytes","rss_after_evaluation_bytes"):
        summary[k]=float(np.median([r[k] for r in rows]))
    summary["sampled_peak_process_rss_bytes"]=max(r["sampled_peak_process_rss_bytes"] for r in rows)
    summary.update(model_bytes=model.stat().st_size,sha256=file_hash(model),trials=rows)
    return summary

def run(model,calibration_path,validation_path,test_path,folder,threads=2,repeats=300,warmups=25,trials=3,max_drop=.01,objective='latency'):
    if threads<1 or repeats<2 or warmups<1 or trials<1 or not 0<=max_drop<=1 or objective not in {'latency','size'}:
        raise ValueError("invalid benchmark settings")
    model,calibration_path,validation_path,test_path,folder=map(Path,(model,calibration_path,validation_path,test_path,folder))
    baseline_graph=validate_model(model)
    if any(n.op_type in {'QuantizeLinear','DequantizeLinear','DynamicQuantizeLinear','MatMulInteger','QLinearMatMul','QLinearConv','ConvInteger'} for n in baseline_graph.graph.node):
        raise ValueError('provide an unquantized FP32 baseline model')
    calib,_=read_partition(calibration_path,labeled=False)
    val,_=read_partition(validation_path)
    # Only inspect held-out data structure and input overlap before selection; never use its outcomes.
    test,_=read_partition(test_path)
    check_partitions(calib,val,test)
    folder.mkdir(parents=True,exist_ok=False)
    fp32=folder/"fp32.onnx"
    shutil.copyfile(model,fp32)
    print("Building INT8 candidates...")
    variants={"fp32":{"path":fp32},**make_variants(fp32,folder,calib)}
    validation=[]
    for name,info in variants.items():
        print(f"Validation: {name}",flush=True)
        if "error" in info:
            validation.append({"variant":name,"status":"failed","error":info["error"]})
            continue
        try:
            result=benchmark(info["path"],validation_path,threads,repeats,warmups,trials)
            validation.append({"variant":name,"status":"ok",**result,**({"graph":info["graph"]} if "graph" in info else {})})
        except Exception as e:
            if name=="fp32": raise
            validation.append({"variant":name,"status":"failed","error":f"{type(e).__name__}: {e}"})
    selected=choose_candidate(validation,max_drop,objective)
    # Persist selection before any held-out inference.
    (folder/"selection.json").write_text(json.dumps({"selected":selected,"selection_partition":"validation","objective":objective,
                  "max_accuracy_and_macro_f1_drop":max_drop,"validation":validation},indent=2,allow_nan=False),encoding="utf-8")
    print(f"Selected on validation: {selected}",flush=True)
    print("Held-out evaluation: fp32",flush=True)
    base_test=benchmark(fp32,test_path,threads,repeats,warmups,trials)
    if selected!="fp32":
        print(f"Held-out evaluation: {selected}",flush=True)
        selected_test=benchmark(variants[selected]["path"],test_path,threads,repeats,warmups,trials)
    else:
        selected_test=base_test
    passed=quality_gate(selected_test,base_test,max_drop)
    report={"schema_version":1,"device":{"os":platform.platform(),"architecture":platform.machine(),
              "processor":platform.processor(),"logical_cpus":os.cpu_count(),"physical_cpus":psutil.cpu_count(logical=False),
              "system_ram_bytes":psutil.virtual_memory().total,"python":platform.python_version(),
              "onnx":onnx.__version__,"onnxruntime":ort.__version__,"numpy":np.__version__,"provider":"CPUExecutionProvider"},
            "settings":{"threads":threads,"batch_size":1,"repeats":repeats,"warmups":warmups,"trials":trials,
                        "max_accuracy_and_macro_f1_drop":max_drop,"objective":objective,"latency_tie_tolerance":.05},
            "data":{"calibration_count":len(calib),"validation_count":len(val),"test_count":len(test),
                    "calibration_sha256":file_hash(calibration_path),"validation_sha256":file_hash(validation_path),
                    "test_sha256":file_hash(test_path),"exact_cross_partition_overlap":False},
            "validation":validation,"selected_variant":selected,
            "held_out":{"fp32":base_test,"selected":selected_test,"quality_gate_passed":passed},
            "comparison":{"size_reduction_fraction":1-selected_test["model_bytes"]/base_test["model_bytes"],
                          "median_latency_speedup":base_test["median_latency_ms"]/selected_test["median_latency_ms"],
                          "accuracy_change":selected_test["accuracy"]-base_test["accuracy"],
                          "macro_f1_change":selected_test["macro_f1"]-base_test["macro_f1"],
                          "sampled_peak_rss_change_bytes":selected_test["sampled_peak_process_rss_bytes"]-base_test["sampled_peak_process_rss_bytes"]},
            "notes":["Candidate chosen on validation only; test failure does not trigger reselection.",
                     "Median of trial medians and median of trial p95s; sequential batch-one CPU session.run timings.",
                     "RSS is sampled total worker process memory including libraries, input arrays and model, not model-only memory.",
                     "Short-process RSS peaks may be missed; latency varies with OS, power, hardware and background tasks.",
                     "Exact input overlap check cannot detect near-duplicates or establish external training separation.",
                     "The latency objective uses a 5% tie tolerance to prefer smaller files; the size objective minimizes file size. No statistical equivalence is claimed.",
                     "Only supported operators may be quantized; the graph node count is evidence of conversion, not full INT8 coverage."]}
    (folder/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    return report
