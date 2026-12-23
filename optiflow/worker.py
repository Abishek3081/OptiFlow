"""One benchmark trial in a fresh process, identical runtime configuration."""
import argparse
import json
import time
import numpy as np
import onnxruntime as ort
import psutil
from .data import read_partition
from .metrics import classification_metrics

def trial(model, partition, threads, repeats, warmups):
    x,y=read_partition(partition)
    process=psutil.Process()
    before=process.memory_info().rss
    options=ort.SessionOptions()
    options.intra_op_num_threads=threads
    options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    load_start=time.perf_counter()
    session=ort.InferenceSession(str(model),sess_options=options,providers=["CPUExecutionProvider"])
    load_ms=(time.perf_counter()-load_start)*1000
    inputs,outputs=session.get_inputs(),session.get_outputs()
    if len(inputs)!=1 or len(outputs)!=1 or inputs[0].type!="tensor(float)":
        raise ValueError("phase 1 requires one float32 tensor input and one logits output")
    name=inputs[0].name
    def infer(a):
        z=np.asarray(session.run(None,{name:a})[0])
        if z.ndim!=2 or z.shape[0]!=len(a) or z.shape[1]<2 or not np.isfinite(z).all():
            raise ValueError("expected finite [batch, classes] logits")
        return z
    for i in range(warmups):
        infer(x[i%len(x):i%len(x)+1])
    # Measure synchronous session.run only; validation and slicing stay outside timer.
    times=[]
    for i in range(repeats):
        a=x[i%len(x):i%len(x)+1]
        t=time.perf_counter_ns()
        session.run(None,{name:a})
        times.append((time.perf_counter_ns()-t)/1e6)
    # Batch-one evaluation also supports models with fixed batch size 1.
    scores=np.concatenate([infer(x[i:i+1]) for i in range(len(x))],axis=0)
    m=classification_metrics(y,scores.argmax(axis=1),scores.shape[1])
    return {**m,"median_latency_ms":float(np.median(times)),
            "p95_latency_ms":float(np.percentile(times,95)),
            "mean_latency_ms":float(np.mean(times)),
            "serial_samples_per_second":float(1000/np.mean(times)),
            "session_load_ms":load_ms,"rss_before_session_bytes":before,
            "rss_after_evaluation_bytes":process.memory_info().rss}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("partition")
    p.add_argument("threads",type=int)
    p.add_argument("repeats",type=int)
    p.add_argument("warmups",type=int)
    args=p.parse_args()
    print(json.dumps(trial(**vars(args)),allow_nan=False))
