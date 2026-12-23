import numpy as np

def classification_metrics(y, prediction, n_classes):
    if y.shape != prediction.shape or y.ndim != 1 or not len(y):
        raise ValueError("invalid prediction or target shape")
    if (y >= n_classes).any() or (y < 0).any() or (prediction >= n_classes).any() or (prediction < 0).any():
        raise ValueError("class index outside output classes")
    cm = np.zeros((n_classes,n_classes), dtype=np.int64)
    np.add.at(cm, (y,prediction), 1)
    tp = np.diag(cm)
    denominators = cm.sum(axis=0) + cm.sum(axis=1)
    present = denominators > 0
    f1 = np.divide(2*tp,denominators,out=np.zeros(n_classes,dtype=float),where=present)
    return {"accuracy": float(tp.sum()/len(y)), "macro_f1": float(f1[present].mean()),
            "sample_count": len(y), "confusion": cm.tolist()}

def quality_gate(candidate, baseline, max_drop):
    return all(candidate[k] >= baseline[k]-max_drop-1e-12 for k in ("accuracy","macro_f1"))

def choose_candidate(candidates, max_drop, objective='latency'):
    """Selection uses validation only. FP32 stays eligible as a fallback."""
    baseline = next(c for c in candidates if c["variant"] == "fp32")
    eligible = []
    for c in candidates:
        if c.get("status") != "ok":
            c["validation_eligible"] = False
            continue
        c["validation_eligible"] = quality_gate(c,baseline,max_drop)
        if c["validation_eligible"]:
            eligible.append(c)
    if not eligible:
        raise ValueError("baseline unavailable")
    if objective == 'size':
        return min(eligible,key=lambda c:(c["model_bytes"],c["median_latency_ms"],c["variant"]))["variant"]
    if objective != 'latency':
        raise ValueError('unsupported selection objective')
    # If improvements are below the simple 5% latency tolerance, prefer smaller artifacts.
    fastest = min(c["median_latency_ms"] for c in eligible)
    competitive = [c for c in eligible if c["median_latency_ms"] <= 1.05*fastest]
    return min(competitive,key=lambda c:(c["model_bytes"],c["median_latency_ms"],c["variant"]))["variant"]
