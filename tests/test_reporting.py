import json
from pathlib import Path
import tempfile
import unittest
from optiflow.reporting import normalize,recommend,scan_runs

def vision():
    def v(name,ms,size,recall,rss):
        return {"variant":name,"status":"ok","encoder_bytes":size,"encoder_and_patch_profile_bytes":size+50,
                "metrics":{"median_inference_ms":ms,"sampled_peak_process_rss_bytes":rss,"accuracy":.92,
                "roc_auc":.971,"recall":recall,"false_positive_rate":.09}}
    return {"product":"test","test_count":115,"original_profile_unchanged":True,"results":[
            v("pytorch_fp32",82,1000,.9247,4000),v("onnx_fp32",72,995,.9247,4100),
            v("onnx_int8_static",78,255,.914,4200)]}

def retrieval():
    def v(name,ms,size,rss,mrr):
        return {"variant":name,"status":"ok","encoder_bytes":size,"metrics":{
          "dense":{"median_query_ms":ms,"recall_at_k":.9667,"mrr_at_k":mrr},
          "hybrid":{"median_query_ms":ms,"recall_at_k":1,"mrr_at_k":.9333},
          "sampled_peak_process_rss_bytes":rss}}
    return {"model_id":"fixture","query_count":15,"k":3,"original_index_unchanged":True,
            "results":[v("pytorch_fp32",24,1000,4000,.8222),v("onnx_fp32",8,995,3500,.8222),
                       v("onnx_int8_dynamic",7,650,3000,.8556)]}

def classifier(held_pass=True):
    def v(name,ms,size,acc):
        return {"variant":name,"status":"ok","median_latency_ms":ms,"model_bytes":size,"accuracy":acc,
                "macro_f1":acc,"sampled_peak_process_rss_bytes":1000,"validation_eligible":True}
    rows=[v("fp32",1,100,.95),v("int8_dynamic",.8,50,.95)]
    return {"settings":{"objective":"latency"},"data":{"test_count":30},"validation":rows,
            "selected_variant":"int8_dynamic","held_out":{"fp32":rows[0],"selected":rows[1],"quality_gate_passed":held_pass}}

def llm(passes=(2,2,1),partial=False):
    variants={}; results=[]
    names=("baseline","cpu_threads","compact_evidence")
    for name,n,ms in zip(names,passes,(141000,174000,158000)):
        complete=not (partial and name=="compact_evidence")
        completed=6 if complete else 1
        n=min(n,completed)
        variants[name]={"complete":complete,"completed_cases":completed,"proxy_passes":n,"total_cases":6,
                        "quality_proxy_gate":complete and n==6,"median_wall_ms":ms,
                        "max_reported_runner_bytes":3186108660}
        for i in range(completed):
            results.append({"variant":name,"id":f"l{i}","quality":{"passed_proxy":i<n,"checks":{"citations":i<n}}})
    return {"configurations":{name:{} for name in names},"identity":{},"summary":{"variants":variants},
            "results":results,"model":"fixture"}

class TestReporting(unittest.TestCase):
    def test_vision_strict_recall(self):
        r=normalize(vision())
        self.assertEqual(recommend(r,"latency")["candidate"],"onnx_fp32")
        self.assertEqual(recommend(r,"size")["candidate"],"onnx_fp32")
        self.assertEqual(recommend(r,"size",recall_drop=.02)["candidate"],"onnx_int8_static")
        self.assertEqual(recommend(r,"memory")["candidate"],"pytorch_fp32")

    def test_vision_integrity_blocks(self):
        raw=vision(); raw["original_profile_unchanged"]=False
        self.assertIsNone(recommend(normalize(raw))["candidate"])

    def test_retrieval_choices(self):
        r=normalize(retrieval())
        for objective in ("latency","size","memory"):
            out=recommend(r,objective)
            self.assertEqual(out["candidate"],"onnx_int8_dynamic")
            self.assertEqual(out["status"],"shortlist_for_validation")
            self.assertFalse(out["deployment_approved"])

    def test_retrieval_regression(self):
        raw=retrieval()
        raw["results"][-1]["metrics"]["dense"]["mrr_at_k"]=.70
        self.assertEqual(recommend(normalize(raw))["candidate"],"onnx_fp32")

    def test_classifier_no_reselection(self):
        self.assertEqual(recommend(normalize(classifier()))["candidate"],"int8_dynamic")
        self.assertIsNone(recommend(normalize(classifier(False)))["candidate"])
        self.assertEqual(recommend(normalize(classifier()),"size")["status"],"rerun_required")

    def test_llm_all_failed(self):
        r=normalize(llm())
        self.assertIsNone(recommend(r)["candidate"])
        self.assertTrue(all(not c["eligible"] for c in recommend(r)["rows"]))
        self.assertIsNone(recommend(r,"memory")["candidate"])

    def test_llm_baseline_retained_and_partial(self):
        self.assertEqual(recommend(normalize(llm((6,6,6))))["candidate"],"baseline")
        self.assertIsNone(recommend(normalize(llm((6,6,6),partial=True)))["candidate"])

    def test_llm_inconsistent_summary(self):
        x=llm()
        x["summary"]["variants"]["baseline"]["proxy_passes"]=6
        with self.assertRaises(ValueError): normalize(x)

    def test_scan_rejects_unknown_and_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            for name,value in (("cv",vision()),("rag",retrieval()),("bad",{"unknown":True})):
                p=Path(d)/name; p.mkdir(); (p/"report.json").write_text(json.dumps(value))
            reports,errors=scan_runs(d)
            self.assertEqual(set(reports),{"cv/report.json","rag/report.json"})
            self.assertEqual(set(errors),{"bad/report.json"})
            self.assertEqual(len(reports["cv/report.json"]["source_sha256"]),64)

    def test_nonfinite_metric_fails(self):
        raw=vision(); raw["results"][0]["metrics"]["median_inference_ms"]=float("nan")
        with self.assertRaises(ValueError): normalize(raw)
