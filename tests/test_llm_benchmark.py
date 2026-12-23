import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from optiflow.llm_prepare import configure
from optiflow.llm_benchmark import assess,timings,summarize,chat,run

def fixture_validator(raw,evidence):
    if not raw or raw["status"]!="answered":
        return {"status":"insufficient_evidence","claims":[],"missing":"Unknown"}
    claims=[]
    for c in raw["claims"]:
        e=evidence.get(c["evidence_id"])
        if not e or not c["quote"] in e.text:
            return {"status":"insufficient_evidence","claims":[],"missing":"Invalid quote"}
        claims.append({"claim":c["claim"],"source":e.source})
    return {"status":"answered","claims":claims,"missing":""}

def response(raw,reason="stop"):
    return {"message":{"content":json.dumps(raw)},"done":True,"done_reason":reason,
            "eval_count":12,"prompt_eval_count":20,"eval_duration":2_000_000_000,
            "prompt_eval_duration":1_000_000_000,"load_duration":0,"total_duration":3_000_000_000}

class LLMTests(unittest.TestCase):
    def test_configurations(self):
        opts={"num_ctx":4096,"num_predict":2048,"temperature":0}
        c=configure(opts,4)
        self.assertEqual(c["baseline"]["options"]["num_predict"],384)
        self.assertEqual(c["cpu_threads"]["options"]["num_thread"],4)
        self.assertEqual(c["compact_evidence"]["options"]["num_predict"],384)
        self.assertEqual(c["compact_evidence"]["k"],2)
        self.assertNotIn("seed",opts)

    def test_good_and_fake_citation(self):
        case={"status":"answered","patterns":["95th"],"sources":["p.md"]}
        evidence={"S1":SimpleNamespace(source="p.md",text="95th percentile of normal scores")}
        raw={"status":"answered","claims":[{"claim":"95th percentile","evidence_id":"S1",
              "quote":"95th percentile of normal scores"}],"missing":""}
        self.assertTrue(assess(response(raw),case,evidence,fixture_validator,{"num_ctx":4096})["passed_proxy"])
        raw["claims"][0]["quote"]="not in evidence"
        self.assertFalse(assess(response(raw),case,evidence,fixture_validator,{"num_ctx":4096})["passed_proxy"])

    def test_abstention_and_truncation(self):
        case={"status":"insufficient_evidence","patterns":[],"sources":[]}
        valid={"status":"insufficient_evidence","claims":[],"missing":"Not documented."}
        self.assertTrue(assess(response(valid),case,{},fixture_validator,{"num_ctx":4096})["passed_proxy"])
        for r in (response(valid,"length"),response({"status":[],"claims":[],"missing":""}),
                  response({"status":"answered","claims":[],"missing":""})):
            self.assertFalse(assess(r,case,{},fixture_validator,{"num_ctx":4096})["passed_proxy"])

    def test_timing_and_transport(self):
        raw={"status":"insufficient_evidence","claims":[],"missing":"Unknown"}
        def fake(route,payload):
            self.assertEqual(route,"/api/chat")
            self.assertEqual(payload["model"],"qwen")
            self.assertEqual(payload["messages"][1]["content"],"question")
            self.assertFalse(payload["stream"])
            return response(raw)
        r,wall=chat("qwen",{},{"seed":42},{"system":"system","prompt":"question"},fake)
        t=timings(r,wall)
        self.assertEqual(t["decode_tokens_per_s"],6)
        self.assertEqual(t["prefill_tokens_per_s"],20)

    def test_reject_fast_wrong_candidate(self):
        cases=[{"id":"1"}]
        rows=[]
        for variant,elapsed,passed in (("baseline",300,True),("cpu_threads",200,True),("compact_evidence",100,False)):
            t=timings(response({}),elapsed)
            rows.append({"variant":variant,"id":"1","timings":t,"quality":{"passed_proxy":passed},"runner":{"size":100}})
        self.assertEqual(summarize(rows,cases)["fastest_passing_proxy"],"cpu_threads")
        self.assertIsNone(summarize(rows[:-1],cases)["fastest_passing_proxy"])

    @unittest.skipUnless(os.environ.get("OPTIFLOW_STARTSENSE_ROOT"),"set OPTIFLOW_STARTSENSE_ROOT to test real prompt integration")
    def test_mocked_resumable_integration(self):
        root=Path(os.environ["OPTIFLOW_STARTSENSE_ROOT"])
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            cases=d/"cases.json"
            cases.write_text(json.dumps([{"id":"1","question":"What is annual revenue?","status":"insufficient_evidence","sources":[],"patterns":[]}]))
            identity={"name":"qwen3:4b-instruct","model":"qwen3:4b-instruct","digest":"fake","size":123,
                      "details":{"quantization_level":"Q4_K_M"}}
            calls={"chat":0,"fail":True}
            def fake(route,payload=None,**kwargs):
                if route=="/api/tags": return {"models":[identity]}
                if route=="/api/ps": return {"models":[]}
                if route=="/api/chat":
                    if "format" not in payload: return {}
                    calls["chat"]+=1
                    if calls["fail"] and calls["chat"]==2: raise TimeoutError("mock timeout")
                    return response({"status":"insufficient_evidence","claims":[],"missing":"No evidence."})
                raise AssertionError(route)
            with patch("optiflow.llm_benchmark.api",fake),patch("optiflow.llm_benchmark.chat",
                    lambda model,schema,options,prompt:chat(model,schema,options,prompt,fake)):
                with self.assertRaisesRegex(RuntimeError,"Partial results"):
                    run(root,d/"run",cases,identity["name"],threads=2,mode="bm25")
                partial=json.loads((d/"run"/"report.json").read_text(encoding="utf-8"))
                self.assertEqual(len(partial["results"]),2)
                calls["fail"]=False
                report=run(root,d/"run",cases,identity["name"],threads=2,mode="bm25")
            self.assertEqual(calls["chat"],4)
            self.assertEqual(len(report["results"]),3)
            self.assertTrue(all(v["quality_proxy_gate"] for v in report["summary"]["variants"].values()))
