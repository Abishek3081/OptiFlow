"""Freeze actual StartSense prompts in a separate process, avoiding Torch during generation."""
import argparse
import ast
import inspect
import json
import re
from pathlib import Path
import psutil
import sys
from .data import file_hash

def baseline_options(grounding):
    tree=ast.parse(inspect.getsource(grounding.ollama_generate))
    for node in ast.walk(tree):
        if isinstance(node,ast.Dict):
            for key,value in zip(node.keys,node.values):
                if isinstance(key,ast.Constant) and key.value=="options":
                    options=ast.literal_eval(value)
                    if isinstance(options,dict):
                        return options
    raise ValueError("Cannot extract literal options from StartSense ollama_generate")

def configure(options,threads=None):
    base=dict(options)
    for key in ("num_ctx","num_predict"):
        if not isinstance(base.get(key),int) or base[key]<=0:
            raise ValueError("StartSense must specify positive num_ctx and num_predict")
    base["num_predict"] = min(base["num_predict"], 384) # common controlled token budget
    base["seed"]=42 # common reproducibility control
    tuned=dict(base,num_thread=threads or psutil.cpu_count(logical=False) or 2)
    # Keep context capacity and capped token budget constant; compact changes evidence count.
    compact=dict(tuned)
    return {"baseline":{"options":base,"k":3},
            "cpu_threads":{"options":tuned,"k":3},
            "compact_evidence":{"options":compact,"k":2}}

def prepare(root,cases_path,output,threads=None,mode="hybrid"):
    root=Path(root).resolve()
    sys.path.insert(0,str(root))
    from startsense import grounding,index
    if Path(grounding.__file__).resolve().parent!=root/"startsense":
        raise RuntimeError("wrong StartSense package")
    cases=json.loads(Path(cases_path).read_text(encoding="utf-8"))
    if not cases or len({c["id"] for c in cases})!=len(cases):
        raise ValueError("invalid case IDs")
    for case in cases:
        if case["status"] not in ("answered","insufficient_evidence") or not case["question"].strip():
            raise ValueError("invalid case: "+case["id"])
        for pattern in case["patterns"]: re.compile(pattern)
    origin=root/".index"
    searcher=index.load(origin,semantic=mode!="bm25")
    configs=configure(baseline_options(grounding),threads)
    prepared={}
    for case in cases:
        hits=searcher.search(case["question"],mode=mode,limit=3)
        if not hits:
            raise ValueError("No evidence for "+case["id"])
        prompts={}
        for k in (2,3):
            evidence={f"S{i}":chunk for i,(chunk,_) in enumerate(hits[:k],1)}
            class Frozen:
                def search(self,*args,**kwargs):
                    return hits[:k]
            captured={}
            def capture(system,prompt):
                captured.update(system=system,prompt=prompt)
                return {"status":"insufficient_evidence","claims":[],"missing":"Preparation only"}
            grounding.answer(Frozen(),case["question"],capture,mode,k)
            if not captured:
                raise RuntimeError("could not capture actual StartSense generator prompt")
            captured["evidence"]={label:chunk.as_dict() for label,chunk in evidence.items()}
            prompts[str(k)]=captured
        prepared[case["id"]]=prompts
    hashes={str(p.relative_to(root)):file_hash(p) for p in
            (origin/"index.json",origin/"vectors.npy",root/"startsense"/"grounding.py",
             root/"startsense"/"retrieval.py",root/"startsense"/"index.py") if p.is_file()}
    result={"root":str(root),"source_hashes":hashes,"cases":cases,"case_sha256":file_hash(cases_path),
            "schema":grounding.SCHEMA,"variants":configs,"prompts":prepared,"mode":mode}
    Path(output).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--startsense-root",required=True)
    p.add_argument("--cases",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--threads",type=int)
    p.add_argument("--mode",choices=["hybrid","bm25"],default="hybrid")
    a=p.parse_args()
    prepare(a.startsense_root,a.cases,a.output,a.threads,a.mode)
