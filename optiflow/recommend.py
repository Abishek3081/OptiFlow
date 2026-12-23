"""Print and optionally export evidence-scoped optimization recommendations."""
import argparse
import json
from pathlib import Path
from .reporting import recommend,scan_runs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",default="runs")
    p.add_argument("--objective",choices=["latency","size","memory"],default="latency")
    p.add_argument("--max-recall-drop",type=float,default=0.0,
                   help="Maximum absolute vision recall and accuracy drop, e.g. .02 = 2 percentage points")
    p.add_argument("--max-fpr-increase",type=float,default=0.0)
    p.add_argument("--max-auroc-drop",type=float,default=0.0)
    p.add_argument("--max-retrieval-drop",type=float,default=0.0)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    reports,errors=scan_runs(a.runs)
    if not reports: p.exit(1,"No recognized benchmark report found.\n"+json.dumps(errors,indent=2)+"\n")
    result={"objective":a.objective,"runs":[],"unrecognized_reports":errors}
    for path,info in reports.items():
        choice=recommend(info,a.objective,a.max_recall_drop,a.max_fpr_increase,a.max_auroc_drop,a.max_retrieval_drop)
        result["runs"].append({"path":path,"sha256":info["source_sha256"],**choice})
        print(f"{path}\n  {choice['title']} | {choice['status']} | {choice['candidate'] or 'NONE'}\n  {choice['message']}")
        for r in choice["rows"]:
            if not r["eligible"]: print(f"  - {r['variant']}: {'; '.join(r['reasons'])}")
    for path,error in errors.items(): print(f"Skipped {path}: {error}")
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open("x",encoding="utf-8") as f: json.dump(result,f,indent=2,allow_nan=False)
        print("Saved:",a.output)

if __name__=="__main__":
    main()
