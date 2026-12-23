import argparse
import json
from pathlib import Path
from . import __version__

def options(p):
    p.add_argument("--output",type=Path,required=True,help="new output directory (never overwritten)")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--repeats",type=int,default=300)
    p.add_argument("--warmups",type=int,default=25)
    p.add_argument("--trials",type=int,default=3)
    p.add_argument("--objective",choices=["latency","size"],default="latency",help="validation-based selection objective")
    p.add_argument("--max-drop",type=float,default=.01,help="absolute accuracy and macro-F1 tolerance")

def main():
    parser=argparse.ArgumentParser(prog="optiflow")
    parser.add_argument("--version",action="version",version=__version__)
    sub=parser.add_subparsers(dest="command",required=True)
    demo=sub.add_parser("demo",help="train and benchmark a bundled-data MLP")
    options(demo)
    demo.add_argument("--seed",type=int,default=42)
    custom=sub.add_parser("run",help="benchmark a supported local ONNX classifier")
    options(custom)
    for name in ("model","calibration","validation","test"):
        custom.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    from .runner import run
    settings={k:getattr(args,k) for k in ("threads","repeats","warmups","trials","max_drop","objective")}
    try:
        if args.output.exists(): raise ValueError(f"output already exists: {args.output}")
        if args.command=="demo":
            from .demo import prepare_demo
            print("Training offline digits MLP (seed 42 by default)...",flush=True)
            files=args.output/"inputs"
            meta=prepare_demo(files,args.seed)
            print(json.dumps(meta,indent=2))
            report=run(files/"fp32.onnx",files/"calibration.npz",files/"validation.npz",files/"test.npz",
                       args.output/"benchmark",**settings)
            path=args.output/"benchmark"/"report.json"
        else:
            report=run(args.model,args.calibration,args.validation,args.test,args.output,**settings)
            path=args.output/"report.json"
        print("\nValidation comparison:")
        for v in report["validation"]:
            if v["status"]!="ok":
                print(f'{v["variant"]}: FAILED — {v["error"]}')
            else:
                print(f'{v["variant"]:14s} accuracy={v["accuracy"]:.4f} F1={v["macro_f1"]:.4f} '
                      f'p50={v["median_latency_ms"]:.5f} ms size={v["model_bytes"]/1024:.1f} KiB '
                      f'eligible={v["validation_eligible"]}')
        print(f'\nSelected: {report["selected_variant"]} | held-out quality gate: {report["held_out"]["quality_gate_passed"]}')
        print(json.dumps(report["comparison"],indent=2))
        print("Saved:",path)
    except (ValueError,RuntimeError,OSError,KeyError) as e:
        parser.exit(1,f"OptiFlow: {e}\n")

if __name__=="__main__":
    main()
