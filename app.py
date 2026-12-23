"""OptiFlow local report dashboard. It never loads or runs a model."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from optiflow.reporting import scan_runs,recommend

st.set_page_config(page_title="OptiFlow | Optimization Studio",layout="wide")
st.title("OptiFlow")
st.caption("AI model optimization • Benchmark explorer")
roots=st.sidebar.text_input("Benchmark directory",value=str(Path(__file__).resolve().parent/"runs"))
if st.sidebar.button("Refresh reports",width="stretch"):
    st.rerun()
reports,errors=scan_runs(roots)
if not reports:
    st.info("No optimization reports found. Run an OptiFlow benchmark or select its runs folder.")
    if errors: st.json(errors)
    st.stop()
st.sidebar.markdown("### Workload")
path=st.sidebar.selectbox("Benchmark run",list(reports),format_func=lambda k:reports[k]["title"]+" · "+str(Path(k).parent))
info=reports[path]
st.sidebar.markdown("### Optimization objective")
objective=st.sidebar.radio("Prioritize",["latency","size","memory"],
    format_func={"latency":"Lower latency","size":"Smaller model artifact","memory":"Lower sampled process memory"}.get)
limits={"recall_drop":0.0,"fpr_increase":0.0,"auroc_drop":0.0,"retrieval_drop":0.0}
if info["kind"]=="vision":
    with st.sidebar.expander("Quality constraints",expanded=True):
        limits["recall_drop"]=st.slider("Max recall / accuracy drop (pp)",0.0,5.0,0.0,.1)/100
        limits["fpr_increase"]=st.slider("Max false-positive increase (pp)",0.0,5.0,0.0,.1)/100
        limits["auroc_drop"]=st.slider("Max AUROC drop (pp)",0.0,5.0,0.0,.1)/100
if info["kind"]=="retrieval":
    limits["retrieval_drop"]=st.sidebar.slider("Max Recall@k / MRR drop (pp)",0.0,5.0,0.0,.1)/100
if info["kind"]=="llm":
    st.sidebar.caption("All scored cases must pass. Only latency is comparable; same installed model.")
if errors:
    with st.sidebar.expander(f"Skipped reports ({len(errors)})"):
        st.json(errors)
choice=recommend(info,objective,**limits)
base=next(r for r in choice["rows"] if r["variant"]==info["baseline"])
pick=next((r for r in choice["rows"] if r["variant"]==choice["candidate"]),None)
st.header(info["title"])
st.caption(info["scope"])
c1,c2,c3,c4=st.columns(4)
c1.metric("Benchmark variants",len(info["rows"]))
c2.metric("Eligible variants",sum(r["eligible"] for r in choice["rows"]))
if info.get("sample_count") is not None: c3.metric("Evaluation samples / queries",info["sample_count"])
else: c3.metric("Scored cases per variant",max((r["extras"].get("total_cases",0) for r in choice["rows"]),default=0))
c4.metric("Candidate",choice["candidate"] or "None")
if choice["candidate"] is None:
    st.warning(choice["message"])
elif choice["status"]=="shortlist_for_validation":
    st.info(choice["message"])
else:
    st.success(choice["message"])
if pick is not None:
    st.subheader("Candidate vs baseline")
    cols=st.columns(3)
    for col,key,label,scale,suffix in zip(cols,["latency_ms","artifact_bytes","rss_bytes"],
          ["Median latency","Artifact size","Sampled process RSS"],[1,1048576,1048576],["ms","MiB","MiB"]):
        value=pick[key]
        reduction=pick["deltas"].get(key+"_reduction_fraction")
        col.metric(label,"Unavailable" if value is None else f"{value/scale:,.2f} {suffix}",
                   None if reduction is None else f"{-100*reduction:+.2f}% vs baseline",
                   delta_color="inverse")

tabs=st.tabs(["Comparison","Quality gates","Evidence & settings"])
with tabs[0]:
    for key,label,scale,unit in [
        ("latency_ms",info["latency_label"],1,"ms"),
        ("artifact_bytes",info["artifact_label"],1048576,"MiB"),
        ("rss_bytes","Sampled peak process RSS",1048576,"MiB")]:
        vals=[{"Variant":r["variant"],unit:r[key]/scale} for r in choice["rows"] if r[key] is not None]
        if not vals: continue
        st.subheader(label)
        frame=pd.DataFrame(vals).set_index("Variant")
        st.bar_chart(frame,y=unit,color="#278D88",horizontal=True)
    if info["kind"]=="llm":
        st.caption("No process RSS is reported for this workload; runner allocation is shown separately.")
        st.dataframe(pd.DataFrame([{"Variant":r["variant"],"Decode (tok/s)":r["extras"].get("decode_tokens_per_s"),
            "Median prompt tokens":r["extras"].get("prompt_tokens"),"Median output tokens":r["extras"].get("generated_tokens"),
            "Runner-reported MiB":r["extras"]["runner_bytes"]/1048576 if isinstance(r["extras"].get("runner_bytes"),(int,float)) else None}
            for r in choice["rows"]]),hide_index=True,width="stretch")
    if info["kind"]=="classifier":
        st.subheader("Held-out verification")
        st.caption("Only baseline and the original validation-selected candidate were evaluated on held-out samples.")
        st.dataframe(pd.DataFrame([{"Role":role,"Variant":r["variant"],"Accuracy":r["quality"]["accuracy"],
            "Macro F1":r["quality"]["macro_f1"],"Median latency (ms)":r["latency_ms"],"Model size (MiB)":r["artifact_bytes"]/1048576,
            "Peak RSS (MiB)":r["rss_bytes"]/1048576} for role,r in info["held_out"].items()]),hide_index=True,width="stretch")
        st.write("Recorded held-out gate:", "Passed" if info["held_out_gate"] else "Failed")
    if info["kind"]=="vision":
        sizes=[{"Variant":r["variant"],"Encoder + patch profile (MiB)":r["extras"]["encoder_and_profile_bytes"]/1048576}
          for r in choice["rows"] if isinstance(r["extras"].get("encoder_and_profile_bytes"),(int,float))]
        if sizes:
            st.caption("Full encoder plus corresponding patch profile, separate from encoder-only size.")
            st.dataframe(pd.DataFrame(sizes),hide_index=True,width="stretch")
with tabs[1]:
    st.subheader("Candidate quality")
    table=[]
    for r in choice["rows"]:
        table.append({"Variant":r["variant"],**{k.replace("_"," ").title():round(100*v,2) for k,v in r["quality"].items()},
             "Decision":"Eligible" if r["eligible"] else "Blocked","Reasons":"; ".join(r["reasons"]) or "—"})
    st.caption("Quality metrics are percentages; gates use unrounded values.")
    st.dataframe(pd.DataFrame(table),hide_index=True,width="stretch")
    if info["kind"]=="llm":
        st.subheader("Per-case checks")
        checks=pd.DataFrame(info.get("case_checks",[]))
        if not checks.empty:
            checks["failed_checks"]=checks["failed_checks"].apply(lambda v:", ".join(v))
            st.dataframe(checks,hide_index=True,width="stretch")
        st.caption("Proxy failures may reflect truncation, missing patterns, unsupported citations or incorrect status. Human review is required.")
with tabs[2]:
    st.subheader("Benchmark provenance")
    st.write("Report:",path)
    st.code(info["source_sha256"],language=None)
    with st.expander("Benchmark configuration",expanded=True):
        st.json(info["settings"])
        if info["device"]: st.json(info["device"])
    if info["notes"]:
        st.subheader("Limitations")
        for note in info["notes"]: st.write("• "+note)
    st.download_button("Export recommendation JSON",
        data=json.dumps({"report":path,"sha256":info["source_sha256"],**choice},indent=2,allow_nan=False),
        file_name="optiflow-recommendation.json",mime="application/json")
