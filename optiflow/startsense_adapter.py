"""StartSense MiniLM embedding adapter: same tokenizer, pooling and normalization."""
from pathlib import Path
import json
import sys
import numpy as np

def connect(root):
    root=Path(root).resolve()
    if not (root/"startsense"/"retrieval.py").is_file():
        raise FileNotFoundError("StartSense retrieval.py not found")
    sys.path.insert(0,str(root))
    from startsense import retrieval, evaluation, ingestion
    if Path(retrieval.__file__).resolve().parent!=root/"startsense":
        raise RuntimeError("wrong StartSense package imported")
    return retrieval,evaluation,ingestion

def workload(root,index_path,questions_path):
    _,evaluation,ingestion=connect(root)
    manifest=json.loads(Path(index_path).read_text(encoding="utf-8"))
    if manifest.get("schema")!=1:
        raise ValueError("unsupported StartSense index")
    chunks=[ingestion.Chunk(**c) for c in manifest["chunks"]]
    if not chunks or len({c.id for c in chunks})!=len(chunks):
        raise ValueError("empty index or duplicate chunk IDs")
    sources={c.source for c in chunks}
    cases=evaluation.read_cases(questions_path)
    if not cases or len({c["id"] for c in cases})!=len(cases):
        raise ValueError("empty evaluation set or duplicate IDs")
    for c in cases:
        if not c["question"].strip() or not c["relevant_sources"] or not set(c["relevant_sources"])<=sources:
            raise ValueError(f"invalid or missing relevant sources for {c['id']}")
    return manifest,chunks,cases

def torch_model(model_id,threads):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(threads)
    model=SentenceTransformer(model_id,device="cpu",local_files_only=True)
    model.eval()
    return model

def torch_embed(model,texts):
    return np.asarray(model.encode(list(texts),batch_size=16,show_progress_bar=False,
                     convert_to_numpy=True,normalize_embeddings=True),dtype=np.float32)

def ort_session(model_path,threads):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=threads
    options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path),sess_options=options,providers=["CPUExecutionProvider"])

def tokenize(tokenizer,texts,max_length,lower_case=False):
    cleaned=[str(t).strip() for t in texts]
    if lower_case:
        cleaned=[t.lower() for t in cleaned]
    result=tokenizer(cleaned,padding=True,truncation="longest_first",
                       max_length=max_length,return_tensors="np")
    return {k:np.ascontiguousarray(result[k],dtype=np.int64)
            for k in ("input_ids","attention_mask","token_type_ids") if k in result}

def make_ort_embed(model_path,tokenizer_path,settings,threads):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(tokenizer_path),local_files_only=True)
    session=ort_session(model_path,threads)
    inputs=[i.name for i in session.get_inputs()]
    def embed(texts):
        result=[]
        for offset in range(0,len(texts),16):
            data=tokenize(tokenizer,texts[offset:offset+16],settings["max_seq_length"],
                          settings["do_lower_case"])
            vectors=session.run(None,{k:data[k] for k in inputs})[0]
            result.append(vectors)
        if not result:
            raise ValueError("empty text input")
        array=np.asarray(np.concatenate(result,axis=0),dtype=np.float32)
        if array.ndim!=2 or not np.isfinite(array).all():
            raise ValueError("invalid embedding output")
        return array
    return embed

def export_minilm(model,output,calibration_texts,threads):
    import torch
    import torch.nn.functional as F
    import onnx
    module=model[0]
    # Intended for BERT-style MiniLM mean-pooled sentence encoders;
    # parity checks reject unsupported pooling/truncation configurations.
    if getattr(module.auto_model.config,"model_type",None)!="bert":
        raise ValueError("Phase 3 supports BERT-style MiniLM encoders only")
    tokenizer=module.tokenizer
    max_len=int(model.max_seq_length)
    settings={"max_seq_length":max_len,"do_lower_case":bool(getattr(module,"do_lower_case",False)),
              "pooling":"attention-mask mean, then L2 normalization"}
    tokenizer_path=output/"tokenizer"
    tokenizer.save_pretrained(str(tokenizer_path))
    class SentenceEncoder(torch.nn.Module):
        def __init__(self,backbone):
            super().__init__()
            self.backbone=backbone
        def forward(self,input_ids,attention_mask,token_type_ids):
            hidden=self.backbone(input_ids=input_ids,attention_mask=attention_mask,
                                 token_type_ids=token_type_ids,return_dict=False)[0]
            mask=attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled=(hidden*mask).sum(dim=1)/mask.sum(dim=1).clamp_min(1e-9)
            return F.normalize(pooled,p=2,dim=1)
    wrapper=SentenceEncoder(module.auto_model).eval()
    onnx_path=output/"minilm_fp32.onnx"
    sample=tokenize(tokenizer,calibration_texts[:2],max_len,settings["do_lower_case"])
    if set(sample)!={"input_ids","attention_mask","token_type_ids"}:
        raise ValueError("expected MiniLM/BERT token inputs")
    names=["input_ids","attention_mask","token_type_ids"]
    axes={k:{0:"batch",1:"sequence"} for k in names}
    axes["embedding"]={0:"batch"}
    with torch.inference_mode():
        torch.onnx.export(wrapper,tuple(torch.from_numpy(sample[k]) for k in names),
            str(onnx_path),input_names=names,output_names=["embedding"],opset_version=17,
            dynamic_axes=axes,dynamo=False)
    onnx.checker.check_model(str(onnx_path))
    # Use corpus text (not evaluation questions) for export parity checks.
    embed=make_ort_embed(onnx_path,tokenizer_path,settings,threads)
    audits=[]
    for texts in ([calibration_texts[0]],calibration_texts[:min(3,len(calibration_texts))],
                  ["Short audit sentence.","A different length input for dynamic axis verification."]):
        expected=torch_embed(model,texts)
        actual=embed(texts)
        np.testing.assert_allclose(actual,expected,rtol=1e-3,atol=3e-4)
        audits.append({"count":len(texts),"max_abs_delta":float(np.max(np.abs(actual-expected)))})
    return onnx_path,tokenizer_path,settings,audits
