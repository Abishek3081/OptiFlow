"""InspectIQ v2 integration: identical patch score, variant-specific calibration."""
from pathlib import Path
import json
import sys
import numpy as np

def connect(root):
    root=Path(root).resolve()
    src=root/"src"
    if not (src/"inspectiq"/"profiles.py").is_file():
        raise ValueError("InspectIQ v2 src/inspectiq/profiles.py not found")
    sys.path.insert(0,str(src))
    from inspectiq import profiles, evaluation
    if Path(profiles.__file__).resolve().parent != src/"inspectiq":
        raise RuntimeError("wrong InspectIQ package imported")
    return profiles,evaluation

def dataset(root,product,normal_dir,test_dir):
    profiles,evaluation=connect(root)
    normal_dir,test_dir=Path(normal_dir),Path(test_dir)
    profile=profiles.read_profile(product,Path(root)/"artifacts"/"products")
    folder=profiles.product_dir(product,Path(root)/"artifacts"/"products")
    records=profile["records"]
    if len(records)!=profile["normal_count"]:
        raise ValueError("invalid record count in profile")
    splits={"reference":[],"calibration":[]}
    known=set()
    for r in records:
        name=r["filename"]
        if Path(name).name!=name or name in (".","..") or "/" in name or "\\" in name:
            raise ValueError("unsafe profile filename")
        path=normal_dir/name
        digest=profiles.image_hash(profiles.load_image(path))
        if digest!=r["rgb_sha256"] or digest in known:
            raise ValueError(f"reference/calibration content mismatch: {name}")
        known.add(digest)
        splits[r["split"]].append(path)
    if len(splits["reference"])!=profile["reference_count"] or len(splits["calibration"])!=profile["calibration_count"]:
        raise ValueError("split counts do not match profile")
    if not splits["reference"] or len(splits["calibration"])<5:
        raise ValueError("insufficient reference/calibration samples")
    test=[]
    for group,path in evaluation.discover_test_images(test_dir):
        digest=profiles.image_hash(profiles.load_image(path))
        if digest in known:
            raise ValueError(f"test duplicate or overlap: {path}")
        known.add(digest)
        test.append({"file":path.relative_to(test_dir).as_posix(),"group":group,
                     "rgb_sha256":digest,"expected":"NORMAL" if group=="good" else "ANOMALY"})
    return profile,folder,splits,test

def configure_threads(threads):
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

def preprocess():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((224,224)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def ort_encoder(path,threads):
    import torch
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=threads
    options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
    input_name=session.get_inputs()[0].name
    def encode(tensor):
        return torch.from_numpy(session.run(None,{input_name:tensor.numpy()})[0])
    return encode

def patches(feature):
    import torch
    import torch.nn.functional as F
    if feature.ndim!=4 or feature.shape[0]!=1 or not torch.isfinite(feature).all():
        raise ValueError("invalid feature map")
    _,c,h,w=feature.shape
    return F.normalize(feature.permute(0,2,3,1).reshape(-1,c).float(),dim=1),h,w

def score_map(feature,bank):
    values,h,w=patches(feature)
    distances=(1-(values@bank.T).max(dim=1).values).clamp_min(0)
    return float(distances.topk(max(1,int(.05*h*w))).values.mean())

def fit_variant(encode,reference,calibration,load_image,transform,seed,bank_size,progress=None):
    import torch
    with torch.inference_mode():
        vectors=[]
        for i,path in enumerate(reference,1):
            fmap=encode(transform(load_image(path)).unsqueeze(0))
            vectors.append(patches(fmap)[0])
            if progress and (i%25==0 or i==len(reference)):
                progress(f"Reference {i}/{len(reference)}")
        all_patches=torch.cat(vectors)
        generator=torch.Generator().manual_seed(seed)
        bank=all_patches[torch.randperm(len(all_patches),generator=generator)[:bank_size]].contiguous()
        if len(bank)!=bank_size:
            raise ValueError("unexpected patch bank size")
        scores=[]
        for path in calibration:
            scores.append(score_map(encode(transform(load_image(path)).unsqueeze(0)),bank))
        threshold=float(np.quantile(np.asarray(scores,dtype=np.float64),.95))
    return bank,threshold,scores

def save_profile(path,bank,threshold):
    np.savez(path,bank=bank.detach().cpu().numpy(),threshold=np.asarray(threshold,dtype=np.float64))

def read_variant_profile(path):
    import torch
    with np.load(path,allow_pickle=False) as data:
        return torch.from_numpy(data["bank"].astype(np.float32)),float(data["threshold"].item())

def check_export(torch_map,onnx_map):
    # Export parity is verified before quantization or test data is scored.
    np.testing.assert_allclose(onnx_map.detach().cpu().numpy(),torch_map.detach().cpu().numpy(),
                               rtol=1e-3,atol=2e-4)

def json_write(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
