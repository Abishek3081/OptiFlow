"""Train a real small model offline; no downloaded weights or synthetic scores."""
from pathlib import Path
import json
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

def prepare_demo(folder, seed=42):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    ds=load_digits()
    x=(ds.data/16.0).astype(np.float32)
    y=ds.target.astype(np.int64)
    # Remove exact duplicate images before splitting.
    _, unique=np.unique(x,axis=0,return_index=True)
    unique.sort()
    x,y=x[unique],y[unique]
    idx=np.arange(len(y))
    remaining,test=train_test_split(idx,test_size=.20,random_state=seed,stratify=y)
    train,held=train_test_split(remaining,test_size=.375,random_state=seed,stratify=y[remaining])
    calib,val=train_test_split(held,test_size=.5,random_state=seed,stratify=y[held])
    with threadpool_limits(limits=2):
        mlp=MLPClassifier(hidden_layer_sizes=(128,64),max_iter=300,random_state=seed,
                          solver="adam",early_stopping=True,validation_fraction=.12)
        mlp.fit(x[train],y[train])
    nodes=[]
    initializers=[]
    current="x"
    for i,(w,b) in enumerate(zip(mlp.coefs_,mlp.intercepts_)):
        wn, bn, mm, add=f"W{i}",f"b{i}",f"matmul_{i}",f"add_{i}"
        initializers.extend([numpy_helper.from_array(w.astype(np.float32),wn),
                             numpy_helper.from_array(b.astype(np.float32),bn)])
        nodes.append(helper.make_node("MatMul",[current,wn],[mm],name=f"linear_{i}"))
        last=i==len(mlp.coefs_)-1
        dest="logits" if last else add
        nodes.append(helper.make_node("Add",[mm,bn],[dest],name=f"bias_{i}"))
        if not last:
            current=f"relu_{i}"
            nodes.append(helper.make_node("Relu",[dest],[current],name=current))
    graph=helper.make_graph(nodes,"DigitsMLP",
             [helper.make_tensor_value_info("x",TensorProto.FLOAT,["batch",64])],
             [helper.make_tensor_value_info("logits",TensorProto.FLOAT,["batch",10])],
             initializer=initializers)
    model=helper.make_model(graph,producer_name="optiflow",opset_imports=[helper.make_opsetid("",17)])
    model.ir_version=9
    onnx.checker.check_model(model)
    onnx.save(model,folder/"fp32.onnx")
    for name,ids in (("calibration",calib),("validation",val),("test",test)):
        np.savez_compressed(folder/f"{name}.npz",x=x[ids],y=y[ids])
    # Check the manually exported ONNX against sklearn before comparing compression.
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    session=ort.InferenceSession(str(folder/"fp32.onnx"),sess_options=options,providers=["CPUExecutionProvider"])
    logits=session.run(None,{"x":x[val]})[0]
    if not np.array_equal(logits.argmax(axis=1), mlp.predict(x[val])):
        raise RuntimeError("ONNX export disagrees with sklearn on validation")
    meta={"dataset":"scikit-learn digits (8x8 grayscale)",
          "seed":seed,"original_count":len(ds.target),"deduplicated_count":len(y),
          "train_count":len(train),"calibration_count":len(calib),
          "validation_count":len(val),"test_count":len(test),
          "training_early_stopping":"internal split of train only",
          "source_validation_predictions_match":True,
          "architecture":[64,128,64,10],"preprocessing":"float32 pixels divided by 16"}
    (folder/"dataset.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    return meta
