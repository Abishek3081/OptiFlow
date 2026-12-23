"""Post-training quantization; no claim of universal operator coverage."""
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantType, QuantFormat,
                                      quantize_dynamic, quantize_static, CalibrationMethod)

def validate_model(path):
    model=onnx.load(str(path),load_external_data=False)
    if any(t.data_location==onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        raise ValueError("external tensor data is not supported in phase 1")
    onnx.checker.check_model(model)
    return model

class Reader(CalibrationDataReader):
    def __init__(self,name,x):
        self.name=name
        self.x=x
        self.rewind()
    def get_next(self):
        try:
            i=next(self.indices)
            return {self.name: self.x[i:i+1]}
        except StopIteration:
            return None
    def rewind(self):
        self.indices=iter(range(len(self.x)))

def inspect_quantized(path):
    model=validate_model(path)
    ops=[n.op_type for n in model.graph.node]
    count=sum(o in {"QuantizeLinear","DequantizeLinear","DynamicQuantizeLinear","MatMulInteger",
                    "QLinearMatMul","QLinearConv","ConvInteger","DynamicQuantizeMatMul"} for o in ops)
    if not count:
        raise RuntimeError("quantization produced no recognized quantized operators")
    return {"quantization_related_nodes":count,"operators":dict(sorted((o,ops.count(o)) for o in set(ops)))}

def make_variants(fp32,folder,calibration):
    # Independent candidate failures are recorded instead of aborting the baseline.
    result={}
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    session=ort.InferenceSession(str(fp32),sess_options=options,providers=["CPUExecutionProvider"])
    inputs=session.get_inputs()
    if len(inputs)!=1 or len(session.get_outputs())!=1 or inputs[0].type!="tensor(float)":
        raise ValueError("phase 1 supports one float32 tensor input and one logits output")
    name=inputs[0].name
    del session
    for variant in ("int8_dynamic","int8_static"):
        path=folder/f"{variant}.onnx"
        try:
            if variant=="int8_dynamic":
                quantize_dynamic(str(fp32),str(path),weight_type=QuantType.QInt8,op_types_to_quantize=["MatMul","Gemm"])
            else:
                quantize_static(str(fp32),str(path),Reader(name,calibration),
                    quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8,calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=["MatMul","Gemm","Conv"])
            result[variant]={"path":path,"graph":inspect_quantized(path)}
        except Exception as e:
            if path.exists(): path.unlink()
            result[variant]={"error":f"{type(e).__name__}: {e}"}
    return result
