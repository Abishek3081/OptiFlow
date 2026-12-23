import tempfile
import unittest
from pathlib import Path
import numpy as np
from optiflow.data import read_partition,check_partitions
from optiflow.metrics import classification_metrics,quality_gate,choose_candidate

class CoreTests(unittest.TestCase):
    def test_metrics(self):
        result=classification_metrics(np.array([0,0,1,1]),np.array([0,1,1,1]),2)
        self.assertEqual(result["confusion"],[[1,1],[0,2]])
        self.assertAlmostEqual(result["accuracy"],.75)
        self.assertAlmostEqual(result["macro_f1"],(2/3+4/5)/2)
    def test_invalid_class(self):
        with self.assertRaises(ValueError):
            classification_metrics(np.array([2]),np.array([0]),2)
    def test_partitions(self):
        a=np.array([[1.,2.],[3.,4.]],dtype=np.float32)
        with self.assertRaisesRegex(ValueError,"overlap"):
            check_partitions(a,a[:1])
        check_partitions(a,np.array([[5.,6.]],dtype=np.float32))
    def test_shape(self):
        with self.assertRaises(ValueError):
            check_partitions(np.zeros((2,3)),np.zeros((2,4)))
    def test_file_types(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"data.npz"
            np.savez(path,x=np.ones((2,4),dtype=np.float64),y=np.array([1,2]))
            with self.assertRaises(ValueError):
                read_partition(path)
    def test_quality_gate_and_selection(self):
        base={"variant":"fp32","status":"ok","accuracy":.95,"macro_f1":.95,"median_latency_ms":1.,"model_bytes":100}
        bad={"variant":"bad","status":"ok","accuracy":.94,"macro_f1":.8,"median_latency_ms":.1,"model_bytes":2}
        good={"variant":"int8","status":"ok","accuracy":.945,"macro_f1":.945,"median_latency_ms":.98,"model_bytes":30}
        self.assertFalse(quality_gate(bad,base,.01))
        self.assertEqual(choose_candidate([base,bad,good],.01),"int8")
        self.assertFalse(bad["validation_eligible"])
        self.assertEqual(choose_candidate([base,bad],.01),"fp32")
    def test_size_objective(self):
        base={"variant":"fp32","status":"ok","accuracy":.95,"macro_f1":.95,"median_latency_ms":1,"model_bytes":100}
        small={"variant":"int8","status":"ok","accuracy":.95,"macro_f1":.95,"median_latency_ms":2,"model_bytes":30}
        self.assertEqual(choose_candidate([base,small],.01,"latency"),"fp32")
        self.assertEqual(choose_candidate([base,small],.01,"size"),"int8")
    def test_failed_candidate(self):
        base={"variant":"fp32","status":"ok","accuracy":.9,"macro_f1":.9,"median_latency_ms":1,"model_bytes":100}
        self.assertEqual(choose_candidate([base,{"variant":"int8","status":"failed"}],.01),"fp32")
