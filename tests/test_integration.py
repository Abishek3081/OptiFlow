import tempfile
import json
import unittest
from pathlib import Path
from optiflow.demo import prepare_demo
from optiflow.runner import run

class IntegrationTests(unittest.TestCase):
    def test_demo_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            data=root/"inputs"
            meta=prepare_demo(data)
            self.assertTrue(meta["source_validation_predictions_match"])
            self.assertGreater(meta["test_count"],100)
            out=root/"run"
            r=run(data/"fp32.onnx",data/"calibration.npz",data/"validation.npz",
                  data/"test.npz",out,threads=1,repeats=15,warmups=3,trials=1)
            self.assertGreater(r["held_out"]["fp32"]["accuracy"],.9)
            self.assertTrue(any(v["status"]=="ok" and v["variant"].startswith("int8") for v in r["validation"]))
            self.assertEqual(json.loads((out/"selection.json").read_text())["selected"],r["selected_variant"])
            self.assertEqual(json.loads((out/"report.json").read_text())["selected_variant"],r["selected_variant"])
            self.assertGreater(r["held_out"]["selected"]["sampled_peak_process_rss_bytes"],0)
            with self.assertRaises(FileExistsError):
                run(data/"fp32.onnx",data/"calibration.npz",data/"validation.npz",data/"test.npz",out,
                    threads=1,repeats=2,warmups=1,trials=1)
