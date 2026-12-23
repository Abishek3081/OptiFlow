import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np

class InspectIQAdapterTests(unittest.TestCase):
    def test_score_matches_inspectiq_formula(self):
        import torch
        import torch.nn.functional as F
        from optiflow.inspectiq_adapter import score_map
        fmap=torch.tensor([[[[1.,0.],[1.,1.]],[[0.,1.],[0.,0.]]]])
        bank=F.normalize(torch.tensor([[1.,0.],[0.,1.]]),dim=1)
        self.assertAlmostEqual(score_map(fmap,bank),0.)
        orthogonal=F.normalize(torch.tensor([[-1.,0.]]),dim=1)
        self.assertAlmostEqual(score_map(fmap,orthogonal),2.)
    def test_variant_profile_roundtrip(self):
        import torch
        from optiflow.inspectiq_adapter import save_profile,read_variant_profile
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"profile.npz"
            x=torch.arange(6,dtype=torch.float32).reshape(2,3)
            save_profile(path,x,.15)
            restored,threshold=read_variant_profile(path)
            self.assertTrue(torch.equal(x,restored))
            self.assertEqual(threshold,.15)
    def test_export_check(self):
        import torch
        from optiflow.inspectiq_adapter import check_export
        x=torch.ones((1,3,3,3))
        check_export(x,x+.00001)
        with self.assertRaises(AssertionError):
            check_export(x,x+1)

    @unittest.skipUnless(os.environ.get("OPTIFLOW_INSPECTIQ_ROOT"),"set OPTIFLOW_INSPECTIQ_ROOT to actual v2 source to run full smoke test")
    def test_synthetic_full_integration(self):
        import torch
        from PIL import Image
        from torchvision import models
        from optiflow.inspectiq_adapter import connect
        from optiflow.data import file_hash
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            root=d/"InspectIQ"
            shutil.copytree(Path(os.environ["OPTIFLOW_INSPECTIQ_ROOT"])/"src",root/"src",ignore=shutil.ignore_patterns("__pycache__"))
            profiles,_=connect(root)
            encoder=torch.nn.Sequential(*list(models.resnet18(weights=None).children())[:7]).eval()
            base=d/"base.pt"
            torch.save({"schema_version":1,"encoder_state_dict":encoder.state_dict(),
                         "patch_bank":torch.nn.functional.normalize(torch.randn(4,256),dim=1),
                         "thresholds":{"patch":.1}},base)
            rng=np.random.default_rng(42)
            normals=d/"normal"; normals.mkdir()
            for i in range(20):
                Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(normals/f"{i:02d}.png")
            tests=d/"test"
            for group in ("good","defective"):
                (tests/group).mkdir(parents=True)
                for i in range(2):
                    Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(tests/group/f"{i}.png")
            profiles.fit_profile("test-product",normals,base_model=base,root=root/"artifacts"/"products")
            original=root/"artifacts"/"products"/"test-product"/"model_bundle.pt"
            digest=file_hash(original)
            out=d/"run"
            res=subprocess.run([sys.executable,"-m","optiflow.inspectiq_benchmark",
                      "--inspectiq-root",str(root),"--product","test-product",
                      "--normal-dir",str(normals),"--test-dir",str(tests),"--output",str(out),
                      "--threads","2","--trials","1","--warmups","1","--quant-samples","4"],
                      capture_output=True,text=True,timeout=300)
            self.assertEqual(res.returncode,0,res.stdout+"\n"+res.stderr)
            r=json.loads((out/"report.json").read_text(encoding="utf-8"))
            self.assertEqual([v["status"] for v in r["results"]],["ok","ok","ok"],str(r["results"]))
            self.assertEqual(r["test_count"],4)
            self.assertEqual(file_hash(original),digest)
            self.assertTrue(r["original_profile_unchanged"])
            print("Synthetic three-variant test passed. No predictive-quality claims.",flush=True)
