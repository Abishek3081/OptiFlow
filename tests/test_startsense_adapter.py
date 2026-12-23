import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from optiflow.startsense_adapter import tokenize

class StartSenseAdapterTests(unittest.TestCase):
    def test_tokenizer_adapter(self):
        class FakeTokenizer:
            def __call__(self,texts,**kwargs):
                assert texts==["alpha","beta"]
                assert kwargs["max_length"]==16
                return {"input_ids":np.array([[1],[2]],dtype=np.int32),
                        "attention_mask":np.array([[1],[1]])}
        tokens=tokenize(FakeTokenizer(),[" ALPHA ","Beta"],16,True)
        self.assertEqual(tokens["input_ids"].dtype,np.int64)
        self.assertEqual(tokens["input_ids"].shape,(2,1))
    @unittest.skipUnless(os.environ.get("OPTIFLOW_STARTSENSE_ROOT"),"set OPTIFLOW_STARTSENSE_ROOT for offline smoke integration")
    def test_synthetic_bert_retrieval_roundtrip(self):
        import torch
        from transformers import BertConfig,BertModel,BertTokenizerFast
        from sentence_transformers import SentenceTransformer,models
        root=Path(os.environ["OPTIFLOW_STARTSENSE_ROOT"]).resolve()
        torch.manual_seed(42)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            backbone=d/"bert"
            backbone.mkdir()
            words=["[PAD]","[UNK]","[CLS]","[SEP]","[MASK]"]
            words+=sorted(set(re.findall(r"[a-z0-9]+",(root/".index"/"index.json").read_text(encoding="utf-8").lower())))
            vocab=backbone/"vocab.txt"
            vocab.write_text("\n".join(words)+"\n",encoding="utf-8")
            param="vocab" if "vocab" in inspect.signature(BertTokenizerFast).parameters else "vocab_file"
            tokenizer=BertTokenizerFast(**{param:str(vocab)},do_lower_case=True)
            tokenizer.save_pretrained(str(backbone))
            BertModel(BertConfig(vocab_size=len(tokenizer),hidden_size=24,num_hidden_layers=1,
                      num_attention_heads=3,intermediate_size=48,max_position_embeddings=128)).save_pretrained(str(backbone))
            trans=models.Transformer(str(backbone),max_seq_length=64)
            sentence=SentenceTransformer(modules=[trans,models.Pooling(24),models.Normalize()],device="cpu")
            model=d/"sentence"
            sentence.save(str(model))
            out=d/"run"
            result=subprocess.run([sys.executable,"-m","optiflow.startsense_benchmark",
                     "--startsense-root",str(root),"--output",str(out),"--model-path",str(model),
                     "--trials","1","--threads","2"],capture_output=True,text=True,timeout=300)
            self.assertEqual(result.returncode,0,result.stdout+"\n"+result.stderr)
            r=json.loads((out/"report.json").read_text(encoding="utf-8"))
            self.assertEqual([v["status"] for v in r["results"]],["ok","ok","ok"],str(r["results"]))
            self.assertTrue(r["original_index_unchanged"])
            self.assertGreater(r["query_count"],0)
            print("Synthetic BERT three-variant retrieval smoke test passed. No predictive-quality claims.")
