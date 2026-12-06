"""CPU tests only: no CUDA, checkpoint loading or dataset inference."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import numpy as np
import torch
from multilayer import combine, LayerExtractor, LAYERS
import multilayer_protocol as p
import multilayer_runtime as r

class FeatureTests(unittest.TestCase):
    def test_unit_mean_and_contiguous(self):
        outputs={5:torch.tensor([[3.,0.],[0.,4.]]),8:torch.tensor([[0.,8.],[2.,0.]]),
                 11:torch.tensor([[1.,1.],[1.,1.]])}
        actual=combine(outputs,[5,8,11])
        np.testing.assert_allclose(actual,np.full((2,2),1/np.sqrt(2)),atol=1e-6)
        self.assertTrue(actual.flags.c_contiguous)
        self.assertEqual(actual.dtype,np.float32)

    def test_single_layer_is_unchanged(self):
        x=torch.arange(12,dtype=torch.float32).reshape(3,4).T
        np.testing.assert_array_equal(combine({11:x},[11]),x.numpy())
        self.assertTrue(combine({11:x},[11]).flags.c_contiguous)

    def test_degenerate_and_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            combine({5:torch.ones(2,3),11:-torch.ones(2,3)},[5,11])
        with self.assertRaises(ValueError):
            combine({11:torch.tensor([[float("nan")]])},[11])

    def test_layer_indices_and_mask_source(self):
        calls=[]
        class Model:
            def get_intermediate_layers(self,x,n,norm):
                calls.append((n,norm))
                return tuple(torch.full((1,4,384),float(i+1)) for i in n)
        e=LayerExtractor.__new__(LayerExtractor)
        e.view=SimpleNamespace(model=Model(),device="cpu",
            prepare_image=lambda image:(torch.zeros(3,28,28),(2,2)),
            compute_background_mask=lambda raw,grid,**kwargs:raw[:,0]==12)
        for v in LAYERS:
            f,raw,grid,_=e.extract(None,v)
            self.assertEqual(calls[-1],(sorted(set(LAYERS[v])|{11}),True))
            self.assertTrue((raw==12).all())
            self.assertEqual(f.shape,(4,384))
            self.assertTrue(e.mask(raw,grid,v).all())

class ProtocolTests(unittest.TestCase):
    def test_fixed_schedule(self):
        jobs=list(p.schedule())
        self.assertEqual(len(jobs),180)
        self.assertEqual(sum(v=="ml6912" for *_,v in jobs),72)
        self.assertEqual(sum(v in ("l6","l9") for *_,v in jobs),36)
        self.assertTrue(all(k==1 for _,k,_,v in jobs if v in ("l6","l9")))
        self.assertEqual(len(list(p.schedule(stage="main"))),144)
        self.assertEqual(len(list(p.schedule(stage="ablation"))),54)

    def test_normal_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            p.safe_file(tmp,"candle/train/good/a.JPG",True)
            for name in ("candle/test/good/a.JPG","candle/ground_truth/bad/a.png",
                         "../a","/absolute","C:/a","candle/train/good/../../a"):
                with self.assertRaises(ValueError): p.safe_file(tmp,name,True)

    def test_normal_verification_never_reads_test_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/"data";source=root/"source";hub=root/"hub"
            hub.mkdir();(hub/"dummy.py").write_text("model")
            checkpoint=root/"weights";checkpoint.write_text("weights")
            names=[]
            for i in range(22):
                name=f"candle/train/good/{i:04}.JPG";names.append(name)
                target=data/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b"normal")
            code=[f"external/AnomalyDINO-main/src/{x}.py" for x in ("backbones","utils","post_eval")]
            code+=["tools/gpu_part2_metrics.py"]
            contract=dict(configuration=dict(code_sha256={n:p.digest(p.ROOT/n) for n in code},
                model_provenance=dict(checkpoint_sha256=p.digest(checkpoint),
                    source_sha256={"dummy.py":p.digest(hub/"dummy.py")})),
                data_files=[dict(file=n,bytes=6,sha256=p.digest(data/n)) for n in names]+
                           [dict(file="candle/test/bad/never_read.JPG",bytes=99,sha256="not-read")])
            contract["id"]=p.identity(contract)
            folder=source/"candle/1shot_seed0";folder.mkdir(parents=True)
            (source/"experiment.json").write_text(json.dumps(contract))
            manifest=dict(category="candle",shots=1,seed=0,short_edge=448,
                          calibration=names[:20],references=names[20:21])
            (folder/"manifest.json").write_text(json.dumps(manifest))
            (folder/"calibration.csv").write_text("file,score\n")
            (folder/"config.json").write_text("{}")
            stamp=dict(contract_id=contract["id"],artifacts={n:p.digest(folder/n) for n in p.SMALL_FILES[:3]})
            (folder/"complete.json").write_text(json.dumps(stamp))
            args=SimpleNamespace(source=source,data_root=data,hub_source=hub,checkpoint=checkpoint,categories=["candle"])
            original=p.digest
            def checked(path):
                self.assertNotIn("/test/",Path(path).as_posix())
                self.assertNotIn("/ground_truth/",Path(path).as_posix())
                return original(path)
            with patch.object(p,"digest",checked):
                _,runs=p.verify_sources(args,normal_only=True)
                self.assertEqual(len(runs),1)
            (data/names[0]).write_bytes(b"changed")
            with self.assertRaises(ValueError): p.verify_sources(args,normal_only=True)

    def test_paired_mask_mismatch(self):
        with self.assertRaises(ValueError):
            r.check_masks([dict(file="a",mask_sha256="1")],[dict(file="a",mask_sha256="2")])

    def test_resume_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);f=folder/"predictions.csv";f.write_text("original")
            r.atomic_json(folder/"inference_complete.json",dict(contract_id="id",artifacts={"predictions.csv":p.digest(f)}))
            self.assertTrue(r.shared.verify_inference(folder,"id"))
            f.write_text("changed")
            with self.assertRaises(AssertionError): r.shared.verify_inference(folder,"id")

if __name__=="__main__": unittest.main()

