"""Constructed IO/leakage contracts; no actual scientific payloads or models."""
from pathlib import Path
import gzip
import importlib.util
import json
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('fusion_native_io_v001',ROOT/'tools/research_hub_20261016/fusion_native_io_v001.py')
io=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=io
spec.loader.exec_module(io)


def raw(name,values):
    text='spot\ta\tb\tc\n1x1\t'+'\t'.join(str(v) for v in values)+'\n'
    return io.parse_count_payload(gzip.compress(text.encode()),case_id=name,patient_id=name,
                                  support_ids=('1x1',))


class IOTests(unittest.TestCase):
    def test_selection_survives_json_card_boundary(self):
        scratch=ROOT/'work/research_hub_20261016/fusion_io_testtmp';scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as name:
            root=Path(name);p=root/'selection.tsv'
            p.write_text('x\ty\tpixel_x\tpixel_y\n'+''.join(f'{i}\t1\t{i}.0\t20.0\n' for i in range(1,17)),encoding='utf-8')
            card=dict(seed=20261017,support_policy=dict(fit=16,held=32),cases=[dict(case_id='A1',role='fit',width=100,height=100,selection=io.pin_file(p,'selection.tsv'))])
            plan=io.RealInputs(root,card,ledger=[]).selection('A1')
            persisted=json.loads(io.canonical(plan))
            self.assertEqual(plan,persisted)
            self.assertEqual(io.RealInputs(root,json.loads(io.canonical(card)),ledger=[]).selection('A1'),persisted)

    def test_full_fit_universe_and_zero_missing_distinction(self):
        p=gzip.compress(b'spot\ta\tb\n1x1\t0\t3\n9x9\t4\t5\n')
        result=io.parse_count_payload(p,case_id='fit',patient_id='patient',support_ids=('1x1','2x2'))
        self.assertEqual(result.gene_ids,('a','b'))
        self.assertTrue(result.observed[0,0]);self.assertEqual(result.counts[0,0],0)
        self.assertFalse(result.observed[1].any());self.assertTrue(np.isnan(result.counts[1]).all())
        y,m=result.subset(('b','missing'))
        self.assertEqual(y[0,0],3);self.assertFalse(m[:,1].any())
        self.assertEqual(result.metadata['gzip_traversals'],1)

    def test_count_integrity_duplicate_fraction_and_caps(self):
        bad=[b'spot\ta\ta\n1x1\t1\t2\n',b'spot\ta\n1x1\t1\n1x1\t2\n',
             b'spot\ta\n1x1\t1.5\n',b'spot\ta\n1x1\t-1\n',b'spot\ta\n1x1\t1\t2\n']
        for text in bad:
            with self.assertRaises(ValueError):
                io.parse_count_payload(gzip.compress(text),case_id='a',patient_id='p',support_ids=('1x1',))
        with self.assertRaises(ValueError):
            io.parse_count_payload(gzip.compress(b'spot\ta\n1x1\t1\n'),case_id='a',patient_id='p',support_ids=('1x1',),max_decompressed_bytes=4)
        for token in ('nan','inf','-2','9007199254740993'):
            with self.assertRaises(ValueError):io.native_integer(token)
        self.assertEqual(io.native_integer('2.0e1'),20)

    def test_panel_cannot_consume_validation_values(self):
        a,b,c=raw('a',(8,1,0)),raw('b',(4,2,0)),raw('c',(0,0,900000))
        genes,pin=io.select_panel([a,b,c],training_ids=('a','b'),size=2)
        self.assertEqual(genes,('a','b'))
        self.assertEqual(pin['training_case_ids'],['a','b'])
        changed=raw('c',(9999999,10000000,0))
        self.assertEqual(io.select_panel([a,b,changed],training_ids=('a','b'),size=2),(genes,pin))
        self.assertEqual(io.select_panel([a,b,c],training_ids=('a','c'),size=1)[0],('c',))

    def test_held_header_is_unavailable_before_seal_and_read_once(self):
        scratch=ROOT/'work/research_hub_20261016/fusion_io_testtmp';scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as name:
            root=Path(name);output=root/'out';output.mkdir()
            count=root/'held.tsv.gz';count.write_bytes(gzip.compress(b'spot\ta\tb\n1x1\t0\t7\n'))
            card=dict(card_id='new-card',cases=[dict(case_id='held',patient_id='p',role='held',counts=io.pin_file(count,'held.tsv.gz'))])
            ledger=[];inputs=io.RealInputs(root,card,ledger=ledger)
            plan={'support_ids':['1x1']}
            with self.assertRaises(ValueError):inputs.counts('held',plan,genes=('a',))
            self.assertEqual(ledger,[])
            predicted=root/'prediction.bin';predicted.write_bytes(b'constructed prediction fixture')
            with self.assertRaises(ValueError):io.HeldGate(card_id='new-card',expected_keys={('m','held'),('n','held')},predictions={('m','held'):predicted},output=output)
            gate=io.HeldGate(card_id='new-card',expected_keys={('m','held')},predictions={('m','held'):predicted},output=output)
            result=inputs.counts('held',plan,genes=('a','b'),gate=gate)
            self.assertEqual(result.counts.tolist(),[[0.,7.]])
            with self.assertRaises(ValueError):inputs.counts('held',plan,genes=('a','b'),gate=gate)
            self.assertEqual(sum(row['event']=='COUNT_GZIP_TRAVERSAL' for row in ledger),1)

    def test_modified_prediction_blocks_truth(self):
        scratch=ROOT/'work/research_hub_20261016/fusion_io_testtmp';scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as name:
            root=Path(name);p=root/'p';p.write_bytes(b'original')
            gate=io.HeldGate(card_id='new',expected_keys={('m','held')},predictions={('m','held'):p},output=root)
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):gate.consume('held')
            self.assertFalse((root/'held_read_held.json').exists())

    def test_raw_full_final_tokens_without_random_four_feature_fusion(self):
        import torch
        from virtualst.he_st_native_geometry_v001.geometry import build_geometry
        from virtualst.he_st_native_learner_v001.contracts import ImageInput
        class Fake(torch.nn.Module):
            def forward_features(self,views):
                return torch.arange(2*197*768,dtype=torch.float32).reshape(2,197,768)
        image=ImageInput(np.zeros((28,28,3),dtype=np.uint8),build_geometry(source_id='fixture',image_id='image',
            image_width=28,image_height=28,support_ids=('s',),centers_xy=np.array([[14.,14.]]),window_side=28,tokens_per_side=14))
        model=Fake().eval();ledger=[]
        feature=io.extract_final_tokens(model,image,device='cpu',check_budget=lambda:None,ledger=ledger)
        self.assertEqual(feature.shape,(len(image.geometry.atoms),1536))
        window=image.geometry.windows[0];j=window.global_cols[0]
        self.assertEqual(feature[j,0],(window.local_token_indices[0]+1)*768)
        self.assertEqual(feature[j,768],(197+window.context_token_indices[0]+1)*768)
        self.assertEqual(sum(x['event']=='FROZEN_TOKEN_FORWARD' for x in ledger),len(image.geometry.windows))


if __name__=='__main__':unittest.main()
