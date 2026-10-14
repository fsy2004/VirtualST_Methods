"""Constructed source/base invariants and independent diagnostic arithmetic."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
import unittest

import torch

from src.virtualst.data import persist_prediction
from src.virtualst.model import CountQueryEstimator,Prediction
from src.virtualst.observation import ImageCase
from src.virtualst.residual_development import (verify_pins,verify_shared_base,
    compare_base_field,mechanism_diagnostics,_residual_from_base)

torch.set_num_threads(1)


class ResidualDevelopmentChecks(unittest.TestCase):
    def test_source_identity_rejects_changes_and_escape(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)/'source.py';p.write_bytes(b'constructed source')
            pin=dict(path=p.name,bytes=p.stat().st_size,sha256=sha256(p.read_bytes()).hexdigest())
            verify_pins(folder,[pin])
            p.write_bytes(b'changed source')
            with self.assertRaises(ValueError):verify_pins(folder,[pin])
            with self.assertRaises(ValueError):verify_pins(folder,[dict(pin,path='../escape')])

    def test_base_value_and_trainable_scope_cannot_drift(self):
        image=ImageCase('tiny','group',('i0','i1'),torch.eye(2,dtype=torch.float64),
            torch.tensor([[0,1]]),'tiny','native','constructed H&E')
        base=CountQueryEstimator(2,('g0','g1'),torch.eye(2,dtype=torch.float64),('g0',),
            assay='tiny',support='native',prior_source='fixed q',family='direct_mlp',hidden_width=2)
        base.fit_preprocessing([image])
        for family in ('residual_explicit','residual_tangent','residual_state'):
            model,names=_residual_from_base(base,family)
            self.assertIn('residual_drive.bias',names)
            verify_shared_base(model,base)
            model.intercept.requires_grad_(True)
            with self.assertRaises(ValueError):verify_shared_base(model,base)
            model.intercept.requires_grad_(False)
            with torch.no_grad():model.intercept[0]+=1
            with self.assertRaises(ValueError):verify_shared_base(model,base)

    def test_diagnostic_matches_scalar_count_response_without_truth(self):
        dtype=torch.float64
        base=Prediction('tiny',('i',),('g',),torch.zeros((1,1),dtype=dtype),
            torch.tensor([[2.1]],dtype=dtype),dict())
        new=Prediction('tiny',('i',),('g',),torch.tensor([[.2]],dtype=dtype),
            torch.tensor([[2.3]],dtype=dtype),dict())
        model=SimpleNamespace(descriptors=torch.ones((1,1),dtype=dtype),adapter_bound=0.,
            gene_adapter=torch.zeros((1,1),dtype=dtype),anchor_index=torch.tensor([0]),
            alpha=torch.tensor([.5],dtype=dtype),mu=torch.tensor(1.,dtype=dtype))
        d=mechanism_diagnostics(new,base,model)
        self.assertAlmostEqual(d['base_anchor_curvature_over_mu_max'],.5)
        self.assertAlmostEqual(d['moment_to_mu_correction_norm'],.5*math.expm1(.2)/.2)
        self.assertAlmostEqual(d['nonlinear_remainder_to_mu_correction_norm'],.5*(math.expm1(.2)-.2)/.2)
        self.assertAlmostEqual(d['mean_field_relative_l2_to_base'],math.expm1(.2))

    def test_inherited_field_rejects_changed_values_or_ids(self):
        p=Prediction('tiny',('i',),('g',),torch.zeros((1,1),dtype=torch.float64),
            torch.zeros((1,1),dtype=torch.float64),dict(converged=True))
        with TemporaryDirectory() as folder:
            path=Path(folder)/'old.npz';persist_prediction(p,path,model_id='constructed')
            identity=sha256(path.read_bytes()).hexdigest()
            self.assertEqual(compare_base_field(p,path,identity),0.)
            changed=Prediction('tiny',('i',),('g',),torch.ones((1,1),dtype=torch.float64),p.state,p.diagnostics)
            with self.assertRaises(ValueError):compare_base_field(changed,path,identity)
            changed=Prediction('tiny',('other',),('g',),p.log_mean,p.state,p.diagnostics)
            with self.assertRaises(ValueError):compare_base_field(changed,path,identity)


if __name__=='__main__':unittest.main(verbosity=2)
