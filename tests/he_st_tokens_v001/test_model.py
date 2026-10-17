import unittest
import numpy as np
import torch
from torch import nn
from virtualst.he_st_tokens_v001.contract import TokenHOnlyInputs, NativeScoreRecord
from virtualst.he_st_tokens_v001.geometry import TokenGeometry
from virtualst.he_st_tokens_v001.model import NativeTokenAdapter
from virtualst.he_st_measure_v001.score import masked_score

PRIMITIVE_COUNTS = {"fake_backbone_constructions": 0, "fake_forward_features": 0, "native_score_backward": 0,
                    "optimizer_updates": 0, "actual_base_loads": 0, "actual_weight_reads": 0}


class FakeBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim,dim)
        self.mlp = nn.Sequential(nn.Linear(dim,2*dim),nn.SiLU(),nn.Linear(2*dim,dim))

    def forward(self, x):
        x = x + .1*self.attn(x)
        return x + .1*self.mlp(x)


class FakeBackbone(nn.Module):
    def __init__(self, dim=6):
        super().__init__()
        PRIMITIVE_COUNTS["fake_backbone_constructions"] += 1
        self.stem = nn.Linear(3,dim)
        self.blocks = nn.ModuleList([FakeBlock(dim) for _ in range(12)])
        self.norm = nn.LayerNorm(dim)
        self.calls = 0
        self.branch_shift = [0.,0.]

    def forward_features(self, views):
        PRIMITIVE_COUNTS["fake_forward_features"] += 1
        self.calls += 1
        patches = torch.nn.functional.avg_pool2d(views,16).flatten(2).transpose(1,2)
        x = self.stem(patches)
        position = torch.linspace(-1.,1.,196, device=x.device)[None,:,None]
        x = x + position*torch.linspace(.1,.9,x.shape[-1], device=x.device)[None,None,:]
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        shifts = torch.tensor(self.branch_shift, dtype=x.dtype, device=x.device)[:,None,None]
        direction = torch.linspace(-.7,.9,x.shape[-1], device=x.device)[None,None,:]
        x = x + shifts*direction
        return torch.cat((x.mean(1,keepdim=True),x),dim=1)

    def forward(self, views):
        raise AssertionError("adapter must call forward_features exactly once, never model(x)")


def fixture(dim=6):
    torch.manual_seed(71)
    backbone = FakeBackbone(dim)
    adapter = NativeTokenAdapter(backbone, embedding_dim=dim, hidden=9, device="cpu")
    yy,xx = np.indices((448,448))
    canvas = np.stack((xx%256, yy%256, (xx+2*yy)%256),axis=-1).astype(np.uint8)
    image = TokenHOnlyInputs(canvas, adapter.geometry, input_id="constructed_canvas", section_id="constructed_section")
    y = np.array([[3.,0.,1.],[1.,np.nan,2.],[0.,2.,1.],[2.,1.,0.]])
    record = NativeScoreRecord(image,y,np.isfinite(y),np.array([.1,.2,.3,.4]),truth_input_id="constructed_truth")
    return adapter,image,record


class ModelTests(unittest.TestCase):
    def test_one_feature_call_positive_shapes_and_cpu64_bridge(self):
        model,image,_ = fixture()
        out = model(image)
        self.assertEqual(model.backbone.calls,1)
        for name,shape in (("sequence",(2,197,6)),("local_tokens",(196,6)),("context_tokens",(196,6)),
                           ("mapped_context_tokens",(196,6)),("V_device",(196,2)),("mu",(4,3))):
            self.assertEqual(tuple(out[name].shape),shape)
        self.assertEqual(out["V_device"].dtype,torch.float32)
        self.assertEqual(out["V_cpu"].dtype,torch.float64)
        self.assertEqual(out["mu"].dtype,torch.float64)
        self.assertIsNotNone(out["V_cpu"].grad_fn)
        self.assertTrue(bool((out["mu"]>0).all()))
        torch.testing.assert_close(out["B_cpu"].sum(1),torch.ones(2,dtype=torch.float64),atol=1e-15,rtol=0)
        self.assertEqual(model.last_cost["V_to_cpu64_calls"],1)

    def test_same_native_score_backward_reaches_both_branches_and_selected_groups(self):
        model,image,record = fixture()
        out = model(image)
        masked_score(out["mu"],record,kappa=2.,beta=0.,neural_penalty=0.).backward()
        PRIMITIVE_COUNTS["native_score_backward"] += 1
        for name in ("local_tokens","context_tokens","mapped_context_tokens"):
            grad = out[name].grad
            self.assertIsNotNone(grad,name)
            self.assertTrue(bool(torch.isfinite(grad).all()),name)
            self.assertGreater(float(grad.abs().sum()),0.,name)
        for prefix in ("backbone.blocks.11.attn.","backbone.blocks.11.mlp.","backbone.norm."):
            grads = [p.grad for n,p in model.named_parameters() if n.startswith(prefix)]
            self.assertTrue(grads)
            self.assertGreater(sum(float(g.abs().sum()) for g in grads if g is not None),0.)
        for name,param in model.backbone.named_parameters():
            expected = name.startswith("blocks.11.") or name.startswith("norm.")
            self.assertEqual(param.requires_grad,expected,name)
            if not expected:
                self.assertIsNone(param.grad,name)
        self.assertEqual(model.profile_logits.grad.dtype,torch.float64)

    def test_each_feature_branch_changes_native_mu(self):
        model,image,_ = fixture()
        baseline = model(image)["mu"].detach()
        for shifts in ([1.,0.],[0.,1.]):
            model.backbone.branch_shift = shifts
            changed = model(image)["mu"].detach()
            self.assertGreater(float((changed-baseline).abs().max()),1e-6)

    def test_eval_seed_and_no_global_rng_consumption(self):
        torch.manual_seed(5)
        backbone = FakeBackbone()
        before = torch.random.get_rng_state().clone()
        model = NativeTokenAdapter(backbone,embedding_dim=6,hidden=9,device="cpu")
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        model.train(True)
        self.assertTrue(all(not module.training for module in model.modules()))
        _,image,_ = fixture()
        torch.testing.assert_close(model(image)["mu"],model(image)["mu"],rtol=0,atol=0)

    def test_selected_state_exact_and_reload_prediction(self):
        model,image,_ = fixture()
        state = model.selected_state_dict()
        self.assertNotIn("backbone.stem.weight",state)
        self.assertIn("backbone.blocks.11.attn.weight",state)
        self.assertIn("profile_logits",state)
        clone,_,_ = fixture()
        clone.load_selected_state_dict(state)
        torch.testing.assert_close(model(image)["mu"],clone(image)["mu"],rtol=0,atol=0)
        altered = dict(state)
        altered["unknown"] = torch.zeros(1)
        with self.assertRaises(ValueError):
            clone.load_selected_state_dict(altered)
        altered = dict(state)
        altered["profile_logits"] = altered["profile_logits"].float()
        with self.assertRaises(ValueError):
            clone.load_selected_state_dict(altered)

    def test_invalid_sequence_profile_and_geometry_rejected(self):
        model,image,_ = fixture()
        model.backbone.forward_features = lambda x: torch.zeros((2,196,6))
        with self.assertRaises(ValueError):
            model(image)
        with self.assertRaises(ValueError):
            NativeTokenAdapter(FakeBackbone(),embedding_dim=6,device="cpu",B_init=((.3,.3,.4),(.3,.3,.4)))
        with self.assertRaises(TypeError):
            model(np.zeros((448,448,3),dtype=np.uint8))

    def test_parameter_report_matches_selected_state(self):
        model,_,_ = fixture(8)
        report = model.parameter_report()
        self.assertEqual(report["trainable_numel"],sum(v.numel() for v in model.selected_state_dict().values()))
        self.assertGreater(report["frozen_numel"],report["trainable_numel"])
        self.assertEqual(model.architecture()["native_device"],"cpu")

    def test_underflow_in_positive_fields_or_profiles_fails_explicitly(self):
        for field in ("gate", "amplitude", "profile"):
            with self.subTest(field=field):
                model,image,_ = fixture()
                with torch.no_grad():
                    if field == "gate":
                        model.gate.weight.zero_()
                        model.gate.bias.copy_(torch.tensor([1000.,-1000.]))
                    elif field == "amplitude":
                        model.amplitude.weight.zero_()
                        model.amplitude.bias.fill_(-1000.)
                    else:
                        model.profile_logits.copy_(torch.tensor([[1000.,-1000.,0.],[-1000.,1000.,0.]],dtype=torch.float64))
                with self.assertRaisesRegex(ValueError,"strictly positive.*underflow"):
                    model(image)
