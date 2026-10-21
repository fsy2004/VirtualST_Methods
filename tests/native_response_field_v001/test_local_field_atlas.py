"""Independent invented principal-frame/first-adjoint contracts, UNEXECUTED."""
from dataclasses import replace
import unittest
from unittest import mock

import numpy as np
import torch

from virtualst.native_response_field_v001 import atlas
from virtualst.native_response_field_v001.atlas import local_frames,project_charts
from virtualst.native_response_field_v001.contracts import FieldSpec


def polar_reference(inventory,charts):
    """Independent NumPy thin-SVD polar factor, not the production root code."""
    result=[];k=charts.shape[2]
    for row in inventory:
        mixed=np.tensordot(row,charts,axes=(0,0))
        E=np.concatenate((np.eye(k),mixed),axis=0)
        left,_,right=np.linalg.svd(E,full_matrices=False)
        result.append(left@right)
    return np.stack(result)


def finite_difference(inventory,charts,adjoint,step=1e-6):
    gradient=np.empty_like(charts)
    for index in np.ndindex(charts.shape):
        plus=charts.copy();minus=charts.copy();plus[index]+=step;minus[index]-=step
        gradient[index]=np.sum((polar_reference(inventory,plus)-polar_reference(inventory,minus))*adjoint)/(2.*step)
    return gradient


class LocalFieldAtlasContracts(unittest.TestCase):
    def mixture(self):
        spec=FieldSpec(5,4,2,3,3)
        c=torch.tensor([[1.,0.,0.],[.15,.7,.15],[.2,.3,.5],[0.,0.,1.]],dtype=torch.float64)
        S=torch.tensor([[[.2,-.1],[.1,.3]],[[-.15,.25],[.35,-.05]],[[.4,.1],[-.2,.15]]],dtype=torch.float64)
        return spec,c,S

    def test_principal_frames_match_independent_SVD_for_unequal_mixtures(self):
        spec,c,S=self.mixture();F=local_frames(c,S,spec=spec)
        np.testing.assert_allclose(F.numpy(),polar_reference(c.numpy(),S.numpy()),atol=2e-13,rtol=2e-13)
        torch.testing.assert_close(F.transpose(-2,-1)@F,torch.eye(2,dtype=torch.float64).expand(4,-1,-1),atol=2e-13,rtol=2e-13)
        # The anchor block is the symmetric positive principal inverse root;
        # a triangular/Cholesky orthonormalization is a different chart recipe.
        torch.testing.assert_close(F[:,:2,:],F[:,:2,:].transpose(-2,-1),atol=2e-13,rtol=2e-13)
        self.assertTrue(bool((torch.linalg.eigvalsh(F[:,:2,:])>0).all()))

    def test_all_chart_parameter_VJPs_match_independent_finite_differences(self):
        spec,c,base=self.mixture();S=torch.nn.Parameter(base.clone())
        H=torch.tensor(np.sin(np.arange(32).reshape(4,4,2)+.2),dtype=torch.float64)
        gradient=torch.autograd.grad((local_frames(c,S,spec=spec)*H).sum(),S)[0]
        expected=finite_difference(c.numpy(),base.numpy(),H.numpy())
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertTrue(bool((gradient.abs().sum(dim=(1,2))>1e-8).all()))
        np.testing.assert_allclose(gradient.numpy(),expected,atol=3e-8,rtol=3e-7)

    def test_zero_charts_repeated_spectrum_has_exact_finite_first_adjoint(self):
        spec,c,base=self.mixture();S=torch.zeros_like(base,requires_grad=True)
        H=torch.tensor(np.cos(np.arange(32).reshape(4,4,2)*.31),dtype=torch.float64)
        F=local_frames(c,S,spec=spec);gradient=torch.autograd.grad((F*H).sum(),S)[0]
        expected=np.einsum('nc,nrk->crk',c.numpy(),H[:,2:,:].numpy())
        exact=np.concatenate((np.eye(2),np.zeros((2,2))),axis=0)
        np.testing.assert_allclose(F.detach().numpy(),np.broadcast_to(exact,(4,4,2)),atol=2e-14,rtol=2e-14)
        np.testing.assert_allclose(gradient.numpy(),expected,atol=2e-14,rtol=2e-14)
        np.testing.assert_allclose(gradient.numpy(),finite_difference(c.numpy(),S.detach().numpy(),H.numpy()),atol=3e-8,rtol=3e-7)

    def test_nonzero_repeated_root_spectrum_uses_stable_Sylvester_adjoint(self):
        spec=FieldSpec(4,4,2,2,2)
        c=torch.tensor([[1.,0.],[.3,.7],[0.,1.]],dtype=torch.float64)
        S=torch.stack((.2*torch.eye(2,dtype=torch.float64),-.4*torch.eye(2,dtype=torch.float64))).requires_grad_(True)
        H=torch.tensor(np.sin(np.arange(24).reshape(3,4,2)+.7),dtype=torch.float64)
        gradient=torch.autograd.grad((local_frames(c,S,spec=spec)*H).sum(),S)[0]
        np.testing.assert_allclose(gradient.numpy(),finite_difference(c.numpy(),S.detach().numpy(),H.numpy()),atol=3e-8,rtol=3e-7)

    def test_two_contexts_span_two_gene_directions_with_one_local_coordinate(self):
        spec=FieldSpec(2,2,1,2,2)
        F=local_frames(torch.eye(2,dtype=torch.float64),torch.tensor([[[1.]],[[-1.]]],dtype=torch.float64),spec=spec)
        expected=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
        np.testing.assert_allclose(F[:,:,0].numpy(),expected,atol=2e-15,rtol=2e-15)
        self.assertEqual(np.linalg.matrix_rank(F[:,:,0].numpy()),2)
        # G=D=2 here: this is greater global direction capacity, not equal
        # global rank or a measured predictive improvement over a common frame.

    def test_invalid_inventory_and_chart_domains_are_rejected(self):
        spec,c,S=self.mixture()
        bad_inventory=[c.clone().requires_grad_(True),c.float(),c[:,:2],c[:0],
            torch.tensor([[1.1,-.1,0.]],dtype=torch.float64),torch.full((1,3),.2,dtype=torch.float64),
            torch.tensor([[float('nan'),0.,1.]],dtype=torch.float64)]
        for value in bad_inventory:
            with self.subTest(inventory_shape=tuple(value.shape),dtype=value.dtype):
                with self.assertRaises(ValueError):local_frames(value,S,spec=spec)
        for value in (S.float(),S[:2],S*10.,torch.full_like(S,float('inf'))):
            with self.subTest(chart_shape=tuple(value.shape),dtype=value.dtype):
                with self.assertRaises(ValueError):local_frames(c,value,spec=spec)
        with self.assertRaises(TypeError):local_frames(c,S,spec=object())

    def test_array_bound_is_checked_before_frame_or_root_allocation(self):
        spec=FieldSpec(2,2,1,1,2,max_array_bytes=40)
        c=torch.ones((4,1),dtype=torch.float64);S=torch.zeros((1,1,1),dtype=torch.float64)
        with mock.patch.object(atlas.torch,'einsum',side_effect=AssertionError('mixed chart allocated before bound')):
            with self.assertRaisesRegex(MemoryError,'before'):local_frames(c,S,spec=spec)
        with mock.patch.object(atlas.torch,'isfinite',side_effect=AssertionError('input numeric workspace allocated before bound')):
            with self.assertRaises(MemoryError):project_charts(S,S,.1,spec=replace(spec,max_array_bytes=7))

    def test_higher_order_request_is_explicitly_unsupported(self):
        spec,c,S=self.mixture();S.requires_grad_(True)
        with self.assertRaisesRegex(RuntimeError,'first-order VJP only'):
            torch.autograd.grad(local_frames(c,S,spec=spec).sum(),S,create_graph=True)

    def test_projection_zero_inside_and_outside_matches_independent_ball_formula(self):
        spec=FieldSpec(3,3,1,3,2,beta=.5)
        S=torch.nn.Parameter(torch.tensor([[[.2],[.1]],[[.1],[-.1]],[[0.],[0.]]],dtype=torch.float64))
        target=torch.tensor([[[0.],[0.]],[[.1],[.2]],[[3.],[-4.]]],dtype=torch.float64)
        gradient=(S.detach()-target).requires_grad_(True);before=S.detach().clone();g_before=gradient.detach().clone()
        actual=project_charts(S,gradient,1.,spec=spec)
        expected=target.numpy().copy()
        for chart in expected:
            norm=np.linalg.norm(chart)
            if norm>.5:chart*=.5/norm
        np.testing.assert_allclose(actual.numpy(),expected,atol=2e-15,rtol=2e-15)
        self.assertTrue(torch.equal(actual[0],torch.zeros_like(actual[0])))
        self.assertFalse(actual.requires_grad);self.assertIsNone(actual.grad_fn)
        self.assertTrue(torch.equal(S.detach(),before));self.assertTrue(torch.equal(gradient.detach(),g_before))
        self.assertTrue(bool((torch.linalg.vector_norm(actual,dim=(1,2))<=spec.beta+2e-15).all()))
        # The returned boundary proposal is directly admissible by local_frames.
        self.assertEqual(tuple(local_frames(torch.eye(3,dtype=torch.float64),actual,spec=spec).shape),(3,3,1))
        # Every proposal entry is finite although its ordinary norm overflows.
        huge_spec=replace(spec,morphotypes=1)
        huge=project_charts(torch.zeros((1,2,1),dtype=torch.float64),torch.full((1,2,1),-1.7e308,dtype=torch.float64),1.,spec=huge_spec)
        np.testing.assert_allclose(huge.numpy(),np.full((1,2,1),.5/np.sqrt(2.)),atol=2e-15,rtol=2e-15)

    def test_projection_rejects_invalid_gradients_rates_and_overflow(self):
        spec,c,S=self.mixture()
        for value in (S.float(),S[:2],torch.full_like(S,float('nan'))):
            with self.assertRaises(ValueError):project_charts(S,value,.1,spec=spec)
        for rate in (0.,-1.,float('nan'),float('inf'),True):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):project_charts(S,S,rate,spec=spec)
        with self.assertRaises(FloatingPointError):project_charts(S,torch.full_like(S,1e308),1e308,spec=spec)


if __name__=='__main__':unittest.main()
