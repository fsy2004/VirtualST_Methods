"""Authored positive-capability/count-block contracts; execution not released yet."""
import unittest
import numpy as np
import torch
from virtualst.native_response_field_v001.contracts import FieldSpec
from virtualst.native_response_field_v001.atlas import local_frames
from virtualst.native_response_field_v001.decoder import field_coordinates,gene_correction,native_mean_block


class LocalFieldDecoderContracts(unittest.TestCase):
    def test_finite_coordinates_reject_nonfinite_orthonormal_projection(self):
        spec=FieldSpec(3,3,2,1,2);q=2.**-.5
        frames=torch.tensor([[[q,q],[-q,q],[0.,0.]]],dtype=torch.float64)
        z=torch.full((1,2),1.7e308,dtype=torch.float64)
        with self.assertRaisesRegex(FloatingPointError,'shared field coordinates'):
            field_coordinates(z,frames,spec=spec)

    def test_two_morphologies_express_two_gene_directions_at_one_local_coordinate(self):
        spec=FieldSpec(2,2,1,2,2)
        inventory=torch.eye(2,dtype=torch.float64);charts=torch.tensor([[[1.]],[[-1.]]],dtype=torch.float64)
        F=local_frames(inventory,charts,spec=spec);z=torch.ones((2,1),dtype=torch.float64)
        u=field_coordinates(z,F,spec=spec);W=torch.eye(2,dtype=torch.float64)
        actual=native_mean_block(torch.full((2,2),10.,dtype=torch.float64),u,W,0,2,c_R=2.**.5,alpha=1.,spec=spec)
        torch.testing.assert_close(actual,torch.tensor([[11.,11.],[11.,9.]],dtype=torch.float64),atol=1e-12,rtol=1e-12)
        self.assertEqual(int(torch.linalg.matrix_rank(actual-10.)),2)

    def test_blocked_decoder_matches_independent_dense_numpy_with_unequal_coordinates(self):
        spec=FieldSpec(5,3,2,2,4)
        c=torch.tensor([[1.,0.],[.2,.8],[0.,1.]],dtype=torch.float64)
        S=torch.tensor([[[.2,-.1]],[[.4,.3]]],dtype=torch.float64)
        F=local_frames(c,S,spec=spec);z=torch.tensor([[1.,-2.],[.3,.8],[-.4,1.]],dtype=torch.float64)
        W=torch.linalg.qr(torch.tensor([[1.,2.,3.],[3.,1.,0.],[2.,-1.,3.],[0.,4.,-2.],[1.,1.,-1.]],dtype=torch.float64),mode='reduced')[0]
        u=field_coordinates(z,F,spec=spec);parts=[gene_correction(u,W,a,b,c_R=1.7,spec=spec) for a,b in ((0,2),(2,3),(3,5))]
        expected=1.7*np.einsum('gd,ndk,nk->ng',W.numpy(),F.detach().numpy(),z.numpy())
        np.testing.assert_allclose(torch.cat(parts,1).detach().numpy(),expected,atol=1e-12,rtol=1e-12)

    def test_saved_scalar_mix_occurs_after_relu_count_readout(self):
        spec=FieldSpec(2,2,1,1,2);W=torch.eye(2,dtype=torch.float64)
        u=torch.tensor([[-4.,0.]],dtype=torch.float64);d0=torch.ones((1,2),dtype=torch.float64)
        actual=native_mean_block(d0,u,W,0,2,c_R=1.,alpha=.5,spec=spec)
        torch.testing.assert_close(actual,torch.tensor([[.5,1.]],dtype=torch.float64),atol=0,rtol=0)


if __name__=='__main__':unittest.main()
