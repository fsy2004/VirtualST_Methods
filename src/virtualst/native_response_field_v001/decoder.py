"""Native count blocks from a local molecular field, without any target input."""
import math
import torch
from .contracts import FieldSpec,cpu64,bounded


def field_coordinates(z,frames,*,spec):
    if type(spec) is not FieldSpec:raise TypeError('Owned FieldSpec required')
    if type(z) is not torch.Tensor or z.ndim!=2:raise ValueError('Local coordinates[N,K] required')
    n=z.shape[0]
    if n<1:raise ValueError('Nonempty original support coordinates required')
    cpu64(z,(n,spec.local_dim),'local coordinates')
    cpu64(frames,(n,spec.global_dim,spec.local_dim),'local orthonormal frames')
    bounded((n,spec.local_dim,spec.local_dim),spec,'frame Gram')
    gram=torch.einsum('ndk,ndl->nkl',frames.detach(),frames.detach())
    if not torch.allclose(gram,torch.eye(spec.local_dim,dtype=torch.float64).expand_as(gram),atol=1e-10,rtol=1e-10):
        raise ValueError('Every local frame must be orthonormal')
    bounded((n,spec.global_dim),spec,'shared molecular coordinates')
    result=torch.einsum('ndk,nk->nd',frames,z)
    if not bool(torch.isfinite(result.detach()).all()):raise FloatingPointError('Nonfinite shared field coordinates')
    return result


def gene_correction(u,W,start,stop,*,c_R,spec):
    if type(spec) is not FieldSpec:raise TypeError('Owned FieldSpec required')
    if type(u) is not torch.Tensor or u.ndim!=2:raise ValueError('Shared molecular coordinates[N,D] required')
    n=u.shape[0]
    if n<1:raise ValueError('Nonempty shared coordinates required')
    cpu64(u,(n,spec.global_dim),'shared coordinates')
    cpu64(W,(spec.gene_count,spec.global_dim),'shared gene dictionary')
    if (type(start) is not int or type(stop) is not int or not 0<=start<stop<=spec.gene_count):
        raise ValueError('Bounded ordered gene block required')
    if type(c_R) not in (int,float) or not math.isfinite(c_R) or c_R<=0:
        raise ValueError('Frozen finite positive residual count unit required')
    bounded((spec.global_dim,spec.global_dim),spec,'dictionary Gram')
    if not torch.allclose(W.detach().T@W.detach(),torch.eye(spec.global_dim,dtype=torch.float64),atol=1e-10,rtol=1e-10):
        raise ValueError('Shared gene dictionary must be orthonormal')
    bounded((n,stop-start),spec,'native correction block')
    result=float(c_R)*(u@W[start:stop].T)
    if not bool(torch.isfinite(result.detach()).all()):raise FloatingPointError('Nonfinite field correction')
    return result


def native_mean_block(d0,u,W,start,stop,*,c_R,alpha,spec):
    if type(alpha) not in (int,float) or not math.isfinite(alpha) or not 0<=alpha<=1:
        raise ValueError('Saved finite scalar mixture in[0,1] required')
    if type(u) is not torch.Tensor or u.ndim!=2:raise ValueError('Shared molecular coordinates[N,D] required')
    if type(spec) is not FieldSpec:raise TypeError('Owned FieldSpec required')
    if type(start) is not int or type(stop) is not int or not 0<=start<stop<=spec.gene_count:
        raise ValueError('Bounded ordered gene block required')
    cpu64(d0,(u.shape[0],stop-start),'private direct count block')
    if bool((d0.detach()<0).any()):raise ValueError('Nonnegative direct native means required')
    correction=gene_correction(u,W,start,stop,c_R=c_R,spec=spec)
    full=torch.relu(d0+correction)
    result=d0+float(alpha)*(full-d0)
    if not bool(torch.isfinite(result.detach()).all()):raise FloatingPointError('Nonfinite native field mean')
    return result
