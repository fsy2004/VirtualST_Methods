"""Deterministic whole-slide native graph in declared image-pitch coordinates."""
from __future__ import annotations
import math
import torch
from .contracts import NativeResponseSlide, identity, tensor_identity

def build_graph(slide, *, radius, max_edges):
    if type(slide) is not NativeResponseSlide: raise TypeError('Exact full H-only native slide required')
    slide.validate()
    if type(radius) not in (int,float) or not math.isfinite(radius) or radius<=0:
        raise ValueError('Positive finite declared image-pitch radius required')
    if type(max_edges) is not int or max_edges<1: raise ValueError('Positive finite edge cap required')
    centers=slide.centers_xy
    # Normalize once before distances: squaring an otherwise legal tiny/huge
    # radius can underflow to zero or overflow to infinity.
    normalized=centers/float(radius)
    if not bool(torch.isfinite(normalized).all()):
        raise ValueError('Global center/radius ratios must be representable in float64')
    values=normalized.tolist();components=slide.component_ids
    bins={};keys=[]
    for i,(x,y) in enumerate(values):
        key=(components[i],math.floor(x),math.floor(y))
        bins.setdefault(key,[]).append(i);keys.append(key)
    receiver=[];sender=[];kernels=[];candidates=0
    for s,(x,y) in enumerate(values):
        component,bx,by=keys[s];neighbors=[]
        for ox in (-1,0,1):
            for oy in (-1,0,1):
                for r in bins.get((component,bx+ox,by+oy),()):
                    if r==s: continue
                    candidates+=1;dx=values[r][0]-x;dy=values[r][1]-y;distance=math.hypot(dx,dy)
                    if distance<=1.:neighbors.append((r,math.exp(-distance*distance),dx,dy))
        neighbors.sort(key=lambda row:row[0]);denominator=math.fsum(row[1] for row in neighbors)
        if len(sender)+len(neighbors)>max_edges:raise ValueError('Declared full-slide graph edge cap exceeded')
        for r,w,dx,dy in neighbors:
            weight=w/denominator;receiver.append(s);sender.append(r);kernels.append((weight,weight*dx,weight*dy))
    result=dict(receiver=torch.tensor(receiver,dtype=torch.int64),sender=torch.tensor(sender,dtype=torch.int64),
        kernels=torch.tensor(kernels,dtype=torch.float64).reshape(-1,3),n_supports=len(values))
    result['identity']=identity(dict(recipe='response_radius_hash_three_direction_kernels_v001',
        coordinate_recipe=slide.coordinate_recipe,slide_identity=slide.identity,radius=radius,max_edges=max_edges,
        receiver=tensor_identity(result['receiver']),sender=tensor_identity(result['sender']),kernels=tensor_identity(result['kernels'])))
    result['costs']=dict(candidate_distance_checks=candidates,graph_edges=len(sender),spatial_hash_rows=len(values),
        graph_tensor_bytes=sum(v.numel()*v.element_size() for v in result.values() if type(v) is torch.Tensor),
        kernel_axis='image_xy_not_measured_boundary_normal',units='declared_image_pitch_no_physical_MPP_claim')
    return result
