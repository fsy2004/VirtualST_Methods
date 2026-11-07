"""Constructed H-token to morphology bridge; no real-data IO.

Within-source covariance learns a common subspace; encoding retains raw means
along it. Affine archetypes and exact simplex projection produce token weights.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np

@dataclass
class Bridge:
 center:np.ndarray
 subspace:np.ndarray
 vertices:np.ndarray
 mode:str
 eigenvalues:np.ndarray

def bag_weights(bag,weight):
 w=np.asarray(weight,float);return w/w.sum(axis=1,keepdims=True)

def greedy_vertices(points,rank):
 chosen=[int(np.argmax(np.sum(points*points,axis=1)))]
 for _ in range(rank):
  base=points[chosen[0]];residual=points-base
  if len(chosen)>1:
   basis=np.linalg.qr((points[chosen[1:]]-base).T,mode='reduced')[0];residual=residual-(residual@basis)@basis.T
  distance=np.sum(residual*residual,axis=1);index=int(np.argmax(distance))
  if distance[index]<=1e-14*max(1.,float(np.max(np.sum(points*points,axis=1)))):break
  chosen.append(index)
 return points[chosen].copy()

def simplex_coordinates(points,vertices):
 n=len(points);K=len(vertices);best=np.full(n,np.inf);weights=np.zeros((n,K))
 for size in range(1,K+1):
  for face in combinations(range(K),size):
   v=vertices[list(face)]
   if size==1:coeff=np.ones((n,1))
   else:
    basis=v[1:]-v[0];tail=np.linalg.solve(basis@basis.T,basis@(points-v[0]).T).T;coeff=np.column_stack((1-tail.sum(1),tail))
   valid=coeff.min(1)>=-1e-12;coeff=np.maximum(coeff,0);coeff/=coeff.sum(1,keepdims=True);error=np.sum((points-coeff@v)**2,axis=1);take=valid & (error<best)
   weights[take]=0;weights[np.ix_(take,list(face))]=coeff[take];best[take]=error[take]
 gradient=(weights@vertices-points)@vertices.T;gap=np.sum(weights*gradient,axis=1)-gradient.min(1)
 return weights,dict(maximum_dual_gap=float(np.maximum(gap,0).max()),maximum_squared_residual=float(best.max()),mean_squared_residual=float(best.mean()))

def fit_bridge(bags,weights,*,rank=1,mode='within_raw'):
 means=[];within=[]
 for bag,w in zip(bags,weights):
  wn=bag_weights(bag,w);mass=(wn/len(bag)).ravel();x=np.asarray(bag,float).reshape(-1,bag.shape[-1]);mean=mass@x;means.append(mean);within.append((x-mean).T@((x-mean)*mass[:,None]))
 center=np.mean(means,axis=0);cov=np.mean(within,axis=0)
 if mode=='pooled':
  delta=np.asarray(means)-center;cov+=delta.T@delta/len(means)
 values,vectors=np.linalg.eigh(cov);order=np.argsort(values)[::-1];values=values[order];vectors=vectors[:,order];r=min(rank,int(np.count_nonzero(values>1e-12*max(1.,values[0]))));U=vectors[:,:r]
 for j in range(r):
  if U[np.argmax(np.abs(U[:,j])),j]<0:U[:,j]*=-1
 points=[]
 for bag,w,mean in zip(bags,weights,means):
  x=np.asarray(bag,float).reshape(-1,bag.shape[-1]);origin=mean if mode=='case_centered' else center;points.append(((x-origin)@U)[np.asarray(w).ravel()>0])
 z=np.concatenate(points);vertices=greedy_vertices(z,r)
 return Bridge(center,U,vertices,mode,values)

def transform_bridge(bag,weight,bridge):
 wn=bag_weights(bag,weight);x=np.asarray(bag,float).reshape(-1,bag.shape[-1]);origin=(wn/len(bag)).ravel()@x if bridge.mode=='case_centered' else bridge.center
 z=(x-origin)@bridge.subspace;coef,report=simplex_coordinates(z,bridge.vertices);coef=coef.reshape(*bag.shape[:2],len(bridge.vertices));q=np.einsum('nt,ntk->nk',wn,coef)
 return q,report
