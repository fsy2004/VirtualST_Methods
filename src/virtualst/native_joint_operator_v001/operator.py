"""CPU64 full-Gram partial-pooling Schur solve and exact implicit adjoints.

Every acceptance below is a finite NUMERICAL residual check. No inverse, jitter,
eigenspace truncation, rigorous floating certificate or population claim is used.
"""
from __future__ import annotations

import json
import math
import time

import torch

from .contracts import JointOperatorConfig, canonical, checked_ids, deadline_check, identity, tensor_identity
from .moments import ContrastMoments, _owned


def _sym(value): return .5*value+.5*value.transpose(-1,-2)


def _digest(values):
    return identity({name:tensor_identity(value) for name,value in values.items()})


def _record(costs,kind,event,amount=1):
    if costs is None: return
    costs[kind+"_"+event]+=amount
    # Existing unqualified counters remain aliases for actual kernel returns.
    if event=="returned": costs[kind]+=amount


def _work_counts(kinds):
    return {name+suffix:0 for name in kinds for suffix in ("","_attempted","_returned")}


def _factor(matrix,name,*,costs=None,kind=None):
    if not bool(torch.isfinite(matrix).all()): raise FloatingPointError("Nonfinite "+name)
    _record(costs,kind,"attempted")
    try: result=torch.linalg.cholesky(matrix)
    except RuntimeError as error: raise FloatingPointError("Non-SPD "+name+"; no jitter fallback") from error
    _record(costs,kind,"returned")
    return result


def _solve(factor,rhs,*,costs=None,kind=None,rhs_kind=None):
    _record(costs,kind,"attempted")
    if rhs_kind is not None: _record(costs,rhs_kind,"attempted",rhs.shape[-1])
    answer=torch.cholesky_solve(rhs,factor)
    _record(costs,kind,"returned")
    if rhs_kind is not None: _record(costs,rhs_kind,"returned",rhs.shape[-1])
    if not bool(torch.isfinite(answer).all()): raise FloatingPointError("Nonfinite Cholesky solution")
    return answer


def _residual(matrix,solution,rhs,dimension,references,name):
    residual=float((matrix@solution-rhs).abs().max())
    matrix_norm=float(matrix.abs().sum(-1).max())
    solution_norm=float(solution.abs().max()); rhs_norm=float(rhs.abs().max())
    tolerance=1024*torch.finfo(torch.float64).eps*(1+dimension*(references+1))*(1+matrix_norm*solution_norm+rhs_norm)
    if not math.isfinite(residual) or not math.isfinite(tolerance) or residual>tolerance:
        raise FloatingPointError(name+" failed fixed NUMERICAL residual acceptance")
    return dict(name=name,residual_inf=residual,tolerance=tolerance,accepted=True)


class JointSolveState:
    """Owned fitting-only beta/local/factor state bound to full input moments."""
    def __init__(self,moments,reference_ids,indices,values,config,report):
        self._moments=moments; self._moments_identity=moments.identity
        self._reference_ids=tuple(reference_ids); self._indices=tuple(indices)
        self._config=config
        self._values={name:value.detach().cpu().contiguous().clone() for name,value in values.items()}
        self._report_json=canonical(report).decode("utf-8")
        self._adjoint_costs=_work_counts(("adjoint_A_factorizations","adjoint_K_factorizations",
            "adjoint_A_backsolve_calls","adjoint_K_backsolve_calls",
            "adjoint_A_backsolve_rhs_columns","adjoint_K_backsolve_rhs_columns"))
        self._adjoint_costs.update(joint_adjoint_attempts=0,joint_adjoint_calls=0,
                                  adjoint_output_bytes=0,adjoint_seconds=0.)
        self._identity=self._compute_identity()

    @property
    def beta(self):
        self.validate()
        return self._values["beta"].clone()
    @property
    def local_v(self):
        self.validate()
        return self._values["local_v"].clone()
    @property
    def K_cholesky(self):
        self.validate()
        return self._values["K_cholesky"].clone()
    @property
    def A_cholesky(self):
        self.validate()
        return self._values["A_cholesky"].clone()
    @property
    def schur_matrix(self):
        self.validate()
        return self._values["A"].clone()
    @property
    def rhs(self):
        self.validate()
        return self._values["b"].clone()
    @property
    def patient_ids(self): return self._moments.patient_ids
    @property
    def reference_ids(self): return self._reference_ids
    @property
    def gene_ids(self): return self._moments.gene_ids
    @property
    def model_identity(self): return self._moments.model_identity
    @property
    def moments_identity(self): return self._moments_identity
    @property
    def report(self):
        report=json.loads(self._report_json)
        report["adjoint_costs"]=dict(self._adjoint_costs)
        return report
    @property
    def costs(self): return dict(self.report["costs"],**self._adjoint_costs)
    @property
    def adjoint_costs(self): return dict(self._adjoint_costs)
    @property
    def identity(self):
        self.validate()
        return self._identity

    def _compute_identity(self):
        report={key:value for key,value in json.loads(self._report_json).items() if key!="costs"}
        return identity(dict(moments_identity=self._moments_identity,reference_ids=self.reference_ids,
            indices=self._indices,ridge=self._config.operator_ridge,pooling=self._config.operator_pooling,
            tensors=_digest(self._values),report=report))

    def validate(self):
        if self._moments.identity!=self._moments_identity or self._compute_identity()!=self._identity:
            raise ValueError("Joint solve factors/state are stale or mutated")
        return self


def _local_factors(moments,tau,deadline,costs):
    """Resident full-P K/J/h reuse, tied to exact moment identity and fixed tau."""
    binding=moments.identity; key=float(tau).hex()
    cached=moments._factor_cache.get(key)
    if cached is not None:
        if (cached["binding"]!=binding or cached["tau"]!=tau
                or cached["digest"]!=_digest(cached["values"])):
            raise ValueError("Joint local-factor cache is stale or mutated")
        costs["local_factor_cache_hits"]+=1
        return cached["values"]
    costs["local_factor_cache_misses"]+=1
    gram=moments._values["operator_gram"]; cross=moments._values["cross"]
    p,g,d=cross.shape; eye=torch.eye(d,dtype=torch.float64)
    K=gram+tau*eye; factors=torch.empty_like(K); J=torch.empty_like(K); h=torch.empty_like(cross)
    for patient in range(p):
        for gene in range(g):
            deadline_check(deadline)
            factors[patient,gene]=_factor(K[patient,gene],"local K",costs=costs,kind="K_factorizations")
            # One matrix solve with D+1 RHS columns; no inverse is materialized.
            rhs=torch.cat((gram[patient,gene],cross[patient,gene,:,None]),dim=1)
            solved=_solve(factors[patient,gene],rhs,costs=costs,kind="K_backsolve_calls",
                          rhs_kind="K_backsolve_rhs_columns")
            _residual(K[patient,gene],solved,rhs,d,p,"local_K")
            J[patient,gene]=_sym(tau*solved[:,:d]); h[patient,gene]=tau*solved[:,d]
    values=dict(K=K,K_cholesky=factors,J=J,h=h)
    moments._factor_cache[key]=dict(binding=binding,tau=tau,values=values,digest=_digest(values))
    costs["resident_local_cache_bytes"]=sum(v.numel()*v.element_size() for v in values.values())
    return values


def solve_joint(moments,reference_ids,*,config,deadline=math.inf):
    """Equations5/6 with omega fixed at 1/len(reference_ids), even if n<2."""
    started=time.monotonic()
    costs=_work_counts(("K_factorizations","K_backsolve_calls","K_backsolve_rhs_columns",
        "A_factorizations","A_backsolve_calls","A_backsolve_rhs_columns",
        "local_v_backsolve_calls","local_v_backsolve_rhs_columns"))
    costs.update(local_factor_cache_hits=0,local_factor_cache_misses=0,resident_local_cache_bytes=0,
        schur_assembly_matrix_entries=0,normal_residual_coordinate_products=0)
    checks=[]
    try:
        deadline_check(deadline)
        if type(moments) is not ContrastMoments or type(config) is not JointOperatorConfig:
            raise TypeError("Exact contrast moments and joint operator config required")
        moments.validate(); references=checked_ids(reference_ids,"nonempty joint references")
        if not set(references)<=set(moments.patient_ids): raise ValueError("Unknown joint reference patient")
        if moments.dimension!=config.dimension: raise ValueError("Joint probe/operator dimension mismatch")
        indices=tuple(moments.patient_ids.index(x) for x in references)
        p,g,d=len(references),len(moments.gene_ids),moments.dimension
        tau,ridge=config.operator_pooling,config.operator_ridge
        with torch.no_grad():
            local=_local_factors(moments,tau,deadline,costs)
            idx=torch.tensor(indices,dtype=torch.int64)
            K=local["K"].index_select(0,idx); factors=local["K_cholesky"].index_select(0,idx)
            gram=moments._values["operator_gram"].index_select(0,idx)
            cross=moments._values["cross"].index_select(0,idx)
            A=ridge*torch.eye(d,dtype=torch.float64).expand(g,d,d).clone()
            b=torch.zeros((g,d),dtype=torch.float64)
            # Declared reference order is retained for deterministic assembly.
            for patient in indices:
                A+=local["J"][patient]/p; b+=local["h"][patient]/p
                costs["schur_assembly_matrix_entries"]+=g*d*d
            A=_sym(A); Af=torch.empty_like(A); beta=torch.empty_like(b)
            v=torch.empty((p,g,d),dtype=torch.float64)
            for gene in range(g):
                deadline_check(deadline)
                Af[gene]=_factor(A[gene],"shared Schur A",costs=costs,kind="A_factorizations")
                beta[gene]=_solve(Af[gene],b[gene,:,None],costs=costs,kind="A_backsolve_calls",
                                  rhs_kind="A_backsolve_rhs_columns").squeeze(1)
                checks.append(_residual(A[gene],beta[gene,:,None],b[gene,:,None],d,p,"schur"))
                for selected in range(p):
                    rhs=cross[selected,gene]+tau*beta[gene]
                    v[selected,gene]=_solve(factors[selected,gene],rhs[:,None],costs=costs,
                        kind="local_v_backsolve_calls",rhs_kind="local_v_backsolve_rhs_columns").squeeze(1)
                    checks.append(_residual(K[selected,gene],v[selected,gene,:,None],rhs[:,None],d,p,"local_normal"))
                # Check full block normal equation without allocating its dense matrix.
                top=(ridge+tau)*beta[gene]-tau*v[:,gene].sum(0)/p
                bottom=(torch.einsum("pij,pj->pi",K[:,gene],v[:,gene])-tau*beta[gene]-cross[:,gene])/p
                residual=max(float(top.abs().max()),float(bottom.abs().max()))
                block_norm=max(ridge+2*tau,float((K[:,gene].abs().sum(-1)+tau).max())/p)
                solution_norm=max(float(beta[gene].abs().max()),float(v[:,gene].abs().max()))
                rhs_norm=float(cross[:,gene].abs().max())/p
                costs["normal_residual_coordinate_products"]+=p*d*d+d*p
                tolerance=1024*torch.finfo(torch.float64).eps*(1+d*(p+1))*(1+block_norm*solution_norm+rhs_norm)
                if not math.isfinite(residual) or not math.isfinite(tolerance) or residual>tolerance:
                    raise FloatingPointError("Full normal equation failed NUMERICAL residual acceptance")
                checks.append(dict(name="full_block_normal",residual_inf=residual,tolerance=tolerance,accepted=True))
            deadline_check(deadline)
            values=dict(beta=beta,local_v=v,K_cholesky=factors,A_cholesky=Af,A=A,b=b,K=K,
                        selected_gram=gram,selected_cross=cross)
            costs["owned_solve_state_tensor_bytes"]=sum(v.numel()*v.element_size() for v in values.values())
            costs["seconds"]=time.monotonic()-started
            report=dict(status="NUMERICAL_RESIDUAL_ACCEPTED",complete=True,strict=False,
                rigorous_float_certificate=False,optimizer="EXACT_REAL_ARITHMETIC_INNER_LAW_NUMERICAL_CHOLESKY_IMPLEMENTATION",
                weighting="FIXED_1_OVER_DECLARED_REFERENCE_COUNT_INCLUDING_UNAVAILABLE",
                reference_ids=list(references),input_moments_identity=moments.identity,
                ridge=ridge,pooling=tau,symmetrization="ONE_HALF_M_PLUS_ONE_HALF_M_TRANSPOSE; NO_JITTER",
                residual_policy="1024*eps*(1+D*(S+1))*(1+matrix_inf*solution_inf+rhs_inf)",
                residual_checks=checks,storage="RESIDENT_FULL_P_G_D_D_LOCAL_FACTOR_CACHE_AND_SELECTED_SOLVE_STATE",
                costs=costs,scientific_validation=False)
            return JointSolveState(moments,references,indices,values,config,report)
    except Exception as error:
        costs["seconds"]=time.monotonic()-started
        error.costs=dict(costs)
        raise


def joint_adjoint(state,beta_adjoint,*,deadline=math.inf):
    """Exact Eq9 operator adjoint as (full-P Gram adjoint, full-P cross adjoint)."""
    started=time.monotonic()
    if type(state) is not JointSolveState: raise TypeError("Exact JointSolveState required")
    state._adjoint_costs["joint_adjoint_attempts"]+=1
    try:
        deadline_check(deadline)
        state.validate(); g,d=state._values["beta"].shape
        t=_owned(beta_adjoint,(g,d)); p=len(state.reference_ids); tau=state._config.operator_pooling
        full_p=len(state.patient_ids)
        gram_adjoint=torch.zeros((full_p,g,d,d),dtype=torch.float64)
        cross_adjoint=torch.zeros((full_p,g,d),dtype=torch.float64)
        with torch.no_grad():
            for gene in range(g):
                deadline_check(deadline)
                a=_solve(state._values["A_cholesky"][gene],t[gene,:,None],costs=state._adjoint_costs,
                    kind="adjoint_A_backsolve_calls",rhs_kind="adjoint_A_backsolve_rhs_columns").squeeze(1)
                _residual(state._values["A"][gene],a[:,None],t[gene,:,None],d,p,"adjoint_schur")
                for local,original in enumerate(state._indices):
                    u=tau*_solve(state._values["K_cholesky"][local,gene],a[:,None],costs=state._adjoint_costs,
                        kind="adjoint_K_backsolve_calls",rhs_kind="adjoint_K_backsolve_rhs_columns").squeeze(1)
                    cross_adjoint[original,gene]=u/p
                    gram_adjoint[original,gene]=-_sym(u[:,None]*state._values["local_v"][local,gene,None,:])/p
        if not bool(torch.isfinite(gram_adjoint).all()) or not bool(torch.isfinite(cross_adjoint).all()):
            raise FloatingPointError("Nonfinite current-state joint adjoint")
        deadline_check(deadline); state.validate()
        state._adjoint_costs["joint_adjoint_calls"]+=1
        state._adjoint_costs["adjoint_output_bytes"]+=(gram_adjoint.numel()+cross_adjoint.numel())*8
        state._adjoint_costs["adjoint_seconds"]+=time.monotonic()-started
        return gram_adjoint,cross_adjoint
    except Exception as error:
        state._adjoint_costs["adjoint_seconds"]+=time.monotonic()-started
        error.costs=dict(state._adjoint_costs)
        raise
