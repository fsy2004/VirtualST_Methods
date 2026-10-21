"""Unexecuted local-field estimator: a K inverse and a D-coordinate decoder.

The frozen optimized source supplies image/precision primitives. This NEW owned
type composes the SAME local frame into sender response and native readout, and
has its own deployment identity. It is never an old optimized capsule kind.
"""
import math
import torch
from torch import nn

from .contracts import FieldSpec,FieldTrainingConfig,cpu64,bounded
from .atlas import _charts
from .operator import field_raw_blocks,global_field_scale
from .decoder import field_coordinates,gene_correction
from virtualst.native_response_optimized_v001.contracts import (
    FitConfig,IncompleteFit,check_deadline,stable_id,tensor_record)
from virtualst.native_response_optimized_v001.preparation import Preparation,PreparedCase,plain
from virtualst.native_response_optimized_v001.model import (
    DirectPredictor,ResidualPredictor,_linear,_scalar_logit,_freeze_record)
from virtualst.native_response_v002.solver import solve_response,profile_precision
from virtualst.native_response_v002.operator import apply_response


def check_field_contract(prep,config,field_spec,field_config,limits):
    if type(prep) is not Preparation or type(config) is not FitConfig:
        raise TypeError('Owned original preparation/config required')
    if type(field_spec) is not FieldSpec or type(field_config) is not FieldTrainingConfig:
        raise TypeError('Owned field specification/training configuration required')
    prep.validate()
    if config.to_dict()!=prep.config.to_dict():raise ValueError('Original K preparation config changed')
    if ((field_spec.gene_count,field_spec.local_dim,field_spec.morphotypes,field_spec.channels)
            !=(len(prep.gene_ids),config.rank,config.morphotypes,config.m)):
        raise ValueError('Field dimensions must match original panel/K/inventory/channels')
    if field_spec.max_array_bytes!=limits.max_array_bytes:
        raise ValueError('Field and admitted execution array bounds must match')


class FieldResidualPredictor(ResidualPredictor):
    """The inherited image/precision operations retain their exact contracts.

    coordinates returns u=Fz[N,D]. The finite inverse still solves for z[N,K].
    Serial native reversal through u therefore reaches decoder F as well as
    response F. There is no stored case-specific F/z, teacher or target input.
    """
    def __init__(self,prep,config,engine,baseline,W,S,s_Z,*,field_spec,field_config):
        nn.Module.__init__(self)
        check_field_contract(prep,config,field_spec,field_config,engine.limits)
        if type(baseline) is not DirectPredictor:raise TypeError('Owned private direct baseline required')
        baseline.validate_frozen()
        if baseline.prep.identity!=prep.identity or engine.image_spec!=prep.image_spec:
            raise ValueError('Field/private direct/image preparation mismatch')
        if (type(s_Z) not in (int,float) or not math.isfinite(s_Z) or s_Z<1e-8
                or not math.isfinite(float(prep.c_B)*s_Z) or float(prep.c_B)*s_Z<=0):
            raise IncompleteFit('INCOMPLETE_FIELD_RESIDUAL_UNIT')
        self.prep=prep;self.config=config;self.field_spec=field_spec;self.field_config=field_config
        self.mode='inverse';self._engine=engine
        self.baseline=DirectPredictor(prep,config,engine)
        self.baseline.load_state_dict({k:v.detach().clone() for k,v in baseline.state_dict().items()},strict=True)
        self.baseline.freeze()
        self.tail=engine.new_tail(state={k:v.detach().cpu().clone() for k,v in baseline.tail.state_dict().items()},trainable=True)
        G,D,K,C,m=field_spec.gene_count,field_spec.global_dim,field_spec.local_dim,field_spec.morphotypes,field_spec.channels
        bounded((G,D),field_spec,'shared dictionary');cpu64(W,(G,D),'initial dictionary')
        _charts(S,field_spec,'initial local charts',enforce_ball=True)
        self.W=nn.Parameter(W.detach().clone());self.S=nn.Parameter(S.detach().clone())
        length=C*m*D+C*C*3*m*D;bounded((length,),field_spec,'D response parameters')
        generator=torch.Generator(device='cpu').manual_seed(config.seed)
        raw=torch.rand((length,),dtype=torch.float64,generator=generator)*.1-.05
        norm=torch.linalg.vector_norm(raw)
        if not bool(torch.isfinite(norm)) or float(norm)==0:raise IncompleteFit('ZERO_INITIAL_FIELD_OPERATOR_DRAW')
        self.U=nn.Parameter(raw/norm)
        self.register_buffer('s_Z',torch.tensor(float(s_Z),dtype=torch.float64))
        self.register_buffer('c_R',prep.c_B*self.s_Z)
        self._count_unit_identity=stable_id(dict(s_Z=tensor_record(self.s_Z),c_R=tensor_record(self.c_R)))
        e=prep.image_spec['embedding_dim']
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed+1)
            self.reader_hidden=_linear(2*e,config.width)
            self.reader_output=_linear(config.width,config.learned_channels)
            self.background=_linear(2*C,m)
        self.context_weight=nn.Parameter(torch.zeros(C,dtype=torch.float64))
        self.context_bias=nn.Parameter(torch.zeros((),dtype=torch.float64))
        self.omega_raw=nn.Parameter(torch.zeros(m,dtype=torch.float64))
        self.gamma_raw=nn.Parameter(torch.tensor(_scalar_logit(1.,.1,10.),dtype=torch.float64))
        self.rho_raw=nn.Parameter(torch.tensor(_scalar_logit(1.,.01,10.),dtype=torch.float64))
        self._last_report=None;self._field_guard()

    def _field_guard(self):
        spec=self.field_spec
        check_field_contract(self.prep,self.config,spec,self.field_config,self._engine.limits)
        bounded((spec.global_dim,spec.global_dim),spec,'dictionary domain Gram')
        cpu64(self.W,(spec.gene_count,spec.global_dim),'shared dictionary')
        if not torch.allclose(self.W.detach().T@self.W.detach(),torch.eye(spec.global_dim,dtype=torch.float64),atol=1e-9,rtol=1e-9):
            raise ValueError('Field dictionary lost orthonormality')
        _charts(self.S,spec,'local charts',enforce_ball=True)
        C,m,D=spec.morphotypes,spec.channels,spec.global_dim
        cpu64(self.U,(C*m*D+C*C*3*m*D,),'D response coefficients')
        if not math.isclose(float(torch.linalg.vector_norm(self.U.detach())),1.,rel_tol=1e-9,abs_tol=1e-9):
            raise ValueError('Field response lost unit sphere')
        if (not math.isfinite(float(self.s_Z)) or float(self.s_Z)<1e-8
                or not math.isfinite(float(self.c_R)) or float(self.c_R)<=0
                or not math.isclose(float(self.c_R),float(self.prep.c_B)*float(self.s_Z),rel_tol=1e-12,abs_tol=1e-14)):
            raise ValueError('Frozen field count/coordinate units changed')
        if stable_id(dict(s_Z=tensor_record(self.s_Z),c_R=tensor_record(self.c_R)))!=self._count_unit_identity:
            raise ValueError('Initially fitted field count/coordinate units are frozen')
        self.baseline.validate_frozen()

    def _frame_guard(self):self._field_guard()

    def _prepared_B(self,prepared):
        if type(prepared) is not dict or set(prepared)!=set(self.prep.B_case_ids):
            raise ValueError('Complete original B field mapping required')
        for cid,pc in prepared.items():
            if type(pc) is not PreparedCase:raise TypeError('Owned original PreparedCase required')
            pc.validate()
            if pc.case_id!=cid or pc.preparation_identity!=self.prep.identity:
                raise ValueError('Field B case/preparation identity mismatch')

    def raw_operator(self,pc):
        self._field_guard()
        own,edge,_=field_raw_blocks(pc,self.S,self.U,self.context_weight,self.context_bias,spec=self.field_spec)
        return own,edge

    def scale(self,prepared_B):
        self._field_guard();self._prepared_B(prepared_B)
        return global_field_scale(prepared_B,self.S,self.U,self.context_weight,self.context_bias,
            B_case_ids=self.prep.B_case_ids,patient_N=self.prep.patient_N,spec=self.field_spec)

    def initializer_scale(self,prepared_B):
        self._field_guard();self._prepared_B(prepared_B)
        return global_field_scale(prepared_B,self.S.detach(),self.U,
            self.context_weight.detach(),self.context_bias.detach(),B_case_ids=self.prep.B_case_ids,
            patient_N=self.prep.patient_N,spec=self.field_spec)

    def coordinates(self,adaptive,pc,nu,*,deadline):
        check_deadline(deadline);self._field_guard();pc.validate()
        if type(pc) is not PreparedCase or pc.preparation_identity!=self.prep.identity:
            raise ValueError('Field inverse requires complete original H preparation')
        cpu64(nu,(),'saved or complete-B response unit')
        if float(nu.detach())<1e-8:raise IncompleteFit('INCOMPLETE_FIELD_RESPONSE_SCALE')
        own,edge,frames=field_raw_blocks(pc,self.S,self.U,self.context_weight,self.context_bias,spec=self.field_spec)
        omega,gamma,rho=self.precision(pc)
        z,report=solve_response(own/nu,edge/nu,pc.graph,self.response(adaptive,pc),omega,pc.nuisance,rho,gamma,
            max_iterations=self.config.pcg_iterations,rtol=self.config.pcg_rtol,
            atol=self.config.pcg_atol,deadline=deadline)
        self._last_report=report
        if report.get('complete') is not True:
            error=IncompleteFit('INCOMPLETE_FIELD_RESPONSE_SOLVE',plain(report));error.solver_report=report;raise error
        u=field_coordinates(z,frames,spec=self.field_spec)
        check_deadline(deadline);return u,report

    def readout(self,u,baseline_hidden,row_start,row_stop,g0,g1):
        d0=self.baseline.readout(baseline_hidden[row_start:row_stop],g0,g1)
        correction=gene_correction(u[row_start:row_stop],self.W,g0,g1,c_R=float(self.c_R),spec=self.field_spec)
        result=torch.relu(d0+correction)
        if not bool(torch.isfinite(result.detach()).all()):raise FloatingPointError('Nonfinite field native readout')
        return result,d0

    def initializer_loss(self,pc,adaptive,teacher,nu):
        cpu64(teacher,(pc.n_supports,self.field_spec.local_dim),'refreshed B teacher')
        own,edge,_=field_raw_blocks(pc,self.S.detach(),self.U,self.context_weight.detach(),self.context_bias.detach(),spec=self.field_spec)
        error=self.response(adaptive,pc).detach()-apply_response(own/nu,edge/nu,pc.graph,teacher.detach())
        profiled=profile_precision(error,torch.ones_like(error),pc.nuisance,error.new_tensor(1.))
        den=len(self.prep.B_patient_ids)*self.prep.patient_N[pc.patient_id]*self.field_spec.channels
        return (error*profiled).sum()/den

    def euclidean_parameters(self):
        return tuple(p for n,p in self.named_parameters() if p.requires_grad
            and n not in ('U','W','S') and not n.startswith('baseline.'))

    def frame_parameters(self):return self.U,self.W,self.S


def field_nu_binding(model,nu,receipt):
    energy=receipt.get('energy')
    if (type(energy) is not dict or energy.get('complete') is not True
            or set(energy)!={'complete','B_case_ids','value','preparation_identity','field_spec','S','U','context_weight','context_bias'}
            or energy.get('B_case_ids')!=list(model.prep.B_case_ids)
            or energy.get('preparation_identity')!=model.prep.identity
            or energy.get('field_spec')!=model.field_spec.to_dict()
            or energy.get('S')!=tensor_record(model.S) or energy.get('U')!=tensor_record(model.U)
            or energy.get('context_weight')!=tensor_record(model.context_weight)
            or energy.get('context_bias')!=tensor_record(model.context_bias)
            or type(energy.get('value')) not in (int,float)
            or not math.isclose(float(energy['value']),float(nu),rel_tol=1e-12,abs_tol=1e-14)):
        raise ValueError('Completed final all-B field energy binding required')
    return dict(preparation=model.prep.identity,B_ancestry=stable_id(model.prep.ancestry),
        field_spec=model.field_spec.to_dict(),S=tensor_record(model.S),U=tensor_record(model.U),
        context_weight=tensor_record(model.context_weight),context_bias=tensor_record(model.context_bias),
        nu=float(nu),energy=plain(energy))


class FieldPredictor:
    """Owned target-free deployment leaf; field state and flags are bound jointly."""
    def __init__(self,model,prep,alpha,nu,receipt):
        if type(model) is not FieldResidualPredictor or model.prep.identity!=prep.identity:
            raise TypeError('Owned complete local-field model/preparation required')
        if type(alpha) not in (int,float) or not math.isfinite(alpha) or not 0<=alpha<=1:
            raise ValueError('Finite saved field C scalar in[0,1] required')
        if type(nu) not in (int,float) or not math.isfinite(nu) or nu<1e-8:
            raise ValueError('Finite final B field response unit required')
        if type(receipt) is not dict or receipt.get('complete') is not True:
            raise ValueError('Complete field fit receipt required')
        self.model=model;self.prep=prep;self.alpha=float(alpha);self.nu=float(nu);self.receipt=plain(receipt)
        self.nu_binding=field_nu_binding(model,self.nu,self.receipt)
        # Validate completion before changing the caller's flags or modes. The
        # pure shared validator performs no recursive validate or factory work.
        from .persistence import validate_predictor_receipt
        validate_predictor_receipt(self)
        model.train(False)
        for p in model.parameters():p.requires_grad_(False);p.grad=None
        model._field_guard()
        self._execution_identity=stable_id(_freeze_record(model))
        self._deployment_identity=stable_id(dict(alpha=self.alpha,nu=self.nu,receipt=self.receipt))
        self._contract_identity=stable_id(dict(config=model.config.to_dict(),field_spec=model.field_spec.to_dict(),
            field_config=model.field_config.to_dict(),preparation=prep.identity,image_spec=prep.image_spec))

    @property
    def gene_ids(self):return self.prep.gene_ids

    def validate(self):
        self.prep.validate();self.model._field_guard()
        if stable_id(_freeze_record(self.model))!=self._execution_identity:
            raise ValueError('Frozen local-field state/execution flags changed')
        if stable_id(dict(alpha=self.alpha,nu=self.nu,receipt=self.receipt))!=self._deployment_identity:
            raise ValueError('Field deployment scalar/receipt changed')
        if stable_id(dict(config=self.model.config.to_dict(),field_spec=self.model.field_spec.to_dict(),
                field_config=self.model.field_config.to_dict(),preparation=self.prep.identity,image_spec=self.prep.image_spec))!=self._contract_identity:
            raise ValueError('Frozen field configuration/image contract changed')
        if field_nu_binding(self.model,self.nu,self.receipt)!=self.nu_binding:
            raise ValueError('Field chart/operator/final-B unit binding changed')

    def iter_predictions(self,pc,bank,*,limits,deadline):
        if limits.to_dict()!=self.model._engine.limits.to_dict():raise ValueError('Admitted field execution limits changed')
        self.validate();pc.validate();bank.validate();check_deadline(deadline)
        if type(pc) is not PreparedCase or pc.preparation_identity!=self.prep.identity:
            raise ValueError('Field prediction requires complete original H case')
        n=pc.n_supports;G=len(self.gene_ids)
        with torch.no_grad():
            hidden=self.model.baseline_hidden(pc,bank,limits,deadline);u=None
            if self.alpha!=0:
                bounded((n,2*self.prep.image_spec['embedding_dim']),self.model.field_spec,'complete adaptive image table')
                parts=[]
                for r0 in range(0,n,limits.row_block):
                    check_deadline(deadline);r1=min(n,r0+limits.row_block)
                    parts.append(self.model.adaptive_rows(pc,bank,r0,r1))
                u,_=self.model.coordinates(torch.cat(parts),pc,torch.tensor(self.nu,dtype=torch.float64),deadline=deadline)
            for r0 in range(0,n,limits.row_block):
                r1=min(n,r0+limits.row_block)
                for g0 in range(0,G,limits.gene_block):
                    check_deadline(deadline);g1=min(G,g0+limits.gene_block)
                    if u is None:mu=self.model.baseline.readout(hidden[r0:r1],g0,g1)
                    else:
                        f,d0=self.model.readout(u,hidden,r0,r1,g0,g1);mu=d0+self.alpha*(f-d0)
                    if not bool(torch.isfinite(mu).all()) or bool((mu<0).any()):raise ValueError('Invalid deployed field native means')
                    yield r0,r1,g0,g1,mu.detach().cpu().contiguous().clone()
        bank.validate();self.validate();check_deadline(deadline)
