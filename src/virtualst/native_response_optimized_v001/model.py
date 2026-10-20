"""Owned direct/residual predictors and a pure H-only numeric capsule.

The F solver is a pinned unchanged dependency. The learned frame and complete-B
response unit belong to this model, never to an old preparation or cache owner.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import (FitConfig, IMAGE_RECIPE, IncompleteFit, check_deadline, stable_id,
                        tensor_record)
from .preparation import Preparation, PreparedCase, plain, cpu64
from . import operator as owned_operator
from virtualst.native_response_v002.solver import profile_precision, solve_response
from virtualst.native_response_v002.operator import apply_response


def _linear(in_features,out_features):
    return nn.Linear(in_features,out_features,dtype=torch.float64,device='cpu')


def _inverse_softplus(value):
    value=value.clamp_min(1e-8)
    return value+torch.log(-torch.expm1(-value))


def _scalar_logit(value,lo,hi):
    p=(value-lo)/(hi-lo)
    return math.log(p/(1-p))


def _module_state(module):
    return {name:tensor_record(v) for name,v in module.state_dict().items()}


def _freeze_record(module):
    return dict(state=_module_state(module),
        flags={name:p.requires_grad for name,p in module.named_parameters()},
        training={name:m.training for name,m in module.named_modules()})


def _features(adaptive,pc,start,stop):
    if type(pc) is not PreparedCase:raise TypeError('Owned complete PreparedCase required')
    if (adaptive.dtype!=torch.float64 or adaptive.device.type!='cpu'
            or adaptive.shape[0]!=stop-start or not bool(torch.isfinite(adaptive.detach()).all())):
        raise ValueError('Finite CPU64 adaptive rows required')
    return torch.cat((adaptive,pc.fixed[start:stop],pc.inventory[start:stop],
                      pc.summary[None].expand(stop-start,-1)),dim=1)


class DirectPredictor(nn.Module):
    def __init__(self,prep,config,engine):
        super().__init__()
        if type(prep) is not Preparation or type(config) is not FitConfig:
            raise TypeError('Owned preparation/config required')
        prep.validate()
        if config.to_dict()!=prep.config.to_dict() or engine.image_spec!=prep.image_spec:
            raise ValueError('Direct image/config ancestry mismatch')
        self.prep=prep;self.config=config;self._engine=engine
        self.tail=engine.new_tail(trainable=True)
        e=prep.image_spec['embedding_dim'];dim=2*e+config.fixed_channels+2*config.morphotypes
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.hidden_layer=_linear(dim,config.width)
            self.output_layer=_linear(config.width,len(prep.gene_ids))
        with torch.no_grad():self.output_layer.bias.copy_(_inverse_softplus(prep.initial_means))
        self._frozen=None

    @property
    def gene_ids(self):return self.prep.gene_ids
    def train(self,mode=True):
        if getattr(self,'_frozen',None) is not None and mode:
            raise ValueError('Frozen private direct predictor cannot enter train mode')
        super().train(mode);self.tail.eval();return self
    def adaptive_rows(self,pc,bank,start,stop):
        if bank.image_spec!=self.prep.image_spec or pc.preparation_identity!=self.prep.identity:
            raise ValueError('Direct full-case/image preparation mismatch')
        return self.tail(bank.rows(pc.case_id,start,stop))
    def hidden(self,adaptive,pc,start=0):
        return torch.tanh(self.hidden_layer(_features(adaptive,pc,start,start+len(adaptive))))
    def readout(self,hidden,g0,g1):
        if not 0<=g0<g1<=len(self.gene_ids):raise ValueError('Native gene block outside panel')
        return F.softplus(F.linear(hidden,self.output_layer.weight[g0:g1],self.output_layer.bias[g0:g1]))
    def baseline_hidden(self,pc,bank,limits,deadline):
        self.validate_frozen();pc.validate();bank.validate()
        if pc.n_supports*self.config.width*8>limits.max_array_bytes:raise IncompleteFit('BASELINE_HIDDEN_LIMIT')
        parts=[]
        with torch.no_grad():
            for r0 in range(0,pc.n_supports,limits.row_block):
                check_deadline(deadline);r1=min(pc.n_supports,r0+limits.row_block)
                parts.append(self.hidden(self.adaptive_rows(pc,bank,r0,r1),pc,r0).detach())
        bank.validate();self.validate_frozen();return torch.cat(parts)
    def freeze(self):
        if self._frozen is not None:self.validate_frozen();return self
        super().train(False)
        for p in self.parameters():p.requires_grad_(False);p.grad=None
        self._frozen=_freeze_record(self)
        return self
    @property
    def frozen_identity(self):
        self.validate_frozen();return stable_id(self._frozen)
    def validate_frozen(self):
        if self._frozen is None or _freeze_record(self)!=self._frozen:
            raise ValueError('Complete private baseline weights/flags/mode changed')
        ledger=getattr(self._engine,'ledger',None)
        if ledger is not None:ledger.add('frozen_direct_verified_bytes',sum(v.numel()*v.element_size() for v in self.state_dict().values()))


class ResidualPredictor(nn.Module):
    def __init__(self,prep,config,engine,baseline,V,s_Z,*,mode='inverse'):
        super().__init__()
        if mode not in ('inverse','residual_eco'):raise ValueError('Closed residual mode required')
        baseline.validate_frozen()
        if baseline.prep.identity!=prep.identity or config.to_dict()!=prep.config.to_dict():
            raise ValueError('Residual reference ancestry mismatch')
        if type(s_Z) not in (float,int) or not math.isfinite(s_Z) or s_Z<1e-8:
            raise IncompleteFit('INCOMPLETE_RESIDUAL_SCALE')
        if not math.isfinite(float(prep.c_B)*s_Z) or float(prep.c_B)*s_Z<=0:
            raise IncompleteFit('INCOMPLETE_RESIDUAL_SCALE')
        G=len(prep.gene_ids);K=config.rank;C=config.morphotypes;m=config.m;e=prep.image_spec['embedding_dim']
        V=cpu64(V,(G,K),'initial residual frame')
        if not torch.allclose(V.T@V,torch.eye(K,dtype=torch.float64),atol=1e-10,rtol=1e-10):
            raise ValueError('Orthonormal residual frame required')
        self.prep=prep;self.config=config;self.mode=mode;self._engine=engine
        # A fresh module/storage tree owns the baseline. Shared prefix data are
        # owned by ImageEngine; no parameter aliases to the caller are admitted.
        self.baseline=DirectPredictor(prep,config,engine)
        self.baseline.load_state_dict({k:v.detach().clone() for k,v in baseline.state_dict().items()},strict=True)
        self.baseline.freeze()
        self.tail=engine.new_tail(state={k:v.detach().cpu().clone() for k,v in baseline.tail.state_dict().items()},trainable=True)
        self.V=nn.Parameter(V.clone())
        length=C*m*K+C*C*3*m*K
        generator=torch.Generator(device='cpu').manual_seed(config.seed)
        raw=torch.rand((length,),dtype=torch.float64,generator=generator)*.1-.05
        norm=torch.linalg.vector_norm(raw)
        if not bool(torch.isfinite(norm)) or float(norm)==0:raise IncompleteFit('ZERO_INITIAL_OPERATOR_DRAW')
        self.U=nn.Parameter(raw/norm,requires_grad=(mode=='inverse'))
        self.register_buffer('s_Z',torch.tensor(float(s_Z),dtype=torch.float64))
        self.register_buffer('c_R',prep.c_B*self.s_Z)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed+1)
            self.reader_hidden=_linear(2*e,config.width)
            self.reader_output=_linear(config.width,config.learned_channels)
            self.background=_linear(2*C,m)
            if mode=='residual_eco':
                dim=2*e+config.fixed_channels+2*C
                self.eco_hidden=_linear(dim,config.width)
                self.eco_message_hidden=_linear(2*dim+3,config.width)
                self.eco_message_output=_linear(config.width,config.width)
                self.eco_update=_linear(2*config.width,config.width)
                self.eco_output=_linear(config.width,K)
                self.eco_observation=_linear(m,K)
        self.context_weight=nn.Parameter(torch.zeros(C,dtype=torch.float64),requires_grad=(mode=='inverse'))
        self.context_bias=nn.Parameter(torch.zeros((),dtype=torch.float64),requires_grad=(mode=='inverse'))
        self.omega_raw=nn.Parameter(torch.zeros(m,dtype=torch.float64),requires_grad=(mode=='inverse'))
        self.gamma_raw=nn.Parameter(torch.tensor(_scalar_logit(1.,.1,10.),dtype=torch.float64),requires_grad=(mode=='inverse'))
        self.rho_raw=nn.Parameter(torch.tensor(_scalar_logit(1.,.01,10.),dtype=torch.float64),requires_grad=(mode=='inverse'))
        self._last_report=None

    @property
    def gene_ids(self):return self.prep.gene_ids
    def _frame_guard(self):
        if (self.V.dtype!=torch.float64 or self.V.device.type!='cpu'
                or not bool(torch.isfinite(self.V.detach()).all())
                or not torch.allclose(self.V.detach().T@self.V.detach(),
                    torch.eye(self.config.rank,dtype=torch.float64),atol=1e-9,rtol=1e-9)
                or self.U.dtype!=torch.float64 or self.U.device.type!='cpu'
                or not bool(torch.isfinite(self.U.detach()).all())
                or not math.isclose(float(torch.linalg.vector_norm(self.U.detach())),1.,rel_tol=1e-9,abs_tol=1e-9)
                or not math.isfinite(float(self.s_Z)) or float(self.s_Z)<1e-8
                or not math.isfinite(float(self.c_R)) or float(self.c_R)<=0
                or not math.isclose(float(self.c_R),float(self.prep.c_B)*float(self.s_Z),rel_tol=1e-12,abs_tol=1e-14)):
            raise ValueError('Residual frame/operator/coordinate-unit domain changed')
    def train(self,mode=True):
        # nn.Module.train would recursively enter the private frozen baseline.
        self.training=mode
        for name,module in self.named_children():
            if name=='baseline':continue
            module.train(mode)
        self.tail.eval();self.baseline.validate_frozen();return self
    def adaptive_rows(self,pc,bank,start,stop):
        if pc.preparation_identity!=self.prep.identity or bank.image_spec!=self.prep.image_spec:
            raise ValueError('Residual image/full-case ancestry mismatch')
        return self.tail(bank.rows(pc.case_id,start,stop))
    def response(self,adaptive,pc):
        if len(adaptive)!=pc.n_supports:raise ValueError('Response requires complete case rows')
        learned=torch.tanh(self.reader_output(torch.tanh(self.reader_hidden(adaptive))))
        summary=pc.summary[None].expand(pc.n_supports,-1)
        return torch.cat((pc.fixed,learned),dim=1)-self.background(torch.cat((pc.inventory,summary),dim=1))
    def raw_operator(self,pc):
        self._frame_guard()
        return owned_operator.raw_blocks(pc.inventory,pc.graph,self.U,self.context_weight,self.context_bias,
                                         m=self.config.m,k=self.config.rank)
    def scale(self,prepared_B):
        self._frame_guard()
        if set(prepared_B)!=set(self.prep.B_case_ids):raise ValueError('Full original B scale roster required')
        for pc in prepared_B.values():
            pc.validate()
            if pc.preparation_identity!=self.prep.identity:raise ValueError('Scale preparation ancestry mismatch')
        return owned_operator.global_scale(prepared_B,self.U,self.context_weight,self.context_bias,
            patient_N=self.prep.patient_N,k=self.config.rank)
    def initializer_scale(self,prepared_B):
        self._frame_guard()
        if set(prepared_B)!=set(self.prep.B_case_ids):raise ValueError('Full B initializer scale roster required')
        for pc in prepared_B.values():
            pc.validate()
            if pc.preparation_identity!=self.prep.identity:raise ValueError('Initializer scale ancestry mismatch')
        return owned_operator.global_scale(prepared_B,self.U,torch.zeros_like(self.context_weight),
            torch.zeros_like(self.context_bias),patient_N=self.prep.patient_N,k=self.config.rank)
    def precision(self,pc):
        ell=math.log(2)*torch.tanh(self.omega_raw)
        channel=self.config.m*torch.softmax(ell,dim=0)
        omega=channel[None].expand(pc.n_supports,-1)
        gamma=.1+9.9*torch.sigmoid(self.gamma_raw)
        rho=.01+9.99*torch.sigmoid(self.rho_raw)
        return omega,gamma,rho
    def _eco(self,adaptive,pc):
        limits=self._engine.limits
        dim=2*self.prep.image_spec['embedding_dim']+self.config.fixed_channels+2*self.config.morphotypes
        edges=pc.graph['receiver'].numel()
        if pc.n_supports*dim*8>limits.max_array_bytes:raise IncompleteFit('ECO_FEATURE_LIMIT')
        # Check the concatenation and both indexed feature copies BEFORE indexing.
        if edges*(2*dim+3)*8>limits.max_array_bytes:raise IncompleteFit('ECO_EDGE_LIMIT')
        if edges*self.config.width*8>limits.max_array_bytes:raise IncompleteFit('ECO_MESSAGE_LIMIT')
        features=_features(adaptive,pc,0,pc.n_supports)
        hidden=torch.tanh(self.eco_hidden(features))
        receiver=pc.graph['receiver'];sender=pc.graph['sender'];kernels=pc.graph['kernels']
        edge=torch.cat((features[receiver],features[sender],kernels),dim=1)
        messages=self.eco_message_output(torch.tanh(self.eco_message_hidden(edge)))
        aggregate=torch.zeros_like(hidden).index_add(0,receiver,messages)
        updated=hidden+torch.tanh(self.eco_update(torch.cat((hidden,aggregate),dim=1)))
        # Include exactly the same learned response observation opportunity as
        # the inverse, while the graph residual has no solver dependency.
        observation=self.response(adaptive,pc)
        return self.eco_output(updated)+self.eco_observation(observation)
    def coordinates(self,adaptive,pc,nu,*,deadline):
        check_deadline(deadline);pc.validate();self.baseline.validate_frozen();self._frame_guard()
        if self.mode=='residual_eco':
            z=self._eco(adaptive,pc)
            report=dict(complete=True,mode='residual_eco',solver_calls=0,edges=len(pc.graph['sender']))
        else:
            if (type(nu) is not torch.Tensor or nu.dtype!=torch.float64 or nu.device.type!='cpu'
                    or nu.ndim!=0 or not bool(torch.isfinite(nu.detach())) or float(nu.detach())<1e-8):
                raise IncompleteFit('INCOMPLETE_RESPONSE_SCALE')
            sb,eb=self.raw_operator(pc);omega,gamma,rho=self.precision(pc)
            z,report=solve_response(sb/nu,eb/nu,pc.graph,self.response(adaptive,pc),omega,pc.nuisance,rho,gamma,
                max_iterations=self.config.pcg_iterations,rtol=self.config.pcg_rtol,
                atol=self.config.pcg_atol,deadline=deadline)
        self._last_report=report
        if not report.get('complete'):
            error=IncompleteFit('INCOMPLETE_RESPONSE_SOLVE',plain(report));error.solver_report=report;raise error
        if not bool(torch.isfinite(z.detach()).all()):raise IncompleteFit('NONFINITE_COORDINATES')
        check_deadline(deadline);return z,report
    def baseline_hidden(self,pc,bank,limits,deadline):
        return self.baseline.baseline_hidden(pc,bank,limits,deadline)
    def readout(self,z,baseline_hidden,row_start,row_stop,g0,g1):
        d0=self.baseline.readout(baseline_hidden[row_start:row_stop],g0,g1)
        f=torch.relu(d0+self.c_R*(z[row_start:row_stop]@self.V[g0:g1].T))
        return f,d0
    def initializer_loss(self,pc,adaptive,teacher,nu):
        if tuple(teacher.shape)!=(pc.n_supports,self.config.rank):raise ValueError('Full refreshed teacher required')
        den=len(self.prep.B_patient_ids)*self.prep.patient_N[pc.patient_id]
        if self.mode=='residual_eco':
            return (self._eco(adaptive,pc)-teacher.detach()).square().sum()/(den*self.config.rank)
        # Only U participates. Observation, nuisance/reference precision,
        # reader/image/frame and initial context are fixed in this stage.
        sb,eb=owned_operator.raw_blocks(pc.inventory,pc.graph,self.U,
            torch.zeros_like(self.context_weight),torch.zeros_like(self.context_bias),
            m=self.config.m,k=self.config.rank)
        r=self.response(adaptive,pc).detach()
        error=r-apply_response(sb/nu,eb/nu,pc.graph,teacher.detach())
        profiled=profile_precision(error,torch.ones_like(error),pc.nuisance,error.new_tensor(1.))
        return (error*profiled).sum()/(den*self.config.m)
    def euclidean_parameters(self):
        return tuple(p for name,p in self.named_parameters() if p.requires_grad
                     and name not in ('U','V') and not name.startswith('baseline.'))
    def frame_parameters(self):return self.U,self.V
    def initializer_parameters(self):
        return (self.U,) if self.mode=='inverse' else self.euclidean_parameters()


def _nu_binding(model,nu,receipt):
    energy=receipt.get('energy')
    if (type(energy) is not dict or energy.get('complete') is not True
            or energy.get('B_case_ids')!=list(model.prep.B_case_ids)
            or type(energy.get('value')) not in (int,float)
            or not math.isclose(float(energy['value']),float(nu),rel_tol=1e-12,abs_tol=1e-14)):
        raise ValueError('Completed final all-B energy binding required')
    return dict(preparation=model.prep.identity,B_ancestry=stable_id(model.prep.ancestry),
        U=tensor_record(model.U),context_weight=tensor_record(model.context_weight),
        context_bias=tensor_record(model.context_bias),nu=float(nu),energy=plain(energy))


class Predictor:
    def __init__(self,model,prep,alpha,nu,receipt):
        if type(model) not in (DirectPredictor,ResidualPredictor) or model.prep.identity!=prep.identity:
            raise TypeError('Complete owned predictor/preparation required')
        if type(alpha) not in (int,float) or not math.isfinite(alpha) or not 0<=alpha<=1:
            raise ValueError('Finite scalar C mixture required')
        self.model=model;self.prep=prep;self.alpha=float(alpha);self.receipt=plain(receipt)
        if type(model) is DirectPredictor:
            if alpha!=0 or nu is not None:raise ValueError('Direct leaf has no residual alpha/nu')
            model.freeze();self.nu=None;self.nu_binding=None
        else:
            model.baseline.validate_frozen()
            self.nu=None if nu is None else float(nu)
            if model.mode=='inverse':
                if self.nu is None or not math.isfinite(self.nu) or self.nu<1e-8:raise ValueError('Final finite B nu required')
                self.nu_binding=_nu_binding(model,self.nu,self.receipt)
            else:
                if nu is not None:raise ValueError('Residual ECO has no inverse response scale')
                self.nu_binding=None
            model.train(False)
            for p in model.parameters():p.requires_grad_(False);p.grad=None
        self._state_identity=stable_id(_module_state(model))
        self._deployment_identity=stable_id(dict(alpha=self.alpha,nu=self.nu,receipt=self.receipt))

    @property
    def gene_ids(self):return self.prep.gene_ids
    def validate(self):
        self.prep.validate()
        if stable_id(dict(alpha=self.alpha,nu=self.nu,receipt=self.receipt))!=self._deployment_identity:
            raise ValueError('Frozen deployment mixture/receipt changed')
        baseline=self.model if type(self.model) is DirectPredictor else self.model.baseline
        baseline.validate_frozen()
        if stable_id(_module_state(self.model))!=self._state_identity:raise ValueError('Frozen deployed model changed')
        if self.nu_binding is not None and _nu_binding(self.model,self.nu,self.receipt)!=self.nu_binding:
            raise ValueError('Final B operator/scale binding changed')
    def iter_predictions(self,pc,bank,*,limits,deadline):
        if limits.to_dict()!=self.model._engine.limits.to_dict():raise ValueError('Prediction execution limits differ from admitted image/model plan')
        self.validate();pc.validate();bank.validate();check_deadline(deadline)
        if pc.preparation_identity!=self.prep.identity:raise ValueError('Prediction preparation mismatch')
        G=len(self.gene_ids);n=pc.n_supports
        with torch.no_grad():
            if type(self.model) is DirectPredictor:
                hidden=self.model.baseline_hidden(pc,bank,limits,deadline);z=None
            else:
                hidden=self.model.baseline_hidden(pc,bank,limits,deadline)
                if self.alpha!=0:
                    if n*2*self.prep.image_spec['embedding_dim']*8>limits.max_array_bytes:raise IncompleteFit('ADAPTIVE_ROWS_LIMIT')
                    parts=[]
                    for r0 in range(0,n,limits.row_block):
                        check_deadline(deadline);r1=min(n,r0+limits.row_block)
                        parts.append(self.model.adaptive_rows(pc,bank,r0,r1))
                    adaptive=torch.cat(parts)
                    nu=None if self.nu is None else torch.tensor(self.nu,dtype=torch.float64)
                    z,_=self.model.coordinates(adaptive,pc,nu,deadline=deadline)
                else:z=None
            for r0 in range(0,n,limits.row_block):
                r1=min(n,r0+limits.row_block)
                for g0 in range(0,G,limits.gene_block):
                    check_deadline(deadline);g1=min(G,g0+limits.gene_block)
                    if type(self.model) is DirectPredictor:mu=self.model.readout(hidden[r0:r1],g0,g1)
                    elif z is None:mu=self.model.baseline.readout(hidden[r0:r1],g0,g1)
                    else:
                        f,d0=self.model.readout(z,hidden,r0,r1,g0,g1);mu=d0+self.alpha*(f-d0)
                    if not bool(torch.isfinite(mu).all()) or bool((mu<0).any()):raise ValueError('Invalid native deployed mean')
                    yield r0,r1,g0,g1,mu.detach().cpu().contiguous().clone()
        bank.validate();self.validate();check_deadline(deadline)


META_KEYS={'schema','kind','config','preparation','image_spec','alpha','nu','receipt',
           'nu_binding','frozen_direct','state_specs','identity'}


def _validate_image_spec(image):
    from .imaging import _RENDER
    keys={'schema','recipe','embedding_dim','blocks','prefix_tokens','spatial_tokens','prefix_boundary',
          'image_dtype','head_dtype','device','base_reference','frozen_prefix_identity',
          'initial_tail_identity','tail_state_spec','render_recipe','context_recipe'}
    if (type(image) is not dict or set(image)!=keys
            or image['schema']!='virtualst.native_response_optimized.image_spec.v001'
            or image['recipe']!=IMAGE_RECIPE or image['blocks']!=12 or image['prefix_tokens']!=1
            or image['spatial_tokens']!=196 or image['prefix_boundary']!='complete197_before_block11'
            or image['image_dtype']!='float32' or image['head_dtype']!='float64'
            or image['context_recipe']!='frozen_context_prefix_CLS' or image['render_recipe']!=_RENDER
            or type(image['base_reference']) is not dict or not image['base_reference']):
        raise ValueError('Closed owned image recipe/specification required')
    device=image['device']
    if type(device) is not str or (device!='cpu' and not(device.startswith('cuda:') and device[5:].isdigit())):
        raise ValueError('Explicit saved image device required')
    for key in ('frozen_prefix_identity','initial_tail_identity'):
        value=image[key]
        if type(value) is not str or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Exact image foundation digests required')


def _capsule_receipt(predictor):
    """Carry bounded fit/C identities, never arbitrary fitting-work payloads."""
    r=predictor.receipt;cal=r.get('calibration') or {}
    if r.get('schema')=='virtualst.optimized.deployment_receipt.v001':return plain(r)
    # The root fit report is separately durable; the deployment capsule keeps
    # only the prediction boundary and complete energy binding.
    return dict(schema='virtualst.optimized.deployment_receipt.v001',energy=plain(r.get('energy')),
        fit=dict(complete=True,mode='direct' if type(predictor.model) is DirectPredictor else predictor.model.mode,
                 B_case_ids=list(predictor.prep.B_case_ids),C_case_ids=list(r.get('C_case_ids',[]))),
        calibration=dict(alpha=predictor.alpha,rule='finite_C_scalar_or_direct_leaf',
                         prediction_seal=cal.get('prediction_seal')))


def _validate_receipt(receipt,kind,prep,alpha):
    if (type(receipt) is not dict or set(receipt)!={'schema','energy','fit','calibration'}
            or receipt['schema']!='virtualst.optimized.deployment_receipt.v001'):
        raise ValueError('Closed target-free deployment receipt required')
    fit=receipt['fit'];cal=receipt['calibration']
    if (type(fit) is not dict or set(fit)!={'complete','mode','B_case_ids','C_case_ids'}
            or fit['complete'] is not True or fit['mode']!=kind or fit['B_case_ids']!=list(prep.B_case_ids)
            or type(fit['C_case_ids']) is not list or len(set(fit['C_case_ids']))!=len(fit['C_case_ids'])
            or any(type(x) is not str or not x or len(x)>512 for x in fit['C_case_ids'])
            or set(fit['C_case_ids'])&set(prep.B_case_ids)):
        raise ValueError('Declared independent fitting/C case boundary required')
    if (type(cal) is not dict or set(cal)!={'alpha','rule','prediction_seal'} or cal['alpha']!=alpha
            or cal['rule']!='finite_C_scalar_or_direct_leaf'
            or (cal['prediction_seal'] is not None and (type(cal['prediction_seal']) is not str
                or len(cal['prediction_seal'])!=64 or any(c not in '0123456789abcdef' for c in cal['prediction_seal'])))):
        raise ValueError('Closed finite C scalar receipt required')
    energy=receipt['energy']
    if kind!='inverse':
        if energy is not None:raise ValueError('Noninverse deployment has no energy payload')
    elif (type(energy) is not dict or not {'complete','B_case_ids','value'}<=set(energy)
            or not set(energy)<={'complete','B_case_ids','value','preparation_identity'}):
        raise ValueError('Closed final B energy receipt required')


def _head_shapes(e,config,G,kind):
    w=config.width;C=config.morphotypes;m=config.m;K=config.rank;dim=2*e+config.fixed_channels+2*C
    direct={'hidden_layer.weight':(w,dim),'hidden_layer.bias':(w,),
            'output_layer.weight':(G,w),'output_layer.bias':(G,)}
    if kind=='direct':return direct
    shapes={'baseline.'+name:shape for name,shape in direct.items()}
    shapes.update(V=(G,K),U=(C*m*K+C*C*3*m*K,),s_Z=(),c_R=(),
        context_weight=(C,),context_bias=(),omega_raw=(m,),gamma_raw=(),rho_raw=())
    for name,ins,outs in (('reader_hidden',2*e,w),('reader_output',w,config.learned_channels),('background',2*C,m)):
        shapes[name+'.weight']=(outs,ins);shapes[name+'.bias']=(outs,)
    if kind=='residual_eco':
        for name,ins,outs in (('eco_hidden',dim,w),('eco_message_hidden',2*dim+3,w),
                              ('eco_message_output',w,w),('eco_update',2*w,w),('eco_output',w,K),
                              ('eco_observation',m,K)):
            shapes[name+'.weight']=(outs,ins);shapes[name+'.bias']=(outs,)
    return shapes


def bundle_state_spec(meta):
    """Pure closed inventory derived from declared own architecture, no factory."""
    if type(meta) is not dict or set(meta)!=META_KEYS or meta['schema']!='virtualst.optimized.predictor.v001':
        raise ValueError('Closed owned predictor capsule required')
    kind=meta['kind']
    if kind not in ('direct','inverse','residual_eco'):raise ValueError('Closed deployment kind required')
    config=FitConfig(**meta['config']);p=meta['preparation'];image=meta['image_spec']
    _validate_image_spec(image)
    if type(p) is not dict or set(p)!=Preparation.KEYS or p['config']!=meta['config'] or p['image_spec']!=image:
        raise ValueError('Capsule preparation/image/config mismatch')
    e=image.get('embedding_dim');tail=image.get('tail_state_spec')
    if (type(e) is not int or e<1 or type(tail) is not dict or not tail
            or any(not k.startswith(('block.','norm.')) for k in tail)):
        raise ValueError('Declared image-tail architecture required before factory')
    spec={}
    for name,item in tail.items():
        if (type(item) is not dict or set(item)!={'shape','dtype'} or item['dtype']!='float32'
                or type(item['shape']) is not list or any(type(v) is not int or v<1 for v in item['shape'])):
            raise ValueError('Exact float32 tail tensor specification required')
        spec['model.tail.'+name]=plain(item)
        if kind!='direct':spec['model.baseline.tail.'+name]=plain(item)
    G=len(p['gene_ids']);d=3*e+8
    if G!=config.panel_size:raise ValueError('Panel width differs from configured architecture')
    prep_shapes={'c_B':(),'initial_means':(G,),'mean':(d,),'scale':(d,),
                 'projection':(d,config.fixed_channels),'centers':(config.morphotypes,config.fixed_channels)}
    spec.update({'preparation.'+k:dict(shape=list(v),dtype='float64') for k,v in prep_shapes.items()})
    spec.update({'model.'+k:dict(shape=list(v),dtype='float64') for k,v in _head_shapes(e,config,G,kind).items()})
    return spec


def validate_bundle(meta,state):
    """Pure domain/hash/ancestry validation; accepts a bounded lazy Mapping."""
    spec=bundle_state_spec(meta)
    if not isinstance(state,Mapping) or set(state)!=set(spec) or set(meta['state_specs'])!=set(spec):
        raise ValueError('Closed capsule numeric inventory mismatch')
    records={}
    for name,item in spec.items():
        value=state[name]
        if (type(value) is not torch.Tensor or value.device.type!='cpu' or value.requires_grad
                or value.grad_fn is not None or list(value.shape)!=item['shape']
                or str(value.dtype).removeprefix('torch.')!=item['dtype']
                or not bool(torch.isfinite(value).all())):
            raise ValueError('Capsule numeric domain mismatch: '+name)
        records[name]=tensor_record(value)
        if records[name]!=meta['state_specs'][name]:raise ValueError('Capsule tensor binding mismatch: '+name)
    if stable_id({k:v for k,v in meta.items() if k!='identity'})!=meta['identity']:
        raise ValueError('Capsule metadata identity mismatch')
    prep=Preparation({k:state['preparation.'+k] for k in ('c_B','initial_means','mean','scale','projection','centers')},meta['preparation'])
    alpha=meta['alpha'];kind=meta['kind']
    if type(alpha) not in (int,float) or not math.isfinite(alpha) or not 0<=alpha<=1:raise ValueError('Invalid saved alpha')
    _validate_receipt(meta['receipt'],kind,prep,alpha)
    frozen=meta['frozen_direct'];prefix='model.' if kind=='direct' else 'model.baseline.'
    expected={name[len(prefix):]:record for name,record in records.items() if name.startswith(prefix)}
    module_parents={''}
    for name in expected:
        parts=name.split('.')[:-1]
        module_parents.update('.'.join(parts[:i]) for i in range(1,len(parts)+1))
    if (type(frozen) is not dict or set(frozen)!={'state','flags','training'} or frozen['state']!=expected
            or type(frozen['flags']) is not dict or set(frozen['flags'])!=set(expected)
            or any(v is not False for v in frozen['flags'].values())
            or type(frozen['training']) is not dict or frozen['training'].get('') is not False
            or not module_parents<=set(frozen['training'])
            or any(v is not False for v in frozen['training'].values())):
        raise ValueError('Complete frozen baseline capsule guard required')
    if kind=='direct':
        if alpha!=0 or meta['nu'] is not None or meta['nu_binding'] is not None:raise ValueError('Invalid direct-only leaf')
    else:
        config=FitConfig(**meta['config']);V=state['model.V'];U=state['model.U']
        if (not torch.allclose(V.T@V,torch.eye(config.rank,dtype=torch.float64),atol=1e-10,rtol=1e-10)
                or not math.isclose(float(torch.linalg.vector_norm(U)),1.,rel_tol=1e-10,abs_tol=1e-10)):
            raise ValueError('Saved residual frame/operator outside orthonormal/sphere domain')
        sz=float(state['model.s_Z']);cr=float(state['model.c_R'])
        if sz<1e-8 or cr<=0 or not math.isclose(cr,float(prep.c_B)*sz,rel_tol=1e-12,abs_tol=1e-14):
            raise ValueError('Saved residual coordinate units mismatch')
        if kind=='inverse':
            nu=meta['nu'];binding=meta['nu_binding'];energy=meta['receipt'].get('energy')
            if type(nu) not in (int,float) or not math.isfinite(nu) or nu<1e-8:raise ValueError('Invalid final B response unit')
            expected_binding=dict(preparation=prep.identity,B_ancestry=stable_id(prep.ancestry),
                U=records['model.U'],context_weight=records['model.context_weight'],context_bias=records['model.context_bias'],
                nu=float(nu),energy=energy)
            if (binding!=expected_binding or type(energy) is not dict or energy.get('complete') is not True
                    or energy.get('B_case_ids')!=list(prep.B_case_ids)
                    or type(energy.get('value')) not in (int,float)
                    or not math.isclose(float(energy['value']),float(nu),rel_tol=1e-12,abs_tol=1e-14)):
                raise ValueError('Final all-B energy/operator/ancestry binding mismatch')
        elif meta['nu'] is not None or meta['nu_binding'] is not None:raise ValueError('ECO has no inverse scale')
    return spec


def state_bundle(predictor):
    if type(predictor) is not Predictor:raise TypeError('Owned deployment Predictor required')
    predictor.validate();model=predictor.model
    baseline=model if type(model) is DirectPredictor else model.baseline
    state={'preparation.'+k:v for k,v in predictor.prep.state_dict().items()}
    state.update({'model.'+k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()})
    meta=dict(schema='virtualst.optimized.predictor.v001',kind='direct' if type(model) is DirectPredictor else model.mode,
        config=model.config.to_dict(),preparation=predictor.prep.metadata(),image_spec=plain(predictor.prep.image_spec),
        alpha=predictor.alpha,nu=predictor.nu,receipt=_capsule_receipt(predictor),nu_binding=plain(predictor.nu_binding),
        frozen_direct=plain(baseline._frozen),state_specs={k:tensor_record(v) for k,v in state.items()})
    meta['identity']=stable_id(meta);validate_bundle(meta,state);return meta,state


def restore_bundle(meta,state,engine):
    validate_bundle(meta,state)
    if engine.image_spec!=meta['image_spec']:raise ValueError('Reload factory image architecture/ancestry mismatch')
    prep=Preparation({k:state['preparation.'+k] for k in ('c_B','initial_means','mean','scale','projection','centers')},meta['preparation'])
    config=FitConfig(**meta['config']);kind=meta['kind']
    if kind=='direct':
        model=DirectPredictor(prep,config,engine)
        model.load_state_dict({k[len('model.'):]:v for k,v in state.items() if k.startswith('model.')},strict=True)
        model.freeze()
    else:
        baseline=DirectPredictor(prep,config,engine)
        baseline.load_state_dict({k[len('model.baseline.'):]:v for k,v in state.items() if k.startswith('model.baseline.')},strict=True)
        baseline.freeze()
        model=ResidualPredictor(prep,config,engine,baseline,state['model.V'],float(state['model.s_Z']),mode=kind)
        model.load_state_dict({k[len('model.'):]:v for k,v in state.items() if k.startswith('model.')},strict=True)
        model.baseline.validate_frozen()
    predictor=Predictor(model,prep,meta['alpha'],meta['nu'],meta['receipt'])
    if _freeze_record(model if kind=='direct' else model.baseline)!=meta['frozen_direct']:
        raise ValueError('Reloaded private baseline flags/state mismatch')
    return predictor
