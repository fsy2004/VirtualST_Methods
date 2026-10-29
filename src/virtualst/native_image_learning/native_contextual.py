"""Native-index contextual captured-stock calibration, authored UNEXECUTED.

Statistical native observations are never atoms/areas. Full finite recurrence
and finite restarted CD are differentiated literally; no implicit field solve.
No data, weights, fitting or checks execute on import.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace, asdict
from itertools import combinations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .encoder import ImageEvidenceEncoder, _indices
from .native_fit import NativeTrainingScene, NativeInitialization, bind_native_initialization, _model_fingerprint
from .profile_fit import SProfilePredictor, ProfileSchedule, fit_profiled
from .total_shape import ShapeOutput


MODEL_FAMILY = "native_contextual_calibrated_v1"


def _finite(name, value):
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"nonfinite {name}")


@dataclass(frozen=True)
class NativeContextTrainingScene(NativeTrainingScene):
    def validate(self):
        super().validate()
        if self.evidence.geometry.source_kind != "native_index":
            raise ValueError("native contextual calibration requires native-index evidence")


class NativeContextModel(nn.Module):
    """Complete native finite-context + response + conditional calibration model.

    The caller supplies a fixed canonical coordinate-neighbor graph, validated
    by SceneGeometry. Its producer/tie recipe is explicit saved provenance;
    this module does not infer physical mass or modify the sampling layout.
    """

    def __init__(self, *, encoder, n_genes, components=3, basis_count=4,
                 n_states=3, n_channels=3, component_width=4, hidden=32,
                 recurrence_steps=3, response_rank=4, pairwise=True,
                 state_bound=6., capacity_bound=4., embedding_bound=2.,
                 interaction_bound=3., response_bound=4., modulation_bound=1.,
                 gain_bound=4., attention_bound=4., restart_max=.9,
                 modulation_penalty=1e-3, loading_norm_min=1e-10,
                 minimum_normalization=1e-30, gene_chunk=64, native_chunk=128,
                 checkpoint_response=True, graph_recipe_id=None,
                 max_context_values=30_000_000, max_response_values=8_000_000,
                 max_native_values=30_000_000, model_family=MODEL_FAMILY,
                 precision_policy="encoder32_context64_v1"):
        super().__init__()
        if model_family != MODEL_FAMILY or encoder.get("mode") not in ("native_descriptor","native_prefix"):
            raise ValueError("explicit native contextual family and native evidence required")
        if precision_policy!="encoder32_context64_v1":
            raise ValueError("explicit mixed-role precision policy required")
        dimensions=locals().copy()
        for name in ("n_genes","components","basis_count","n_states","n_channels","component_width","hidden","recurrence_steps","gene_chunk","native_chunk","max_context_values","max_response_values","max_native_values"):
            value=dimensions[name]
            if isinstance(value,bool) or not isinstance(value,int) or value<1:
                raise ValueError(f"positive integer {name} required")
        if not 2<=n_states<=32 or not 2<=n_channels<=8 or components>32 or basis_count>128:
            raise ValueError("finite state/channel/component/prototype limits exceeded")
        if isinstance(response_rank,bool) or not isinstance(response_rank,int) or not 0<=response_rank<=64:
            raise ValueError("response rank in [0,64] required")
        for name in ("state_bound","capacity_bound","embedding_bound","interaction_bound","response_bound","modulation_bound","gain_bound","attention_bound","modulation_penalty","loading_norm_min","minimum_normalization"):
            value=dimensions[name]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError(f"finite positive {name} required")
        if not isinstance(pairwise,bool) or not isinstance(checkpoint_response,bool) or not 0<restart_max<1:
            raise ValueError("explicit variants and strictly subunit restart bound required")
        if not isinstance(graph_recipe_id,str) or not graph_recipe_id:
            raise ValueError("saved fixed coordinate graph/tie-rule provenance required")
        if max(capacity_bound,gain_bound,response_bound+response_rank*modulation_bound)>30:
            raise ValueError("safe finite exponential bounds exceeded")
        if n_states*(2**n_channels)*n_genes>max_context_values or n_genes*basis_count>max_native_values:
            raise ValueError("response parameter/coefficient storage cap exceeded")
        self.config={k:copy.deepcopy(v) for k,v in dimensions.items() if k not in ("self","__class__","dimensions")}
        self.encoder=ImageEvidenceEncoder(**encoder)
        self.config["encoder"]=copy.deepcopy(self.encoder.config)
        self.n_genes,self.components,self.basis_count=n_genes,components,basis_count
        self.n_states,self.n_channels=n_states,n_channels
        self.total_mode="shared"
        self.coefficient_count=basis_count
        self.recurrence_steps,self.response_rank=recurrence_steps,response_rank
        for name in ("state_bound","capacity_bound","embedding_bound","interaction_bound","response_bound","modulation_bound","gain_bound","attention_bound","restart_max","modulation_penalty","loading_norm_min","minimum_normalization","gene_chunk","native_chunk","checkpoint_response","max_context_values","max_response_values","max_native_values"):
            setattr(self,name,dimensions[name])
        h=self.encoder.hidden
        self.component_embeddings=nn.Parameter(.05*torch.randn(components,component_width))
        self.state_net=nn.Sequential(nn.Linear(3*h+component_width,hidden),nn.SiLU(),nn.Linear(hidden,n_states))
        self.edge_net=nn.Sequential(nn.Linear(2*h+1,hidden),nn.SiLU(),nn.Linear(hidden,n_channels))
        self.global_net=nn.Linear(h,n_channels)
        self.raw_sender=nn.Parameter(.05*torch.randn(n_states,n_channels))
        self.raw_receiver=nn.Parameter(.05*torch.randn(n_states,n_channels))
        self.raw_restart=nn.Parameter(torch.zeros(n_channels))
        self.raw_global=nn.Parameter(torch.zeros(n_channels))
        self.raw_gain=nn.Parameter(torch.zeros(n_channels))
        q=torch.tensor([[float((mask>>k)&1) for k in range(n_channels)] for mask in range(2**n_channels)])
        self.register_buffer("configurations",q)
        pairs=list(combinations(range(n_channels),2)) if pairwise else []
        self.register_buffer("configuration_pairs",torch.stack([q[:,i]*q[:,j] for i,j in pairs],-1) if pairs else torch.empty(q.shape[0],0))
        self.raw_interactions=nn.Parameter(.02*torch.randn(n_states,len(pairs))) if pairs else None
        self.raw_beta=nn.Parameter(.02*torch.randn(n_states,q.shape[0],n_genes))
        if response_rank:
            self.response_net=nn.Linear(3*h,response_rank)
            self.raw_modulation=nn.Parameter(.02*torch.randn(n_states,q.shape[0],response_rank))
            self.raw_loadings=nn.Parameter(torch.randn(n_genes,response_rank))
        else:
            self.response_net=None
            self.register_parameter("raw_modulation",None)
            self.register_parameter("raw_loadings",None)
        self.mixture_net=nn.Linear(2*h,components) if components>1 else None
        self.basis_net=nn.Linear(2*h,basis_count) if basis_count>1 else None
        self.register_buffer("density_coefficients",torch.zeros(n_genes,basis_count))
        self.register_buffer("coefficients_ready",torch.tensor(False))
        with torch.no_grad():
            self.state_net[-1].weight.mul_(.02)
            self.state_net[-1].bias.mul_(.02)
        self.reset_work()

    @property
    def predictor_class(self):
        return NativeContextPredictor

    def refresh_config(self):
        self.config["encoder"]=copy.deepcopy(self.encoder.config)
        return self.config

    def apply_precision_policy(self,device="cpu"):
        # Role casts are explicit; no autocast/loss scaling is used.
        self.to(device=device,dtype=torch.float64)
        self.encoder.to(device=device,dtype=torch.float32)
        self.refresh_config()
        return self

    def precision_state(self):
        state={name:str(value.dtype) for name,value in self.state_dict().items()}
        for name,value in self.state_dict().items():
            expected=torch.float32 if name.startswith("encoder.") else torch.float64
            if value.is_floating_point() and value.dtype!=expected:
                raise ValueError("native production precision role mismatch: "+name)
        return dict(policy=self.config["precision_policy"],state_dtypes=state)

    def _context_view(self,context):
        self.encoder.assert_current(context)
        # Frozen dataclass replacement keeps actual identity/version binding;
        # cast remains in autograd. Geometry is fixed and is not relabeled.
        fields={name:getattr(context,name).to(dtype=torch.float64) for name in
            ("unit_features","native_features","native_second_moment","native_geometry_features",
             "full_summary","capture_summary","summary_features")}
        return replace(context,**fields)

    def validate_fit_initialization(self,groups):
        self.precision_state()
        binding=getattr(self,"initialization_binding",None)
        if not isinstance(binding,NativeInitialization):
            raise ValueError("complete production initialization binding required")
        construction=getattr(self,"clean_initialization_receipt",None)
        if not isinstance(construction,dict) or construction.get("state_sha256")!=binding.state_sha256 or bool(self.coefficients_ready):
            raise ValueError("initializer-created clean complete state required; relabeling arbitrary fitted state is forbidden")
        binding.validate(groups)
        if tuple(groups)!=getattr(self,"initialization_fit_scope",None):
            raise ValueError("initialization binding belongs to another actual fit scope")
        if binding.state_sha256!=_model_fingerprint(self):
            raise ValueError("complete model changed after clean initialization binding")
        if self.encoder.prefix_backbone=="kaiko_block11":
            if binding.supervision_ancestry!="image_only":
                raise ValueError("proper tail must be freshly image-only initialized")
            self.encoder.require_original_initial_tail()
        elif binding.supervision_ancestry!="fresh":
            raise ValueError("fixture initialization must be explicitly fresh")
        return dict(binding=asdict(binding),construction=copy.deepcopy(construction),fit_scope=list(groups),precision=self.precision_state(),
                    material=self.encoder.require_material_ready())

    def parameter_multipliers(self,tail_factor):
        if tail_factor!=.01:
            raise ValueError("native production tail direction multiplier must be .01")
        roles=[]
        seen=set()
        aliases=list(self.named_parameters(remove_duplicate=False))
        if len({id(p) for _,p in aliases})!=len(aliases):
            raise ValueError("aliased parameters prevent a disjoint role partition")
        for name,p in self.named_parameters():
            if id(p) in seen or not p.requires_grad:
                raise ValueError("production parameters must be exhaustive, disjoint and trainable")
            seen.add(id(p))
            role=self.encoder.parameter_role(name[len("encoder."):]) if name.startswith("encoder.") else "context_response"
            roles.append(dict(name=name,role=role,multiplier=tail_factor if role=="pretrained_tail" else 1.,
                              dtype=str(p.dtype),values=p.numel()))
        if len(seen)!=len(list(self.parameters())):
            raise ValueError("parameter role partition incomplete")
        return roles

    def production_state(self):
        return dict(precision=self.precision_state(),terminal_sha256=_model_fingerprint(self),
                    material=self.encoder.require_material_ready())

    def reset_work(self):
        self.encoder.reset_work()
        self.work=dict(context_calls=0,recurrence_steps=0,edge_channel_visits=0,
            global_reduction_values=0,response_blocks=0,response_values=0,
            response_checkpoints=0,shape_calls=0,native_gene_values=0,
            query_calls=0,initialization_cpu_values=0)

    def work_snapshot(self):
        return dict(model=copy.deepcopy(self.work),encoder=copy.deepcopy(self.encoder.work),
            derivative="literal_finite_recurrence_and_finite_CD_with_zero_projection_tie",
            physical_atoms=False,calibration_unit="count_per_canonical_native_index",
            exact_kernel_work="unknown",peak_allocated_bytes="unmeasured")

    def regularization_loss(self):
        if not self.response_rank:
            return self.raw_beta.new_zeros(())
        return .5*self.modulation_penalty*(self.modulation_bound*torch.tanh(self.raw_modulation)).square().mean()

    def native_context(self, context):
        context=self._context_view(context)
        self.encoder.assert_current(context)
        if context.source_kind!="native_index" or context.atom_features is not None:
            raise ValueError("statistical native context cannot consume/fabricate atoms")
        x,s=context.unit_features,context.full_summary
        n,h=x.shape
        l,k=self.components,self.n_channels
        estimate=l*n*max(3*h+self.component_embeddings.shape[1],self.n_states*self.configurations.shape[0],k*(self.recurrence_steps+3))
        if estimate>self.max_context_values:
            raise ValueError("full native recurrence/state storage cap exceeded")
        embedding=self.embedding_bound*torch.tanh(self.component_embeddings)
        source=torch.cat((x[None].expand(l,-1,-1),s[None,None].expand(l,n,-1),embedding[:,None].expand(-1,n,-1)),-1)
        raw=self.state_net(source)
        z=torch.exp(self.capacity_bound*torch.tanh(raw[...,0]))
        p=torch.cat((self.state_bound*torch.tanh(raw[...,1:]),torch.zeros_like(raw[...,:1])),-1).softmax(-1)
        sender,receiver=F.softplus(self.raw_sender),F.softplus(self.raw_receiver)
        sender,receiver=sender/sender.sum(0,keepdim=True),receiver/receiver.sum(0,keepdim=True)
        t,r=z[...,None]*(p@sender),p@receiver
        u=self._propagate(context,t)
        e=torch.exp(self.gain_bound*torch.tanh(self.raw_gain))*r*u
        _finite("native exposure",e)
        if bool((e<=0).any()):
            raise FloatingPointError("positive native exposure lost; no clipping")
        logw=torch.einsum("lnk,qk->lnq",e.log(),self.configurations)
        if self.raw_interactions is not None:
            interactions=p@(self.interaction_bound*torch.tanh(self.raw_interactions))
            logw=logw+torch.einsum("lnp,qp->lnq",interactions,self.configuration_pairs)
        omega=logw.softmax(-1)
        coefficients=z[...,None,None]*p[..., :,None]*omega[...,None,:]
        self.work["context_calls"]+=1
        return coefficients

    def _propagate(self,context,t):
        x=context.unit_features.to(dtype=torch.float64)
        n=x.shape[0]
        l,_,k=t.shape
        # Fixed undirected graph -> directed receiver/source rows. Self edges
        # occur only for isolated rows, so every attention row is nonempty.
        i,j=context.geometry.edge_index
        target,neighbor=torch.cat((i,j)),torch.cat((j,i))
        isolated=(torch.bincount(target,minlength=n)==0).nonzero().flatten()
        target,neighbor=torch.cat((target,isolated)),torch.cat((neighbor,isolated))
        if target.numel()*(2*x.shape[1]+1+k)>self.max_context_values:
            raise ValueError("complete neighbor-attention feature cap exceeded")
        coordinates=context.geometry.unit_coordinates.to(device=x.device,dtype=x.dtype)
        distance=(coordinates[target]-coordinates[neighbor]).square().sum(-1,keepdim=True).sqrt()
        edge_features=torch.cat((x[target],x[neighbor],torch.log1p(distance)),-1)
        score=self.attention_bound*torch.tanh(self.edge_net(edge_features))
        # Subtract one constant independent of row; exact row-stochastic P.
        edge_positive=(score-self.attention_bound).exp()
        denominator=x.new_zeros((n,k)).index_add(0,target,edge_positive)
        attention=edge_positive/denominator[target]
        alpha=(self.attention_bound*torch.tanh(self.global_net(x))).softmax(0)
        global_sender=(alpha[None]*t).sum(1)
        a=self.restart_max*torch.sigmoid(self.raw_restart)
        d=torch.sigmoid(self.raw_global)
        u=t
        for _ in range(self.recurrence_steps):
            message=torch.zeros_like(u).index_add(1,target,attention[None]*u[:,neighbor])
            u=(1-a)*t+a*((1-d)*message+d*global_sender[:,None])
            self.work["recurrence_steps"]+=1
            self.work["edge_channel_visits"]+=l*target.numel()*k
        self.work["global_reduction_values"]+=n*k+l*n*k
        return u

    def _response(self, coefficients, h, beta, modulation, loadings):
        self.work["response_blocks"]+=1
        self.work["response_values"]+=beta.numel()*(h.shape[0] if self.response_rank else 1)
        logits=beta[None]
        if self.response_rank:
            logits=logits+torch.einsum("nr,sqr,gr->nsqg",h,modulation,loadings)
        b=(logits-self.response_bound-self.response_rank*self.modulation_bound).exp()
        return torch.einsum("lnsq,nsqg->lng",coefficients,b)

    def shape_from_context(self,context,*,gene_start=0,gene_stop=None):
        context=self._context_view(context)
        gene_stop=self.n_genes if gene_stop is None else gene_stop
        if not 0<=gene_start<gene_stop<=self.n_genes:
            raise ValueError("native response gene block outside calibrated panel")
        coefficients=self.native_context(context)
        x,s=context.unit_features,context.full_summary
        n=x.shape[0]
        if self.components*n*(gene_stop-gene_start)>self.max_native_values:
            raise ValueError("native gene-block output cap exceeded")
        h=torch.tanh(self.response_net(torch.cat((x,s.expand(n,-1)),-1))) if self.response_rank else x.new_empty(n,0)
        beta=self.response_bound*torch.tanh(self.raw_beta)
        modulation=loadings=None
        if self.response_rank:
            norms=torch.linalg.vector_norm(self.raw_loadings,dim=0,keepdim=True)
            if not bool(torch.isfinite(norms).all()) or bool((norms<=self.loading_norm_min).any()):
                raise FloatingPointError("nonzero gene-loading norm admission failed")
            loadings=self.raw_loadings/norms
            modulation=self.modulation_bound*torch.tanh(self.raw_modulation)
        outputs=[]
        for first in range(gene_start,gene_stop,self.gene_chunk):
            last=min(first+self.gene_chunk,gene_stop)
            if min(n,self.native_chunk)*beta.shape[0]*beta.shape[1]*(last-first)>self.max_response_values:
                raise ValueError("native response block cap exceeded")
            chunks=[]
            for row in range(0,n,self.native_chunk):
                stop=min(row+self.native_chunk,n)
                args=(coefficients[:,row:stop],h[row:stop],beta[...,first:last],modulation,None if loadings is None else loadings[first:last])
                if self.checkpoint_response and torch.is_grad_enabled():
                    formed=checkpoint(self._response,*args,use_reentrant=False)
                    self.work["response_checkpoints"]+=1
                else:
                    formed=self._response(*args)
                chunks.append(formed)
            outputs.append(torch.cat(chunks,1))
        formed=torch.cat(outputs,-1)
        denominator=formed.sum(1)
        _finite("native captured stock",formed)
        if bool((formed<=0).any()) or bool((denominator<self.minimum_normalization).any()):
            raise FloatingPointError("native stock/normalizer admission failed; no clipping")
        mixture=self.mixture_net(s).softmax(-1) if self.mixture_net is not None else x.new_ones(1)
        basis=n*(self.basis_net(s).softmax(-1) if self.basis_net is not None else x.new_ones(1))
        self.work["shape_calls"]+=1
        self.work["native_gene_values"]+=formed.numel()
        return ShapeOutput(formed/denominator[:,None],mixture,basis,denominator,context)

    def shapes(self,scene,scaler,*,gene_start=0,gene_stop=None):
        if scene.geometry.source_kind!="native_index":
            raise ValueError("new native contextual family requires native-index inputs")
        return self.shape_from_context(self.encoder(scene,scaler),gene_start=gene_start,gene_stop=gene_stop)

    def set_coefficients(self,c):
        if c.shape!=self.density_coefficients.shape or c.dtype!=self.density_coefficients.dtype or c.device!=self.density_coefficients.device or not bool(torch.isfinite(c).all()) or bool((c<0).any()):
            raise ValueError("finite nonnegative native-reference coefficients required")
        with torch.no_grad():
            self.density_coefficients.copy_(c)
            self.coefficients_ready.fill_(True)

    def calibration_initialization(self,scenes,weights,*,floor):
        numerator=torch.zeros(self.n_genes,dtype=torch.float64)
        denominator=torch.zeros_like(numerator)
        for scene in scenes:
            scene.validate()
            if scene.evidence.geometry.source_kind!="native_index":
                raise ValueError("native calibration never initializes from areas/capture")
            mask=scene.observed.to(device="cpu",dtype=torch.float64)
            y=scene.counts.to(device="cpu",dtype=torch.float64)
            numerator+=weights[scene.group_id]*(mask*y).sum(0)
            denominator+=weights[scene.group_id]*mask.sum(0)
            self.work["initialization_cpu_values"]+=mask.numel()+y.numel()
        if bool((denominator<=0).any()):
            raise ValueError("every calibration gene needs observed fitting entries")
        raw=numerator/denominator
        _finite("native fitting mean",raw)
        fitted=raw.clamp_min(floor)
        return fitted,dict(definition="group_weighted_observed_native_count_mean",
            count_unit="count_per_native_reference",raw_mean=raw.tolist(),initialized_mean=fitted.tolist(),
            positive_floor=floor,floored_gene_indices=(raw<floor).nonzero().flatten().tolist())

    def forward(self,scene,scaler,*,native_ids=None,gene_indices=None,_detach_blocks=False):
        if not bool(self.coefficients_ready):
            raise ValueError("fitted native global calibration required")
        if scene.geometry.source_kind!="native_index":
            raise ValueError("native-index scene required")
        c=self.density_coefficients
        if not bool(torch.isfinite(c).all()) or bool((c<0).any()):
            raise ValueError("invalid saved native calibration")
        context=self.encoder(scene,scaler)
        outputs=[]
        for first in range(0,self.n_genes,self.gene_chunk):
            last=min(first+self.gene_chunk,self.n_genes)
            shape=self.shape_from_context(context,gene_start=first,gene_stop=last)
            mean=(shape.mixture[:,None,None]*shape.q).sum(0)*(c[first:last]@shape.basis)[None]
            outputs.append(mean.detach() if _detach_blocks else mean)
            del shape,mean
        mean=torch.cat(outputs,-1)
        rows=_indices(scene.geometry.native_ids,native_ids,mean.device)
        if gene_indices is not None:
            if gene_indices.dtype!=torch.long or gene_indices.ndim!=1 or gene_indices.device!=mean.device or gene_indices.numel()<1 or gene_indices.unique().numel()!=gene_indices.numel() or bool((gene_indices<0).any()) or bool((gene_indices>=self.n_genes).any()):
                raise ValueError("ordered unique calibrated gene indices required")
            mean=mean[:,gene_indices]
        _finite("native calibrated mean",mean)
        self.work["query_calls"]+=1
        return mean[rows]

    def predict_mean(self,scene,scaler,*,native_ids=None,gene_indices=None):
        with torch.enable_grad():
            return self.forward(scene,scaler,native_ids=native_ids,gene_indices=gene_indices,_detach_blocks=True).detach()


class NativeContextPredictor(SProfilePredictor):
    schema="virtualst.native_image_learning.native_contextual.predictor.v2"

    def __init__(self,model,**kwargs):
        if not isinstance(model,NativeContextModel):
            raise ValueError("native contextual schema requires its exact family")
        production=kwargs["receipt"].get("production_state")
        if not isinstance(production,dict) or model.production_state()!=production:
            raise ValueError("saved terminal precision/material/state identity mismatch")
        if "production_initialization" not in kwargs["initialization"]:
            raise ValueError("saved complete initialization ancestry absent")
        ancestry=kwargs["initialization"]["production_initialization"]
        bound=dict(ancestry["binding"])
        bound["fit_group_ids"]=tuple(bound["fit_group_ids"])
        binding=NativeInitialization(**bound)
        binding.validate(tuple(kwargs["scaler"].fit_group_ids))
        if ancestry.get("construction",{}).get("state_sha256")!=binding.state_sha256:
            raise ValueError("saved clean-construction receipt and complete initialization digest disagree")
        if tuple(ancestry["fit_scope"])!=tuple(kwargs["scaler"].fit_group_ids) or binding.seed!=kwargs["receipt"].get("initialization_seed"):
            raise ValueError("saved initialization scope/seed differs from fitted state")
        super().__init__(model,**kwargs)


GENERIC_FAMILY="native_contextual_generic_calibrated_v1"


class NativeGenericContextModel(NativeContextModel):
    """Generic positive native shape, with the identical scale/fit operation.

    Capacity matching is prospective, not asserted by this implementation.
    The generic trunk has full H, component and the same finite neighbor/global
    context, but no sender/receiver/configuration interpretation or parameters.
    """
    def __init__(self,*,model_family=GENERIC_FAMILY,**config):
        if model_family!=GENERIC_FAMILY:
            raise ValueError("explicit generic native family required")
        super().__init__(**config)
        for name in ("state_net","raw_sender","raw_receiver","raw_gain","raw_interactions",
                     "raw_beta","response_net","raw_modulation","raw_loadings",
                     "configurations","configuration_pairs"):
            delattr(self,name)
        h=self.encoder.hidden
        width=3*h+self.component_embeddings.shape[1]
        self.generic_sender=nn.Sequential(nn.Linear(width,self.config["hidden"]),nn.SiLU(),nn.Linear(self.config["hidden"],self.n_channels))
        self.generic_response=nn.Sequential(nn.Linear(width+self.n_channels,self.config["hidden"]),nn.SiLU())
        self.generic_gene=nn.Linear(self.config["hidden"],self.n_genes)
        self.config["model_family"]=GENERIC_FAMILY

    @property
    def predictor_class(self):
        return NativeGenericContextPredictor

    def regularization_loss(self):
        # Same positive weight; generic output-loading quadratic is its explicit
        # regularizer. These are different shape priors, not identical penalties.
        return .5*self.modulation_penalty*self.generic_gene.weight.square().mean()

    def shape_from_context(self,context,*,gene_start=0,gene_stop=None):
        context=self._context_view(context)
        self.encoder.assert_current(context)
        if context.source_kind!="native_index" or context.atom_features is not None:
            raise ValueError("generic native shape requires native indices")
        stop=self.n_genes if gene_stop is None else gene_stop
        if not 0<=gene_start<stop<=self.n_genes:
            raise ValueError("generic native gene block outside panel")
        x,s=context.unit_features,context.full_summary
        n=x.shape[0]
        if self.components*n*max(3*x.shape[1]+self.component_embeddings.shape[1],self.n_channels*(self.recurrence_steps+3),self.config["hidden"])>self.max_context_values or self.components*n*(stop-gene_start)>self.max_native_values:
            raise ValueError("generic full-native work cap exceeded")
        embeddings=self.embedding_bound*torch.tanh(self.component_embeddings)
        source=torch.cat((x[None].expand(self.components,-1,-1),s[None,None].expand(self.components,n,-1),embeddings[:,None].expand(-1,n,-1)),-1)
        t=(self.capacity_bound*torch.tanh(self.generic_sender(source))).exp()
        u=self._propagate(context,t)
        features=self.generic_response(torch.cat((source,u),-1))
        logits=F.linear(features,self.generic_gene.weight[gene_start:stop],self.generic_gene.bias[gene_start:stop])
        formed=(self.response_bound*torch.tanh(logits)-self.response_bound).exp()
        denominator=formed.sum(1)
        _finite("generic native stock",formed)
        if bool((formed<=0).any()) or bool((denominator<self.minimum_normalization).any()):
            raise FloatingPointError("generic native positive normalization lost")
        mixture=self.mixture_net(s).softmax(-1) if self.mixture_net is not None else x.new_ones(1)
        basis=n*(self.basis_net(s).softmax(-1) if self.basis_net is not None else x.new_ones(1))
        self.work["context_calls"]+=1
        self.work["shape_calls"]+=1
        self.work["native_gene_values"]+=formed.numel()
        return ShapeOutput(formed/denominator[:,None],mixture,basis,denominator,context)


class NativeGenericContextPredictor(NativeContextPredictor):
    schema="virtualst.native_image_learning.native_contextual_generic.predictor.v2"


def model_from_config(config):
    config=copy.deepcopy(config)
    family=config.get("model_family")
    if family==MODEL_FAMILY:
        return NativeContextModel(**config)
    if family==GENERIC_FAMILY:
        return NativeGenericContextModel(**config)
    raise ValueError("unknown native contextual family")


def initialize_native_contextual(*,seed,config,dtype=torch.float32,device="cpu"):
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**63 or dtype not in (torch.float32,torch.float64):
        raise ValueError("explicit seed and supported precision required")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        family=config.get("model_family",MODEL_FAMILY)
        model=model_from_config(dict(config,model_family=family)).to(dtype=dtype,device=device)
    model.initialization_seed=seed
    return model


def prepare_native_production(*,seed,config,original_state,provenance,fit_group_ids,source_identity,device="cpu"):
    """Strict original14 installation BEFORE rolecast/refresh/complete binding."""
    model=initialize_native_contextual(seed=seed,config=config,dtype=torch.float32,device=device)
    if model.encoder.prefix_backbone!="kaiko_block11":
        raise ValueError("production requires the strict original proper-tail route")
    model.encoder.initialize_original_tail(original_state,provenance)
    model.encoder.require_original_initial_tail()
    model.apply_precision_policy(device)
    model.initialization_binding=bind_native_initialization(model,supervision_ancestry="image_only",source_identity=source_identity,seed=seed)
    model.clean_initialization_receipt=dict(operation="new_seeded_model_strict_original14_then_rolecast_then_complete_bind",
        state_sha256=model.initialization_binding.state_sha256,material=model.encoder.require_material_ready())
    model.initialization_fit_scope=tuple(fit_group_ids)
    model.validate_fit_initialization(tuple(fit_group_ids))
    return model


def prepare_native_fixture(*,seed,config,fit_group_ids,source_identity,device="cpu"):
    """Explicit freshly created small fixture; never claims original-tail ancestry."""
    model=initialize_native_contextual(seed=seed,config=config,dtype=torch.float32,device=device)
    if model.encoder.prefix_backbone=="kaiko_block11":
        raise ValueError("random proper tail cannot be qualified as a fixture")
    model.apply_precision_policy(device)
    model.initialization_binding=bind_native_initialization(model,supervision_ancestry="fresh",source_identity=source_identity,seed=seed)
    model.clean_initialization_receipt=dict(operation="new_seeded_small_fixture_then_rolecast_then_complete_bind",
        state_sha256=model.initialization_binding.state_sha256,material=model.encoder.require_material_ready())
    model.initialization_fit_scope=tuple(fit_group_ids)
    return model


def fit_native_contextual(model,scenes,*,schedule=ProfileSchedule(),identity):
    """Typed adapter to shared finite-CD objective/transaction; no copied learner."""
    if not isinstance(model,NativeContextModel) or not scenes or not all(isinstance(s,NativeContextTrainingScene) for s in scenes):
        raise ValueError("native contextual model and typed native training scenes required")
    for scene in scenes:
        patient=scene.evidence.identity.patient_id
        if patient is not None and patient!=scene.group_id:
            raise ValueError("known patient identity must match the independent fitting group")
    result=fit_profiled(model,scenes,schedule=schedule,identity=identity)
    if result.predictor is not None:
        fitted=result.predictor.model
        coefficients=fitted.density_coefficients
        coefficient_penalty=.5*schedule.coefficient_penalty*float(coefficients.square().sum())/fitted.coefficient_count
        theta_penalty=.5*schedule.theta_penalty*math.fsum(float(p.detach().double().square().sum()) for p in fitted.parameters())
        model_penalty=float(fitted.regularization_loss().detach())
        decomposition=dict(half_raw_risk=result.receipt["accepted_objective"]-coefficient_penalty-theta_penalty-model_penalty,
            coefficient_penalty=coefficient_penalty,theta_penalty=theta_penalty,model_penalty=model_penalty,
            arithmetic="derived_from_accepted_same_state_objective_no_extra_fit",
            unit="native_count_per_reference_index",physical_density=False)
        result.receipt["terminal_objective_breakdown"]=decomposition
        result.predictor.receipt["terminal_objective_breakdown"]=copy.deepcopy(decomposition)
    return result
