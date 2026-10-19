"""Native signed tissue-response inversion with an independent direct control.

All prediction inputs are a complete H-only slide.  The frozen inventory encoder
and the adaptable retained-token encoder are distinct modules and never share
parameters.  Query subsets are extracted only after the complete slide solve.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import math

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import (NativeImageEncoder, NativeResponseSlide, ResponseConfig,
    checked_ids, deadline_check, identity, plain, tensor_identity, source_pins)
from .geometry import build_graph
from .operator import response_blocks, construction_costs
from .preprocessing import ResponsePreparation
from .solver import solve_response


def _private_generator(seed, name):
    generator = torch.Generator(device='cpu')
    generator.manual_seed(int.from_bytes(sha256((str(seed)+':'+name).encode()).digest()[:8],
        'little') % (2**63))
    return generator


def _linear(n_in, n_out, seed, name):
    # nn.Linear initializes itself; fork_rng prevents that incidental constructor
    # work from consuming the caller's global stream. Actual weights use a named
    # private stream, including when the final model will run on CUDA.
    with torch.random.fork_rng(devices=[]):
        layer = nn.Linear(n_in, n_out, dtype=torch.float64, device='cpu')
    generator = _private_generator(seed, name)
    with torch.no_grad():
        layer.weight.uniform_(-1/math.sqrt(n_in), 1/math.sqrt(n_in), generator=generator)
        layer.bias.zero_()
    return layer


def _inverse_softplus(value):
    value = value.clamp_min(1e-8)
    return value + torch.log(-torch.expm1(-value))


def _head_spec(embedding_dim, config, n_genes):
    f, c, w, k = config.fixed_channels, config.morphotypes, config.width, config.rank
    m = f + config.learned_channels
    d = 2*embedding_dim + f + 2*c
    result = {'alpha': [], 'self_coeff_raw': [c,m,k],
        'edge_coeff_raw': [c,c,3,m,k], 'omega_raw': [m],
        'lambda_raw': [], 'gamma_raw': []}
    for name, rows, cols in (
        ('reader_hidden',w,2*embedding_dim), ('reader_output',config.learned_channels,w),
        ('direct_hidden',w,d), ('direct_output',n_genes,w), ('background',m,2*c),
        ('context_modulation',1,c), ('eco_hidden',w,d),
        ('eco_message_hidden',w,2*d+3), ('eco_message_output',w,w),
        ('eco_update',w,2*w), ('eco_output',n_genes,w)):
        result[name+'.weight'] = [rows,cols]
        result[name+'.bias'] = [rows]
    return {name: dict(shape=shape,dtype='float64') for name,shape in result.items()}


def prediction_state_spec(architecture):
    """Pure shape/schema validation; never constructs a module or a factory."""
    expected = {'schema','config','gene_ids','preparation_identity','encoder',
        'reference_encoder','input_recipe_id','geometry_feature_names','head_dtype',
        'image_dtype','feature_rule','response_rule','eco_rule','active_parameter_counts'}
    if type(architecture) is not dict or set(architecture) != expected:
        raise ValueError('Exact native-response architecture required')
    if architecture['schema'] != 'virtualst.native_response.model.v001':
        raise ValueError('Unsupported native-response model schema')
    if type(architecture['config']) is not dict or set(architecture['config']) != set(asdict(ResponseConfig())):
        raise ValueError('Exact finite response config required')
    config = ResponseConfig(**architecture['config'])
    genes = checked_ids(architecture['gene_ids'],'gene')
    encoder, reference = architecture['encoder'], architecture['reference_encoder']
    if (type(encoder) is not dict or type(reference) is not dict
            or type(encoder.get('embedding_dim')) is not int or not 1<=encoder['embedding_dim']<=8192
            or encoder.get('adapt_late') is not True or reference.get('adapt_late') is not False
            or {key:value for key,value in encoder.items() if key!='adapt_late'}
                != {key:value for key,value in reference.items() if key!='adapt_late'}):
        raise ValueError('Distinct matching adaptive/reference architecture required')
    constants = dict(head_dtype='float64',image_dtype='float32',
        feature_rule='native_weighted_retained_local_mean_context_CLS_fixed_inventory_slide_mean',
        response_rule='signed_rectangular_self_edge_Schur_identity_ridge_ReLU_native_counts',
        eco_rule='independent_directional_message_MLP_receiver_sum_residual_full_gene_softplus')
    if any(architecture[key] != value for key,value in constants.items()):
        raise ValueError('Unsupported response feature/operator convention')
    if (type(architecture['preparation_identity']) is not str or len(architecture['preparation_identity'])!=64
            or any(x not in '0123456789abcdef' for x in architecture['preparation_identity'])
            or type(architecture['input_recipe_id']) is not str or not architecture['input_recipe_id']
            or type(architecture['geometry_feature_names']) is not list
            or not architecture['geometry_feature_names']):
        raise ValueError('Explicit preparation/input binding required')
    spec = _head_spec(encoder['embedding_dim'], config, len(genes))
    counts = _parameter_counts(spec, encoder['selected_state_spec'],config.mode)
    if architecture['active_parameter_counts'] != counts:
        raise ValueError('Declared active parameter counts disagree with shapes/mode')
    return spec


def _parameter_counts(head_spec, selected_spec, mode):
    counts = {}
    for name,spec in head_spec.items():
        if name == 'alpha': continue
        group = ('direct' if name.startswith('direct_') else
            'eco' if name.startswith('eco_') else 'response')
        counts[group] = counts.get(group,0)+math.prod(spec['shape'])
    image = sum(math.prod(spec['shape']) for spec in selected_spec.values())
    active = image + counts['direct'] + (counts['response'] if mode=='inverse' else 0)
    if mode=='eco': active=image+counts['eco']
    return dict(image_selected=image,head_direct=counts['direct'],head_response=counts['response'],
        head_eco=counts['eco'],active=active,owned_head_total=sum(counts.values()),
        inactive_owned_head_total=sum(counts.values())-(active-image),
        meaning='canonical_mode_parameter_elements_not_optimizer_steps_or_measured_runtime')


def prediction_identity_from_state(architecture, head_state, image_state):
    return identity(dict(architecture=architecture,
        head={name:tensor_identity(value) for name,value in sorted(head_state.items())},
        image={name:tensor_identity(value) for name,value in sorted(image_state.items())}))


class NativeResponseModel(nn.Module):
    def __init__(self, encoder, reference_encoder, preparation, *, config):
        super().__init__()
        if (type(encoder) is not NativeImageEncoder or type(reference_encoder) is not NativeImageEncoder
                or encoder is reference_encoder or type(preparation) is not ResponsePreparation
                or type(config) is not ResponseConfig):
            raise TypeError('Exact independent image encoders, preparation and response config required')
        adaptive_parameters = tuple(encoder.parameters())
        reference_parameters = tuple(reference_encoder.parameters())
        if ({id(p) for p in adaptive_parameters}&{id(p) for p in reference_parameters}
                or {p.untyped_storage().data_ptr() for p in adaptive_parameters if p.numel()}
                & {p.untyped_storage().data_ptr() for p in reference_parameters if p.numel()}):
            raise ValueError('Adaptive and frozen reference image parameters may not alias')
        if (not encoder.adapt_late or reference_encoder.adapt_late
                or any(p.requires_grad for p in reference_parameters)
                or encoder.compute_device!=reference_encoder.compute_device):
            raise ValueError('Same-device adaptive tail and wholly frozen reference required')
        reference_architecture = reference_encoder.architecture()
        adaptive_architecture = encoder.architecture()
        if (reference_architecture != preparation.reference_architecture
                or {k:v for k,v in adaptive_architecture.items() if k!='adapt_late'}
                != {k:v for k,v in reference_architecture.items() if k!='adapt_late'}):
            raise ValueError('Preparation and both immutable image architectures must match')
        reference_state = reference_encoder.selected_state_dict()
        saved_reference = preparation.reference_selected
        if set(reference_state)!=set(saved_reference) or any(
                not torch.equal(reference_state[name],saved_reference[name]) for name in reference_state):
            raise ValueError('Frozen inventory selected-image binding changed')
        observation_metadata=preparation.observation_state.metadata()
        if (tuple(preparation.V.shape)!=(len(preparation.gene_ids),config.rank)
                or observation_metadata['morphotypes']!=config.morphotypes
                or observation_metadata['fixed_channels']!=config.fixed_channels):
            raise ValueError('Preparation and response dimensions disagree')
        self.encoder=encoder;self.reference_encoder=reference_encoder
        self.preparation=preparation;self.config=config;self.compute_device=encoder.compute_device
        self.gene_ids=tuple(preparation.gene_ids)
        e=encoder.embedding_dim;c=config.morphotypes;w=config.width
        m=config.fixed_channels+config.learned_channels;k=config.rank
        d=2*e+config.fixed_channels+2*c
        for name,n_in,n_out in (
            ('reader_hidden',2*e,w),('reader_output',w,config.learned_channels),
            ('direct_hidden',d,w),('direct_output',w,len(self.gene_ids)),('background',2*c,m),
            ('context_modulation',c,1),('eco_hidden',d,w),
            ('eco_message_hidden',2*d+3,w),('eco_message_output',w,w),
            ('eco_update',2*w,w),('eco_output',w,len(self.gene_ids))):
            setattr(self,name,_linear(n_in,n_out,config.seed,name).to(self.compute_device))
        for name,shape in (('self_coeff_raw',(c,m,k)),('edge_coeff_raw',(c,c,3,m,k))):
            value=torch.empty(shape,dtype=torch.float64,device='cpu')
            value.uniform_(-.05,.05,generator=_private_generator(config.seed,name))
            setattr(self,name,nn.Parameter(value.to(self.compute_device)))
        self.omega_raw=nn.Parameter(torch.zeros(m,dtype=torch.float64,device=self.compute_device))
        self.lambda_raw=nn.Parameter(torch.tensor(-3.,dtype=torch.float64,device=self.compute_device))
        self.gamma_raw=nn.Parameter(torch.tensor(0.,dtype=torch.float64,device=self.compute_device))
        self.register_buffer('alpha',torch.tensor(1.,dtype=torch.float64,device=self.compute_device))
        with torch.no_grad():
            initial=_inverse_softplus(preparation.initial_means).to(self.compute_device)
            self.direct_output.bias.copy_(initial);self.eco_output.bias.copy_(initial)
        self._frozen_cache={};self._last_costs={}
        self._reference_versions=self._reference_state_versions()
        for name,parameter in self.named_parameters():
            if name.startswith('reference_encoder.'):parameter.requires_grad_(False)
            elif name.startswith('encoder.'):continue
            else:
                group='eco' if name.startswith('eco_') else 'direct' if name.startswith('direct_') else 'response'
                parameter.requires_grad_(group==config.mode or config.mode=='inverse' and group=='response'
                    or config.mode=='inverse' and group=='direct')
        self._canonical_trainable=tuple((name,p.requires_grad) for name,p in self.named_parameters())
        self._source_snapshot=source_pins()
        self.eval()

    def _reference_state_versions(self):
        return tuple((name,id(value),value._version) for name,value in
            list(self.reference_encoder.backbone.named_parameters())+
            list(self.reference_encoder.backbone.named_buffers()))

    def _validate(self, slide=None):
        if (self.encoder.compute_device!=self.compute_device or self.reference_encoder.compute_device!=self.compute_device
                or self.reference_encoder.adapt_late or not self.encoder.adapt_late
                or self._reference_state_versions()!=self._reference_versions
                or any(p.requires_grad for p in self.reference_encoder.parameters())):
            raise ValueError('Frozen inventory encoder/device/selected binding changed')
        self.encoder._check_frozen();self.reference_encoder._check_frozen()
        if tuple((name,p.requires_grad) for name,p in self.named_parameters())!=self._canonical_trainable:
            raise ValueError('Canonical mode-specific parameter gradient flags changed')
        for name,p in self.encoder.backbone.named_parameters():
            if p.requires_grad and not self.encoder._selected(name):
                raise ValueError('Only canonical adaptive late image parameters may train')
        for name,value in list(self.named_parameters())+list(self.named_buffers()):
            if not name.startswith(('encoder.','reference_encoder.')) and (
                    value.dtype!=torch.float64 or value.device!=self.compute_device):
                raise ValueError('Owned heads must remain float64 on the image compute device')
        if self.alpha.ndim!=0 or not bool(torch.isfinite(self.alpha)) or not 0<=float(self.alpha.detach())<=1:
            raise ValueError('One finite scalar alpha in [0,1] required')
        if slide is not None:
            if type(slide) is not NativeResponseSlide:raise TypeError('Only a complete H-only response slide accepted')
            slide.validate()
            if (slide.image.input_recipe_id!=self.preparation.input_recipe_id
                    or tuple(slide.image.geometry_feature_names)!=tuple(self.preparation.geometry_feature_names)):
                raise ValueError('Query input recipe differs from B preparation')

    def clear_caches(self):
        self._frozen_cache.clear();self._last_costs={}

    @property
    def costs(self):
        """Owned copy of the most recently returned branch construction ledger."""
        return plain(self._last_costs)

    def _context(self, slide, deadline):
        deadline_check(deadline);self._validate(slide)
        key=id(slide)
        if key not in self._frozen_cache:
            observation=self.preparation.observation_state.transform(slide,self.reference_encoder)
            graph=build_graph(slide,radius=self.config.radius,max_edges=self.config.max_edges)
            prefix=self.encoder.prefix_cache(slide.image)
            self._frozen_cache[key]=(slide,observation,graph,prefix)
        owner,observation,graph,prefix=self._frozen_cache[key]
        if owner is not slide:raise ValueError('Frozen slide cache owner mismatch')
        self.encoder._validate_cache(slide.image,prefix)
        deadline_check(deadline)
        # Public ephemeral parts cannot mutate private cached fixed features or
        # graph arrays. The expensive image prefix remains private and guarded.
        graph={name:value.clone() if type(value) is torch.Tensor else plain(value)
            for name,value in graph.items()}
        return observation,graph,prefix

    def _features(self, slide, deadline):
        observation,graph,prefix=self._context(slide,deadline)
        encoded=self.encoder(slide.image,cache=prefix)
        weights=encoded.weights/encoded.weights.sum(dim=1,keepdim=True)
        weighted=(encoded.local*weights[:,:,None]).sum(dim=1)
        adaptive=torch.cat((weighted,encoded.context[:,0,:]),dim=1).to(torch.float64)
        fixed=observation['fixed'].to(self.compute_device).clone()
        inventory=observation['inventory'].to(self.compute_device).clone()
        summary=inventory.mean(dim=0,keepdim=True).expand(len(inventory),-1)
        features=torch.cat((adaptive,fixed,inventory,summary),dim=1)
        direct=F.softplus(self.direct_output(torch.tanh(self.direct_hidden(features))))
        return direct,adaptive,fixed,inventory,summary,features,observation,graph

    def response_parts(self, slide, *, deadline=float('inf')):
        direct,adaptive,fixed,inventory,summary,features,observation,graph=self._features(slide,deadline)
        learned=torch.tanh(self.reader_output(torch.tanh(self.reader_hidden(adaptive))))
        response=torch.cat((fixed,learned),dim=1)-self.background(torch.cat((inventory,summary),dim=1))
        context_scale=1.+.25*torch.tanh(self.context_modulation(summary[:1])).reshape(())
        self_coeff=torch.tanh(self.self_coeff_raw);edge_coeff=torch.tanh(self.edge_coeff_raw)
        self_blocks,edge_blocks=response_blocks(inventory,graph,self_coeff,edge_coeff,context_scale)
        omega_channel=self.config.weight_min+(self.config.weight_max-self.config.weight_min)*torch.sigmoid(self.omega_raw)
        omega=omega_channel[None,:].expand_as(response)
        m=response.shape[1];n=response.shape[0]
        constants=torch.eye(m,dtype=torch.float64,device=self.compute_device)[None,:,:].expand(n,-1,-1)
        stain=observation['stain'].to(self.compute_device)
        nuisance=torch.cat((constants,stain[:,None,:].expand(-1,m,-1)),dim=2)
        lambda_=self.config.lambda_min+(self.config.lambda_max-self.config.lambda_min)*torch.sigmoid(self.lambda_raw)
        gamma=self.config.gamma_min+(self.config.gamma_max-self.config.gamma_min)*torch.sigmoid(self.gamma_raw)
        self._last_costs=dict(observations=plain(observation['costs']),graph=plain(graph['costs']),
            response_construction=construction_costs(inventory,graph,self_coeff,edge_coeff),
            image=dict(self.encoder.costs),reference_image=dict(self.reference_encoder.costs))
        deadline_check(deadline)
        return dict(direct=direct,response=response,inventory=inventory,graph=graph,
            self_blocks=self_blocks,edge_blocks=edge_blocks,omega=omega,nuisance=nuisance,
            lambda_=lambda_,gamma=gamma,features=features)

    def _eco(self, features, graph):
        hidden=torch.tanh(self.eco_hidden(features));receiver=graph['receiver'].to(self.compute_device)
        sender=graph['sender'].to(self.compute_device);kernels=graph['kernels'].to(self.compute_device)
        edge_inputs=torch.cat((features.index_select(0,receiver),features.index_select(0,sender),kernels),dim=1)
        messages=self.eco_message_output(torch.tanh(self.eco_message_hidden(edge_inputs)))
        aggregate=torch.zeros_like(hidden).index_add(0,receiver,messages)
        updated=hidden+torch.tanh(self.eco_update(torch.cat((hidden,aggregate),dim=1)))
        self._last_costs['eco']=dict(edges=int(len(sender)),message_rows=int(len(sender)),
            stored_message_elements=int(messages.numel()),full_gene_output_elements=int(len(features)*len(self.gene_ids)))
        return F.softplus(self.eco_output(updated))

    def forward(self, slide, *, branch=None, return_details=False, deadline=float('inf')):
        if branch is None:branch='deployed'
        if branch not in ('direct','inverse','eco','deployed'):raise ValueError('Closed response prediction branch required')
        if type(return_details) is not bool:raise TypeError('Explicit return_details boolean required')
        effective=self.config.mode if branch=='deployed' else branch
        if effective=='inverse':
            parts=self.response_parts(slide,deadline=deadline);direct=parts['direct']
            latent,report=solve_response(parts['self_blocks'],parts['edge_blocks'],parts['graph'],
                parts['response'],parts['omega'],parts['nuisance'],parts['lambda_'],parts['gamma'],
                max_iterations=self.config.solver_iterations,rtol=self.config.solver_rtol,
                atol=self.config.solver_atol,deadline=deadline)
            if not report['complete']:
                error=RuntimeError('Incomplete native response inverse: '+str(report.get('reason')))
                error.solver_report=report
                raise error
            correction=self.preparation.c_B.to(self.compute_device)*(latent@self.preparation.V.to(self.compute_device).T)
            inverse=torch.relu(direct+correction)
            mean=direct+self.alpha*(inverse-direct) if branch=='deployed' else inverse
        else:
            direct,_,_,_,_,features,observation,graph=self._features(slide,deadline)
            self._last_costs=dict(observations=plain(observation['costs']),graph=plain(graph['costs']),
                image=dict(self.encoder.costs),reference_image=dict(self.reference_encoder.costs))
            mean=self._eco(features,graph) if effective=='eco' else direct
            latent=None;report=None;parts=None
        deadline_check(deadline)
        if not bool(torch.isfinite(mean).all()) or bool((mean<0).any()):
            raise ValueError('Native response returned nonfinite/negative counts')
        if return_details:
            return dict(mean=mean,direct=direct,latent=latent,parts=parts,solver_report=report,
                costs=plain(self._last_costs),effective_branch=effective)
        return mean

    def predict_mean(self, slide, *, support_ids=None, gene_ids=None):
        self._validate(slide)
        supports=slide.support_ids if support_ids is None else checked_ids(support_ids,'support')
        genes=self.gene_ids if gene_ids is None else checked_ids(gene_ids,'gene')
        if not set(supports)<=set(slide.support_ids) or not set(genes)<=set(self.gene_ids):
            raise ValueError('Requested prediction IDs absent from full-slide model')
        with torch.no_grad():mean=self(slide,branch='deployed')
        rows=torch.tensor([slide.support_ids.index(x) for x in supports],device=mean.device)
        cols=torch.tensor([self.gene_ids.index(x) for x in genes],device=mean.device)
        return mean.index_select(0,rows).index_select(1,cols).detach().cpu().contiguous().clone()

    def direct_parameters(self):
        return tuple(p for name,p in self.named_parameters() if p.requires_grad and
            (name.startswith('encoder.') or name.startswith('direct_')))

    def response_parameters(self):
        return tuple(p for name,p in self.named_parameters() if p.requires_grad and
            not name.startswith(('encoder.','reference_encoder.','direct_','eco_')))

    def head_state_dict(self):
        self._validate()
        return {name:value.detach().cpu().contiguous().clone() for name,value in self.state_dict().items()
            if not name.startswith(('encoder.','reference_encoder.'))}

    def architecture(self):
        self._validate()
        encoder=self.encoder.architecture();reference=self.reference_encoder.architecture()
        result=dict(schema='virtualst.native_response.model.v001',config=asdict(self.config),
            gene_ids=list(self.gene_ids),preparation_identity=self.preparation.identity,
            encoder=encoder,reference_encoder=reference,input_recipe_id=self.preparation.input_recipe_id,
            geometry_feature_names=list(self.preparation.geometry_feature_names),
            head_dtype='float64',image_dtype='float32',
            feature_rule='native_weighted_retained_local_mean_context_CLS_fixed_inventory_slide_mean',
            response_rule='signed_rectangular_self_edge_Schur_identity_ridge_ReLU_native_counts',
            eco_rule='independent_directional_message_MLP_receiver_sum_residual_full_gene_softplus',
            active_parameter_counts=_parameter_counts(_head_spec(self.encoder.embedding_dim,self.config,len(self.gene_ids)),
                encoder['selected_state_spec'],self.config.mode))
        prediction_state_spec(result)
        return plain(result)

    def prediction_identity(self):
        return prediction_identity_from_state(self.architecture(),self.head_state_dict(),self.encoder.selected_state_dict())
