"""Owned bounded B-only native moments, image inventory and residual frame.

No targets or teacher coordinates are retained by Preparation or PreparedCase.
The source session owns every assay read; complete patient denominators are fit
before blocked losses, residuals or image inventory passes are computed.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math

import torch

from .contracts import (FitConfig, IncompleteFit, canonical, check_deadline,
                        checked_ids, stable_id, tensor_record)


def plain(value):
    return json.loads(canonical(value))


def cpu64(value, shape, name):
    if (type(value) is not torch.Tensor or value.dtype != torch.float64
            or value.device.type != 'cpu' or tuple(value.shape) != tuple(shape)
            or value.requires_grad or value.grad_fn is not None
            or not bool(torch.isfinite(value).all())):
        raise ValueError('Finite detached CPU64 '+name+' required')
    return value.detach().clone().contiguous()


def positive_qr(value):
    q, r = torch.linalg.qr(value, mode='reduced')
    diagonal = torch.diagonal(r)
    if not bool(torch.isfinite(q).all()) or bool((diagonal.abs() < 1e-14).any()):
        raise IncompleteFit('INCOMPLETE_FRAME_RANK')
    return q * torch.where(diagonal < 0, -1., 1.)[None, :]


def _bounded(shape, limits, name, itemsize=8):
    if math.prod(shape)*itemsize > limits.max_array_bytes:
        raise IncompleteFit('ARRAY_LIMIT_'+name)


def scaled_observed_column_sum(values,mask,denominator):
    """Scale BEFORE reduction; an unscaled prefix sum need not be representable."""
    if (values.dtype!=torch.float64 or mask.dtype!=torch.bool or values.shape!=mask.shape
            or denominator.dtype!=torch.float64 or denominator.shape!=(values.shape[1],)
            or not bool(torch.isfinite(denominator).all()) or bool((denominator<=0).any())):
        raise ValueError('Bounded CPU64 values/mask and positive per-gene denominator required')
    return (torch.where(mask,values,torch.zeros_like(values))/denominator[None]).sum(0)


class Preparation:
    """Frozen target-free transforms and exact B ancestry, under an own schema."""
    KEYS = {'schema', 'gene_ids', 'B_case_ids', 'B_patient_ids', 'patient_D',
            'patient_N', 'image_spec', 'config', 'ancestry', 'fit', 'state_specs'}

    def __init__(self, state, metadata):
        metadata = plain(metadata)
        if set(metadata) != self.KEYS or metadata['schema'] != 'virtualst.optimized.preparation.v001':
            raise ValueError('Exact optimized preparation metadata required')
        self.gene_ids = checked_ids(metadata['gene_ids'], 'panel')
        self.B_case_ids = checked_ids(metadata['B_case_ids'], 'B case')
        self.B_patient_ids = checked_ids(metadata['B_patient_ids'], 'B patient')
        if tuple(sorted(self.B_case_ids)) != self.B_case_ids or tuple(sorted(self.B_patient_ids)) != self.B_patient_ids:
            raise ValueError('Canonical fitting identities required')
        self.config = FitConfig(**metadata['config'])
        if self.config.to_dict() != metadata['config'] or len(self.gene_ids) != self.config.panel_size:
            raise ValueError('Exact preparation config and panel required')
        self.patient_D = dict(metadata['patient_D']); self.patient_N = dict(metadata['patient_N'])
        for mapping in (self.patient_D, self.patient_N):
            if set(mapping) != set(self.B_patient_ids) or any(type(v) is not int or v < 1 for v in mapping.values()):
                raise ValueError('Complete positive patient denominators required')
        e = metadata['image_spec'].get('embedding_dim')
        if type(e) is not int or e < 1:
            raise ValueError('Image embedding dimension required')
        d = 3*e+8
        expected = {'c_B': (), 'initial_means': (len(self.gene_ids),), 'mean': (d,),
                    'scale': (d,), 'projection': (d, self.config.fixed_channels),
                    'centers': (self.config.morphotypes, self.config.fixed_channels)}
        if set(state) != set(expected):
            raise ValueError('Exact preparation tensor keys required')
        self._state = {k: cpu64(state[k], shape, k) for k, shape in expected.items()}
        if (float(self._state['c_B']) < 1 or bool((self._state['initial_means'] < 0).any())
                or bool((self._state['scale'] < 1e-6).any())):
            raise ValueError('Native moments and image population scales outside domain')
        if not torch.allclose(self._state['projection'].T@self._state['projection'],
                              torch.eye(self.config.fixed_channels, dtype=torch.float64), atol=1e-10, rtol=1e-10):
            raise ValueError('Orthonormal observation projection required')
        if metadata['state_specs'] != {k: tensor_record(v) for k, v in self._state.items()}:
            raise ValueError('Preparation numeric identity mismatch')
        ancestry = metadata['ancestry']
        if (type(ancestry) is not list or [x.get('case_id') for x in ancestry] != list(self.B_case_ids)
                or set(x.get('patient_id') for x in ancestry) != set(self.B_patient_ids)):
            raise ValueError('Complete original B ancestry required')
        for item in ancestry:
            if set(item) != {'case_id', 'patient_id', 'H_identity', 'assay_identity', 'support_count'}:
                raise ValueError('Closed fitting ancestor receipt required')
            if type(item['support_count']) is not int or item['support_count'] < 1:
                raise ValueError('Original complete support counts required')
            if any(type(item[k]) is not str or len(item[k]) != 64 for k in ('H_identity', 'assay_identity')):
                raise ValueError('Original input digests required')
        for patient in self.B_patient_ids:
            if sum(x['support_count'] for x in ancestry if x['patient_id'] == patient) != self.patient_N[patient]:
                raise ValueError('Patient support denominator and ancestry differ')
            if self.patient_D[patient]>self.patient_N[patient]*len(self.gene_ids):
                raise ValueError('Observed denominator exceeds complete native panel')
        fit=metadata['fit']
        if (type(fit) is not dict or set(fit)!={'panel_recipe','panel_restriction','original_union_gene_ids',
                'second_moment','inventory_objectives','image_population_weight','inventory_initialization','observation_scale'}
                or fit['panel_recipe']!='patient_equal_raw_gene_mean_then_lexical'
                or fit['image_population_weight']!='1/(P*N_patient)'
                or fit['inventory_initialization']!='weighted_first_then_weighted_farthest_first_index_ties'
                or fit['observation_scale']!='sqrt_weighted_population_variance_clamp1e-6'
                or type(fit['second_moment']) not in (int,float) or not math.isfinite(fit['second_moment'])
                or fit['second_moment']<0 or not math.isclose(float(self._state['c_B']),math.sqrt(max(1.,fit['second_moment'])),rel_tol=1e-12)
                or type(fit['inventory_objectives']) is not list or len(fit['inventory_objectives'])!=self.config.inventory_steps
                or any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in fit['inventory_objectives'])):
            raise ValueError('Closed finite native/image fit provenance required')
        union=checked_ids(fit['original_union_gene_ids'],'original assay union')
        if not set(self.gene_ids)<=set(union):raise ValueError('Panel outside original declared assay union')
        if fit['panel_restriction'] is not None and set(checked_ids(fit['panel_restriction'],'common panel'))!=set(self.gene_ids):
            raise ValueError('Common panel set changed')
        self._metadata = metadata
        self.image_spec = plain(metadata['image_spec'])
        self.ancestry = plain(ancestry)
        self._identity = stable_id(metadata)

    @property
    def c_B(self): return self._state['c_B'].clone()
    @property
    def initial_means(self): return self._state['initial_means'].clone()
    @property
    def identity(self):
        self.validate(); return self._identity
    def metadata(self): return plain(self._metadata)
    def state_dict(self): return {k: v.clone() for k, v in self._state.items()}
    def validate(self):
        if (stable_id(self._metadata) != self._identity
                or self._metadata['state_specs'] != {k: tensor_record(v) for k, v in self._state.items()}
                or self.image_spec != self._metadata['image_spec']
                or self.ancestry != self._metadata['ancestry']
                or self.patient_D != self._metadata['patient_D'] or self.patient_N != self._metadata['patient_N']
                or list(self.gene_ids)!=self._metadata['gene_ids'] or list(self.B_case_ids)!=self._metadata['B_case_ids']
                or list(self.B_patient_ids)!=self._metadata['B_patient_ids'] or self.config.to_dict()!=self._metadata['config']):
            raise ValueError('Frozen preparation mutated')
    @classmethod
    def from_state(cls, state, metadata): return cls(state, metadata)


def _rows(session, ids, limits):
    for cid in ids:
        case = session.case(cid)
        for start in range(0, case.n_supports, limits.row_block):
            yield cid, case, start, min(case.n_supports, start+limits.row_block)


def _descriptors(session, bank, ids, limits, ledger, deadline):
    for cid, case, start, stop in _rows(session, ids, limits):
        check_deadline(deadline)
        value = bank.descriptor_rows(cid, start, stop)
        if value.dtype != torch.float64 or value.device.type != 'cpu' or not bool(torch.isfinite(value).all()):
            raise ValueError('Bounded finite CPU64 reference descriptors required')
        ledger.add('preparation_descriptor_rows', stop-start)
        yield cid, case, start, stop, value


def prepare_native(session, bank, B_case_ids, *, config, limits, ledger, deadline, panel_set=None):
    """Bounded original-assay moments then image-only weighted finite inventory."""
    if type(config) is not FitConfig:
        raise TypeError('Exact optimized FitConfig required')
    ids = tuple(sorted(checked_ids(B_case_ids, 'B case')))
    if not set(ids) <= set(bank.case_ids): raise ValueError('B image bank incomplete')
    bank.validate()
    cases = {cid: session.case(cid) for cid in ids}
    patients = tuple(sorted({x.patient_id for x in cases.values()})); P = len(patients)
    patient_N = {p: sum(x.n_supports for x in cases.values() if x.patient_id == p) for p in patients}
    if any(x.n_supports > limits.max_supports for x in cases.values()):
        raise IncompleteFit('SUPPORT_LIMIT')
    union = tuple(sorted({g for cid in ids for g in session.assays[cid].gene_ids}))
    if not union or len(union) > limits.max_genes: raise IncompleteFit('GENE_LIMIT')
    requested=None
    if panel_set is not None:
        requested=tuple(sorted(checked_ids(panel_set, 'common panel set')))
        if len(requested) != config.panel_size: raise ValueError('Common panel size mismatch')
        if not set(requested)<=set(union):raise ValueError('Common panel outside original assay union')
    _bounded((P, len(union)), limits, 'panel_statistics')
    sums = {p: torch.zeros(len(union), dtype=torch.float64) for p in patients}
    numbers = {p: torch.zeros(len(union), dtype=torch.int64) for p in patients}
    # Native source columns are scanned without repeatedly requesting arbitrary
    # lexical subsets. These placements are B-fitting execution metadata only.
    # Each gene still receives the same ordered row-block/case contributions.
    union_index={gene:i for i,gene in enumerate(union)}
    native_placement={cid:{gene:union_index[gene] for gene in session.assays[cid].gene_ids}
                      for cid in ids}
    block_placement={cid:{} for cid in ids}
    workspace_rows=min(limits.row_block,max(case.n_supports for case in cases.values()))
    _bounded((workspace_rows,len(union)),limits,'native_union_row_workspace',itemsize=9)
    workspace_y=torch.full((workspace_rows,len(union)),float('nan'),dtype=torch.float64)
    workspace_mask=torch.zeros_like(workspace_y,dtype=torch.bool)
    workspace_bytes=9*workspace_y.numel()
    ledger.add('native_union_row_workspace_bytes_allocated',workspace_bytes)
    ledger.counts['native_union_row_workspace_peak_bytes']=max(
        ledger.counts.get('native_union_row_workspace_peak_bytes',0),workspace_bytes)
    def original_rows(cid):
        current=None;aligned_y=aligned_mask=None
        for r0,r1,source_genes,y,mask in session.original_blocks(cid,gene_ids=requested,deadline=deadline):
            check_deadline(deadline)
            if current!=(r0,r1):
                if current is not None:
                    if r0!=current[1]:raise ValueError('Native original row blocks changed order or cover')
                    yield current[0],current[1],aligned_y,aligned_mask
                # The prior row has been fully reduced before this generator
                # resumes. Reuse one admitted pair across both scans/cases;
                # consumers may still hold views, so replacing it would overlap
                # two union workspaces even after the old row was consumed.
                aligned_y=workspace_y[:r1-r0];aligned_mask=workspace_mask[:r1-r0]
                aligned_y.fill_(float('nan'));aligned_mask.zero_()
                current=(r0,r1)
                ledger.add('native_union_workspace_reset_bytes',9*aligned_y.numel())
            source_genes=tuple(source_genes)
            placement=block_placement[cid].get(source_genes)
            if placement is None:
                placement=torch.tensor([native_placement[cid][gene] for gene in source_genes],dtype=torch.int64)
                block_placement[cid][source_genes]=placement
            aligned_y.index_copy_(1,placement,y);aligned_mask.index_copy_(1,placement,mask)
            ledger.add('native_union_alignment_copy_bytes',9*y.numel())
        if current is not None:yield current[0],current[1],aligned_y,aligned_mask
    def canonical_blocks(cid):
        # Preserve the old reduction shape/layout as well as each gene's row
        # order: only source I/O traversal changes. One bounded row block is
        # staged, never the complete slide assay. Absent columns remain missing.
        for r0,r1,y,mask in original_rows(cid):
            for g0 in range(0,len(union),limits.gene_block):
                g1=min(len(union),g0+limits.gene_block)
                y_block=y[:,g0:g1];mask_block=mask[:,g0:g1]
                if not y_block.is_contiguous():ledger.add('native_canonical_reduction_copy_bytes',y_block.numel()*8)
                if not mask_block.is_contiguous():ledger.add('native_canonical_reduction_copy_bytes',mask_block.numel())
                yield r0,r1,g0,g1,y_block.contiguous(),mask_block.contiguous()
    ancestry = []
    with session.lease(ids, include_assays=True):
        for cid in ids:
            case = cases[cid]
            ancestry.append(dict(case_id=cid, patient_id=case.patient_id, H_identity=case.identity,
                assay_identity=session.assays[cid].identity, support_count=case.n_supports))
        for cid in ids:
            patient=cases[cid].patient_id
            for r0,r1,g0,g1,y,mask in canonical_blocks(cid):
                numbers[patient][g0:g1]+=mask.sum(0)
                ledger.add('native_original_entries', y.numel())
        # Counts are known before any Y reduction. Never construct raw sum(Y)
        # and divide afterwards, including when fitting the common F panel.
        for cid in ids:
            patient=cases[cid].patient_id
            for r0,r1,g0,g1,y,mask in canonical_blocks(cid):
                denominator=numbers[patient][g0:g1].clamp_min(1).to(torch.float64)
                sums[patient][g0:g1]+=scaled_observed_column_sum(y,mask,denominator)
                ledger.add('native_rank_scaled_entries',y.numel())
        eligible=torch.ones(len(union), dtype=torch.bool); means=[]
        for p in patients:
            eligible &= numbers[p]>0
            means.append(sums[p]/P)
        rank_means=torch.stack(means).sum(0)
        if not bool(torch.isfinite(rank_means).all()): raise IncompleteFit('NONFINITE_NATIVE_MOMENTS')
        ranked=sorted((i for i in range(len(union)) if bool(eligible[i]) and (requested is None or union[i] in requested)),
                      key=lambda i:(-float(rank_means[i]), union[i]))
        if len(ranked)<config.panel_size: raise IncompleteFit('INSUFFICIENT_COMMON_OBSERVED_GENES')
        chosen=ranked[:config.panel_size]; genes=tuple(union[i] for i in chosen)
        # C/held cases are never included here. Cache identities are kept only
        # by the fitting SourceSession/ledger, not Preparation or deployment.
        session.install_panel_cache(ids,genes,bank.directory.parent/'assay_panel_caches',deadline=deadline)
        D={p:int(numbers[p][chosen].sum()) for p in patients}
        weighted_sum=torch.zeros(len(genes),dtype=torch.float64); weight_sum=torch.zeros_like(weighted_sum)
        for p in patients:weight_sum += numbers[p][chosen].to(torch.float64)/D[p]/P
        second=0.
        for cid,case,r0,r1 in _rows(session,ids,limits):
            for g0 in range(0,len(genes),limits.gene_block):
                check_deadline(deadline);g1=min(len(genes),g0+limits.gene_block)
                y,mask=session.assay_block(cid,r0,r1,genes[g0:g1])
                denominator=torch.full((g1-g0,),float(D[case.patient_id])*P,dtype=torch.float64)
                weighted_sum[g0:g1]+=scaled_observed_column_sum(y,mask,denominator)
                scaled=torch.where(mask,y,torch.zeros_like(y))/math.sqrt(D[case.patient_id])/math.sqrt(P)
                second += float(scaled.square().sum())
                ledger.add('native_scale_entries',y.numel())
        initial=weighted_sum/weight_sum
    if not math.isfinite(second) or not bool(torch.isfinite(initial).all()):
        raise IncompleteFit('NONFINITE_NATIVE_SCALE')
    d=3*bank.embedding_dim+8; f=config.fixed_channels; C=config.morphotypes
    if f>d or sum(patient_N.values())<C: raise ValueError('Insufficient descriptor dimension or rows')
    mean=torch.zeros(d,dtype=torch.float64)
    for _,case,_,_,x in _descriptors(session,bank,ids,limits,ledger,deadline):
        mean += (x/(P*patient_N[case.patient_id])).sum(0)
    var=torch.zeros_like(mean)
    for _,case,_,_,x in _descriptors(session,bank,ids,limits,ledger,deadline):
        var += ((x-mean).square()/(P*patient_N[case.patient_id])).sum(0)
    scale=var.clamp_min(0).sqrt().clamp_min(1e-6)
    generator=torch.Generator(device='cpu').manual_seed(config.seed)
    projection=positive_qr(torch.randn((d,f),dtype=torch.float64,generator=generator))
    # Preserve weighted-first/farthest-first order while storing O(N) weights,
    # not resident complete N by descriptor_dim features.
    total=sum(patient_N.values());_bounded((total,),limits,'inventory_weights')
    weights=torch.cat([torch.full((cases[cid].n_supports,),1/(P*patient_N[cases[cid].patient_id]),dtype=torch.float64) for cid in ids])
    first=int(torch.multinomial(weights,1,generator=generator)); selected={first}; centers=[]
    offset=0
    for cid in ids:
        if offset<=first<offset+cases[cid].n_supports:
            x=bank.descriptor_rows(cid,first-offset,first-offset+1)
            centers.append((((x-mean)/scale)@projection)[0]);break
        offset+=cases[cid].n_supports
    while len(centers)<C:
        best=None; offset=0; center_tensor=torch.stack(centers)
        for _,case,r0,_,x in _descriptors(session,bank,ids,limits,ledger,deadline):
            fixed=((x-mean)/scale)@projection
            scores=(fixed[:,None]-center_tensor[None]).square().sum(2).min(1).values/(P*patient_N[case.patient_id])
            for j in range(len(x)):
                index=offset+j
                if index in selected:continue
                candidate=(float(scores[j]),-index)
                if best is None or candidate>best[0]:best=(candidate,index,fixed[j].clone())
            offset+=len(x)
        if best is None:raise IncompleteFit('INCOMPLETE_INVENTORY_INITIALIZATION')
        selected.add(best[1]);centers.append(best[2])
    centers=torch.stack(centers); objectives=[]
    for _ in range(config.inventory_steps):
        sums_c=torch.zeros_like(centers); masses=torch.zeros(C,dtype=torch.float64)
        for _,case,_,_,x in _descriptors(session,bank,ids,limits,ledger,deadline):
            fixed=((x-mean)/scale)@projection
            assignment=(fixed[:,None]-centers[None]).square().sum(2).argmin(1)
            w=1/(P*patient_N[case.patient_id])
            sums_c.index_add_(0,assignment,fixed*w)
            masses.index_add_(0,assignment,torch.full((len(x),),w,dtype=torch.float64))
        present=masses>0;centers[present]=sums_c[present]/masses[present,None]
        objective=0.
        for _,case,_,_,x in _descriptors(session,bank,ids,limits,ledger,deadline):
            fixed=((x-mean)/scale)@projection
            objective+=float((fixed[:,None]-centers[None]).square().sum(2).min(1).values.sum())/(P*patient_N[case.patient_id])
        if not math.isfinite(objective):raise IncompleteFit('NONFINITE_INVENTORY')
        objectives.append(objective)
    bank.validate();check_deadline(deadline)
    state=dict(c_B=torch.tensor(math.sqrt(max(1.,second)),dtype=torch.float64),initial_means=initial,
               mean=mean,scale=scale,projection=projection,centers=centers)
    meta=dict(schema='virtualst.optimized.preparation.v001',gene_ids=list(genes),B_case_ids=list(ids),
        B_patient_ids=list(patients),patient_D=D,patient_N=patient_N,image_spec=plain(bank.image_spec),
        config=config.to_dict(),ancestry=ancestry,fit=dict(panel_recipe='patient_equal_raw_gene_mean_then_lexical',
        panel_restriction=None if requested is None else list(requested),
        original_union_gene_ids=list(union),second_moment=second,inventory_objectives=objectives,
        image_population_weight='1/(P*N_patient)',inventory_initialization='weighted_first_then_weighted_farthest_first_index_ties',
        observation_scale='sqrt_weighted_population_variance_clamp1e-6'),
        state_specs={k:tensor_record(v) for k,v in state.items()})
    return Preparation(state,meta)


@dataclass
class PreparedCase:
    hcase: object
    fixed: torch.Tensor
    inventory: torch.Tensor
    stain: torch.Tensor
    summary: torch.Tensor
    nuisance: torch.Tensor
    graph: dict
    preparation_identity: str
    _identity: str

    @property
    def patient_id(self):return self.hcase.patient_id
    @property
    def case_id(self):return self.hcase.case_id
    @property
    def n_supports(self):return self.hcase.n_supports
    def _record(self):
        return dict(H=self.hcase.identity,preparation=self.preparation_identity,
            tensors={k:tensor_record(getattr(self,k)) for k in ('fixed','inventory','stain','summary','nuisance')},
            graph={k:tensor_record(v) if type(v) is torch.Tensor else v for k,v in self.graph.items()})
    @property
    def identity(self):self.validate();return self._identity
    def validate(self):
        if stable_id(self._record())!=self._identity:raise ValueError('Prepared full-case state changed')


def prepare_H(hcase,bank,prep,*,config,limits,ledger,deadline):
    from .operator import build_graph,normalize_nuisance
    if type(prep) is not Preparation or config.to_dict()!=prep.config.to_dict():raise ValueError('Exact fitted preparation/config required')
    prep.validate();bank.validate();hcase.validate(ledger);check_deadline(deadline)
    if bank.image_spec!=prep.image_spec or hcase.case_id not in bank.case_ids:raise ValueError('Image state/complete case mismatch')
    if hcase.identity!=bank.case_identity(hcase.case_id):raise ValueError('Exact original H/ImageBank identity binding required')
    n=hcase.n_supports
    if n>limits.max_supports:raise IncompleteFit('SUPPORT_LIMIT')
    _bounded((n,config.fixed_channels+config.morphotypes+3),limits,'prepared_observation')
    state=prep.state_dict();fixed=[];inventory=[];stain=[];e=bank.embedding_dim
    for r0 in range(0,n,limits.row_block):
        check_deadline(deadline);r1=min(n,r0+limits.row_block)
        x=(bank.descriptor_rows(hcase.case_id,r0,r1)-state['mean'])/state['scale']
        f=x@state['projection'];c=torch.softmax(-(f[:,None]-state['centers'][None]).square().sum(2),dim=1)
        fixed.append(f);inventory.append(c);stain.append(x[:,3*e:3*e+3].clone())
    fixed=torch.cat(fixed);inventory=torch.cat(inventory);stain=torch.cat(stain)
    summary=inventory.mean(0)
    nuisance=normalize_nuisance(stain,config.m)
    graph=build_graph(hcase.centers_xy/hcase.side_pixels,hcase.component_ids,radius=config.radius,
                      max_edges=limits.max_edges,max_candidates=limits.max_candidates)
    _bounded(tuple(nuisance.shape),limits,'nuisance')
    pc=PreparedCase(hcase,fixed,inventory,stain,summary,nuisance,graph,prep.identity,'')
    pc._identity=stable_id(pc._record());bank.validate();check_deadline(deadline)
    ledger.add('prepared_cases');ledger.add('prepared_supports',n)
    return pc


def residual_coordinates(session,B_case_ids,prepared,bank,baseline,*,config,limits,ledger,deadline):
    """Finite masked uncentered B residual factorization and refreshed teachers."""
    ids=tuple(sorted(checked_ids(B_case_ids,'residual B case')));prep=baseline.prep
    if ids!=prep.B_case_ids or set(prepared)!=set(ids):raise ValueError('Complete exact B residual ancestry required')
    baseline.validate_frozen();bank.validate()
    G=len(prep.gene_ids);K=config.rank;P=len(prep.B_patient_ids)
    _bounded((G,K),limits,'residual_frame')
    hidden={cid:baseline.baseline_hidden(prepared[cid],bank,limits,deadline) for cid in ids}
    generator=torch.Generator(device='cpu').manual_seed(config.seed)
    V=positive_qr(torch.randn((G,K),dtype=torch.float64,generator=generator));objectives=[];steps=[]
    def row_teachers(frame):
        result={}
        for cid in ids:
            pc=prepared[cid];n=pc.n_supports;p=pc.patient_id
            _bounded((n,K,K),limits,'axis_row_systems')
            A=torch.eye(K,dtype=torch.float64)[None].repeat(n,1,1)*(config.axis_ridge*prep.patient_D[p]/prep.patient_N[p])
            b=torch.zeros((n,K),dtype=torch.float64)
            for r0 in range(0,n,limits.row_block):
                r1=min(n,r0+limits.row_block)
                for g0 in range(0,G,limits.gene_block):
                    check_deadline(deadline);g1=min(G,g0+limits.gene_block)
                    y,mask=session.assay_block(cid,r0,r1,prep.gene_ids[g0:g1])
                    with torch.no_grad():d0=baseline.readout(hidden[cid][r0:r1],g0,g1)
                    E=torch.where(mask,(y-d0)/prep.c_B,torch.zeros_like(y));v=frame[g0:g1]
                    A[r0:r1]+=torch.einsum('bg,gk,gl->bkl',mask.to(torch.float64),v,v)
                    b[r0:r1]+=E@v;ledger.add('residual_assay_entries',y.numel())
            z=torch.linalg.solve(A,b[:,:,None]).squeeze(2)
            if not bool(torch.isfinite(z).all()):raise IncompleteFit('NONFINITE_RESIDUAL_TEACHER')
            result[cid]=z;ledger.add('axis_row_ridge_solves',n)
        return result
    with session.lease(ids,include_assays=True):
        for _ in range(config.axis_steps):
            Z=row_teachers(V);grad=torch.zeros_like(V);objective=0.;lip=0.
            for cid in ids:
                pc=prepared[cid];p=pc.patient_id;z=Z[cid];D=prep.patient_D[p];N=prep.patient_N[p]
                lip+=float(z.square().sum())/(P*D)
                objective+=config.axis_ridge*float(z.square().sum())/(P*N)
                for r0 in range(0,pc.n_supports,limits.row_block):
                    r1=min(pc.n_supports,r0+limits.row_block)
                    for g0 in range(0,G,limits.gene_block):
                        check_deadline(deadline);g1=min(G,g0+limits.gene_block)
                        y,mask=session.assay_block(cid,r0,r1,prep.gene_ids[g0:g1])
                        with torch.no_grad():d0=baseline.readout(hidden[cid][r0:r1],g0,g1)
                        E=torch.where(mask,(y-d0)/prep.c_B,torch.zeros_like(y))
                        error=torch.where(mask,z[r0:r1]@V[g0:g1].T-E,torch.zeros_like(E))
                        grad[g0:g1]+=2*error.T@z[r0:r1]/(P*D)
                        objective+=float(error.square().sum())/(P*D)
            step=1/(1+2*lip);V=positive_qr(V-step*grad)
            objectives.append(objective);steps.append(step);ledger.add('axis_gradient_steps')
        Z=row_teachers(V)  # Mandatory refresh after the final frame update.
    s2=sum(float(Z[cid].square().sum())/(P*prep.patient_N[prepared[cid].patient_id]*K) for cid in ids)
    s_Z=math.sqrt(s2)
    if not math.isfinite(s_Z) or s_Z<1e-8 or not math.isfinite(float(prep.c_B)*s_Z):
        raise IncompleteFit('INCOMPLETE_RESIDUAL_SCALE',dict(s_Z=s_Z))
    teachers={cid:(z/s_Z).detach().clone() for cid,z in Z.items()}
    baseline.validate_frozen();bank.validate();check_deadline(deadline)
    receipt=dict(schema='virtualst.optimized.residual_coordinates.v001',complete=True,B_case_ids=list(ids),
        preparation_identity=prep.identity,baseline_identity=baseline.frozen_identity,centering='NONE',
        axis_objectives=objectives,axis_step_sizes=steps,teacher_refreshed_after_final_frame=True,
        s_Z=s_Z,c_R=float(prep.c_B)*s_Z,frame=tensor_record(V),
        teacher_specs={cid:tensor_record(t) for cid,t in teachers.items()})
    return V.detach(),teachers,s_Z,receipt
