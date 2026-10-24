"""Scoped descriptor and old-state replay primitives."""
import hashlib
import dataclasses
import torch
from torch.nn import functional as F
from ..native_response_optimized_v001.contracts import stable_id

def _charge(c,k,n):
    if c is None: return
    if isinstance(c,dict): c[k]=c.get(k,0)+n
    elif callable(c): c(k,n)
    else: c.add(k,n)

def _identity(t):
    return (id(t),str(t.dtype),str(t.device),tuple(t.shape),t.requires_grad,t._version,hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())

def _runtime_policy():
    return (str(torch.__version__),torch.are_deterministic_algorithms_enabled(),
            torch.get_float32_matmul_precision(),
            tuple((device,torch.is_autocast_enabled(device),str(torch.get_autocast_dtype(device)))
                  for device in ('cpu','cuda')),
            torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
            'capture_and_tail_chunk_enable_grad')

def _require_eval(features):
    if any(m.training for m in features.modules()):
        raise ValueError('Canonical all-eval feature modules required')

def state_identity(features,cases,*,charge=None):
    tensors=tuple((n,_identity(t)) for n,t in list(features.named_parameters())+list(features.named_buffers()))
    _charge(charge,'state_hash_bytes',sum(t.numel()*t.element_size() for _,t in list(features.named_parameters())+list(features.named_buffers())))
    cfg=dataclasses.asdict(features.config) if dataclasses.is_dataclass(features.config) else vars(features.config)
    return (_runtime_policy(),tensors,tuple((n,m.training) for n,m in features.named_modules()),stable_id(cfg),stable_id(features.image_spec),tuple((s.case_id,tuple(s.support_ids),_identity(s.graph.indices),_identity(s.graph.weights),id(s.bank),s.bank.identity,stable_id(s.bank.case_identity(s.case_id))) for s in cases))

def capture_values(features,cases,*,initial=False,charge=None):
    _require_eval(features)
    cases=tuple(cases); old=state_identity(features,cases,charge=charge); result={}
    for scene in cases:
        if scene.case_id in result: raise ValueError('Duplicate case')
        scene.validate(); parts=[]
        with scene.bank.lease([scene.case_id]):
            for start in range(0,len(scene.support_ids),features.config.row_block):
                if hasattr(charge,'check_deadline'): charge.check_deadline()
                end=min(start+features.config.row_block,len(scene.support_ids))
                chunk=scene.bank.rows(scene.case_id,start,end)
                _charge(charge,'descriptor_read_rows',end-start)
                chunk.validate(features.config.embedding_dim)
                if features.image_spec is not None and chunk.image_identity!=stable_id(features.image_spec): raise ValueError('Image identity mismatch')
                with torch.enable_grad():
                    frozen=features._branch(chunk,features.frozen_block,features.frozen_norm)
                    tail=features._branch(chunk,features.frozen_block if initial else features.tail_block,
                                          features.frozen_norm if initial else features.tail_norm)
                    value=torch.cat((frozen,tail),1).detach().to('cpu',torch.float64)
                if not torch.isfinite(value).all(): raise ValueError('Nonfinite descriptors')
                parts.append(value)
                del frozen,tail,chunk,value
                features._count('materialized_rows',end-start)
                _charge(charge,'descriptor_view_rows',4*(end-start))
                if hasattr(charge,'check_deadline'): charge.check_deadline()
        result[scene.case_id]=torch.cat(parts,0)
    if state_identity(features,cases,charge=charge)!=old: raise RuntimeError('Capture state changed')
    return result

def fixed_scaler(values,case_ids,scale_floor):
    xs=[values[k] for k in case_ids]
    if not xs or not scale_floor>0: raise ValueError('Invalid fit scaler')
    x=torch.cat(xs).detach().to('cpu',torch.float64)
    if x.ndim!=2 or not len(x) or not torch.isfinite(x).all(): raise ValueError('Invalid initial values')
    return x.mean(0).detach(),x.std(0,unbiased=False).clamp_min(scale_floor).detach()

def basis_from_values(features,scene,X,scaler,*,charge=None):
    from .dictionary import basis_from_values as dictionary_basis
    return dictionary_basis(features,scene,X,scaler,charge=charge)

def tail_vjp(features,cases,values,covectors,*,charge=None,expected_state=None):
    _require_eval(features)
    cases=tuple(cases); old=state_identity(features,cases,charge=charge)
    if expected_state is not None and old!=expected_state: raise RuntimeError('Old state mismatch')
    named=[(n,p) for n,p in features.named_parameters() if n.startswith(('tail_block.','tail_norm.')) and p.requires_grad]
    result={n:torch.zeros_like(p) for n,p in named}
    def live():
        ts=list(features.named_parameters())+list(features.named_buffers())
        return (_runtime_policy(),tuple((n,id(t),t._version,str(t.dtype),str(t.device),t.requires_grad) for n,t in ts),
                tuple((n,m.training) for n,m in features.named_modules()),
                tuple((s.case_id,tuple(s.support_ids),id(s.graph.indices),s.graph.indices._version,
                       id(s.graph.weights),s.graph.weights._version,id(s.bank),s.bank.identity,
                       stable_id(s.bank.case_identity(s.case_id))) for s in cases))
    admitted=live()
    def check():
        if hasattr(charge,'check_deadline'): charge.check_deadline()
        if live()!=admitted: raise RuntimeError('Replay state changed')
    try:
        for s in cases:
            s.validate(); x=values[s.case_id]; bar=covectors[s.case_id]
            if x.shape!=bar.shape or x.shape!=(len(s.support_ids),features.feature_dim) or bar.dtype!=torch.float64 or bar.device.type!='cpu' or not torch.isfinite(bar).all(): raise ValueError('Invalid aggregate covector')
            cache_error=None
            with s.bank.lease([s.case_id]):
                for start in range(0,len(s.support_ids),features.config.row_block):
                    check(); end=min(start+features.config.row_block,len(s.support_ids)); chunk=s.bank.rows(s.case_id,start,end)
                    _charge(charge,'replay_read_rows',end-start); chunk.validate(features.config.embedding_dim)
                    if features.image_spec is not None and chunk.image_identity!=stable_id(features.image_spec): raise ValueError('Image identity mismatch')
                    for view,tokens in enumerate((chunk.local,chunk.context)):
                        check(); p=next(features.tail_block.parameters(),None)
                        with torch.enable_grad():
                            if p is not None: tokens=tokens.to(device=p.device,dtype=p.dtype)
                            out=features.tail_norm(features.tail_block(tokens))[:,0].to('cpu',torch.float64)
                            _charge(charge,'replay_view_rows',end-start); d=features.config.embedding_dim; sl=slice((2+view)*d,(3+view)*d)
                            if not torch.equal(out.detach(),x[start:end,sl]):
                                cache_error=RuntimeError('Cached CLS mismatch')
                                break
                            gs=torch.autograd.grad(out,[p for _,p in named],grad_outputs=bar[start:end,sl],allow_unused=True) if named else ()
                        for (n,p),g in zip(named,gs):
                            if g is not None:
                                if not torch.isfinite(g).all(): raise ValueError('Nonfinite gradient')
                                result[n]=result[n]+g
                        check()
                    if cache_error is not None: break
            if cache_error is not None: raise cache_error
        if state_identity(features,cases,charge=charge)!=old: raise RuntimeError('Replay end hash changed')
    except BaseException as primary:
        try:
            check()
        except BaseException as secondary:
            primary.add_note(f'Replay cleanup guard failed: {type(secondary).__name__}: {secondary}')
        raise
    check()
    return result





