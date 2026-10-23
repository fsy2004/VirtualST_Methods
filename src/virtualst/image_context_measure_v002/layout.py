"""Independent allocation layouts and local source provenance; no model factory."""
from pathlib import Path
from hashlib import sha256
from math import prod

def source_pins():
    here=Path(__file__).parent; root=here.parent
    files=list(here.glob('*.py'))
    # Exact additional eager-import closure outside the three package globs.
    files.extend(root / name for name in ('__init__.py',
        'native_response_v002/__init__.py', 'native_response_v002/operator.py',
        'native_response_v002/solver.py'))
    for package in ('native_context_measure_v001','native_response_optimized_v001','he_st_tokens_v001'):
        files.extend((root/package).glob('*.py'))
    return {str(p.relative_to(root)).replace('\\','/'):sha256(p.read_bytes()).hexdigest() for p in sorted(files)}

def kaiko_layout():
    d=768; out={'cls_token':[1,1,d],'pos_embed':[1,197,d],'patch_embed.proj.weight':[d,3,16,16],'patch_embed.proj.bias':[d],'norm.weight':[d],'norm.bias':[d]}
    for j in range(12):
        prefix='blocks.'+str(j)+'.'
        for n,s in {'norm1.weight':[d],'norm1.bias':[d],'attn.qkv.weight':[3*d,d],'attn.qkv.bias':[3*d],'attn.proj.weight':[d,d],'attn.proj.bias':[d],'norm2.weight':[d],'norm2.bias':[d],'mlp.fc1.weight':[4*d,d],'mlp.fc1.bias':[4*d],'mlp.fc2.weight':[d,4*d],'mlp.fc2.bias':[d]}.items(): out[prefix+n]=s
    return {k:{'shape':s,'dtype':'float32'} for k,s in out.items()}

def expected(spec,ancestry,limits):
    d=spec.feature_dim; w=spec.width; k=spec.programs; r=spec.rank; g=len(spec.genes)
    if g>limits.max_genes: raise ValueError('Gene allocation limit')
    shapes={'encoder.0.weight':[w,d],'encoder.0.bias':[w],'amplitude.weight':[k,3*w],'amplitude.bias':[k],'modulation.weight':[r,3*w],'modulation.bias':[r],'V':[k,g],'S':[k,r],'D':[r,g],'direct.0.weight':[w,3*w],'direct.0.bias':[w],'direct.2.weight':[g,w],'direct.2.bias':[g]}
    model={'core.'+n:{'shape':s,'dtype':'float64'} for n,s in shapes.items()}
    for name,record in ancestry.items():
        if name.startswith('blocks.11.'): model['tail.block.'+name[len('blocks.11.'):]]=record
        elif name.startswith('norm.'): model['tail.'+name]=record
    if not any(n.startswith('tail.') for n in model): raise ValueError('Missing tail layout')
    total=0
    for state in (ancestry,model):
        for rec in state.values():
            if set(rec)!={'shape','dtype'} or rec['dtype'] not in ('float32','float64') or any(type(x)!=int or x<1 for x in rec['shape']): raise ValueError('Trusted layout')
            size=prod(rec['shape'])*(4 if rec['dtype']=='float32' else 8)
            if size>limits.max_array_bytes: raise ValueError('Parameter allocation limit')
            total+=size
    # Includes loaded state, owned ancestry, engine, templates, model and rollback/Adam.
    if total*10>limits.max_store_bytes: raise ValueError('Aggregate model allocation reservation')
    flags={}
    for name in model:
        active=True
        if name.startswith('core.'):
            n=name[5:]
            if n.startswith('direct.'): active=spec.mode=='direct'
            elif n.startswith(('amplitude.','modulation.')) or n in ('V','S','D'):
                active=spec.mode!='direct'
                if spec.mode=='fixed' and (n.startswith('modulation.') or n in ('S','D')): active=False
        flags[name]=active
    return model,flags

def validate_layout(meta,spec,ancestry,limits):
    model,flags=expected(spec,ancestry,limits)
    for group,wanted in {'ancestry':ancestry,'model':model}.items():
        actual=meta['inventory'][group]
        if set(actual)!=set(wanted): raise ValueError('Independent state keys')
        for name,rec in wanted.items():
            if actual[name]['shape']!=rec['shape'] or actual[name]['dtype']!=rec['dtype']: raise ValueError('Independent state shape/dtype')
    if meta['flags']!=flags or any(type(v)!=bool for v in meta['flags'].values()): raise ValueError('Canonical trainability flags')
    if meta['module_policy']!='all_eval_selected_parameters_trainable': raise ValueError('Module policy')

