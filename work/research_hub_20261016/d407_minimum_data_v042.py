"""Small real input variant. NumPy only, train2 RNA; A1 target stays unopened."""
import hashlib
import json
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ID='D407_MINI_COUNT_HASH256_POOLED768_V042'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    return h.hexdigest()

def prepare():
    from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
    start=time.monotonic();before=Q.stdlib_memory()
    if before['available_bytes']<2*1024**3:raise MemoryError('D407 data preparation OS2GiB reserve')
    audit=json.loads((HERE/'d405_fitting_payload_v039.json').read_text(encoding='utf-8-sig'))
    panel=json.loads((HERE/'d405_common_panel_v039.json').read_text(encoding='utf-8-sig'));genes=panel['genes']
    chosen=set(sorted(genes,key=lambda g:hashlib.sha256((ID+'\0'+g).encode()).hexdigest())[:256]);selected=[g for g in genes if g in chosen]
    design=dict(id=ID+'_ROI6',panel_selection_id=ID,region='Complete6x6 native-grid window centered at H-grid-median-nearest support, ID tie break; all supports/zeros/missing inside window retained',selection='SHA256(protocolID+NUL+gene_symbol) smallest256; original panel order retained; no expression/zero/outcome selection',panel=selected,panel_sha256=hashlib.sha256(json.dumps(selected,separators=(',',':')).encode()).hexdigest(),train=['B1','D1'],query='A1',input_variant='Existing frozen Kaiko pooled768 + whole-field relativeXY, train2 source-equal scaling; not original197/full2314',genes=256,seed=405,query_counts_opened=False,full_final_goal_unchanged=True)
    (HERE/'d407_minimum_design_v042.json').write_text(json.dumps(design,indent=2)+'\n',encoding='utf-8')
    directory=HERE/'d407_minimum_local_v042'/'input02_roi6'
    if directory.exists():raise ValueError('fresh minimum input required; do not overwrite')
    directory.mkdir(parents=True)
    import numpy as np
    fields={};inputs=[]
    def checked(x):
        p=ROOT/x['path'];actual=sha(p)
        if actual!=x['sha256']:raise ValueError('input provenance differs')
        inputs.append(dict(path=x['path'],bytes=p.stat().st_size,sha256=actual));return p
    for case in ('A1','B1','D1'):
        c=next(x for x in audit['cases'] if x['case_id']==case);p=checked(c['files']['features'])
        if p.stat().st_size>8*1024**2:raise ValueError('bounded existing feature archive')
        with np.load(p,allow_pickle=False) as ar:
            ids=tuple(ar['spot_ids'].tolist());x=ar['embeddings'].astype(np.float64);pos=ar['pixel_xy'].astype(np.float64);grid=ar['grid_xy'].astype(np.int64)
        center=min(range(len(ids)),key=lambda i:(float(((grid[i]-np.median(grid,axis=0))**2).sum()),str(ids[i])))
        low=grid[center]-3;high=grid[center]+2;inside=((grid>=low)&(grid<=high)).all(1)
        ids=tuple(s for s,yes in zip(ids,inside) if yes);x=x[inside];pos=pos[inside]
        design.setdefault('regions',{})[case]=dict(grid_low=low.tolist(),grid_high=high.tolist(),retained_H=len(ids),selection_input='H grid/IDs only; no RNA/variance/zero selection')
        if x.shape!=(len(ids),768) or pos.shape!=(len(ids),2) or not np.isfinite(x).all() or not np.isfinite(pos).all():raise ValueError('real H shape')
        fields[case]=dict(ids=ids,raw=x,positions=pos)
        if case=='A1':continue # No query assay/count payload path is opened.
        assay=json.loads(checked(c['converted_assay']['metadata']).read_text(encoding='utf-8-sig'));lookup={s:i for i,s in enumerate(assay['support_ids'])};gl={g:i for i,g in enumerate(assay['gene_ids'])}
        rows=np.asarray([lookup[s] for s in ids]);cols=np.asarray([gl[g] for g in selected]);values={}
        for role in ('counts','observed'):
            src=checked(c['converted_assay']['files'][role]);a=np.load(src,mmap_mode='r',allow_pickle=False);values[role]=np.array(a[np.ix_(rows,cols)],copy=True);del a
        y=values['counts'].astype(np.float64);mask=values['observed']
        if mask.dtype!=np.bool_ or not np.isfinite(y[mask]).all() or (y[mask]<0).any() or not np.equal(y[mask],np.floor(y[mask])).all():raise ValueError('native counts/mask')
        y[~mask]=np.nan;fields[case].update(y=y,mask=mask)
    mean=sum(fields[c]['raw'].mean(0) for c in design['train'])/2
    second=sum((fields[c]['raw']**2).mean(0) for c in design['train'])/2
    scale=np.sqrt(np.maximum(second-mean**2,1e-10))
    arrays=dict(mean=mean,scale=scale,panel=np.array(selected))
    shape={}
    for case,f in fields.items():
        pos=f['positions'];relative=pos-pos.mean(0);relative=(relative/max(1.,np.abs(relative).max())).astype(np.float32).astype(np.float64)
        x=np.concatenate(((f['raw']-mean)/scale,relative),axis=1)
        arrays.update({case+'_ids':np.array(f['ids']),case+'_positions':pos,case+'_x':x})
        if case in design['train']:arrays.update({case+'_y':f['y'],case+'_mask':f['mask']})
        shape[case]=dict(H=len(f['ids']),D=x.shape[1],observed_entries=int(f['mask'].sum()) if case in design['train'] else None)
    target=directory/'fold_input.npz'
    with target.open('xb') as stream:np.savez(stream,**arrays)
    final=Q.stdlib_memory()
    if final['available_bytes']<2*1024**3:raise MemoryError('D407 data preparation OS floor at return')
    result=dict(status='REAL_SMALL_COMPLETE_ROI_INPUT_CLOSED_TRAIN2_ONLY',design=design,artifact=dict(path=target.relative_to(ROOT).as_posix(),bytes=target.stat().st_size,sha256=sha(target)),shape=shape,source_inputs=inputs,normalization_fitting_cases=design['train'],normalization_query_excluded=True,observed_zero_entries_train=sum(int((f['y'][f['mask']]==0).sum()) for c,f in fields.items() if c in design['train']),query_counts_opened=False,torch_imported='torch' in __import__('sys').modules,seconds=time.monotonic()-start,memory_before=before,memory_after=final,goal_status='BOTH_ACTIVE_UNPROVEN')
    (HERE/'d407_minimum_data_result_v042.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:result[k] for k in ('status','shape','artifact','query_counts_opened','seconds')}))
if __name__=='__main__':prepare()
