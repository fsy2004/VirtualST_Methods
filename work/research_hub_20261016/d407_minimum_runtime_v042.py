"""One60s actual minimum's mandatory-runtime/resource probe; no optimizer/score."""
import argparse
import json
from pathlib import Path
import sys
import time
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
ROOT=Q.ROOT;HERE=Q.HERE

def worker(card,deadline,directory):
    started=time.monotonic();events=[]
    def check(stage):
        m=Q.stdlib_memory();events.append(dict(stage=stage,memory=m))
        Q.atomic_json(directory/'progress.json',dict(stage=stage,memory=m))
        if Q.budget_usage(m)>card['private_bytes'] or m['available_bytes']<card['OS_available_floor_bytes']:raise MemoryError('THIS_MINIMUM_RESOURCE_NOT_ADMITTED '+stage)
        if time.monotonic()>=deadline:raise TimeoutError('minimum60s deadline')
        return m
    try:
        check('BEFORE_NUMERIC_RUNTIME')
        import torch
        check('AFTER_TORCH_IMPORT')
        from work.research_hub_20261016 import d405_countfield_whole_v040 as C
        from work.research_hub_20261016 import d405_countfield_context_v040 as G
        from work.research_hub_20261016 import d406_teacher_H_solver_v041 as H
        from work.research_hub_20261016.d406_fit_control_v041 import FitControl
        import numpy as np
        torch.set_num_threads(1);check('AFTER_REQUIRED_CURRENT_MODEL_IMPORTS')
        source=json.loads((HERE/'d407_minimum_data_result_v042.json').read_text());path=ROOT/source['artifact']['path']
        if Q.sha(path)!=source['artifact']['sha256']:raise ValueError('minimum input changed')
        fields=[]
        with np.load(path,allow_pickle=False) as a:
            for case in ('B1','D1'):
                h=C.CoreH(tuple(a[case+'_ids'].tolist()),torch.from_numpy(a[case+'_positions'].copy()),torch.from_numpy(a[case+'_x'].copy()))
                fields.append(C.CoreCounts(h,'HER2ST_2021_'+case[0],torch.from_numpy(a[case+'_y'].copy()),torch.from_numpy(a[case+'_mask'].copy()),'minimum:'+case))
        spec=C.CountFieldSpec(**card['count_spec']);gs=G.ContextSpec(**card['context_spec']);ctl=FitControl(deadline=deadline,memory_limit_bytes=card['private_bytes'],min_available_bytes=card['OS_available_floor_bytes'],memory_sample=Q.stdlib_memory)
        check('ACTUAL_604H_770D_256G_BOUND_TRAIN2_ONLY')
        support,_=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields];prior=C.prepare_gamma_prior(fields,support,spec,control=ctl);theta,c=C.initial_parameters(fields,spec,prior,support)
        posts=[C.detached(C.count_posterior(f,theta,c,spec,t)) for f,t in zip(fields,trees)];check('MINIMUM_ACTUAL_E_RETURNED')
        H.compressed_value_gradient(C,fields,H.compress_posterior(posts,trees),theta,spec,trees,support,budget=H.Budget(spec,ctl));check('MINIMUM_EXACT_STREAMED_H_GRADIENT_RETURNED')
        net=G.ContextNet(770,8,len(spec.metrics),gs);check('REQUIRED_DISTINCT_GNN_CONSTRUCTED_NO_UPDATES')
        result=dict(status='MINIMUM_PRIMITIVE_RESOURCE_ONLY_PASS',events=events,elapsed_seconds=time.monotonic()-started,real_fits=0,optimizer_updates=0,query_RNA_reads=0,query_predictions=0,scientific_gain=None)
        Q.atomic_json(directory/'result.json',result);return 0
    except BaseException as exc:
        result=dict(status='RESOURCE_NOT_ADMITTED' if isinstance(exc,MemoryError) or getattr(exc,'terminal',None)=='RESOURCE_STOP' else 'FAILED_EXECUTION',error=repr(exc),events=events,elapsed_seconds=time.monotonic()-started,real_fits=0,optimizer_updates=0,query_RNA_reads=0,query_predictions=0,scientific_gain=None)
        Q.atomic_json(directory/'result.json',result);return 2

def main():
    p=argparse.ArgumentParser();p.add_argument('--card',required=True);p.add_argument('--sha',required=True);p.add_argument('--worker',action='store_true');p.add_argument('--deadline',type=float);a=p.parse_args()
    path=Q.owned(a.card)
    if Q.sha(path)!=a.sha:raise ValueError('external minimum card SHA differs')
    card=json.loads(path.read_text());Q.validate_identity(ROOT,card)
    if card['id']!='D407_MINI_COUNT_HASH256_POOLED768_V042' or card['genes']!=256 or card['H_train']!=604 or card['feature_width']!=770 or card['query']!='A1':raise ValueError('exact minimum boundary')
    for x in card['source_pins']:
        if Q.sha(ROOT/x['path'])!=x['sha256']:raise ValueError('current source changed')
    directory=Q.owned(card['output'])
    if a.worker:return worker(card,a.deadline,directory)
    if directory.exists():raise ValueError('immutable unique output; no restart')
    directory.mkdir(parents=True);before=Q.stdlib_memory();Q.atomic_json(directory/'admission_memory.json',before)
    if before['available_bytes']<card['OS_available_floor_bytes']:
        Q.atomic_json(directory/'supervisor_terminal.json',dict(status='MINIMUM_STARTUP_RESOURCE_NOT_ADMITTED',memory=before,minimum_id=card['id'],real_fits=0,scientific_gain=None));return 2
    deadline=time.monotonic()+60
    result=Q.supervise([sys.executable,'-B','-m','work.research_hub_20261016.d407_minimum_runtime_v042','--card',a.card,'--sha',a.sha,'--worker','--deadline',str(deadline)],directory,deadline,card['private_bytes'],card['OS_available_floor_bytes'])
    Q.atomic_json(directory/'supervisor_terminal.json',dict(result,minimum_id=card['id'],input_scope='604trainH/348queryH/256genes/770features',real_fits=0,query_RNA_reads=0,scientific_gain=None))
    return 0 if result['status']=='CHILD_EXITED' and result['returncode']==0 else 2
if __name__=='__main__':raise SystemExit(main())
