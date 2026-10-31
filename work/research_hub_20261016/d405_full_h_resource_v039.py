"""Explicit full-size F H-only resource probe; no RNA or optimizer step.

Largest existing three-source image training universe is A1/B1/D1,952 nodes.
The scalar adjoint below is artificial and is NEVER a prediction score/MSE.
"""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import argparse
from types import SimpleNamespace
import psutil
import torch
from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
from work.research_hub_20261016.d405_full_h_v039 import (
    FullHConfig,FullHEncoder,FullWalshPredictor,full_field_from_recovery)
from work.research_hub_20261016.d405_overlap_model_v039 import OverlapConfig

ROOT=Path(__file__).resolve().parents[2];FOLDER=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--outputs',type=int,choices=(128,13538),default=128)
parser.add_argument('--attempt',type=int,default=1)
args=parser.parse_args();OUTPUTS=args.outputs
if not 1<=args.attempt<=99:raise ValueError('explicit bounded fresh attempt')
stem='d405_full_h_resource_v039_result' if OUTPUTS==128 else 'd405_full_h_resource_fullpanel_v039_result'
TARGET=FOLDER/(stem+('' if args.attempt==1 else '_attempt'+str(args.attempt).zfill(2))+'.json')
if TARGET.exists():raise RuntimeError('immutable completed probe path exists; do not overwrite/restart')
start=time.monotonic();deadline=start+240
result=dict(schema='d405.full_h_resource.v039',pid=os.getpid(),
    scope='actual F image-prefix numerical/resource probe, artificial scalar adjoint; no RNA/no optimizer/no scientific score',
    cases=['A1','B1','D1'],expected_nodes=952,output_gene_count=OUTPUTS,H_held_arrays_read=False,
    RNA_read=False,optimizer_steps=0,phases=[],status='STARTED',source_pins={})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save():
    result['elapsed_seconds']=time.monotonic()-start
    result['host_process_memory']=dict(psutil.Process().memory_info()._asdict())
    TARGET.write_text(json.dumps(result,indent=2)+'\n')
def phase(name):
    memory=psutil.Process().memory_info()
    result['phases'].append(dict(name=name,seconds=time.monotonic()-start,rss_bytes=memory.rss,
        peak_rss_bytes=getattr(memory,'peak_wset',memory.rss),host_available_bytes=psutil.virtual_memory().available))
    save();print(json.dumps(dict(pid=os.getpid(),phase=name,seconds=time.monotonic()-start)),flush=True)
def checked_reader(reader):
    def read(a,b):
        if time.monotonic()>deadline:raise TimeoutError('240s actual full-input resource deadline')
        return reader(a,b)
    return read
try:
    torch.set_num_threads(2)
    if not torch.cuda.is_available():raise RuntimeError('explicit CUDA0 resource target unavailable')
    free,total=torch.cuda.mem_get_info(0);available=psutil.virtual_memory().available
    result['preflight']=dict(gpu_free_bytes=free,gpu_total_bytes=total,host_available_bytes=available,
                             unit_batch=4,checkpoint_tail=True,gpu_allocator_fraction=.6,deadline_seconds=240)
    if free<4*1024**3 or available<5*1024**3:raise RuntimeError('bounded preflight not admitted; complete input unchanged')
    torch.cuda.set_per_process_memory_fraction(.6,0);torch.cuda.reset_peak_memory_stats(0)
    for n in ('d405_full_h_v039.py','d405_full_h_fit_v039.py','d405_overlap_model_v039.py'):
        result['source_pins'][n]=sha(FOLDER/n)
    phase('preflight_admitted')
    r=FOLDER/'d405_full_information_recovery_v039.json';a=FOLDER/'d405_fitting_payload_v039.json'
    args=dict(repository_root=ROOT,recovery_path=str(r.relative_to(ROOT)),expected_recovery_sha256=sha(r),
        F_audit_path=str(a.relative_to(ROOT)),expected_F_audit_sha256=sha(a),
        target_manifest='work/research_hub_20261016/energy_ownfit_local_qualification_v002/run01/ownfit/image_bank/bank.json')
    fields=[]
    for case in result['cases']:
        h=full_field_from_recovery(**args,case_id=case)
        h.provider.read_rows=checked_reader(h.provider.read_rows)
        fields.append(SimpleNamespace(h=h,source_id='HER2ST_2021_'+case[0]))
    result['nodes']={t.h.field_id:len(t.h.support_ids) for t in fields}
    if sum(result['nodes'].values())!=952:raise RuntimeError('full training universe differs')
    phase('actual_F_fields_bound_no_token_values_yet')
    original,origin,read=load_original14();result['original14_read']=read
    torch.manual_seed(405039)
    front=FullHEncoder(FullHConfig(representation=8,unit_batch=4,checkpoint_tail=True,device='cuda:0'),original,origin)
    phase('original14_verified')
    front.fit_normalization(fields)
    result['F_token_numeric_decode']=True
    result['normalizer_sources']=[t.source_id for t in fields]
    phase('full_initial_H_only_normalization_done')
    model=FullWalshPredictor(OverlapConfig(programmes=3,representation=8,free_flat=True),
        tuple(f'RUNTIME_ONLY_G{i}' for i in range(OUTPUTS)),tuple(f'RUNTIME_ONLY_G{i}' for i in range(8)),front)
    with torch.no_grad():
        model.U.normal_(0,.02);model.W.normal_(0,.02)
        model.flat_auxiliary.normal_(0,.01);model.flat_lograte.normal_(0,.01)
        model.project_()
    parameter_signature=tuple((n,p._version) for n,p in model.named_parameters())
    adj=torch.linspace(-.3,.3,OUTPUTS,dtype=torch.float64)
    score=torch.zeros((),dtype=torch.float64);shapes={}
    for field in fields:
        prediction=model(field.h)
        if not bool(torch.isfinite(prediction).all()):raise FloatingPointError('nonfinite actual F full-H forward')
        shapes[field.h.field_id]=list(prediction.shape)
        score=score+(prediction*adj).mean()/len(fields)
    result['prediction_shapes_only']=shapes
    phase('full_three_source_'+str(OUTPUTS)+'_output_forward_done')
    parameters=[p for p in model.parameters() if p.requires_grad]
    gradients=torch.autograd.grad(score,parameters,allow_unused=True)
    if any(g is not None and not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('nonfinite full image gradient')
    if parameter_signature!=tuple((n,p._version) for n,p in model.named_parameters()):raise RuntimeError('parameter changed despite no optimizer')
    result['gradient_norm']=sum(float(g.double().square().sum()) for g in gradients if g is not None)**.5
    result['all_gradients_finite']=True;result['parameters_unchanged']=True
    phase('full_original14_checkpoint_backward_done')
    for n,h in result['source_pins'].items():
        if sha(FOLDER/n)!=h:raise RuntimeError('source changed during probe')
    if time.monotonic()>deadline:raise TimeoutError('completed after bounded resource deadline')
    result['frontend_work']=front.work
    result['status']='PASS_FULL_H_RESOURCE_SCOPE_ONLY_NO_SCIENTIFIC_FIT'
except BaseException as exc:
    result['status']='FAILED_OR_UNADMITTED_COMPLETE_INPUT_UNCHANGED'
    result['error']=repr(exc);result['traceback']=traceback.format_exc()
finally:
    if torch.cuda.is_available():
        torch.cuda.synchronize(0)
        result['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated(0)
        result['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved(0)
    save();print(json.dumps({k:v for k,v in result.items() if k not in ('host_process_memory','traceback')},indent=2),flush=True)
if result['status']!='PASS_FULL_H_RESOURCE_SCOPE_ONLY_NO_SCIENTIFIC_FIT':raise SystemExit(1)
