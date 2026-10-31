"""One existing A1 image-only native support; CPU frozen ORIGINAL14, no RNA."""
import os,sys,json,time,hashlib
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q

def main():
    out=ROOT/'work/research_hub_20261016/d407_full_h_probe02_v043d'
    if len(sys.argv)==1:
        if out.exists():raise ValueError('one exclusive probe only')
        out.mkdir();end=time.monotonic()+120
        result=Q.supervise([sys.executable,'-B',str(Path(__file__).resolve()),'--worker'],out,end,3*Q.GIB,2*Q.GIB)
        Q.atomic_json(out/'supervisor_terminal.json',result);print(json.dumps(result));return int(result.get('returncode') or (result['status']!='CHILD_EXITED'))
    start=time.monotonic()
    def check():
        m=Q.stdlib_memory()
        if m['available_bytes']<2*Q.GIB or m['private_bytes']>3*Q.GIB:raise MemoryError('OS2GiB/private3GiB reserve')
        return m
    try:
        before=check()
        import torch,numpy as np
        torch.set_num_threads(1);check()
        from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
        from src.virtualst.native_image_learning.pretrained_tail import OriginalKaikoTail,tail_state_identity
        from work.research_hub_20261016.d405_full_h_v039 import full_field_from_recovery,file_hash
        state,origin,ancestry=load_original14();check()
        model=OriginalKaikoTail(attention_backend='manual');model.initialize_original(state,origin);model.eval();model.requires_grad_(False);del state
        before_sha=tail_state_identity(dict(model.named_parameters()))
        with np.load(ROOT/'work/research_hub_20261016/d407_minimum_local_v042/input02_roi6/fold_input.npz',allow_pickle=False) as z:
            selected=str(z['A1_ids'][0])
        recovery='work/research_hub_20261016/d405_full_information_recovery_v039.json';audit='work/research_hub_20261016/d405_fitting_payload_v039.json'
        field=full_field_from_recovery(repository_root=ROOT,recovery_path=recovery,expected_recovery_sha256=file_hash(ROOT/recovery),F_audit_path=audit,expected_F_audit_sha256=file_hash(ROOT/audit),case_id='A1',target_manifest='work/research_hub_20261016/energy_ownfit_local_qualification_v002/run01/ownfit/image_bank/bank.json')
        index=field.support_ids.index(selected);batch=field.provider.read_rows(index,index+1);check();shapes={}
        with torch.inference_mode():
            for role in ('local','context'):
                late=model(batch[role]);assert late.shape==(1,197,768) and torch.isfinite(late).all();shapes[role]=dict(shape=list(late.shape),dtype=str(late.dtype),spatial_patches=196,CLS=1);check();del late
        after_sha=tail_state_identity(dict(model.named_parameters()));assert after_sha==before_sha
        result=dict(status='ACTUAL_ONE_SUPPORT_FULL_H_CPU_FORWARD_PASS',case='A1',selected_from='Frozen H-only ROI IDs',rows=1,roles=shapes,original14_state_sha256=before_sha,parameters_unchanged=True,original_ancestry=ancestry,device='cpu',autograd=False,counts_read=False,scientific_fits=0,query_targets_read=False,seconds=time.monotonic()-start,before=before,after=check(),scope='Actual existing input/ORIGINAL14 CPU inference feasibility only; no scientific benefit/full minimum admission')
        Q.atomic_json(out/'result.json',result);return 0
    except BaseException as exc:
        Q.atomic_json(out/'result.json',dict(status='RESOURCE_NOT_ADMITTED' if isinstance(exc,MemoryError) else 'FAILED_EXECUTION',error=repr(exc),scientific_fits=0,counts_read=False,seconds=time.monotonic()-start));return 2

if __name__=='__main__':raise SystemExit(main())
