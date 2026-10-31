"""One admitted fixed-H native-head fit; no H update or held score."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q


def main():
    started=time.monotonic()
    p=argparse.ArgumentParser()
    p.add_argument('--card',required=True);p.add_argument('--sha',required=True)
    p.add_argument('--worker',action='store_true');p.add_argument('--deadline',type=float)
    args=p.parse_args();cardpath=Q.owned(args.card)
    if Q.sha(cardpath)!=args.sha:raise ValueError('head admission changed')
    card=json.loads(cardpath.read_text(encoding='utf-8'))
    if card['status']!='ROOT_FROZEN' or card['wrapper_sha256']!=Q.sha(__file__):raise ValueError('head source/admission not frozen')
    Q.checked_sources(card['current_source_hashes'])
    directory=Q.owned(card['output_directory'])
    if not args.worker:
        if directory.exists():raise ValueError('immutable new head output required')
        directory.mkdir(parents=True);monitor=directory/'monitor';monitor.mkdir()
        deadline=started+120
        command=[sys.executable,str(Path(__file__)),'--card',str(cardpath),'--sha',args.sha,'--worker','--deadline',str(deadline)]
        result=Q.supervise(command,monitor,deadline,3*Q.GIB,2*Q.GIB)
        Q.atomic_json(directory/'supervisor_terminal.json',result)
        return 0 if result['status']=='CHILD_EXITED' and result['returncode']==0 else 1
    if args.deadline is None or not started<args.deadline<=started+120:raise ValueError('owned head deadline required')
    import torch
    from work.research_hub_20261016 import d405_countfield_whole_v040 as C
    from work.research_hub_20261016.d406_fit_control_v041 import FitControl
    torch.set_num_threads(1)
    peaks={'private_bytes':0,'RSS_bytes':0,'OS_peak_commit_bytes':0}
    def sample():
        value=Q.stdlib_memory()
        for k in peaks:peaks[k]=max(peaks[k],value[k])
        return value
    ctl=FitControl(deadline=args.deadline,memory_limit_bytes=3*Q.GIB,min_available_bytes=2*Q.GIB,memory_sample=sample)
    try:
        old=Q.owned(card['producer_directory'])
        payload=Q.load_private(old,card['fitting_artifact'])
        if payload['source_hashes']!=card['input_producer_source_hashes']:raise ValueError('fitting producer differs')
        fields=Q.core_fields(payload);panel=tuple(payload['panel'])
        bundle=Q.load_private(old,card['teacher_artifact'])
        spec=C.CountFieldSpec(**card['count_spec'])
        bundle=C.validate_teacher_bundle(bundle,fields,panel,spec)
        if bundle['bundle_identity']!=card['teacher_bundle_identity']:raise ValueError('frozen teacher identity differs')
        weights=C.source_weights(fields)[1]
        rows=sum(len(f.h.ids) for f in fields);entries=sum(int(f.mask.sum()) for f in fields)
        if (rows,len(panel),entries)!=(952,13538,12820486):raise ValueError('complete native endpoint changed')
        coefficients,certificate=C.refit_native(fields,bundle['theta'],spec,bundle['trees'],weights,control=ctl)
        ctl.check('complete_head')
        artifact=Q.save_new(directory/'conditional_head.pt',{'cN':coefficients,'certificate':certificate,'teacher_bundle_identity':bundle['bundle_identity']})
        result={'status':'CONDITIONAL_HEAD_COMPLETED','certificate':certificate,'artifact':artifact,
                'seconds':time.monotonic()-started,'peaks':peaks,'final_memory':sample(),
                'source_hashes':card['current_source_hashes'],'teacher_bundle_identity':bundle['bundle_identity'],
                'teacher_H_status':'OPTIMIZATION_INCOMPLETE','head_fits':1,'H_updates':0,
                'RNA_scope':'A1/B1/D1 fitting-only','held_scores':0,'ranking':'NONE',
                'scientific_goals':'BOTH_ACTIVE_UNPROVEN'}
        Q.atomic_json(directory/'result.json',result,args.deadline);return 0
    except BaseException as exc:
        Q.atomic_json(directory/'failure.json',{'status':getattr(exc,'terminal','FAILED_EXECUTION'),'error':repr(exc),'phase':ctl.last_phase,'seconds':time.monotonic()-started,'peaks':peaks,'held_scores':0})
        return 1


if __name__=='__main__':raise SystemExit(main())
