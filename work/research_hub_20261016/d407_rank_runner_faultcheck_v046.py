"""Stdlib fault injection of exact AST-extracted wrapper functions, no models."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'work/research_hub_20261016/d407_rank_minimum_runner_v045.py'
OUT = ROOT/'work/d407_rank_runner_faultcheck_v046/run01'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def perform():
    OUT.mkdir(parents=True, exist_ok=False)
    clock = SimpleNamespace(value=10.)
    tree = ast.parse(SOURCE.read_text(encoding='utf-8-sig'))
    names = {'small_json','_pin','_query_path','_query_models','_read_ownership',
             'ownership_prepare','rollback_query','supervise_phase'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    require(len(nodes) == len(names), 'exact public helper inventory')
    def safe_path(relative):
        p = ROOT/relative
        require(p.resolve().is_relative_to(ROOT), 'path boundary')
        require(not any(q.is_symlink() for q in (p,*p.parents)), 'symlink boundary')
        return p
    def atomic_json(p, value):
        p.write_text(json.dumps(value,allow_nan=False),encoding='utf-8')
    R = SimpleNamespace(require=require,path=safe_path,
        read_json=lambda p:json.loads(p.read_text(encoding='utf-8')),
        finite_json=lambda v:json.dumps(v,allow_nan=False))
    Q = SimpleNamespace(GIB=1024**3,sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(),atomic_json=atomic_json)
    env = dict(ROOT=ROOT,R=R,Q=Q,Path=Path,json=json,re=re,os=os,sys=sys,
               MODULE='NO_MODEL_MODULE_EXECUTED',MODES=dict(C='C',G0='G0'),
               time=SimpleNamespace(monotonic=lambda:clock.value))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),env)
    checks = []
    for label, result, late in [('hardkill',dict(status='HARD_DEADLINE',returncode=-1),False),
                                ('badexit',dict(status='CHILD_EXITED',returncode=2),False),
                                ('latezero',dict(status='CHILD_EXITED',returncode=0),True),
                                ('success',dict(status='CHILD_EXITED',returncode=0),False)]:
        fold=OUT/label;fold.mkdir()
        for m in ('C','G0'):(fold/(m+'_query')).mkdir()
        ticket=fold/'C_query/worker_spec.json'
        spec=dict(phase='query',arm=dict(id='C'),case='A1',card_sha256='a'*64,
                  query_transaction=uuid.uuid4().hex,deadline=20.)
        atomic_json(ticket,spec)
        before={}
        unknown={}
        def supervisor(*args):
            owner=R.read_json(fold/'C_query/query_ownership.json')
            for m in ('C','G0'):
                d=fold/(m+'_query');array=d/'model_prediction.npy';array.write_bytes(b'PRESERVED_OPAQUE_PREDICTION')
                before[array]=array.read_bytes()
                tx=uuid.uuid4().hex;marker=d/('model_prediction.npy.'+tx+'.publication.json')
                atomic_json(marker,dict(transaction=tx,archive=str(array),receipt=str(marker),
                    partial=str(d/('model_prediction.npy.'+tx+'.partial')),status='QUALIFIED',published=True))
                atomic_json(d/'prediction_seal.json',dict(status='H_ONLY_SEALED',case='A1',arm=m,query_ownership=owner))
                foreign=d/('model_prediction.npy.'+uuid.uuid4().hex+'.publication.json')
                foreign.write_text('{"status":"QUALIFIED","transaction":"foreign"}',encoding='utf-8');unknown[foreign]=foreign.read_bytes()
            if late:clock.value=21.
            return result
        Q.supervise=supervisor;clock.value=10.
        failed=False
        try:env['supervise_phase'](ticket,spec,20.)
        except ValueError:failed=True
        require(failed == (label!='success'), 'terminal branch '+label)
        for m in ('C','G0'):
            d=fold/(m+'_query');seal=R.read_json(d/'prediction_seal.json')
            require(seal['status']==('INCOMPLETE' if failed else 'H_ONLY_SEALED'),'joint controllerseal '+label)
            owned=[R.read_json(p) for p in d.glob('*.publication.json') if 'receipt' in R.read_json(p)]
            require(len(owned)==1 and owned[0]['status']==('INCOMPLETE' if failed else 'QUALIFIED'),'builtin receipt '+label)
        require(all(p.read_bytes()==b for p,b in before.items()),'prediction bytes preserved')
        require(all(p.read_bytes()==b for p,b in unknown.items()),'foreign markers preserved')
        if label=='success':
            owner=R.read_json(fold/'C_query/query_ownership.json')
            env['rollback_query'](owner,RuntimeError('G0-only failure'),('G0',))
            require(R.read_json(fold/'C_query/prediction_seal.json')['status']=='H_ONLY_SEALED','C retained on G0-only failure')
            require(R.read_json(fold/'G0_query/prediction_seal.json')['status']=='INCOMPLETE','G0 alone revoked')
        checks.append(label+'_joint_owned_rollback_and_unknown_preservation')
    oversized=OUT/'oversized.json'
    try:env['small_json'](oversized,dict(payload='x'*(2*1024**2)))
    except ValueError:pass
    else:raise AssertionError('original2MiB pregate not enforced')
    require(not oversized.exists(),'rejected oversized metadata not written')
    checks.append('original2MiB_pregate')
    cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='CallerBudget')
    class BaseBudget:
        def __init__(self,seconds=240.,reserve=30.):
            self.deadline=clock.value+seconds;self.learning_deadline=self.deadline-reserve
    env.update(M=SimpleNamespace(Budget=BaseBudget),spec=dict(deadline=20.))
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(SOURCE),'exec'),env)
    clock.value=19.;b=env['CallerBudget'](30.,0.)
    require(b.deadline==20. and b.learning_deadline==20.,'reload-origin clock cannot extend caller deadline')
    checks.append('actual_nested_CallerBudget_absolute_clamp')
    report=dict(status='PASS',runner_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),checks=checks,
        scope='EXACT_AST_EXTRACTED_HELPERS_WITH_FAKE_SUPERVISOR_AND_CLOCK',model_imports=0,
        actual_data_reads=0,scientific_numerics=0,limitations='No full worker/model import or OS hardkill exercised; supervisor statuses injected. Frozen model resource remains separate.')
    (OUT/'receipt.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    print(json.dumps(perform()))
