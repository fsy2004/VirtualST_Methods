"""One NEW four-arm native PSD comparison; cached H only, prospective source lease."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,gc,json,os,platform,signal,subprocess,sys,time,zipfile
import numpy as np
from fusion_native_io_v001 import RealInputs,HeldGate,canonical,digest,pin_file,write_json,scoped,select_panel
from run_fusion_native_v001 import Events,save_npz,manifest,make_atomic,raw_mse,comparison,output_pin

ARMS=('softplus_direct','psd_direct_profile','psd_reference_profile','psd_reference_bp')
FIT=('A1','B1','C1','D1');HELD=('E1','F1','G2','H1')


def check_card(card):
    if card.get('schema')!='virtualst.native_psd.card.v001' or card.get('card_id')!=digest({k:v for k,v in card.items() if k!='card_id'}):raise ValueError('NEW PSD card identity')
    if tuple(card['arm_ids'])!=ARMS or tuple(card['fit_case_ids'])!=FIT or tuple(card['held_case_ids'])!=HELD:raise ValueError('Four-arm finite cases')
    if [v['case_id'] for v in card['cases']]!=list(FIT+HELD) or len({v['patient_id'] for v in card['cases']})!=8:raise ValueError('Declared eight patient groups')
    if card['source_digest']!=digest(sorted(card['source_pins'],key=lambda p:p['path'])):raise ValueError('Frozen PSD source closure')
    if any(len(card['controls'][arm])!=2 for arm in ARMS):raise ValueError('Two controls per arm')
    if card['support_policy']!={'fit':16,'held':32}:raise ValueError('Frozen sampled supports')


def admit(root,card_path,release_path):
    card=json.loads(scoped(root,card_path).read_text(encoding='utf-8'));check_card(card)
    release=json.loads(scoped(root,release_path).read_text(encoding='utf-8'))
    if release!=dict(schema='virtualst.native_psd.owner_release.v001',card_id=card['card_id'],source_digest=card['source_digest'],authority='D234',allowed_stage='one_finite_actual_micro',invocations=1):raise ValueError('One NEW finite PSD release required')
    for p in card['source_pins']:
        if pin_file(scoped(root,p['path']),p['path'])!=p:raise ValueError('PSD source changed: '+p['path'])
    return card,release


def cached_feature(inputs,case,plan,output,events,card):
    data=inputs.read(case,'features',card['limits']['max_feature_file_bytes'])
    path=output/'features'/(case+'.npz')
    with path.open('xb') as f:f.write(data)
    with zipfile.ZipFile(path) as z:
        if len(z.infolist())>16 or sum(i.file_size for i in z.infolist())>card['limits']['max_feature_expanded_bytes']:raise ValueError('Bounded pure-H NPZ required')
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'h','row','col','weight','n_supports','support_ids','metadata_json'}:raise ValueError('Exact cached H array contract')
        meta=json.loads(str(z['metadata_json'].item()));values={k:z[k].copy() for k in ('h','row','col','weight')}
        values.update(n_supports=int(z['n_supports']),support_ids=tuple(z['support_ids'].tolist()))
    h=values['h'];row=values['row'];col=values['col'];w=values['weight']
    if h.ndim!=2 or h.shape[1]!=card['feature_width'] or h.dtype!=np.float64 or not np.isfinite(h).all():raise ValueError('Finite declared H basis')
    if meta['case_id']!=case or meta['patient_id']!=inputs.cases[case]['patient_id'] or meta['feature_basis_identity']!=card['feature_basis_identity']:raise ValueError('Cached H identity')
    if meta.get('contract')!=card['feature_contract'] or meta.get('image_pin')!=inputs.cases[case]['image'] or meta.get('selection_pin')!=inputs.cases[case]['selection']:raise ValueError('Cached H recipe/source pins')
    if values['support_ids']!=tuple(plan['support_ids']) or values['n_supports']!=len(plan['support_ids']):raise ValueError('Cached support order')
    if row.dtype!=np.int64 or col.dtype!=np.int64 or row.shape!=col.shape or w.shape!=row.shape or not np.isfinite(w).all() or np.any(w<0):raise ValueError('Cached fixed COO')
    if np.any(row<0) or np.any(row>=values['n_supports']) or np.any(col<0) or np.any(col>=len(h)) or np.any(np.bincount(row,weights=w,minlength=values['n_supports'])<=0):raise ValueError('Cached nonempty support geometry')
    pin=output_pin(output,path)
    events.append(dict(event='CACHED_H_FEATURE_READY',case_id=case,pin=pin,atom_count=len(h),width=h.shape[1],bytes=len(data)))
    return dict(values,case_id=case,patient_id=inputs.cases[case]['patient_id'],identity=pin['sha256'],file=pin,basis_identity=card['feature_basis_identity'])


def execute(root,card,release,*,mode='actual'):
    import torch,psutil
    from virtualst.fused_native_v001.training import Control as OldControl,fit_model as old_fit
    from virtualst.fused_native_v001.persistence import save_h_only as old_save,load_h_only as old_load
    from virtualst.native_psd_v001.training import PSDControl,fit_model as psd_fit
    from virtualst.native_psd_v001.persistence import save_h_only as psd_save,load_h_only as psd_load
    root=Path(root).resolve();output=scoped(root,card['output_relative']);output.mkdir(parents=True,exist_ok=False)
    began=time.monotonic();rss_peak=0
    for leaf in ('features','models','predictions','truth','scores','fit_runs'):(output/leaf).mkdir()
    write_json(output/'card.json',card);write_json(output/'owner_release.json',release)
    write_json(output/'lease.json',dict(card_id=card['card_id'],pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),reservation='EXCLUSIVE_ONE_INVOCATION'))
    events=Events(output/'events.jsonl',began)
    def budget():
        nonlocal rss_peak
        rss_peak=max(rss_peak,psutil.Process().memory_info().rss)
        if time.monotonic()-began>card['limits']['wall_seconds']-5:raise RuntimeError('TOTAL_TIME_LIMIT')
        if rss_peak>card['limits']['RSS_bytes']:raise RuntimeError('PROCESS_RSS_LIMIT')
    try:
        if mode=='actual' and (platform.python_version()!='3.12.5' or str(torch.__version__)!='2.6.0+cu124'):raise ValueError('Exact actual runtime')
        inputs=RealInputs(root,card,ledger=events);plans={c:inputs.selection(c) for c in FIT+HELD}
        if plans!=card['support_plans']:raise ValueError('Frozen support metadata differs')
        write_json(output/'support_plan.json',dict(cases=[plans[c] for c in FIT+HELD]))
        features={}
        for case in FIT+HELD:
            f=cached_feature(inputs,case,plans[case],output,events,card)
            features[case]=dict(f,tensor=torch.tensor(f['h'],dtype=torch.float64),row=torch.tensor(f['row'],dtype=torch.int64),col=torch.tensor(f['col'],dtype=torch.int64),weight=torch.tensor(f['weight'],dtype=torch.float64));budget()
        raw={c:inputs.counts(c,plans[c]) for c in FIT}
        panels={};reports=[];selection={};models={}
        def panel_for(train):
            key=tuple(train)
            if key not in panels:panels[key]=select_panel([raw[c] for c in key],training_ids=key,size=card['panel']['size'])
            return panels[key]
        def one(arm,index,held,train,genes,panel):
            budget();fit_id=arm+'__c'+str(index)+'__'+(held or 'final')
            engine='softplus_adam' if arm=='softplus_direct' else 'psd_factor_bp' if arm.endswith('_bp') else 'psd_profile'
            events.append(dict(event='FIT_STARTED',fit_id=fit_id,arm_id=arm,engine=engine,control_index=index,held_case_id=held,train_case_ids=list(train),panel_identity=panel['identity']))
            cases=[make_atomic(features[c],raw[c],genes) for c in train];start=time.monotonic()
            kwargs=dict(card['model']);kwargs['dtype']=torch.float64
            if engine=='softplus_adam':
                fit=old_fit(cases,genes,OldControl(**card['controls'][arm][index]),model_kwargs=kwargs,max_steps=card['fit']['max_steps'],seconds=card['fit']['seconds']-2.,lr=card['fit']['lr'],seed=card['seed'])
            else:
                kwargs=dict(card['psd_model']);kwargs['dtype']=torch.float64
                settings=dict(card['psd_fit']);settings.update(seconds=card['fit']['seconds']-2.,max_steps=card['fit']['max_steps'],lr=card['fit']['lr'],seed=card['seed'])
                fit=psd_fit(cases,genes,PSDControl(**card['controls'][arm][index]),solver='factor_bp' if arm.endswith('_bp') else 'profile',reference_enabled=arm!='psd_direct_profile',model_kwargs=kwargs,**settings)
            report=fit.report
            wrapper=dict(fit_id=fit_id,card_id=card['card_id'],arm_id=arm,engine=engine,control_index=index,held_case_id=held,train_case_ids=list(train),panel_identity=panel['identity'],report=report)
            relative='fit_runs/'+fit_id+'.json';write_json(output/relative,wrapper);reports.append(wrapper)
            events.append(dict(event='FIT_RETURNED',fit_id=fit_id,arm_id=arm,engine=engine,report_path=relative,status=report['status'],wrapper_seconds=time.monotonic()-start))
            if not report.get('latest_finite_state') or any(s in str(report['status']).lower() for s in ('exception','nonfinite','failed')):raise ValueError('No valid fitted state: '+fit_id)
            budget();return fit,relative
        for arm in ARMS:
            folds=[];risks=[]
            for index in range(2):
                scores=[]
                for held in FIT:
                    train=tuple(c for c in FIT if c!=held);genes,panel=panel_for(train);fit,path=one(arm,index,held,train,genes,panel)
                    query=make_atomic(features[held],None,genes)
                    with torch.no_grad():pred=fit.model.predict_mean(query,fit.bank,reference_enabled=arm not in ('softplus_direct','psd_direct_profile')).detach().cpu().numpy()
                    score=raw_mse(pred,raw[held],genes)['mse'];scores.append(score)
                    folds.append(dict(control_index=index,held_case_id=held,train_case_ids=list(train),panel=panel,raw_mse=score,fit_report_path=path));del fit;gc.collect();budget()
                risks.append(float(np.mean(scores)))
            selected=min(range(2),key=lambda i:(risks[i],i));selection[arm]=dict(selected_index=selected,candidate_risks=risks,selected_control=card['controls'][arm][selected],folds=folds)
        genes,panel=panel_for(FIT);write_json(output/'panel.json',panel)
        for arm in ARMS:
            fit,path=one(arm,selection[arm]['selected_index'],None,FIT,genes,panel)
            save=old_save if arm=='softplus_direct' else psd_save
            save(fit.model,fit.bank,output/'models'/arm,ancestry=dict(card_id=card['card_id'],arm_id=arm,panel_identity=panel['identity'],source_digest=card['source_digest'],selected_control_index=selection[arm]['selected_index'],feature_contract=card['feature_contract'],backbone_adapted=False))
            models[arm]=manifest(output,output/'models'/arm);selection[arm]['final_fit_report']=path;del fit;gc.collect();budget()
        write_json(output/'selection.json',selection);prediction_paths={}
        for arm in ARMS:
            load=old_load if arm=='softplus_direct' else psd_load;model,bank,_=load(output/'models'/arm,device='cpu')
            events.append(dict(event='DEPLOYMENT_MODEL_RELOADED',arm_id=arm,model_identity=models[arm]['identity']))
            for case in HELD:
                query=make_atomic(features[case],None,genes)
                with torch.no_grad():mean=model.predict_mean(query,bank,reference_enabled=arm not in ('softplus_direct','psd_direct_profile')).detach().cpu().numpy().astype(np.float64,copy=False)
                if not np.isfinite(mean).all() or np.any(mean<0):raise ValueError('Finite nonnegative deployed native mean')
                meta=dict(schema='virtualst.native_psd.prediction.v001',card_id=card['card_id'],arm_id=arm,case_id=case,model_identity=models[arm]['identity'],panel_identity=panel['identity'],feature_identity=features[case]['identity'],units='expected_observed_native_count',backbone_adapted=False)
                path=output/'predictions'/(arm+'__'+case+'.npz');save_npz(path,mean=mean,support_ids=np.asarray(query.support_ids,dtype=np.str_),gene_ids=np.asarray(genes,dtype=np.str_),metadata_json=np.asarray(canonical(meta).decode(),dtype=np.str_));prediction_paths[(arm,case)]=path
                events.append(dict(event='PREDICTION_SAVED',arm_id=arm,case_id=case,pin=output_pin(output,path)));budget()
            del model,bank;gc.collect()
        gate=HeldGate(card_id=card['card_id'],expected_keys={(a,c) for a in ARMS for c in HELD},predictions=prediction_paths,output=output)
        events.append(dict(event='PREDICTION_SEALED',seal_identity=gate.seal['identity']));mse={c:{} for c in HELD}
        for case in HELD:
            truth=inputs.counts(case,plans[case],genes=genes,gate=gate)
            meta=dict(schema='virtualst.native_psd.truth.v001',card_id=card['card_id'],case_id=case,source_key=inputs.cases[case]['source_key'],input_counts_sha256=inputs.cases[case]['counts']['sha256'],seal_identity=gate.seal['identity'])
            path=output/'truth'/(case+'.npz');save_npz(path,counts=truth.counts,observed=truth.observed,support_ids=np.asarray(truth.support_ids,dtype=np.str_),gene_ids=np.asarray(genes,dtype=np.str_),metadata_json=np.asarray(canonical(meta).decode(),dtype=np.str_));events.append(dict(event='HELD_TRUTH_SAVED',case_id=case,pin=output_pin(output,path)))
            for arm in ARMS:
                with np.load(prediction_paths[(arm,case)],allow_pickle=False) as p:score=raw_mse(p['mean'],truth,genes)
                mse[case][arm]=score['mse'];write_json(output/'scores'/(arm+'__'+case+'.json'),dict(card_id=card['card_id'],arm_id=arm,case_id=case,**score))
            budget()
        counts={}
        counter_names=('model_constructions','bank_constructions','posterior_count','optimizer_attempts','optimizer_executed','optimizer_committed','head_solve_calls','head_attempted_iterations','head_spectral_proposals','head_committed_iterations','head_restarts','outer_attempts','outer_accepted','reference_cache_builds','moment_compilations','adapter_forwards')
        for arm in ARMS:
            selected_reports=[w['report'] for w in reports if w['arm_id']==arm]
            counts[arm]={name:sum(r[name] for r in selected_reports) if all(name in r for r in selected_reports) else None for name in counter_names}
        summary=dict(fit_started=len(reports),fit_returned=len(reports),selected_states=4,deployment_model_reloads=4,panel_constructions=len(panels),fitting_original_count_reads=4,held_original_count_reads=4,by_arm=counts,scientific_fit_calls=len(reports) if mode=='actual' else 0,missing_counters='null means unavailable, never inferred as zero')
        write_json(output/'fitting_summary.json',summary)
        aggregate=dict(card_id=card['card_id'],per_case=[dict(case_id=c,mse=mse[c]) for c in HELD],primary=comparison(HELD,mse,'psd_reference_profile','softplus_direct',primary=True),comparisons=dict(psd_direct_vs_softplus=comparison(HELD,mse,'psd_direct_profile','softplus_direct'),reference_vs_psd_direct=comparison(HELD,mse,'psd_reference_profile','psd_direct_profile'),profile_vs_factor_bp=comparison(HELD,mse,'psd_reference_profile','psd_reference_bp')),scope=card['scientific_scope'])
        write_json(output/'aggregate.json',aggregate)
        runtime=dict(card_id=card['card_id'],elapsed_seconds=time.monotonic()-began,own_RSS_peak_bytes=rss_peak,cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if mode=='actual' else 0,new_base_model_constructions=0,new_image_decodes=0,pure_H_cache_parent=card.get('cache_parent'),python=platform.python_version(),torch=str(torch.__version__))
        write_json(output/'runtime.json',runtime)
        result=dict(schema='virtualst.native_psd.result.v001',status='COMPLETE',mode=mode,card_id=card['card_id'],source_digest=card['source_digest'],panel_identity=panel['identity'],models=models,features={c:dict(pin=features[c]['file'],feature_identity=features[c]['identity']) for c in features},aggregate=aggregate,fitting_summary=summary,runtime=runtime)
        write_json(output/'finalresult.json',result);events.append(dict(event='RESULT_SAVED',status='COMPLETE'));return output,result
    except BaseException as error:
        write_json(output/'failure.json',dict(card_id=card['card_id'],status='FAILED_OR_CAPPED',error_type=type(error).__name__,message=str(error),elapsed_seconds=time.monotonic()-began));raise
    finally:events.close()


def supervise(root,card_path,release_path):
    began=time.monotonic()
    import psutil
    root=Path(root).resolve();card,release=admit(root,card_path,release_path);output=scoped(root,card['output_relative']);job=output.parent
    if output.exists():raise ValueError('Exclusive NEW output already exists')
    job.mkdir(parents=True,exist_ok=True);write_json(job/'invocation.json',dict(card_id=card['card_id'],authority='D234',reservation='ONE_ACTUAL_INVOCATION'))
    env=dict(os.environ,PYTHONPATH=str(root/'src'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED=str(card['seed']))
    command=[sys.executable,'-B',str(Path(__file__).resolve()),'run','--root',str(root),'--card',card_path,'--release',release_path];own=psutil.Process();peak=own.memory_info().rss;wall=rss=False
    with (job/'controller_stdout.txt').open('xb') as out,(job/'controller_stderr.txt').open('xb') as err:
        child=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
        write_json(job/'launch.json',dict(card_id=card['card_id'],supervisor_pid=os.getpid(),child_pid=child.pid,command=command))
        while child.poll() is None:
            try:
                p=psutil.Process(child.pid);peak=max(peak,own.memory_info().rss+sum(v.memory_info().rss for v in [p]+p.children(recursive=True) if v.is_running()))
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            wall=time.monotonic()-began>card['limits']['wall_seconds'];rss=peak>card['limits']['RSS_bytes']
            if wall or rss:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
                break
            time.sleep(.5)
        code=child.wait()
    gpu=False
    if (output/'runtime.json').exists():gpu=json.loads((output/'runtime.json').read_text())['cuda_peak_allocated_bytes']>card['limits']['GPU_bytes']
    receipt=dict(schema='virtualst.native_psd.supervisor.v001',card_id=card['card_id'],status='PASS' if code==0 and not(wall or rss or gpu) else 'FAIL',exit_code=code,wall_cap_exceeded=wall,RSS_cap_exceeded=rss,GPU_cap_exceeded=gpu,process_tree_RSS_peak_bytes=peak,elapsed_seconds=time.monotonic()-began)
    write_json(output/'supervisor_result.json' if output.is_dir() else job/'supervisor_failure.json',receipt);print(json.dumps(receipt),flush=True);return 0 if receipt['status']=='PASS' else 1


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','supervise'));p.add_argument('--root',required=True);p.add_argument('--card',required=True);p.add_argument('--release',required=True);a=p.parse_args()
    root=Path(a.root).resolve()
    if a.action=='supervise':return supervise(root,a.card,a.release)
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    card,release=admit(root,a.card,a.release);execute(root,card,release,mode='actual');return 0


if __name__=='__main__':raise SystemExit(main())
