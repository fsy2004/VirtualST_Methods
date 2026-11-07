"""Same native amount/composition operation with preconditioned Fisher solver."""
import os,sys,json,time,argparse
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from tools.research_hub_20261016 import molecular_state_real_v047 as common
load=common.load;write=common.write;sha=common.sha;verify=common.verify

def run(card_path):
 import numpy as np,psutil,torch
 torch.set_num_threads(1)
 from virtualst.molecular_image_state.tissue_measure import TokenBank
 from virtualst.molecular_image_state.amount_composition import AmountConfig as MeasureConfig,AmountPredictor as MeasurePredictor
 from virtualst.molecular_image_state.amount_fisher import AmountFisherLearner as MeasureLearner
 card=load(card_path);out=ROOT/card['output'];out.mkdir(parents=True,exist_ok=False);start=time.monotonic();phases=[];seals=[];fits=0;peak=0;process=psutil.Process()
 def memory():
  nonlocal peak
  info=process.memory_info();private=getattr(info,'private',info.rss);peak=max(peak,private)
  if private>3*1024**3 or psutil.virtual_memory().available<2*1024**3:raise RuntimeError('local resource boundary')
 for p in card['sources']:verify(p)
 for p in card['bank_files']:verify(p)
 meta=load(verify(card['bank']));bp=(ROOT/card['bank']['path']).parent
 bank=TokenBank(np.load(bp/meta['tokens']['file'],mmap_mode='r',allow_pickle=False),np.load(bp/meta['weights']['file'],mmap_mode='r',allow_pickle=False),meta['cases'],meta['ids'])
 for case in card['cases']:
  for p in card['references'][case].values():verify(p)
 try:
  for case in card['cases']:
   fold=card['folds'][case];packet=np.load(verify(fold['packet']),allow_pickle=False);assert packet['panel'].tolist()==card['panel']
   assert set(k for k in packet.files if k.endswith('_y') or k.endswith('_mask'))=={c+s for c in fold['train'] for s in ('_y','_mask')}
   fields=[]
   for patient in fold['train']:
    assert packet[patient+'_ids'].tolist()==card['ids'][patient]
    fields.append(dict(case=patient,rows=bank.rows(patient,card['ids'][patient]),y=packet[patient+'_y'].copy(),mask=packet[patient+'_mask'].copy()))
   query_rows=bank.rows(case,card['ids'][case])
   for arm,overrides in card['arms'].items():
    memory();fit_start=time.monotonic();fits+=1;cfg=MeasureConfig(**dict(card['config'],**overrides))
    def progress(stage):
     memory()
     if time.monotonic()-fit_start>210:raise TimeoutError('learning210')
    predictor,report=MeasureLearner(cfg).fit(bank,fields,card['panel'],progress)
    assert report['accepted']<=100 and np.isfinite(report['maximum_gradient'])
    folder=out/case/arm;folder.mkdir(parents=True);predictor.save(folder/'predictor.npz');del predictor
    query_start=time.monotonic();prediction=MeasurePredictor.load(folder/'predictor.npz').predict(bank,query_rows);assert time.monotonic()-query_start<30
    assert np.isfinite(prediction).all() and (prediction>=0).all()
    np.savez(folder/'prediction.npz',prediction=prediction,ids=np.asarray(card['ids'][case]),panel=np.asarray(card['panel']))
    seals.append(dict(case=case,arm=arm,path=str((folder/'prediction.npz').relative_to(ROOT)),sha256=sha(folder/'prediction.npz')))
    phase=dict(case=case,arm=arm,seconds=time.monotonic()-fit_start,**report);phases.append(phase);write(folder/'fit.json',phase);print(json.dumps({k:v for k,v in phase.items() if k!='trace'}),flush=True)
   packet.close()
  write(out/'all_predictions_sealed.json',dict(card_sha256=sha(card_path),seals=seals));terminal=dict(status='ALL9_PREDICTIONS_SEALED',card_sha256=sha(card_path),fit_calls=fits,seconds=time.monotonic()-start,peak_private_bytes=peak,phases=phases)
 except Exception as error:
  terminal=dict(status='EXECUTION_INCOMPLETE_NO_SCORE',error=repr(error),fit_calls=fits,seconds=time.monotonic()-start,peak_private_bytes=peak,phases=phases);write(out/'terminal.json',terminal);raise
 write(out/'terminal.json',terminal)

def score(card_path):
 result=common.score(card_path);card=load(card_path);strong=min(list(card['references']['A1'])+['INDEPENDENT'],key=result['means'].get);result['strongest_reference']=strong;result['gain']=1-result['means']['C']/result['means'][strong];write(ROOT/card['output']/'score/result.json',result);print(json.dumps(dict(final_reference=strong,final_gain=result['gain'])))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','score','recheck']);p.add_argument('card');a=p.parse_args();(common.recheck if a.mode=='recheck' else globals()[a.mode])(Path(a.card))
