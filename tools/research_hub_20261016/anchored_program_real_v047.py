"""Second prospectively frozen real comparison: anchored native programs."""
import argparse,sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from tools.research_hub_20261016 import molecular_state_real_v047 as common
load=common.load;write=common.write;verify=common.verify;sha=common.sha

def run(card_path):
 import numpy as np,torch,psutil
 from virtualst.molecular_image_state.model import ImageCase,TrainingCase
 from virtualst.molecular_image_state.anchored_program import ProgramConfig,ProgramLearner,ProgramPredictor
 torch.set_num_threads(1);card=load(card_path);out=ROOT/card['output'];out.mkdir(parents=True,exist_ok=False);start=time.monotonic();phases=[];seals=[];fits=0;peak=0;process=psutil.Process()
 def memory():
  nonlocal peak
  info=process.memory_info();private=getattr(info,'private',info.rss);peak=max(peak,private)
  if private>3*1024**3 or psutil.virtual_memory().available<2*1024**3:raise RuntimeError('local resource boundary')
 for p in card['sources']:verify(p)
 for case in card['cases']:
  for p in card['references'][case].values():verify(p)
 try:
  for case in card['cases']:
   fold=card['folds'][case];packet=np.load(verify(fold['packet']),allow_pickle=False)
   assert set(k for k in packet.files if k.endswith('_y') or k.endswith('_mask'))=={c+s for c in fold['train'] for s in ('_y','_mask')}
   assert packet['panel'].tolist()==card['panel']
   train=[]
   for patient in fold['train']:
    assert packet[patient+'_ids'].tolist()==card['ids'][patient]
    train.append(TrainingCase(ImageCase(torch.from_numpy(packet[patient+'_x'].copy()).double(),tuple(card['ids'][patient])),torch.from_numpy(packet[patient+'_y'].copy()).double(),torch.from_numpy(packet[patient+'_mask'].copy()),patient))
   query=ImageCase(torch.from_numpy(packet[case+'_x'].copy()).double(),tuple(card['ids'][case]))
   for arm,overrides in card['arms'].items():
    memory();fit_start=time.monotonic();fits+=1;cfg=ProgramConfig(**dict(card['config'],**overrides))
    def progress(step,loss):
     memory()
     if time.monotonic()-fit_start>210:raise TimeoutError('learning210')
    pred,history=ProgramLearner(cfg).fit(train,panel=card['panel'],total_steps=card['steps'],learning_rate=card['learning_rate'],progress=progress)
    folder=out/case/arm;folder.mkdir(parents=True);pred.save(folder/'predictor.pt');del pred
    qs=time.monotonic();prediction=ProgramPredictor.load(folder/'predictor.pt').predict(query).numpy();assert time.monotonic()-qs<30
    assert np.isfinite(prediction).all() and (prediction>=0).all()
    np.savez(folder/'prediction.npz',prediction=prediction,ids=np.asarray(card['ids'][case]),panel=np.asarray(card['panel']))
    seals.append(dict(case=case,arm=arm,path=str((folder/'prediction.npz').relative_to(ROOT)),sha256=sha(folder/'prediction.npz')))
    phase=dict(case=case,arm=arm,seconds=time.monotonic()-fit_start,nmf_steps=len(history['nmf']),image_steps=len(history['image']),first=history['image'][0],last=history['image'][-1],nmf_first=history['nmf'][0] if history['nmf'] else None,nmf_last=history['nmf'][-1] if history['nmf'] else None)
    phases.append(phase);write(folder/'fit.json',dict(summary=phase,history=history));print(json.dumps(phase),flush=True)
   packet.close()
  write(out/'all_predictions_sealed.json',dict(card_sha256=sha(card_path),seals=seals));terminal=dict(status='ALL9_PREDICTIONS_SEALED',card_sha256=sha(card_path),fit_calls=fits,seconds=time.monotonic()-start,peak_private_bytes=peak,phases=phases)
 except Exception as error:
  terminal=dict(status='EXECUTION_INCOMPLETE_NO_SCORE',error=repr(error),fit_calls=fits,seconds=time.monotonic()-start,peak_private_bytes=peak,phases=phases);write(out/'terminal.json',terminal);raise
 write(out/'terminal.json',terminal)

def score(card_path):
 result=common.score(card_path);card=load(card_path)
 references=list(card['references']['A1'])+['DIRECT'];strong=min(references,key=result['means'].get);result['strongest_reference']=strong;result['gain']=1-result['means']['C']/result['means'][strong];write(ROOT/card['output']/'score/result.json',result)
 print(json.dumps(dict(final_strongest_reference=strong,final_gain=result['gain'])))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','score','recheck']);p.add_argument('card');a=p.parse_args()
 (common.recheck if a.mode=='recheck' else globals()[a.mode])(Path(a.card))
