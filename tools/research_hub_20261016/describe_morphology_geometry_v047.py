"""Read-only H geometry for construction; no RNA, model prediction or score."""
from pathlib import Path
import os,json,time,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import psutil
ROOT=Path(__file__).resolve().parents[2]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 started=time.monotonic();process=psutil.Process();peak=0
 def check():
  nonlocal peak
  mem=process.memory_info();private=getattr(mem,'private',mem.rss);peak=max(peak,private)
  if private>3*1024**3 or psutil.virtual_memory().available<2*1024**3:raise RuntimeError('existing local memory boundary')
  if time.monotonic()-started>240:raise TimeoutError('H description240seconds')
 card=json.loads((ROOT/'protocols/molecular_state_real_v047_04.json').read_text());bp=ROOT/card['bank']['path'];assert sha(bp)==card['bank']['sha256'];meta=json.loads(bp.read_text())
 for pin in card['bank_files']:assert sha(ROOT/pin['path'])==pin['sha256']
 tokens=np.load(bp.parent/meta['tokens']['file'],mmap_mode='r',allow_pickle=False);weights=np.load(bp.parent/meta['weights']['file'],mmap_mode='r',allow_pickle=False);lookup={(c,i):j for j,(c,i) in enumerate(zip(meta['cases'],meta['ids']))};statistics={};cases=card['cases']
 for case in cases:
  rows=[lookup[(case,i)] for i in card['ids'][case]];assert len(rows)==36;statistics[case]=[]
  for role in [0,1]:
   mean=np.zeros(tokens.shape[-1]);second=np.zeros((tokens.shape[-1],tokens.shape[-1]));positive=0
   for row in rows:
    check();x=np.asarray(tokens[row,role,1:],dtype=float);w=np.asarray(weights[row],dtype=float) if role==0 else np.ones(len(x));w=w/w.sum();mean+=w@x/len(rows);second+=x.T@(x*w[:,None])/len(rows);positive+=int((w>0).sum())
   cov=(second-np.outer(mean,mean));cov=(cov+cov.T)/2;statistics[case].append(dict(mean=mean,cov=cov,positive_tokens=positive))
  print(json.dumps(dict(case=case,status='H_MOMENTS_READ',rows=len(rows))),flush=True)
 results={}
 for held in cases:
  sources=[c for c in cases if c!=held];results[held]=[]
  for role in [0,1]:
   check();s1,s2=[statistics[c][role] for c in sources];within=(s1['cov']+s2['cov'])/2;delta=s1['mean']-s2['mean'];between=np.outer(delta,delta)/4;pool=within+between
   ew,U=np.linalg.eigh(within);ep,_=np.linalg.eigh(pool);U=U[:,::-1];ew=np.maximum(ew[::-1],0);ep=np.maximum(ep[::-1],0);e1,U1=np.linalg.eigh(s1['cov']);e2,U2=np.linalg.eigh(s2['cov']);U1=U1[:,::-1];U2=U2[:,::-1]
   dims={}
   for rank in [1,2,4,8,16,32]:
    projected=U[:,:rank];dims[str(rank)]=dict(within_variance_fraction=float(ew[:rank].sum()/ew.sum()),pooled_variance_fraction=float(ep[:rank].sum()/ep.sum()),source_mean_contrast_fraction=float(np.sum((delta@projected)**2)/(delta@delta)),source_subspace_overlap=float(np.sum((U1[:,:rank].T@U2[:,:rank])**2)/rank))
   results[held].append(dict(role='local' if role==0 else 'context',source_cases=sources,source_rows=72,channels=tokens.shape[-1],between_fraction=float(np.trace(between)/np.trace(pool)),dimensions=dims))
 record=dict(status='TRAINING_H_GEOMETRY_DESCRIPTION',real_RNA_reads=0,new_native_fits=0,new_native_predictions=0,real_H_rows_read=108,source_rows_per_fold=72,bank_pin=card['bank'],results=results,seconds=time.monotonic()-started,peak_private_bytes=peak,meaning='Descriptions of source H geometry only; source mean differences may be biology or appearance, and are not labelled nuisance.',source_sha256=sha(__file__))
 (ROOT/'work/research_hub_20261016/morphology_geometry_v047.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8');print(json.dumps(dict(status=record['status'],results=results,seconds=record['seconds']),indent=2))
if __name__=='__main__':main()
