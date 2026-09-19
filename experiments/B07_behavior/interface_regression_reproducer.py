from pathlib import Path
import sys,tempfile,json,dataclasses,copy,time,hashlib
import numpy as np
sys.path[:0]=[str(Path('.').resolve()),str(Path('tests').resolve())]
from test_feature_io import disk_fixture,descriptor
import torch
from src.n3_pipeline import N3Plan,N3Episode,N3Labels
from src.n3_semantic_budget import SemanticCandidate
from src.feature_io import FeatureStore,load_n1_inference,load_n3_role

start=time.process_time()
report={}
with tempfile.TemporaryDirectory(dir='work/b07_review') as directory:
 root=Path(directory).resolve();path,m=disk_fixture(root)
 store=FeatureStore(path);original=store.manifest_sha256
 store.manifest['sections'][0]['features']=copy.deepcopy(store.manifest['sections'][1]['features'])
 try:
  load_n1_inference(store,'r0')
  report['mutable_manifest']={'status':'ACCEPTED_MUTATION','access_paths':[a['path'] for a in store.access_log],'original_manifest_hash_retained':store.manifest_sha256==original}
 except Exception as error:report['mutable_manifest']={'status':'REJECTED','error':str(error)}
 p=N3Plan(('M0',),('G0','G1'),('C0','C1'),('E0',),'1'*64,'2'*64,'3'*64,0.,.5,.25,2)
 episodes={pid:N3Episode(pid,'episode_'+pid,('A0','A1'),('R0',),torch.tensor([[0.,1.],[1.,0.]],dtype=torch.float64),torch.tensor([[.5,.5]],dtype=torch.float64),(1.,2.),(1.,1.),(SemanticCandidate('pair',('A0','A1')),),('pair',),'1'*64,'2'*64,'3'*64) for pid in ('G0','G1','C0','C1','E0')}
 labels={pid:N3Labels(pid,e.episode_id,e.atom_ids,(1.,2.)) for pid,e in episodes.items()}
 m['task']='N3';m['plan']=dataclasses.asdict(p)
 m.pop('contract');m.pop('sections');m['patient_sources']={pid:{'source_accession':'public_fixture','source_patient':pid,'identity_evidence':'artificial_known'} for pid in p.mean_fit_patients+p.geometry_fit_patients+p.calibration_patients+p.evaluation_patients}
 entries=[]
 for role in ('geometry_fit','calibration','evaluation'):
  for pid in getattr(p,role+'_patients'):
   ep=episodes[pid];fp=root/(pid+'_features.npz');yp=root/(pid+'_labels.npz')
   np.savez(fp,atom_ids=np.array(ep.atom_ids),reference_atom_ids=np.array(ep.reference_atom_ids),atom_features=ep.atom_features.numpy(),reference_features=ep.reference_features.numpy(),predicted_contrasts=np.array(ep.predicted_contrasts),atom_areas=np.array(ep.atom_areas))
   np.savez(yp,atom_ids=np.array(labels[pid].atom_ids),observed_contrasts=np.array(labels[pid].observed_contrasts))
   label_descriptor=dict(descriptor(yp),program_sha256=ep.program_sha256,episode_rule_sha256=ep.episode_rule_sha256,contrast_transform_sha256='4'*64,reference_atom_ids=ep.reference_atom_ids)
   entries.append(dict(role=role,patient_id=pid,episode_id=ep.episode_id,features=descriptor(fp),labels=label_descriptor,candidates=[dataclasses.asdict(c) for c in ep.candidates],candidate_order=ep.candidate_order,mean_model_sha256=ep.mean_model_sha256,program_sha256=ep.program_sha256,episode_rule_sha256=ep.episode_rule_sha256,contrast_transform_sha256='4'*64))
 m['episodes']=entries;path.write_text(json.dumps(m),encoding='utf-8')
 store=FeatureStore(path)
 try:
  result=load_n3_role(store,'evaluation',include_labels='false')
  report['false_string_flag']={'status':'ACCEPTED','result_tuple_length':len(result),'access_paths':[a['path'] for a in store.access_log]}
 except Exception as error:report['false_string_flag']={'status':'REJECTED','error':str(error),'access_paths':[a['path'] for a in store.access_log]}
report['cpu_seconds_without_imports']=time.process_time()-start
print(json.dumps(report,ensure_ascii=False,indent=2))
