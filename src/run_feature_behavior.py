"""Generate tiny artificial disk fixtures and replay all B07 methods once.

No raw patient arrays or pathology embeddings are used. Generated NPZ and model
states stay under a new ignored work directory. Metrics have no biological use.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .feature_io import FeatureStore, load_n1_inference, load_n3_role
from .method_training import support_sha256
from .run_feature_experiment import run, restore_n1, restore_n3, save_json


def descriptor(path):
    raw = path.read_bytes()
    return dict(path=path.name, bytes=len(raw), sha256=sha256(raw).hexdigest())


def manifest(task):
    return dict(schema='virtualst.features.v1', task=task, status='frozen',
        evidence_kind='artificial_behavior', data_root='.', max_archive_bytes=1024**2,
        max_total_bytes=16*1024**2, provenance=dict(source_version='artificial_B07_fixed_v1',
            identity_audit='artificial_not_real_patients', encoder_version='artificial_arrays_no_encoder',
            encoder_sha256=sha256(b'no_encoder_artificial_B07').hexdigest(),
            license_evidence='constructed_by_project', physical_scale_evidence='artificial_unit_area',
            preprocessing_evidence='fixed_identity', pretraining_overlap='unknown',
            feature_inputs=['H&E', 'image_geometry']))


def n1_fixture(root):
    root.mkdir()
    m = manifest('N1'); rows, sections = [], []
    genes, spots = ('g0','g1'), ('a','b','c')
    for i in range(2):
        rid, sid = f'r{i}', f's{i}'
        fp, yp = root/f'{rid}_features.npz', root/f'{rid}_labels.npz'
        np.savez(fp, features=np.array([[0.,1.],[1.,0.],[1.,1.]]), context=np.array([.2+i*.1]),
            spot_ids=np.array(spots), gene_ids=np.array(genes),
            spot_edges=np.array([[0,1],[1,2]], dtype='int64'), gene_edges=np.array([[0,1]], dtype='int64'))
        np.savez(yp, counts=np.array([[2,1],[1,3],[3,2]], dtype='int64')+i,
            spot_ids=np.array(spots), gene_ids=np.array(genes))
        rows.append(dict(record_id=rid,section_id=sid,source_patient=f'p{i}', source_group=f'p{i}',
            source_accession='artificial_B07',identity_evidence='constructed_not_real',role='train',
            complete_support=True,connected_design=True,support_sha256=support_sha256(rid,sid,spots,genes)))
        sections.append(dict(record_id=rid,features=descriptor(fp),labels=descriptor(yp)))
    m['sections'] = sections
    m['contract'] = dict(records=rows, prediction_artifact='model', artifacts=[dict(artifact_id='model',
        kind='train_fit',fit_record_ids=['r0','r1'],dependencies=[],inference_inputs=['image_features','image_context'])])
    save_json(root/'manifest.json',m)
    return root/'manifest.json'


def n3_fixture(root):
    root.mkdir()
    m = manifest('N3')
    scope = dict(mean_model_sha256=sha256(b'artificial_fixed_mean').hexdigest(),
        program_sha256=sha256(b'artificial_fixed_program').hexdigest(),
        episode_rule_sha256=sha256(b'artificial_fixed_episode_rule').hexdigest())
    m['plan'] = dict(mean_fit_patients=['M0'],geometry_fit_patients=['G0','G1'],
        calibration_patients=['C0','C1','C2'],evaluation_patients=['E0'],tau=0.,alpha=.25,eta=.34,
        feature_dim=2,**scope)
    m['episodes'] = []; m['patient_sources'] = {}
    for pid in ['M0','G0','G1','C0','C1','C2','E0']:
        m['patient_sources'][pid] = dict(source_accession='artificial_B07',source_patient=pid,
            identity_evidence='constructed_not_real')
        if pid == 'M0': continue
        role = 'geometry_fit' if pid.startswith('G') else 'calibration' if pid.startswith('C') else 'evaluation'
        fp, yp = root/f'{pid}_features.npz',root/f'{pid}_labels.npz'
        atoms, refs = ['A0','A1','A2'], ['R0']
        np.savez(fp, atom_ids=np.array(atoms), reference_atom_ids=np.array(refs),
            atom_features=np.array([[0.,1.],[1.,0.],[1.,1.]]),reference_features=np.array([[.5,.5]]),
            predicted_contrasts=np.array([1.,2.,3.]),atom_areas=np.ones(3))
        observed = np.array([1.,2.,3.]); observed[0] = 0. if pid in ['G0','C0','E0'] else 1.
        np.savez(yp, atom_ids=np.array(atoms),observed_contrasts=observed)
        transform = sha256(b'artificial_identity_contrast').hexdigest()
        label_meta = dict(**descriptor(yp),program_sha256=scope['program_sha256'],
            episode_rule_sha256=scope['episode_rule_sha256'],reference_atom_ids=refs,contrast_transform_sha256=transform)
        m['episodes'].append(dict(patient_id=pid,episode_id=f'episode_{pid}',role=role,
            features=descriptor(fp),labels=label_meta,**scope,contrast_transform_sha256=transform,
            candidates=[dict(candidate_id='whole',atom_ids=atoms)],candidate_order=['whole']))
    save_json(root/'manifest.json',m)
    return root/'manifest.json'


def execute(config_path, output):
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    if cfg != {'schema':'virtualst.B07.behavior.v1','seed':17,'max_steps':2,'device':'cpu',
               'scope':'artificial_computation_only_no_tuning'}:
        raise ValueError('only the preregistered artificial behavior configuration is supported')
    out = Path(output).resolve(); out.mkdir(parents=True,exist_ok=False)
    summary = {'evidence_kind':'artificial_behavior','scientific_validity_established':False,'tasks':{}}
    for task, maker in [('N1',n1_fixture),('N3',n3_fixture)]:
        mp = maker(out/task)
        fit = dict(max_steps=cfg['max_steps'],max_wall_seconds=10.,seed=cfg['seed'],device='cpu',hidden_dim=3,learning_rate=.001)
        if task == 'N1': fit.update(rank=2,max_total_wall_seconds=30.)
        else: fit.update(quadrature_points=5)
        config = dict(schema='virtualst.feature_run.v1',status='frozen',evidence_kind='artificial_behavior',
            manifest='manifest.json',manifest_sha256=sha256(mp.read_bytes()).hexdigest(),fit=fit,max_run_wall_seconds=45.)
        if task == 'N1': config['artifact_id']='model'
        else: config['patients_exchangeable']=True
        cp = mp.parent/'run_config.json'; save_json(cp,config)
        report = run(cp,out/f'{task}_run')
        if report['result']['status'] != 'completed': raise RuntimeError('artificial fit exhausted its fixed budget')
        summary['tasks'][task] = {'status':report['result']['status'],'elapsed_seconds':report['elapsed_seconds'],
            'manifest_sha256':report['manifest_sha256'],'source_sha256':report['source_sha256']}
        if task == 'N1':
            from .n1_benchmark import predict_n1_mode
            f = load_n1_inference(FeatureStore(mp),'r0')
            summary['tasks'][task]['common_initialization_matched'] = report['result']['common_initialization_matched']
            summary['tasks'][task]['restored_predictions'] = {}
            for mode in report['result']['fits']:
                model = restore_n1(out/'N1_run',mode)
                pred = predict_n1_mode(model,f['features'],f['context'],**{k:v for k,v in f.items() if k not in ['features','context']})
                summary['tasks'][task]['restored_predictions'][mode] = {'point_status':pred['point_status'],
                    'interaction_shape':list(pred['conditional_interaction'].shape)}
        else:
            summary['tasks'][task]['patient_results'] = report['result']['patient_results']
            summary['tasks'][task]['calibration_patients'] = 3
            access = json.loads((out/'N3_run'/'access_before_evaluation_labels.json').read_text(encoding='utf-8'))
            if any(r['path']=='E0_labels.npz' for r in access): raise AssertionError('evaluation RNA read before prediction')
            summary['tasks'][task]['evaluation_label_unopened_before_prediction'] = True
            from .n3_pipeline import predict_episode
            fit_model, calibration, plan = restore_n3(out/'N3_run')
            episodes, _ = load_n3_role(FeatureStore(mp),'evaluation')
            restored = [predict_episode(fit_model,calibration,e,plan).signature for e in episodes]
            saved = json.loads((out/'N3_run'/'predictions_before_labels.json').read_text(encoding='utf-8'))
            if restored != [p['signature'] for p in saved]: raise AssertionError('restored N3 prediction differs')
            summary['tasks'][task]['frozen_pipeline_prediction_roundtrip_equal'] = True
    save_json(out/'summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();result=execute(a.config,a.output)
    print(json.dumps({'status':'completed','evidence_kind':result['evidence_kind'],'output':str(Path(a.output).resolve())}))


if __name__=='__main__':main()
