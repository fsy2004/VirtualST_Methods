"""Independent saved-only math verification: no fitting/model/original input reads."""
import hashlib,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'work/research_hub_20261016/d407_minimum_local_v042/fit05_context_profile'
ARMS=('C','C0','GU','G0','R')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    return h.hexdigest()
def run():
    seal=json.loads((D/'prediction_seal.json').read_text());score=json.loads((D/'score_result.json').read_text());fit=json.loads((D/'fit_result.json').read_text());card=json.loads((ROOT/'protocols/d407_context_profile_study_v042.json').read_text(encoding='utf-8'))
    assert sha(D/'sealed_predictions.npz')==seal['sha256'] and seal['arms']==list(ARMS) and seal['query_RNA_reads']==0 and fit['status']=='ALL_REQUIRED_ARMS_LOCALLY_QUALIFIED'
    assert (D/'prediction_seal.json').stat().st_mtime_ns<=(D/'saved_score_package.npz').stat().st_mtime_ns<=(D/'score_result.json').stat().st_mtime_ns
    risks={}
    with np.load(D/'saved_score_package.npz',allow_pickle=False) as z,np.load(D/'sealed_predictions.npz',allow_pickle=False) as p:
        mask=z['mask'];y=z['y'];assert mask.dtype==np.bool_ and y.shape==(36,256) and np.isfinite(y[mask]).all() and (y[mask]>=0).all() and np.equal(y[mask],np.floor(y[mask])).all()
        assert p['panel'].tolist()==card['panel'] and len(set(p['ids'].tolist()))==36
        entries=int(mask.sum());zeros=int((y[mask]==0).sum())
        for arm in ARMS:
            pred=z[arm];assert pred.shape==y.shape and np.isfinite(pred).all() and (pred>=0).all() and np.array_equal(pred,p[arm])
            errors=pred[mask]-y[mask];risks[arm]=math.fsum(float(e)*float(e) for e in errors)/entries
    for a in ARMS:assert abs(risks[a]-score['risks'][a])<=1e-12*max(1.,risks[a])
    for a,record in fit['states'].items():assert sha(D/record['file'])==record['sha256']
    envelope=min(risks[a] for a in ('GU','G0','R'));winner=min(('GU','G0','R'),key=risks.get);gain=1-risks['C']/envelope;removal=1-risks['C']/risks['C0'];assert abs(gain-score['gain'])<1e-13 and abs(removal-score['removal_gain'])<1e-13 and entries==score['raw_observed_entries'] and zeros==score['observed_zero_entries']
    result=dict(status='PASS',source='ONLY_SAVED_PREDICTIONS_SCORE_PACKAGE_MODELS_AS_OPAQUE_BYTES_AND_METADATA',original_input_reads=0,model_imports=0,fits=0,parameters_updated=0,sum_method='independent_python_math_fsum_squared_errors',risks=risks,reference_winner=winner,gain=gain,removal_gain=removal,observed_entries=entries,measured_zero_entries=zeros,predictions_sealed_before_scoring=True,source_seal_sha=sha(D/'prediction_seal.json'),saved_package_sha=sha(D/'saved_score_package.npz'),scientific_scope='ONE_ADAPTIVE_PATIENT_SMALL_ROI_HASH256_DEVELOPMENT_ONLY',full_goals='BOTH_ACTIVE_UNPROVEN')
    (D/'independent_saved_only_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':run()
