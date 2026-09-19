"""Bounded artificial optimization/inference integration, never scientific evidence.

Run from project root: python -m src.run_method_behavior --output work/b06_run
CPU only; no downloads, real datasets, encoder, server, or tuning. Existing output
directories are refused to preserve failures/history. Checkpoints remain ignored.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from src.n1_conditional_field import (ConditionalInteractionField, cartesian_quads,
    conditional_composite_loss, point_poisson_loss, quad_log_odds)
from src.n3_semantic_budget import (SharedReferenceGeometryHead,
    shared_reference_probit_nll, SemanticGeometry, SemanticCandidate,
    semantic_error_score, calibrate_semantic_budget, select_semantic_reports)

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output, config):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Refusing to overwrite any existing run directory')
    if config['evidence_type'] != 'artificial_computational_behavior_only':
        raise ValueError('This entry point must never load scientific data')
    if config['device'] != 'cpu' or config['steps_per_branch'] not in range(1, 6):
        raise ValueError('CPU and at most five steps per branch in this bounded run')
    started = time.perf_counter()
    output.mkdir(parents=True)
    (output / 'config.json').write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    torch.set_num_threads(1)
    torch.manual_seed(config['seed'])
    dtype = torch.float64
    n, g, d = 8, 6, 4
    genes = [f'ARTIFICIAL_G{j}' for j in range(g)]
    quads = cartesian_quads(torch.tensor([[i, i+1] for i in range(n-1)]),
                            torch.tensor([[j, j+1] for j in range(g-1)]))
    rows = []
    for p in range(3):
        features = torch.randn(n, d, dtype=dtype)
        context = features.mean(0)
        # Poisson construction checks an implementation under its working law;
        # it must not be used to infer biological superiority or select a model.
        means = torch.exp(.15*features[:, :1] * torch.linspace(-1, 1, g, dtype=dtype)[None, :]+1)
        rows.append((features, context, torch.poisson(means),
                     [f'ARTIFICIAL_P{p}']*n, [f'ARTIFICIAL_P{p}_S0']*n,
                     [f'ARTIFICIAL_P{p}_SP{i}' for i in range(n)]))
    model = ConditionalInteractionField(d, d, genes, rank=3, hidden_dim=8).to(dtype=dtype)
    relation_opt = torch.optim.Adam(model.relation_parameters(), lr=config['learning_rate'])
    level_opt = torch.optim.Adam(model.level_parameters(), lr=config['learning_rate'])

    def prediction(row):
        x,c,_,_,_,ids=row
        return model(x,c,support_ids=ids,complete_support=True)

    relation_trace=[]
    for _ in range(config['steps_per_branch']):
        relation_opt.zero_grad(set_to_none=True)
        values=[conditional_composite_loss(prediction(r)['interaction_scores'],r[2],quads,r[3],r[4],
                    design_origin='preregistered')['loss'] for r in rows]
        loss=torch.stack(values).mean()
        loss.backward();relation_opt.step()
        relation_trace.append(float(loss.detach()))
    protected=[p.detach().clone() for p in model.relation_parameters()]
    h_before=prediction(rows[0])['interaction_scores'].detach().clone()
    level_trace=[]
    for _ in range(config['steps_per_branch']):
        level_opt.zero_grad(set_to_none=True)
        loss=torch.stack([point_poisson_loss(prediction(r)['empirical_log_mean'],r[2],r[3]) for r in rows]).mean()
        loss.backward();level_opt.step()
        level_trace.append(float(loss.detach()))
    relation_unchanged=all(torch.equal(a,b) for a,b in zip(protected,model.relation_parameters()))
    pred=prediction(rows[0])
    identity_error=float((quad_log_odds(pred['empirical_log_mean'],quads)-
                          quad_log_odds(pred['interaction_scores'],quads)).abs().max().detach())
    if not relation_unchanged or not torch.equal(h_before,pred['interaction_scores'].detach()):
        raise AssertionError('Level update changed the protected relation branch')
    if identity_error>1e-12:
        raise AssertionError('Additive point restoration changed double contrasts')
    checkpoint=output/'artificial_model.pt'
    torch.save(model.state_dict(),checkpoint)
    restored=ConditionalInteractionField(d,d,genes,rank=3,hidden_dim=8).to(dtype=dtype)
    restored.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    restored_pred=restored(rows[0][0],rows[0][1],support_ids=rows[0][5],complete_support=True)
    reload_exact=torch.equal(pred['empirical_log_mean'],restored_pred['empirical_log_mean'])
    if not reload_exact:raise AssertionError('Checkpoint roundtrip changed inference')

    head=SharedReferenceGeometryHead(d,hidden_dim=8).to(dtype=dtype)
    geometry_opt=torch.optim.Adam(head.parameters(),lr=config['learning_rate'])
    margins=torch.tensor([.7,.9,1.2,.6],dtype=dtype)
    directions=torch.tensor([1.,1.,-1.,-1.],dtype=dtype)
    masks=[torch.tensor(a,dtype=torch.bool) for a in ([1,0,0,0],[0,0,1,0],[0,0,0,0])]
    geometry_trace=[]
    for _ in range(config['steps_per_branch']):
        geometry_opt.zero_grad(set_to_none=True)
        losses=[]
        for row,mask in zip(rows,masks):
            shape=head(row[0][:4],row[0][4:])
            losses.append(shared_reference_probit_nll(margins,directions,shape['atom_scales'],
                shape['reference_scale'],mask,quadrature_points=config['quadrature_points']))
        loss=torch.stack(losses).mean();loss.backward();geometry_opt.step()
        geometry_trace.append(float(loss.detach()))
    with torch.no_grad():shape=head(rows[0][0][:4],rows[0][0][4:])
    geometry=SemanticGeometry(tuple(f'A{i}' for i in range(4)),tuple(margins.tolist()),(1,1,-1,-1),
        tuple(shape['atom_scales'].tolist()),float(shape['reference_scale']),(1.,)*4)
    # Constructed rank-statistic fixture, not new independent human patients.
    cal_masks=[(False,False,False,False)]*17+[(True,False,False,False),(False,False,True,False)]
    scores=[semantic_error_score(geometry.margins,geometry.directions,geometry.atom_scales,
        geometry.reference_scale,m) for m in cal_masks]
    budget=calibrate_semantic_budget(scores,[f'ARTIFICIAL_CAL{i}' for i in range(19)],.1,
        fixed_before_calibration=True,patients_exchangeable=True,calibration_disjoint=True)
    candidates=[SemanticCandidate('Rplus',('A0','A1')),SemanticCandidate('Rminus',('A2','A3'))]
    selection=select_semantic_reports(geometry,candidates,['Rplus','Rminus'],budget,.5)
    source_files=['src/run_method_behavior.py','src/n1_conditional_field.py','src/n3_semantic_budget.py']
    result={
        'evidence_type':config['evidence_type'],'seed':config['seed'],
        'runtime':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
                   'device':'cpu','dtype':'float64','threads':1},
        'n1':{'relation_training_loss_trace':relation_trace,'level_training_loss_trace':level_trace,
              'relation_unchanged_after_level_updates':relation_unchanged,
              'restoration_contrast_max_abs_error':identity_error,'checkpoint_reload_exact':reload_exact,
              'checkpoint_sha256':sha(checkpoint),'source_patients':0,'artificial_groups':3},
        'n3':{'geometry_training_loss_trace':geometry_trace,'calibration_fixture_groups':19,
              'q_exact':str(budget.q),'selected_regions':list(selection.selected_candidate_ids),
              'selected_atoms':list(selection.atom_ids),'rejections':selection.rejections,
              'certificate_energies':{k:str(v.energy) for k,v in selection.certificates.items()},
              'scientific_coverage_or_utility_validated':False},
        'source_sha256':{p:sha(ROOT/p) for p in source_files},
        'elapsed_seconds':time.perf_counter()-started,
        'limitations':['No real data or encoder','Artificial Poisson and error-mask fixtures',
          'No hyperparameter search or effect estimate','ID/role declarations are not proof of provenance']}
    (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'experiments/B06_behavior/config.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.output,json.loads(args.config.read_text(encoding='utf-8')))
