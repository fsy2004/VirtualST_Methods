"""Complete finite E0 study, using the real M/K7/F/Q fit and persistence APIs.

Authored source; importing this module does not import torch or open study inputs.
Launch requires externally completed selected admission/resource qualification.
No resume: failed exclusive directories and attempted work remain preserved.
"""
from __future__ import annotations

from dataclasses import asdict
import copy
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import time
import uuid

from .saved_scoring import (FAMILIES, SEEDS, FIT_IDS, HELD_IDS, digest, read_json,
                            validate_design, verify_prediction_seal, saved_score)


def atomic_json(path, value, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    payload = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode('utf-8')
    try:
        with temp.open('xb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        if replace:
            deadline = time.monotonic()+5
            while True:
                try:
                    os.replace(temp, path)
                    break
                except PermissionError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.05)
        else:
            os.link(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _rows(tensor):
    import torch
    return tensor.detach().cpu().to(dtype=torch.float64).tolist()


def _contract(value):
    return value.to_dict() if hasattr(value, 'to_dict') else dict(value)


def _identity(evidence, design, case):
    return dict(case_id=case, native_ids=list(evidence.geometry.native_ids),
                gene_ids=list(design['panel']['gene_ids']), group_id=design['cohort']['reported_groups'][case],
                observation_contract=design['observation_contract'], source_kind=evidence.geometry.source_kind,
                full_domain_id=evidence.geometry.full_domain_id, canonical_C0_id=evidence.geometry.canonical_C0_id,
                coordinate_id=evidence.geometry.coordinate_id)


def _validated_prediction(prediction, evidence, design, case, family):
    from .study_identity import StudySceneIdentity, prediction_identity
    scene = StudySceneIdentity(scene_id=case, group_id=design['cohort']['reported_groups'][case],
        native_ids=tuple(evidence.geometry.native_ids), gene_ids=tuple(design['panel']['gene_ids']),
        source_kind='native_index', full_domain_id=evidence.geometry.full_domain_id,
        canonical_C0_id=evidence.geometry.canonical_C0_id, coordinate_id=evidence.geometry.coordinate_id,
        observation_contract=design['observation_contract'])
    return prediction_identity(prediction, evidence, scene, family=family)


def _mse(mean, supervision):
    y, mask = _rows(supervision.counts), supervision.observed.detach().cpu().tolist()
    values = [(float(p)-float(t))**2 for pr, yr, mr in zip(mean, y, mask) for p, t, m in zip(pr, yr, mr) if m]
    if not values:
        raise ValueError('empty fitting-only held fold')
    return math.fsum(values)/len(values)


def _constant(scenes):
    # Exactly the learner's fitting group/observed-entry weighting, independently
    # computed in binary64. Each group's count includes every observed gene.
    groups = {}
    for s in scenes:
        groups.setdefault(s.group_id, []).append(s)
    numerators, denominators = [[] for _ in range(128)], [[] for _ in range(128)]
    for members in groups.values():
        entries = sum(int(s.observed.sum()) for s in members)
        if entries < 1:
            raise ValueError('empty fitting group')
        weight = 1/(len(groups)*entries)
        for s in members:
            for row, mask in zip(_rows(s.counts), s.observed.detach().cpu().tolist()):
                for j, (v, observed) in enumerate(zip(row, mask)):
                    if observed:
                        numerators[j].append(weight*float(v))
                        denominators[j].append(weight)
    if any(not values for values in denominators):
        raise ValueError('a prescribed gene has no fitting observations')
    return [math.fsum(n)/math.fsum(d) for n, d in zip(numerators, denominators)]


class ActualLearners:
    """Typed binding to existing implementations, never a second learner."""

    def __init__(self, inputs, identity, design, qualification, *, device):
        self.inputs, self.identity, self.design = inputs, identity, design
        self.qualification, self.device = qualification, device
        self.anchor_plans = {}
        self.original = None
        self.evidence_identities = {}

    def evidence(self, case):
        value = self.inputs.evidence(case)
        identity = dict(evidence=asdict(value.identity), native_ids=list(value.geometry.native_ids),
                        unit_ids=list(value.geometry.unit_ids), source_kind=value.geometry.source_kind,
                        full_domain_id=value.geometry.full_domain_id, canonical_C0_id=value.geometry.canonical_C0_id,
                        coordinate_id=value.geometry.coordinate_id)
        if case in self.evidence_identities and identity != self.evidence_identities[case]:
            raise ValueError('immutable full scene/evidence identity changed')
        self.evidence_identities[case] = identity
        return value

    def fit(self, family, config, seed, cases, steps):
        import torch
        from .native_fit import (initialize_native_model, bind_native_initialization,
                                 fit_native, NativeSchedule)
        from .shared_function import initialize_shared_function, declare_parameter_ancestry
        from .quadratic_function import initialize_quadratic_function
        from .function_fit import fit_function, FunctionSchedule
        from .pretrained_tail import OriginalTailProvenance

        d = self.design
        encoder = dict(mode='native_prefix', input_width=778, hidden=64, heads=4,
                       local_layers=2, context_layers=2, use_halo=True,
                       unit_batch_size=self.qualification['unit_batch_size'], checkpoint_local=True,
                       input_staging=True, max_staged_bytes=268435456,
                       prefix_backbone='kaiko_block11', context_policy='shared_tail',
                       proper_tail_origin=None, tail_attention_backend='sdpa')
        scenes = [self.inputs.supervision(c).as_training_scene(family, self.evidence(c)) for c in cases]
        if self.original is None:
            self.original = self.inputs.original_tail()
        state, provenance = self.original
        source = OriginalTailProvenance.from_dict(provenance).to_dict()
        origin = json.dumps(source, sort_keys=True)
        phase = 'final' if tuple(cases)==tuple(FIT_IDS) else 'inner'
        per_family = self.qualification.get('family_fit_seconds',{}).get(family)
        budget = (per_family[phase] if per_family is not None else
                  self.qualification[phase+'_fit_seconds'])
        if family in ('M', 'K7'):
            head = dict(hidden=64, n_genes=128, head_width=128, pooling='moments',
                        kind=('generic' if config == 0 else 'total_profile') if family == 'M' else 'fixed_program',
                        positive_floor=5e-7 if family == 'M' else 1e-6/14, n_programs=7)
            model, _ = initialize_native_model(encoder=encoder, head=head, seed=seed, dtype=torch.float32, device=self.device)
            model.encoder.initialize_original_tail(state, source)
            ancestry = bind_native_initialization(model, supervision_ancestry='image_only', source_identity=origin, seed=seed)
            schedule = NativeSchedule(steps=steps, learning_rate=.001, parameter_l2=1e-6,
                normalization='identity', adaptation='all', native_initialization='empirical_mean',
                tail_lr_factor=.01, objective='poisson_mean' if family == 'K7' and config == 1 else 'native_mse',
                program_contrast=.1, max_seconds=budget,
                max_retained_encoder_scenes=d['resources'].get('max_retained_encoder_scenes',0))
            result = fit_native(model, scenes, schedule=schedule, initialization=ancestry,
                                identity=self.identity.native_identity())
        else:
            kwargs = dict(encoder=encoder, n_genes=128, n_functions=8, n_inducing=64,
                observation_mode='native_index', include_full_summary=True, include_coordinates=True,
                include_domain_size=True, encoder_dtype='float32', kernel_dtype='float64', gene_chunk=128)
            factory = initialize_shared_function if family == 'F' else initialize_quadratic_function
            if family == 'F':
                kwargs['covariance_mode'] = 'learned'
            model = factory(seed=seed, device=self.device, **kwargs)
            model.encoder.initialize_original_tail(state, source)
            ancestry = declare_parameter_ancestry(model, kind='image_only', source_id=origin)
            schedule = FunctionSchedule(steps=steps, learning_rate=.001, tail_lr_factor=.01,
                objective='native', eta=(.001, .01)[config], parameter_l2=0,
                mean_form='moments' if family == 'F' else 'quadratic', normalization='identity', seed=seed,
                density_floor=1e-6, initial_mean_perturbation=.001, max_seconds=budget,
                max_retained_encoder_scenes=d['resources'].get('max_retained_encoder_scenes',0))
            key = (tuple(cases), seed)
            result = fit_function(model, scenes, schedule=schedule, source_identity=self.identity.function_identity(),
                initialization_ancestry=ancestry, anchor_refs=self.anchor_plans.get(key))
            refs = tuple(tuple(x) for x in result.receipt['anchor_refs'])
            if key in self.anchor_plans and refs != self.anchor_plans[key]:
                raise ValueError('F/Q anchors differ on the same fitting split/seed')
            self.anchor_plans[key] = refs
        return result, asdict(schedule)

    def reload(self, family, path):
        from .native_fit import NativePredictor
        from .function_fit import FunctionPredictor
        cls = NativePredictor if family in ('M', 'K7') else FunctionPredictor
        return cls.load(path, device=self.device)


def run_study(design, inputs, identity, output, *, source_pins, qualification, device='cuda:0',
              mode='REAL_ADAPTIVE'):
    """Run one exclusive, nonresumable 32-inner/12-final adaptive comparison.

    source_pins maps absolute source paths to frozen SHA256. qualification is an
    actual saved no-H-truth admission/resource receipt, not inferred readiness.
    An external owned-process-tree supervisor enforces RSS/CUDA/wall/output caps
    during indivisible fits; this driver additionally checks between operations.
    """
    d = copy.deepcopy(design)
    if mode not in ('REAL_ADAPTIVE', 'INVENTED_COMPUTATIONAL_ONLY'):
        raise ValueError('explicit real/adaptive or invented computational scope required')
    d['execution_mode'] = mode
    if mode == 'INVENTED_COMPUTATIONAL_ONLY':
        d['resources']['inner_steps'] = d['resources']['final_steps'] = 2
        d['scope'] = 'INVENTED_COMPUTATIONAL_ONLY_NO_EFFICACY_INTERPRETATION'
    validate_design(d)
    if mode == 'REAL_ADAPTIVE' and (d['resources']['inner_steps'] != 200 or d['resources']['final_steps'] != 600):
        raise ValueError('declared full finite study schedule required')
    q = copy.deepcopy(qualification)
    required_status = 'QUALIFIED' if mode == 'REAL_ADAPTIVE' else 'CONSTRUCTED_INPUTS_ADMITTED'
    if q.get('status') != required_status or q.get('H_truth_accesses') != 0 or q.get('owned_process_tree_supervisor') != 'ACTIVE':
        raise ValueError('actual no-truth qualification and active resource supervisor required')
    if q['unit_batch_size'] != d['resources']['unit_batch_size'] or not 0 < q['inner_fit_seconds'] <= 21600 or not 0 < q['final_fit_seconds'] <= 21600 or q['projected_total_seconds'] > 259200:
        raise ValueError('full required work exceeds prospective resource limits')
    if q.get('source_pins') != source_pins:
        raise ValueError('qualification must bind the same frozen dependency union')
    if q.get('max_retained_encoder_scenes',0) != d['resources'].get('max_retained_encoder_scenes',0):
        raise ValueError('qualification and study graph-retention policies differ')
    if q.get('qualification_policy_id') != d['resources'].get('qualification_policy_id'):
        raise ValueError('qualification timing policy differs from the frozen design')
    if mode=='REAL_ADAPTIVE':
        prices=q.get('family_fit_seconds',{})
        if set(prices)!=set(FAMILIES) or any(set(v)!=set(('inner','final')) or
                any(not isinstance(t,(int,float)) or isinstance(t,bool) or not 0<t<=21600 for t in v.values())
                for v in prices.values()):
            raise ValueError('complete bounded per-family fit prices required')
    if not source_pins or any(digest(p) != h for p, h in source_pins.items()):
        raise ValueError('frozen dependency bytes differ')
    output = Path(output).resolve()
    if shutil.disk_usage(output.parent).free < 16*1024**3:
        raise ValueError('launch requires at least 16GiB free')
    output.mkdir(parents=False, exist_ok=False)
    started = time.monotonic()
    state = dict(schema='virtualst.native_study.state.v1', phase='created', status='RUNNING',
                 attempted_fits=[], returned_fits=[], committed_fits=[], truth_provider_calls=0)
    artifacts, fields, fits = {}, {}, {}

    def publish(name, value):
        atomic_json(output/name, value)
        artifacts[name] = digest(output/name)
        return name

    def progress(phase):
        state['phase'], state['elapsed_seconds'] = phase, time.monotonic()-started
        state['input_attempts'] = [json.loads(x) for x in inputs.attempt_receipts]
        atomic_json(output/'state.json', state, replace=True)
        if state['elapsed_seconds'] > 259200:
            raise TimeoutError('whole comparison wall limit')
        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > d['resources']['comparison_output_bytes']:
            raise MemoryError('comparison output byte limit')
        if shutil.disk_usage(output).free < 1024**3:
            raise MemoryError('remaining output storage below 1GiB safety margin')
        if any(digest(p) != h for p, h in source_pins.items()):
            raise ValueError('dependency source changed during study')

    learner = ActualLearners(inputs, identity, d, q, device=device)

    def fit_one(key, family, config, seed, cases, steps):
        state['attempted_fits'].append(key)
        progress('fit/'+key)
        result, schedule = learner.fit(family, config, seed, cases, steps)
        state['returned_fits'].append(key)
        state['last_returned_fit'] = dict(fit_key=key, receipt=copy.deepcopy(result.receipt), schedule=schedule)
        folder = 'fits/'+key
        checkpoint, training = folder+'/predictor.pt', folder+'/training.pt'
        result.predictor.save(output/checkpoint)
        artifacts[checkpoint] = digest(output/checkpoint)
        result.save_training(output/training)
        artifacts[training] = digest(output/training)
        receipt = copy.deepcopy(result.receipt)
        objectives = [r.get('postupdate_objective', r.get('accepted_state', {}).get('objective')) for r in receipt['history']]
        objective_values = [v for v in objectives if isinstance(v, (int, float))]
        diagnostic = dict(last20=objective_values[-20:], gradient_norms=[r.get('gradient_norm') for r in receipt['history']],
                          interpretation='plateau diagnostic only; no optimum certificate')
        if len(objective_values) >= 40:
            before = statistics.median(objective_values[-40:-20])
            diagnostic['relative_median_change'] = None if before == 0 else (statistics.median(objective_values[-20:])-before)/abs(before)
        name = publish(folder+'/receipt.json', dict(fit_key=key, family=family, config=config, seed=seed,
            fit_cases=list(cases), schedule=schedule, receipt=receipt, diagnostics=diagnostic,
            checkpoint=checkpoint, training_state=training))
        fits[key] = name
        if receipt['status'] != 'completed_finite_schedule' or receipt.get('failure') or receipt['work']['steps_committed'] != steps or len(receipt['history']) != steps:
            raise RuntimeError('required fit incomplete; saved last state: '+key)
        state['committed_fits'].append(key)
        # Drop training/model copies before reload; preserve actual terminal files.
        del result
        progress('fit_saved/'+key)
        return checkpoint

    try:
        publish('design.json', d)
        publish('source_pins.json', source_pins)
        publish('qualification.json', q)
        publish('provenance.json', dict(native=identity.native_identity(), function=identity.function_identity()))
        inner = {}
        for family in FAMILIES:
            inner[family] = []
            for config in (0, 1):
                scores = []
                for held in FIT_IDS:
                    cases = tuple(c for c in FIT_IDS if c != held)
                    key = f'inner/{family}/{config}/{held}'
                    checkpoint = fit_one(key, family, config, 41, cases, d['resources']['inner_steps'])
                    predictor = learner.reload(family, output/checkpoint)
                    evidence = learner.evidence(held)
                    prediction = predictor.predict(evidence, requested_contract=d['observation_contract'])
                    envelope = _validated_prediction(prediction, evidence, d, held, family)
                    values = _rows(envelope.mean)
                    truth = inputs.supervision(held)
                    score = _mse(values, truth)
                    scores.append(score)
                    publish('inner_predictions/'+key+'.json', dict(**_identity(evidence, d, held),
                        mean=values, counts=_rows(truth.counts), observed=truth.observed.detach().cpu().tolist(), risk=score))
                    del predictor, prediction, envelope, evidence, truth
                    progress('inner_scored/'+key)
                inner[family].append(math.fsum(scores)/4)
        choices = {f: 1 if inner[f][1] < inner[f][0]-1e-12 else 0 for f in FAMILIES}
        publish('selection.json', dict(configs=choices, equal_fold_risks=inner,
            selection='F-only; listed config wins ties within absolute1e-12; historical panel adaptive'))
        final_paths = {}
        for family in FAMILIES:
            for seed in SEEDS:
                final_paths[(family, seed)] = fit_one(f'final/{family}/{seed}', family, choices[family], seed, FIT_IDS, d['resources']['final_steps'])
        fitting_supervision = [inputs.supervision(c) for c in FIT_IDS]
        constant = _constant(fitting_supervision)
        publish('constant.json', dict(gene_ids=d['panel']['gene_ids'], mean=constant,
                                      weighting='equal fitting groups, observed-entry risk weights', fit_cases=list(FIT_IDS)))
        del fitting_supervision
        for case in HELD_IDS:
            evidence = learner.evidence(case)
            axis = _identity(evidence, d, case)
            for family in FAMILIES:
                values = []
                for seed in SEEDS:
                    predictor = learner.reload(family, output/final_paths[(family, seed)])
                    prediction = predictor.predict(evidence, requested_contract=d['observation_contract'])
                    envelope = _validated_prediction(prediction, evidence, d, case, family)
                    mean = _rows(envelope.mean)
                    values.append(mean)
                    key = f'{family}/seed_{seed}/{case}'
                    fields[key] = publish('predictions/'+key+'.json', dict(**axis, field_key=key,
                        mean=mean, model_identity=artifacts[final_paths[(family, seed)]],
                        source_identity=identity.native_identity(), work=json.loads(envelope.work_json),
                        checkpoint_reload_bytes=(output/final_paths[(family, seed)]).stat().st_size))
                    del predictor, prediction, envelope
                    progress('prediction/'+key)
                mean = [[math.fsum(v[i][j] for v in values)/3 for j in range(128)] for i in range(len(axis['native_ids']))]
                key = f'{family}/ensemble/{case}'
                fields[key] = publish('predictions/'+key+'.json', dict(**axis, field_key=key, mean=mean,
                    model_identity=[artifacts[final_paths[(family, s)]] for s in SEEDS], source_identity=identity.native_identity()))
            key = f'C/constant/{case}'
            fields[key] = publish('predictions/'+key+'.json', dict(**axis, field_key=key,
                mean=[list(constant) for _ in axis['native_ids']], model_identity=artifacts['constant.json'], source_identity=identity.native_identity()))
            del evidence
        progress('complete_prediction_publication')
        publish('input_attempts_pretruth.json', [json.loads(x) for x in inputs.attempt_receipts])
        publish('scene_identities.json', learner.evidence_identities)
        seal = dict(schema='virtualst.native_study.prediction_seal.v1', design_sha256=artifacts['design.json'],
                    artifacts=dict(artifacts), fields=fields, fits=fits)
        atomic_json(output/'prediction_seal.json', seal)
        verify_prediction_seal(output, seal)
        state['truth_provider_calls'] = 1  # persist intent BEFORE the once-only read
        progress('truth_call_committed')
        truth = inputs.release_truth_once(seal)
        if set(truth) != set(HELD_IDS):
            raise ValueError('all four truth cases required')
        truth_cases = {}
        for case in HELD_IDS:
            t = truth[case]
            axis = {k: read_json(output/fields[f'C/constant/{case}'])[k] for k in ('case_id','native_ids','gene_ids','group_id','observation_contract','source_kind','full_domain_id','canonical_C0_id','coordinate_id')}
            if tuple(t.native_ids) != tuple(axis['native_ids']) or tuple(t.gene_ids) != tuple(axis['gene_ids']) or t.group_id != axis['group_id'] or _contract(t.observation_contract) != axis['observation_contract']:
                raise ValueError('truth native/gene/group/observation identity changed')
            name = 'truth/'+case+'.json'
            atomic_json(output/name, dict(**axis, counts=_rows(t.counts), observed=t.observed.detach().cpu().tolist(), receipt=json.loads(t.receipt_json)))
            truth_cases[case] = dict(path=name, sha256=digest(output/name))
        atomic_json(output/'truth_seal.json', dict(prediction_seal_sha256=digest(output/'prediction_seal.json'), cases=truth_cases))
        atomic_json(output/'input_attempts_final.json', [json.loads(x) for x in inputs.attempt_receipts])
        progress('saved_only_audit')
        audit = saved_score(output)
        atomic_json(output/'saved_audit.json', audit)
        state['status'] = 'COMPLETE_ADAPTIVE_DEVELOPMENT_COMPARISON' if mode == 'REAL_ADAPTIVE' else 'COMPLETE_INVENTED_COMPUTATIONAL_ONLY'
        progress('complete')
        return audit
    except BaseException as exc:
        state.update(status='INCOMPLETE_NO_POSITIVE_CLAIM', failure=dict(type=type(exc).__name__, message=str(exc),
                     receipt=getattr(exc, 'receipt', None)), elapsed_seconds=time.monotonic()-started)
        state['input_attempts'] = [json.loads(x) for x in inputs.attempt_receipts]
        atomic_json(output/'state.json', state, replace=True)
        atomic_json(output/'failure.json', state)
        raise
