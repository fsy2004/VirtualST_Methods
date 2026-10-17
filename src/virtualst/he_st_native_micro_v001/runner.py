"""One three-arm micro attempt, with twelve H-only predictions before held RNA."""
import gc
from pathlib import Path

from virtualst.he_st_native_execution_v001.artifacts import ArtifactStore
from virtualst.he_st_native_execution_v001.contracts import ExecutionError, ObservationGate, digest, json_write
from virtualst.he_st_native_execution_v001.runner import ExecutionLedger, _fit_summary, _json_finite
from . import ARM_IDS, SCORE_CASES, CANDIDATE_ARM, PRIMARY_ARM, RESULT_SCHEMA, SEAL_SCHEMA


def observation_gate(card_id, models, predictions, *, verify_ref, support_plan):
    if set(models) != set(ARM_IDS) or set(predictions) != set(SCORE_CASES):
        raise ExecutionError('INCOMPLETE_MICRO_SEAL', 'Exactly three fits/four cases required')
    refs = []
    for arm in ARM_IDS:
        ref = models[arm]
        if ref.get('kind') != 'model' or ref.get('arm_id') != arm or ref.get('card_id') != card_id:
            raise ExecutionError('INCOMPLETE_MICRO_SEAL', 'Model key/identity mismatch')
        verify_ref(ref); refs.append(ref)
    plans = {row['case_id']: row for row in support_plan['cases']}
    keys = ('source_key', 'input_identity', 'image_identity', 'geometry_identity',
            'support_ids', 'gene_ids', 'neighbor_pairs', 'order_identity')
    metadata = {}
    for case in SCORE_CASES:
        if set(predictions[case]) != set(ARM_IDS):
            raise ExecutionError('INCOMPLETE_MICRO_SEAL', 'Exactly twelve predictions required')
        rows = []
        for arm in ARM_IDS:
            ref = predictions[case][arm]
            if (ref.get('kind') != 'prediction' or ref.get('case_id') != case
                    or ref.get('arm_id') != arm or ref.get('card_id') != card_id):
                raise ExecutionError('INCOMPLETE_MICRO_SEAL', 'Prediction key/identity mismatch')
            rows.append(verify_ref(ref)); refs.append(ref)
        if (any(any(row[key] != rows[0][key] for key in keys) for row in rows[1:])
                or rows[0]['support_ids'] != plans[case]['support_ids']):
            raise ExecutionError('MICRO_SUPPORT_IDENTITY', 'Arms differ from frozen support plan')
        metadata[case] = rows[0]
    return ObservationGate(card_id, SCORE_CASES, digest({'references': refs, 'support_plan': support_plan})), metadata


def run_pipeline(permit, backend, *, lease=None, scoring_api=None):
    from .card import MicroPermit, acquire_lease, verify_lease
    if not isinstance(permit, MicroPermit):
        raise ExecutionError('MICRO_PERMIT_REQUIRED')
    permit.require('cuda_interface'); permit.require('fit_predict_score')
    if getattr(backend, 'constructed_backend', None) is not (permit.mode == 'fixture'):
        raise ExecutionError('BACKEND_MODE_MISMATCH')
    if [arm['id'] for arm in permit.card['proposal']['arms']] != list(ARM_IDS):
        raise ExecutionError('MICRO_ARMS')
    if lease is None:
        lease = acquire_lease(permit)
    out = Path(verify_lease(permit, lease))
    ledger = ExecutionLedger(out/'events.jsonl')
    store = ArtifactStore(out, permit.card, ledger)
    models, predictions, truths, scores = {}, {case: {} for case in SCORE_CASES}, {}, {}
    context = None
    try:
        card_ref = store.json('card.json', permit.card, 'card')
        ledger.event('STARTED', card_id=permit.card_id, mode=permit.mode, experiment_kind='native_micro_v001')
        plan_ref = store.json('support_plan.json', permit.card['support_plan'], 'support_plan')
        ledger.event('ALL_SUPPORT_PLANS_SEALED', support_plan_sha256=plan_ref['sha256'])
        cuda = backend.cuda_interface(permit, out, ledger)
        _json_finite(cuda, 'STAGE0_RECEIPT_INVALID')
        if not isinstance(cuda, dict) or cuda.get('status') != 'PASS':
            raise ExecutionError('STAGE0_RECEIPT_INVALID')
        ledger.event('CUDA_PASSED', details=cuda)
        context = backend.load_fitting(permit, ledger)
        _json_finite(context.summary, 'FIT_CONTEXT_INVALID'); _fit_summary(context.summary)
        store.json('fitting_summary.json', context.summary, 'fitting_summary')
        results = {}
        arms = permit.card['proposal']['arms']
        for arm in arms:
            result = backend.fit(arm, context, permit, out, ledger)
            models[arm['id']] = store.model(arm['id'], result)
            store.verify_ref(models[arm['id']])
            results[arm['id']] = {key: result[key] for key in ('artifact_dir', 'status', 'state_valid', 'details') if key in result}
            ledger.event('MODEL_SEALED', arm_id=arm['id'], status=result['status'])
        store.bound_output()
        if hasattr(backend, 'close_fitting'):
            backend.close_fitting(context)
        context = None; gc.collect()
        for arm in arms:
            for case in SCORE_CASES:
                item = backend.predict(arm, results[arm['id']], case, permit, out, ledger)
                predictions[case][arm['id']] = store.prediction(case, arm['id'], item)
                store.verify_ref(predictions[case][arm['id']])
                ledger.event('PREDICTION_SEALED', case_id=case, arm_id=arm['id'])
                del item
        if hasattr(backend, 'close'):
            backend.close()
        gate, metadata = observation_gate(permit.card_id, models, predictions,
            verify_ref=store.verify_ref, support_plan=permit.card['support_plan'])
        seal = dict(schema=SEAL_SCHEMA, card_id=permit.card_id, source_digest=permit.card['source_digest'],
            panel_identity=permit.card['panel']['identity'], card=card_ref, support_plan=plan_ref,
            models=models, predictions=predictions, gate_identity=gate.seal_identity,
            held_counts_opened=False, expected_arms=list(ARM_IDS), expected_prediction_count=12)
        seal_ref = store.json('seal.json', seal, 'seal')
        ledger.event('ALL_PREDICTIONS_SEALED', seal_sha256=seal_ref['sha256'])
        store.bound_output()
        if scoring_api is None:
            from virtualst import he_st_native_scoring_v001 as scoring_api
        case_scores = []
        for case in SCORE_CASES:
            before = set(gate.opened)
            truth = backend.load_held(case, metadata[case], permit, gate, ledger)
            if set(gate.opened) != before | {case}:
                raise ExecutionError('HELD_OBSERVATION_ORDER')
            ledger.event('HELD_COUNTS_OPENED', case_id=case)
            truths[case] = store.truth(case, truth, metadata[case]); del truth
            ledger.event('TRUTH_SEALED', case_id=case)
            truth_metadata, Y, M = store.read_truth(truths[case])
            means = {}
            for arm in ARM_IDS:
                row, means[arm] = store.read_prediction(predictions[case][arm])
                for key in ('source_key', 'input_identity', 'image_identity', 'geometry_identity',
                            'support_ids', 'gene_ids', 'neighbor_pairs', 'order_identity'):
                    if row[key] != truth_metadata[key]:
                        raise ExecutionError('TRUTH_IDENTITY_MISMATCH')
            score = scoring_api.score_case(case, Y, M, means, support_ids=truth_metadata['support_ids'],
                gene_ids=truth_metadata['gene_ids'], source_key=truth_metadata['source_key'],
                expected_arms=ARM_IDS, neighbor_pairs=truth_metadata['neighbor_pairs'])
            _json_finite(score, 'SCORING_INVALID')
            scores[case] = store.json('scores/'+case+'.json', score, 'score', case_id=case)
            case_scores.append(store.read_json(scores[case])); ledger.event('SCORED', case_id=case)
            del Y, M, means
        aggregate = scoring_api.aggregate_scores(case_scores, candidate_arm=CANDIDATE_ARM,
            primary_arm=PRIMARY_ARM, expected_case_ids=SCORE_CASES, expected_arms=ARM_IDS,
            target_percent=30., minimum_percent=20.)
        _json_finite(aggregate, 'SCORING_INVALID')
        aggregate_ref = store.json('aggregate.json', aggregate, 'aggregate')
        if set(gate.opened) != set(SCORE_CASES):
            raise ExecutionError('HELD_OBSERVATION_ORDER')
        ledger.event('COMPLETE', status='PASS')
        result = dict(schema=RESULT_SCHEMA, status='PASS', card_id=permit.card_id,
            source_digest=permit.card['source_digest'], panel_identity=permit.card['panel']['identity'],
            mode=permit.mode, card=card_ref, support_plan=plan_ref, cuda=cuda, seal=seal_ref,
            models=models, predictions=predictions, truths=truths, case_scores=scores,
            aggregate=aggregate_ref, events=store.pin(out/'events.jsonl', 'events'), costs=ledger.report(),
            expected_arms=list(ARM_IDS), scientific_scope='Adaptive sampled-support micro only')
        store.json('finalresult.json', result, 'result'); store.bound_output()
        return result
    except BaseException as exc:
        failure = dict(schema='virtualst.native_micro_failure.v001', status=getattr(exc, 'status', 'MICRO_FAILED'),
            card_id=permit.card_id, mode=permit.mode, error_type=type(exc).__name__, detail=str(exc),
            models=models, predictions=predictions, truths=truths, case_scores=scores, costs=ledger.report())
        try:
            json_write(out/'failure.json', failure)
        finally:
            if context is not None and hasattr(backend, 'close_fitting'):
                backend.close_fitting(context)
            if hasattr(backend, 'close'):
                backend.close()
        raise
