"""One-lease, five-arm H-only execution with an all-predictions RNA barrier."""
from pathlib import Path
import gc
import json

from . import contracts
from .artifacts import ArtifactStore
from .contracts import ARM_IDS, FIT_CASES, SCORE_CASES, ExecutionError, Ledger, canonical, digest, json_write


class ExecutionLedger(Ledger):
    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        with self.path.open('xb'):
            pass

    def event(self, stage, **fields):
        super().event(stage, **fields)
        row = dict(index=len(self.events)-1, **self.events[-1])
        raw = canonical(row) + b'\n'
        with self.path.open('ab') as stream:
            stream.write(raw)
        self.add('event_write_bytes',len(raw))


def _guard(permit, backend):
    # Import only the standard-library card module; never construct a backend here.
    from .card import ExecutionPermit
    if not isinstance(permit,ExecutionPermit):
        raise ExecutionError('INVALID_PERMIT','A validated execution permit is required')
    if permit.mode not in ('fixture','actual'):
        raise ExecutionError('INVALID_PERMIT','Unknown execution mode')
    flag = getattr(backend,'constructed_backend',None)
    if type(flag) is not bool or flag != (permit.mode == 'fixture'):
        raise ExecutionError('BACKEND_MODE_MISMATCH','Explicit constructed backend required only for fixture mode')
    permit.require('cuda_interface')
    if permit.mode == 'actual':
        for key in ('max_output_bytes','max_artifact_bytes','max_array_bytes','max_json_bytes'):
            if type(permit.card['limits'].get(key)) is not int or permit.card['limits'][key] <= 0:
                raise ExecutionError('INVALID_PERMIT','Actual artifact budgets must be frozen')


def _json_finite(value, status):
    try:
        canonical(value)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ExecutionError(status,'Non-finite or non-JSON backend metadata') from exc


def _fit_summary(summary):
    if not isinstance(summary,dict) or summary.get('case_ids') != list(FIT_CASES):
        raise ExecutionError('FIT_CONTEXT_INVALID','Summary must bind exactly fitting cases')
    def walk(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key in ('held','held_counts','held_case_ids','scoring_cases','score_case_ids'):
                    raise ExecutionError('FIT_CONTEXT_INVALID','Held observations in fit summary')
                if key == 'case_id' and item not in FIT_CASES:
                    raise ExecutionError('FIT_CONTEXT_INVALID','Non-fit case in fit summary')
                if key in ('case_ids','fitting_case_ids') and item != list(FIT_CASES):
                    raise ExecutionError('FIT_CONTEXT_INVALID','Non-fit case collection in summary')
                walk(item)
        elif isinstance(value,list):
            for item in value: walk(item)
    walk(summary)


def run_pipeline(permit, backend, *, output=None, lease=None, scoring_api=None, stage=None):
    """Run authorized stages automatically; retain failures without partial primary.

    A parent may acquire the one exclusive lease and supply it here. The same
    validated permit must verify that lease. No input/backend call precedes the
    strict permit/mode/stage guard, including in the CUDA-only case.
    """
    _guard(permit,backend)
    if stage not in (None, 'all', 'cuda_interface'):
        raise ExecutionError('INVALID_STAGE')
    if stage == 'all':
        permit.require('fit_predict_score')
    from .card import acquire_lease, verify_lease
    if lease is None:
        lease=acquire_lease(permit,output=output)
    out=Path(verify_lease(permit,lease)).resolve(strict=True)
    if output is not None and Path(output).resolve() != out:
        raise ExecutionError('LEASE_MISMATCH','Explicit output differs from acquired lease')
    ledger=ExecutionLedger(out/'events.jsonl')
    store=ArtifactStore(out,permit.card,ledger)
    models,predictions,truths,case_score_refs={},{case:{} for case in SCORE_CASES},{},{}
    context=None
    try:
        card_ref=store.json('card.json',permit.card,'card')
        ledger.event('STARTED',card_id=permit.card_id,mode=permit.mode)
        cuda=backend.cuda_interface(permit,out,ledger)
        _json_finite(cuda,'CUDA_INTERFACE_INVALID')
        if not isinstance(cuda,dict) or cuda.get('status') != 'PASS':
            raise ExecutionError('CUDA_INTERFACE_FAILED','Finite interface stage did not pass')
        ledger.event('CUDA_PASSED',details=cuda)
        store.bound_output()
        if stage == 'cuda_interface' or 'fit_predict_score' not in permit.allowed_stages:
            ledger.event('COMPLETE',status='PASS_STAGE')
            result=dict(schema='virtualst.native_execution_result.v001',status='PASS_STAGE',
                        card_id=permit.card_id,mode=permit.mode,card=card_ref,cuda=cuda,
                        source_digest=permit.card['source_digest'],panel_identity=permit.card['panel']['identity'],
                        events=store.pin(out/'events.jsonl','events'),costs=ledger.report())
            store.json('finalresult.json',result,'result')
            return result
        permit.require('fit_predict_score')
        context=backend.load_fitting(permit,ledger)
        summary=context.summary
        _json_finite(summary,'FIT_CONTEXT_INVALID')
        _fit_summary(summary)
        store.json('fitting_summary.json',summary,'fitting_summary')
        arms=permit.card['proposal']['arms']
        if not isinstance(arms,list) or [arm.get('id') for arm in arms] != list(ARM_IDS):
            raise ExecutionError('ARM_CONTRACT','Exact five config-bound arms and order required')
        results={}
        for arm in arms:
            arm_id=arm['id']
            model_result=backend.fit(arm,context,permit,out,ledger)
            models[arm_id]=store.model(arm_id,model_result)
            store.verify_ref(models[arm_id])
            # Keep references/metadata only, never the in-memory training model.
            results[arm_id]={key:model_result[key] for key in ('artifact_dir','status','state_valid','details') if key in model_result}
            ledger.event('MODEL_SEALED',arm_id=arm_id,status=model_result['status'])
        store.bound_output()
        if hasattr(backend,'close_fitting'):
            backend.close_fitting(context)
        context=None
        gc.collect()
        # Arm outer order permits exactly one H-only reload per arm backend cache.
        for arm in arms:
            arm_id=arm['id']
            for case in SCORE_CASES:
                item=backend.predict(arm,results[arm_id],case,permit,out,ledger)
                predictions[case][arm_id]=store.prediction(case,arm_id,item)
                store.verify_ref(predictions[case][arm_id])
                ledger.event('PREDICTION_SEALED',case_id=case,arm_id=arm_id)
                del item
        if hasattr(backend,'close'):
            backend.close()
        gate=contracts.observation_gate(permit.card_id,models,predictions,verify_ref=store.verify_ref)
        # All arms must share exactly the same pre-outcome native geometry/order.
        metadata={}
        for case in SCORE_CASES:
            rows=[store.verify_ref(predictions[case][arm]) for arm in ARM_IDS]
            keys=('source_key','input_identity','image_identity','geometry_identity','support_ids','gene_ids','neighbor_pairs','order_identity')
            if any(any(row[key]!=rows[0][key] for key in keys) for row in rows[1:]):
                raise ExecutionError('PREDICTION_IDENTITY_MISMATCH','Arms changed native case identity')
            metadata[case]=rows[0]
        seal=dict(schema='virtualst.native_execution_seal.v001',card_id=permit.card_id,
                  source_digest=permit.card['source_digest'],panel_identity=permit.card['panel']['identity'],
                  card=card_ref,models=models,predictions=predictions,gate_identity=gate.seal_identity,
                  held_counts_opened=False)
        seal_ref=store.json('seal.json',seal,'seal')
        ledger.event('ALL_PREDICTIONS_SEALED',seal_sha256=seal_ref['sha256'])
        store.bound_output()
        if scoring_api is None:
            from virtualst import he_st_native_scoring_v001 as scoring_api
        case_scores=[]
        for case in SCORE_CASES:
            opened_before=set(gate.opened)
            truth=backend.load_held(case,metadata[case],permit,gate,ledger)
            if set(gate.opened) != opened_before | {case}:
                raise ExecutionError('HELD_OBSERVATION_ORDER','Backend must consume the single-use gate')
            ledger.event('HELD_COUNTS_OPENED',case_id=case)
            truths[case]=store.truth(case,truth,metadata[case])
            del truth
            ledger.event('TRUTH_SEALED',case_id=case)
            truth_metadata,Y,M=store.read_truth(truths[case])
            persisted={}
            for arm in ARM_IDS:
                pred_metadata,persisted[arm]=store.read_prediction(predictions[case][arm])
                for key in ('source_key','input_identity','image_identity','geometry_identity','support_ids','gene_ids','neighbor_pairs','order_identity'):
                    if pred_metadata[key] != truth_metadata[key]:
                        raise ExecutionError('TRUTH_IDENTITY_MISMATCH','Persisted truth/prediction disagreement')
            score=scoring_api.score_case(case,Y,M,persisted,support_ids=truth_metadata['support_ids'],
                    gene_ids=truth_metadata['gene_ids'],source_key=truth_metadata['source_key'],
                    expected_arms=ARM_IDS,neighbor_pairs=truth_metadata['neighbor_pairs'])
            _json_finite(score,'SCORING_INVALID')
            case_score_refs[case]=store.json('scores/'+case+'.json',score,'score',case_id=case)
            case_scores.append(store.read_json(case_score_refs[case]))
            ledger.event('SCORED',case_id=case)
            del Y,M,persisted
        aggregate=scoring_api.aggregate_scores(case_scores,candidate_arm=contracts.CANDIDATE_ARM,
                    primary_arm=contracts.PRIMARY_ARM,expected_case_ids=SCORE_CASES,expected_arms=ARM_IDS,
                    target_percent=30.,minimum_percent=20.)
        _json_finite(aggregate,'SCORING_INVALID')
        aggregate_ref=store.json('aggregate.json',aggregate,'aggregate')
        if set(gate.opened) != set(SCORE_CASES):
            raise ExecutionError('HELD_OBSERVATION_ORDER','Every held case must be retained')
        ledger.event('COMPLETE',status='PASS')
        result=dict(schema='virtualst.native_execution_result.v001',status='PASS',card_id=permit.card_id,
                    source_digest=permit.card['source_digest'],panel_identity=permit.card['panel']['identity'],
                    mode=permit.mode,card=card_ref,cuda=cuda,seal=seal_ref,models=models,predictions=predictions,
                    truths=truths,case_scores=case_score_refs,aggregate=aggregate_ref,
                    events=store.pin(out/'events.jsonl','events'),costs=ledger.report())
        store.json('finalresult.json',result,'result')
        store.bound_output()
        return result
    except BaseException as exc:
        status=getattr(exc,'status','EXECUTION_FAILED')
        # No aggregate/result is published on a failed scientific sequence.
        failure=dict(schema='virtualst.native_execution_failure.v001',status=status,
                     card_id=permit.card_id,mode=permit.mode,error_type=type(exc).__name__,
                     detail=str(exc),models=models,predictions=predictions,truths=truths,
                     case_scores=case_score_refs,costs=ledger.report())
        try:
            json_write(out/'failure.json',failure)
        finally:
            if context is not None and hasattr(backend,'close_fitting'):
                backend.close_fitting(context)
            if hasattr(backend,'close'):
                backend.close()
        raise
