"""Literal constructed backend; no source payload reads or model/learning calls."""
from pathlib import Path
from types import SimpleNamespace

from virtualst.he_st_native_execution_v001.adapter import Truth, card_case_binding_identity
from virtualst.he_st_native_execution_v001.contracts import digest, json_write, ExecutionError
from . import ARM_IDS, FIT_CASES


class FixtureBackend:
    constructed_backend = True
    def __init__(self):
        self.calls = []
    def cuda_interface(self, permit, output, ledger):
        if permit.mode != 'fixture':
            raise ExecutionError('FIXTURE_ONLY')
        self.calls.append(('cuda',))
        return dict(status='PASS', evidence_kind='CONSTRUCTED_REUSED_STAGE0',
            stage0=permit.card['stage0'], new_stage0_model_calls=0)
    def load_fitting(self, permit, ledger):
        self.calls.append(('load_fitting',))
        return SimpleNamespace(summary=dict(case_ids=list(FIT_CASES), kind='LITERAL_NO_RNA'))
    def fit(self, arm, context, permit, output, ledger):
        self.calls.append(('fit', arm['id']))
        directory = Path(output)/'deployment'/arm['id']
        json_write(directory/'literal_state.json', dict(schema='virtualst.native_execution_stub_model.v001',
            card_id=permit.card_id, arm_id=arm['id'], kind='handwritten_constructed_state',
            values=[.25, .5, 1.], optimizer_updates=0))
        return dict(artifact_dir=directory, status='MAX_STEPS', state_valid=True,
            details=dict(kind='CONSTRUCTED_ZERO_MODELS_AND_UPDATES'))
    def close_fitting(self, context):
        self.calls.append(('close_fitting',))
    def predict(self, arm, model_result, case_id, permit, output, ledger):
        import numpy as np
        self.calls.append(('predict', arm['id'], case_id))
        plan = next(row for row in permit.card['support_plan']['cases'] if row['case_id'] == case_id)
        case = permit.case(case_id)
        genes = permit.card['panel']['gene_ids']
        return dict(mean=np.full((len(plan['support_ids']), len(genes)), .25*(ARM_IDS.index(arm['id'])+1), dtype=np.float64),
            support_ids=plan['support_ids'], gene_ids=genes, source_key=case['source_key'],
            input_identity=card_case_binding_identity(permit.card, case_id),
            image_identity=digest(['CONSTRUCTED_IMAGE', case_id]), geometry_identity=digest(plan),
            neighbor_pairs=np.empty((0, 2), dtype=np.int64))
    def close(self):
        self.calls.append(('close',))
    def load_held(self, case_id, metadata, permit, gate, ledger):
        import numpy as np
        gate.consume(permit.card_id, case_id)
        self.calls.append(('held', case_id))
        shape = (len(metadata['support_ids']), len(metadata['gene_ids']))
        Y = np.ones(shape, dtype=np.float64); M = np.ones(shape, dtype=np.bool_)
        Y[0, 0] = 0.
        if shape[1] > 1:
            Y[-1, -1] = np.nan; M[-1, -1] = False
        count_identity = digest(dict(binding=metadata['input_identity'], counts=permit.case(case_id)['counts'],
            support_ids=metadata['support_ids'], gene_ids=metadata['gene_ids'],
            geometry_identity=metadata['geometry_identity'], assay=permit.card['assay'], support=permit.card['support']))
        return Truth(Y, M, tuple(metadata['support_ids']), tuple(metadata['gene_ids']),
            metadata['source_key'], case_id, metadata['input_identity'], metadata['geometry_identity'],
            metadata['image_identity'], count_identity)
