"""Explicit constructed I/O backend. Literal states only, no learning campaign."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .contracts import ARM_IDS, FIT_CASES, SCORE_CASES, ExecutionError, digest, json_write


@dataclass
class FixtureTruth:
    Y: np.ndarray
    M: np.ndarray
    support_ids: tuple
    gene_ids: tuple
    source_key: str
    case_id: str
    input_identity: str
    image_identity: str
    geometry_identity: str


class FixtureBackend:
    """An opt-in backend for sequence/persistence checks, with no optimizer path.

    Callers must explicitly declare the constructed mode. This class neither
    imports Torch nor decodes an image or biological count file. Its fixed values
    test I/O ordering and are not a model, benchmark, or scientific result.
    """
    constructed_backend=True

    def __init__(self, *, constructed=False, fit_status='MAX_STEPS'):
        if constructed is not True:
            raise ExecutionError('FIXTURE_OPT_IN','constructed=True is required')
        self.calls=[]
        self.fit_status=fit_status
        self.closed=False

    def _fixture(self,permit):
        if permit.mode != 'fixture':
            raise ExecutionError('BACKEND_MODE_MISMATCH','Fixture backend accepts fixture permits only')

    def cuda_interface(self,permit,output,ledger):
        self._fixture(permit)
        self.calls.append(('cuda',))
        ledger.add('constructed_cuda_calls')
        return dict(status='PASS',mode='constructed',model_loads=0,optimizer_updates=0,
                    biological_RNA_reads=0)

    def load_fitting(self,permit,ledger):
        self._fixture(permit)
        self.calls.append(('load_fitting',))
        ledger.add('constructed_fit_contexts')
        return SimpleNamespace(summary=dict(case_ids=list(FIT_CASES),kind='literal_constructed_context',
                                             actual_data=False,optimizer_updates=0))

    def close_fitting(self,context):
        self.calls.append(('close_fitting',))

    def fit(self,arm,context,permit,output,ledger):
        self._fixture(permit)
        arm_id=arm['id']
        self.calls.append(('fit',arm_id))
        path=Path(output)/'deployment'/arm_id
        json_write(path/'literal_state.json',dict(schema='virtualst.native_execution_stub_model.v001',kind='handwritten_constructed_state',arm_id=arm_id,
                    card_id=permit.card_id,values=[0.25,0.5,1.0],optimizer_updates=0))
        ledger.add('constructed_fit_stubs')
        return dict(artifact_dir=path,status=self.fit_status,state_valid=True,
                    details=dict(constructed=True,optimizer_updates=0,latest_accepted_state_retained=True))

    def _metadata(self,case_id,permit):
        case=permit.case(case_id)
        inputs={key:case[key] for key in ('image','selection')}
        supports=('literal-native-1','literal-native-2')
        genes=tuple(permit.card['panel']['gene_ids'])
        return dict(source_key=case['source_key'],support_ids=supports,gene_ids=genes,
                    input_identity=digest(dict(card_id=permit.card_id,case=case,
                        panel_identity=permit.card['panel']['identity'],gene_ids=list(genes))),
                    image_identity=digest(['literal_RGB',case_id,case['image']]),
                    geometry_identity=digest([case_id,case['window_side'],case['width'],case['height'],case['orientation']]),
                    neighbor_pairs=[[0,1]])

    def predict(self,arm,model_result,case_id,permit,output,ledger):
        self._fixture(permit)
        self.calls.append(('predict',arm['id'],case_id))
        ledger.add('constructed_prediction_stubs')
        metadata=self._metadata(case_id,permit)
        offset=(ARM_IDS.index(arm['id'])+1)*0.125
        mean=np.full((2,len(metadata['gene_ids'])),offset,dtype=np.float64)
        return dict(mean=mean,**metadata,cost=dict(constructed=True,model_forwards=0))

    def load_held(self,case_id,prediction_metadata,permit,gate,ledger):
        self._fixture(permit)
        gate.consume(permit.card_id,case_id)
        self.calls.append(('held',case_id))
        ledger.add('constructed_held_intakes')
        metadata=self._metadata(case_id,permit)
        shape=(2,len(metadata['gene_ids']))
        Y=np.ones(shape,dtype=np.float64)
        Y[0,0]=0.0
        M=np.ones(shape,dtype=np.bool_)
        if shape[1]>1:
            M[1,-1]=False;Y[1,-1]=np.nan
        metadata.pop('neighbor_pairs')
        return FixtureTruth(Y=Y,M=M,case_id=case_id,**metadata)

    def close(self):
        self.closed=True
        self.calls.append(('close',))
