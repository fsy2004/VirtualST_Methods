"""Invented metadata regressions; no config, arrays, model, truth or fit reads."""
from pathlib import Path
import copy
import importlib.util
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('checker_metadata_fixture',
    ROOT/'tools/research_hub_20261016/verify_adaptive_actual_v006.py')
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


class MetadataRegression(unittest.TestCase):
    def test_configuration_canonical_UTF8_has_terminal_LF_only(self):
        value={'b':[1.0,True],'a':'\u03bc'}
        self.assertEqual(checker.configuration_bytes(value),
                         '{"a":"\u03bc","b":[1.0,true]}\n'.encode('utf-8'))
        self.assertEqual(checker.encoded({'b':1,'a':2}),b'{"a":2,"b":1}')

    def test_actual_stage_contract_and_order_rejects_corruption(self):
        # Only invented structural metadata, with the exact frozen producer names.
        barrier={'models':{k:[] for k in checker.MODELS},
                 'fields':{'case_plan:'+c:[] for c in checker.ALL_CASES}}
        ids=[('model',k) for k in checker.MODELS]+[
            ('field','case_plan:'+c) for c in checker.ALL_CASES]
        audit=[dict(index=i,event=k+'_registered',artifact_id=name)
               for i,(k,name) in enumerate(ids)]
        audit.append(dict(index=len(audit),event='barrier_sealed',receipt_sha256='inventedhash'))
        events=['ALL_H_MODELS_POLICIES_AND_EIGHT_PLANS_SEALED_BEFORE_HELD_DECODE']
        stages=[dict(stage='all_H_model_policy_barrier',status='complete')]
        for c in checker.EVAL_CASES:
            events.extend(['isolated_held_simulator:'+c,'case_predictions_persisted:'+c])
            stages.extend(dict(stage=k+':'+c,status='complete') for k in
                ('held_simulator_decode_once','sparse_adaptive_rb_predictions',
                 'sparse_no_rna_rb_predictions','sparse_uniform_rb_predictions',
                 'persist_all_source_law_predictions'))
        events.extend(['ALL_CASE_PREDICTIONS_AND_ACTUAL_LAWS_PERSISTED_BEFORE_ANY_TRUTH_OR_BASELINE_SCORE',
                       'cached_fixed_control_JSON_first_numeric_access_after_all_predictions'])
        stages.append(dict(stage='postprediction_cached_fixed_control_validation',status='complete'))
        stages.extend(dict(stage='separate_full_truth_scoring:'+c,status='complete')
                      for c in checker.EVAL_CASES)
        release={'config_sha256':'inventedconfig'}
        result=dict(preassay_barrier_audit=audit,held_simulator_decoded_once_cases=list(checker.EVAL_CASES),
                    events=events,costs={'stages':stages},release_identity=release,
                    cached_control_pins={},new_arms=list(checker.NEW_ARMS),raw_unclipped_RB=True,
                    raw_direct_preserved_with_separate_range_control=True)
        saved={'prediction_barrier.json':barrier,
               'actual_release_lease.json':dict(one_invocation=True,retry_allowed=False,
                                               release=release,nonce='inventednonce'),
               'invocation_started.json':dict(retry_allowed=False,nonce='inventednonce',
                                              config_sha256='inventedconfig')}
        with patch.object(checker,'json_file',side_effect=lambda p:saved[p.name]), \
             patch.object(checker,'verify_pin'), \
             patch.object(checker,'digest',return_value='inventedhash'):
            self.assertEqual(checker.verify_workflow(ROOT,{'baseline':{}},result),barrier)
            for kind in ('duplicate','preseal','missinglaw'):
                bad=copy.deepcopy(result)
                if kind=='duplicate': bad['costs']['stages'].append(bad['costs']['stages'][2])
                elif kind=='preseal':
                    rows=bad['costs']['stages'];rows[0],rows[1]=rows[1],rows[0]
                else:
                    bad['costs']['stages']=[r for r in bad['costs']['stages']
                        if r['stage']!='sparse_no_rna_rb_predictions:E1']
                with self.subTest(kind=kind),self.assertRaises(ValueError):
                    checker.verify_workflow(ROOT,{'baseline':{}},bad)


if __name__=='__main__': unittest.main()
