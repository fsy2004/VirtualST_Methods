"""Invented arithmetic/gate fixtures only; never reads the actual run or config."""
import builtins
import contextlib
import copy
import gzip
from hashlib import sha256
import importlib.util
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'verify_adaptive_actual_v002.py'
spec = importlib.util.spec_from_file_location('independent_adaptive_source', SOURCE)
v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)


class GateFixtures(unittest.TestCase):
    def test_import_inert_and_standard_library_only(self):
        code = """import builtins, importlib.util, pathlib
old = builtins.__import__
def guard(name, *a, **kw):
    if name == 'numpy' or name.startswith('virtualst'):
        raise AssertionError('Forbidden import before gate: '+name)
    return old(name, *a, **kw)
builtins.__import__ = guard
s = importlib.util.spec_from_file_location('inert', pathlib.Path(__import__('sys').argv[1]))
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
print('INERT_STDLIB_ONLY')
"""
        child = subprocess.run([sys.executable, '-c', code, str(SOURCE)], capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(child.stdout.strip(), 'INERT_STDLIB_ONLY')

    def fixture(self, root):
        expected = 'a'*64
        process = root/v.PROCESS_PATH; process.parent.mkdir(parents=True)
        process.write_text(json.dumps(dict(exit_code=0, config_sha256=expected)), encoding='utf-8-sig')
        resultpath = root/v.RUN_PATH/'result.json'; resultpath.parent.mkdir(parents=True)
        result = dict(status='ADAPTIVE_ACTUAL_COMPLETE', scientific_evidence=True,
            execution_kind='actual_scientific', input_material_kind='declared_actual_data',
            release_identity=dict(config_sha256=expected, schema='virtualst.query_adaptive.actual_release.v2',
                scientific_evidence=True, execution_kind='actual_scientific', fixture_root=None))
        resultpath.write_text(json.dumps(result), encoding='utf-8')
        return expected, process, resultpath, result

    def test_gate_bom_and_only_two_reads(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            root = Path(folder); expected, _, _, _ = self.fixture(root)
            reads = []; real = v.json_file
            def spy(path, *args):
                reads.append(path.relative_to(root).as_posix()); return real(path, *args)
            with patch.object(v, 'json_file', spy):
                v.completion_gate(root, expected)
            self.assertEqual(reads, [v.PROCESS_PATH, v.RUN_PATH+'/result.json'])
            self.assertFalse((root/v.CONFIG_PATH).exists())

    def test_gate_rejects_process_and_payload_before_config(self):
        for exitcode, configsha in ((None,'a'*64),(1,'a'*64),(False,'a'*64),(0,'b'*64),(0,None)):
            with self.subTest(exitcode=exitcode, sha=configsha), tempfile.TemporaryDirectory(dir=HERE) as folder:
                root = Path(folder); expected, process, _, _ = self.fixture(root)
                process.write_text(json.dumps(dict(exit_code=exitcode, config_sha256=configsha)))
                with self.assertRaises(ValueError):
                    v.completion_gate(root,expected)
        fields = [('status','IN_PROGRESS'),('scientific_evidence',False),('execution_kind','fixture'),('input_material_kind','invented_disk_fixture')]
        for key, value in fields:
            with self.subTest(key=key), tempfile.TemporaryDirectory(dir=HERE) as folder:
                root = Path(folder); expected, _, path, result = self.fixture(root); result[key] = value
                path.write_text(json.dumps(result))
                with self.assertRaises(ValueError):
                    v.completion_gate(root,expected)
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            root = Path(folder); expected,_,path,result = self.fixture(root)
            for key, value in (('config_sha256','b'*64),('scientific_evidence',False),('fixture_root','invented')):
                changed = copy.deepcopy(result); changed['release_identity'][key] = value; path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    v.completion_gate(root,expected)

    def test_main_closed_gate_creates_no_output_or_numpy_import(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            root = Path(folder); stream = io.StringIO(); old_import = builtins.__import__
            def guard(name, *args, **kwargs):
                if name == 'numpy' or name.startswith('virtualst'):
                    raise AssertionError('Numeric import before gate')
                return old_import(name, *args, **kwargs)
            with patch.object(v,'REPOSITORY',root), patch('builtins.__import__',guard), contextlib.redirect_stdout(stream):
                code = v.main(['--config-sha','a'*64])
            self.assertEqual(code,2); self.assertEqual(json.loads(stream.getvalue())['status'],'VERIFICATION_NOT_STARTED')
            self.assertFalse((root/v.CHECK_PATH).exists()); self.assertEqual(list(root.iterdir()),[])


class ArithmeticFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        cls.np = np

    def matching(self):
        # Exactly three disconnected original cardinal edges, not scientific RNA.
        return v.native_population(('0x0','0x1','0x3','1x3','3x0','3x1'))

    def test_matching_analytic_gain_and_negative_parent(self):
        np = self.np; pop = self.matching(); q=np.array([[0,.5,.5],[.25,0,.75],[4/7,3/7,0]])
        law=v.reconstruct_law(pop,q,np.array([0.,1.,4.]))
        expected={(0,1):(1/4,1/3),(0,2):(5/14,32/15),(1,2):(11/28,23/11)}
        for j,induced in enumerate(pop['induced']):
            np.testing.assert_allclose((law['p'][j],law['values'][j]),expected[induced],atol=1e-14)
        risk=v.risk_statistics(law['values'],law['p'],5/3)
        self.assertAlmostEqual(risk['design_expected_mse'],587/990,places=13)
        self.assertAlmostEqual(risk['design_bias'],0.,places=13)
        self.assertTrue(any(h['parent_value']<0 for row in law['histories'] for h in row))
        self.assertTrue((law['values']>=0).all())
        np.testing.assert_allclose(law['mean'],law['values'],atol=1e-13)

    def test_matching_losing_regime_preserved(self):
        np=self.np; pop=self.matching(); q=np.array([[0,.5,.5],[.25,0,.75],[.5,.5,0]])
        adaptive=v.reconstruct_law(pop,q,np.array([0.,1.,0.]))
        uniform=v.reconstruct_law(pop,np.array([[0,.5,.5],[.5,0,.5],[.5,.5,0]]),np.array([0.,1.,0.]))
        self.assertAlmostEqual(v.risk_statistics(adaptive['values'],adaptive['p'],1/3)['design_expected_mse'],1/15,places=13)
        self.assertAlmostEqual(v.risk_statistics(uniform['values'],uniform['p'],1/3)['design_expected_mse'],1/18,places=13)

    def test_full_and_incomplete_native_support_and_shared_padding(self):
        np=self.np; pop=v.native_population(tuple(f'{x}x{y}' for x in range(4) for y in range(4)))
        self.assertEqual(len(pop['edges']),24); self.assertEqual(len(pop['states']),647)
        N=len(pop['edges']); q=np.full((N,N),1/(N-1)); np.fill_diagonal(q,0)
        truth=np.arange(N,dtype=float); law=v.reconstruct_law(pop,q,truth)
        self.assertAlmostEqual(float(law['p'].sum()),1.,places=13)
        self.assertAlmostEqual(float(law['p']@law['values']),float(truth.mean()),places=12)
        self.assertTrue(any(abs(h['padding_probability']-1/13)<1e-14 for row in law['histories'] for h in row))
        self.assertTrue(any(h['padding_probability']==1 for row in law['histories'] for h in row))
        self.assertTrue(all(len(row)>=2 for row in pop['induced']))
        sparse=v.native_population(('0x0','0x1','0x3','1x3','3x0','3x1','2x3'))
        self.assertEqual(sparse['B'],4); self.assertFalse(sparse['census'])
        self.assertEqual(pop['states'],v.native_population(tuple(reversed(pop['ids'])))['states'])

    def test_constant_zero_and_census(self):
        np=self.np; pop=self.matching(); q=np.array([[0,.25,.75],[.5,0,.5],[.6,.4,0]])
        for constant in (0.,7.):
            law=v.reconstruct_law(pop,q,np.full(3,constant))
            np.testing.assert_allclose(law['values'],constant,atol=1e-13)
            self.assertAlmostEqual(v.risk_statistics(law['values'],law['p'],constant)['design_expected_mse'],0.,places=20)
        census=v.native_population(('0x0','0x1','1x0','1x1'))
        self.assertTrue(census['census']); law=v.reconstruct_law(census,None,np.array([1.,3.,5.,7.]))
        np.testing.assert_equal(law['values'],[4.]); np.testing.assert_equal(law['p'],[1.])
        with self.assertRaises(ValueError):
            v.native_population(('0x0','2x2'))

    def test_half_uniform_floor_root_and_invalid_q(self):
        np=self.np
        for scores in ((0.,1.,1.),(0.,0.,0.),(0.,1e-300,1e300),(0.,0.,16.,4.)):
            q=np.asarray(v.q_from_scores(scores,0)); self.assertEqual(q[0],0.)
            self.assertGreaterEqual(min(q[1:]),1/(2*(len(q)-1))-1e-15); self.assertAlmostEqual(q.sum(),1.,places=14)
        valid=np.array([[0,.5,.5],[.5,0,.5],[.5,.5,0.]])
        for bad in (valid[:2], valid+np.eye(3), np.array([[0,.1,.9],[.5,0,.5],[.5,.5,0.]]), valid*2):
            with self.assertRaises(ValueError):
                v.validate_q(bad,3)

    def test_equal_source_screen_and_zero_comparator(self):
        sources={c:{a:5. for a in v.ARMS} for c in v.EVAL_CASES}
        for c in v.EVAL_CASES: sources[c]['adaptive_rb']=4.
        primary={a:sum(sources[c][a] for c in v.EVAL_CASES)/4 for a in v.ARMS}
        self.assertTrue(v.expansion_screen(primary,sources)['passes_each_of_twelve'])
        primary['uniform_rb']=0.
        screen=v.expansion_screen(primary,sources)
        self.assertIsNone(screen['comparisons']['uniform_rb']['relative_mse_reduction'])
        self.assertFalse(screen['passes_each_of_twelve'])
        primary['uniform_rb']=5.; sources['H1']['no_rna_rb']=4.
        self.assertFalse(v.expansion_screen(primary,sources)['passes_each_of_twelve'])

    def test_native_six_columns_and_missing_not_zero(self):
        np=self.np
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            path=Path(folder)/'invented.tsv.gz'; genes=list(v.GENES)+['UNRELATED']
            with gzip.open(path,'wt',encoding='utf-8') as stream:
                stream.write('ID\t'+'\t'.join(genes)+'\n')
                stream.write('0x0\t1\t2\t3\t4\t5\t6\tnot_a_number\n')
                stream.write('0x1\t0\t0\t0\t0\t0\t0\tignore\n')
            spec=dict(header_columns=len(genes),ordered_gene_ids_sha256=sha256(json.dumps(tuple(genes),separators=(',',':')).encode()).hexdigest())
            counts=v.read_six_gene_counts(path,spec,['0x0','0x1'])
            np.testing.assert_equal(counts['0x0'],[1,2,3,4,5,6])
            with self.assertRaises(ValueError): v.read_six_gene_counts(path,spec,['0x0','0x2'])
            bad=dict(spec,ordered_gene_ids_sha256='b'*64)
            with self.assertRaises(ValueError): v.read_six_gene_counts(path,bad,['0x0'])

    def test_selection_retains_unavailable_and_archive_schema(self):
        np=self.np
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            root=Path(folder); path=root/'selection.tsv'
            path.write_text('x\ty\n0\t0\n0\t1\n5\t5\n',encoding='utf-8')
            bank=v.selection_bank(path,3,'E1',dict(support_ids=['0x0','0x1'],gene_ids=list(v.GENES)))
            self.assertEqual([r['eligible'] for r in bank],[True,False]); self.assertEqual(bank[1]['reason'],'no_internal_cardinal_edges')
            arraypath=root/'invented.npz'; np.savez_compressed(arraypath,ids=np.array(['0x0']),q=np.array([1.]))
            loaded=v.numeric_archive(arraypath,('ids','q')); self.assertEqual(loaded['ids'][0],'0x0')
            with self.assertRaises(ValueError): v.numeric_archive(arraypath,('q',))
            np.savez_compressed(root/'object.npz',bad=np.array([{}],dtype=object))
            with self.assertRaises(ValueError): v.numeric_archive(root/'object.npz')

    def journal_fixture(self, path):
        np=self.np; pop=self.matching(); census=v.native_population(('8x8','8x9'))
        plan=dict(adaptive_state_identity='adaptive-policy',no_rna_state_identity='noRNA-policy',
                  allowed_policy_identities=['adaptive-policy','noRNA-policy','uniform-policy'])
        records=[dict(index=5,query_id='E1:tile:0,0',prepared_identity='prepared-5'),
                 dict(index=6,query_id='E1:tile:2,2',prepared_identity='prepared-6')]
        q=np.array([[0,.5,.5],[.5,0,.5],[.5,.5,0.]])
        laws=v.reconstruct_law(pop,q,np.array([0.,1.,4.]))
        censuslaw=v.reconstruct_law(census,None,np.array([2.]))
        entries=[(records[0],pop,[laws,laws,laws]),(records[1],census,[censuslaw,censuslaw,censuslaw])]
        arrays={'ROI5_adaptive_q_by_pilot':q,'ROI5_no_rna_q_by_pilot':q}
        rows=[]
        for arm,policy in zip(v.NEW_ARMS[:3],['adaptive-policy','noRNA-policy','uniform-policy']):
            for record,pop,lawbank in entries:
                law=lawbank[0]
                for ordinal,state in enumerate(pop['states']):
                    aid=f'{arm}:{record["index"]}:{ordinal}'; events=[]; seen=[]
                    def event(name,**details): events.append(dict(index=len(events),event=name,**details))
                    def request(ids,stage):
                        rid=aid+':'+stage
                        event('REQUEST_ISSUED',stage=stage,endpoint_ids=list(ids),request_identity=rid)
                        seen.extend(ids)
                        event('REQUEST_OBSERVED',stage=stage,endpoint_ids=list(ids),unique_endpoint_count=len(seen))
                    mode='random_acquisition' if pop['census'] else 'exact_history_replay'
                    event('FROZEN_POLICY_AND_H_BOUND',prepared_identity=record['prepared_identity'],policy_identity=policy,mode=mode)
                    if pop['census']:
                        request(pop['active'],'census'); scores={}; hp=1.
                    else:
                        induced=pop['induced'][ordinal]; pilot,second=induced[:2]
                        request(pop['edges'][pilot],'pilot')
                        event('CONDITIONAL_LAW_FROZEN_BEFORE_SECOND_RNA',pilot_index=pilot,q=q[pilot].tolist(),conditional_law_identity='invented')
                        request([x for x in pop['edges'][second] if x not in seen],'second_edge')
                        padding=[x for x in state if x not in seen]
                        if padding: request(padding,'padding')
                        hp=q[pilot,second]/len(pop['edges'])
                        scores={str(i):[0. if f==i else 1. for f in range(len(pop['edges']))] for i in induced}
                    finalrequest=aid+':final'
                    event('FINAL_OBSERVATION_SEALED',endpoint_ids=sorted(state),request_identity=finalrequest)
                    event('FINAL_RB_RECONSTRUCTED',final_set_probability=law['p'][ordinal])
                    rows.append(dict(query_id=record['query_id'],S_ordinal=ordinal,arm=arm,acquisition_identity=aid,
                        final_counts_identity='invented-counts',final_request_identity=finalrequest,mode=mode,
                        policy_identity=policy,unique_endpoint_count=pop['B'],replayed_history_probability=hp,
                        probability_used_for_risk='actual final-S probability, not replay history probability',
                        events=events,conditional_scores=scores,compatible_histories=law['histories'][ordinal],diagnostic_residuals={}))
        self.write_journal(path,rows)
        return entries,arrays,plan,rows

    @staticmethod
    def write_journal(path,rows):
        with gzip.open(path,'wt',encoding='utf-8') as stream:
            for row in rows: stream.write(json.dumps(row)+'\n')

    def test_fresh_journal_native_order_q_provenance_and_reject_extra(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            path=Path(folder)/'invented_journal.jsonl.gz'; entries,arrays,plan,rows=self.journal_fixture(path)
            out=v.verify_journal(path,entries,arrays,plan,v.Residuals())
            self.assertEqual(out['rows'],12); self.assertEqual(out['fresh_acquisitions'],12)
            # Native row-major state order differs from broker lexicographic rows.
            self.assertTrue(any(tuple(sorted(s))!=s for s in entries[0][1]['states']))
            self.write_journal(path,rows+[{}])
            with self.assertRaises(ValueError): v.verify_journal(path,entries,arrays,plan,v.Residuals())
            poisoned=copy.deepcopy(rows); poisoned[0]['conditional_scores'][str(entries[0][1]['induced'][0][0])]=[0.,1.,100.]
            self.write_journal(path,poisoned)
            with self.assertRaises(ValueError): v.verify_journal(path,entries,arrays,plan,v.Residuals())
            self.write_journal(path,rows[:-1])
            with self.assertRaises(ValueError): v.verify_journal(path,entries,arrays,plan,v.Residuals())


if __name__=='__main__':
    unittest.main(verbosity=2)
