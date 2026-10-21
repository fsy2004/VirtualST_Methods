"""Invented complete-bank pass/checkpoint contracts; ROOT alone executes."""
import math
import os
import unittest

import torch

from _fixtures import BASE,factory,make_session
from virtualst.native_response_optimized_v001.imaging import ImageEngine
from virtualst.native_response_optimized_v001.preparation import prepare_native,prepare_H
from virtualst.native_response_optimized_v001.model import DirectPredictor
from virtualst.native_response_optimized_v001.learning import (_direct_case,_optimizer,_risk,
    _snapshot,_transaction)


class ImageBankPassContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def fixture(self,name):
        directory,session,stores,config,limits,ledger=make_session('imagebank_pass_v003_'+name)
        engine=ImageEngine(factory,device='cpu',base_reference=BASE,limits=limits,ledger=ledger)
        bank=engine.prepare(session.H_only(),('b0','b1','b2'),directory/'bank',math.inf)
        return directory,session,config,limits,ledger,engine,bank

    def full_hash_bytes(self,bank):
        total=bank._meta_record['bytes']
        for cid in bank.case_ids:
            case=bank._source.case(cid)
            total+=case.metadata['image']['bytes']+sum(pin['bytes'] for pin,_ in case._ancillary)
            total+=sum(spec['bytes'] for shard in bank._meta['shards'][cid]
                       for spec in shard['members'].values())
        return total

    def mutate(self,path):
        before=path.stat()
        with path.open('r+b') as stream:
            stream.seek(-1,2);old=stream.read(1);stream.seek(-1,2)
            stream.write(bytes([old[0]^1]))
        # A deterministic observable snapshot change, without a sleep/timing test.
        os.utime(path,ns=(before.st_atime_ns,before.st_mtime_ns+10000000))

    def member(self,bank,cid,name='descriptor'):
        return bank.directory/bank._meta['shards'][cid][0]['members'][name]['file']

    def assert_closed(self,bank):
        self.assertFalse(bank.in_pass);self.assertEqual(bank._pass_frames,[])
        self.assertIsNone(bank._pass_token);self.assertIsNone(bank._pass_snapshots)

    def test_outside_validation_and_private_live_helper_both_hash_complete_bank_and_H(self):
        directory,session,config,limits,ledger,engine,bank=self.fixture('outside')
        expected=self.full_hash_bytes(bank);before=ledger.counts['full_hash_bytes']
        entries=ledger.counts['imagebank_full_validation_entries']
        bank.validate();bank._validate_live()
        self.assertEqual(ledger.counts['full_hash_bytes']-before,2*expected)
        self.assertEqual(ledger.counts['imagebank_full_validation_entries']-entries,2)
        self.assert_closed(bank)

    def test_nested_subset_and_inherited_rosters_keep_one_token_without_recursive_full_hashes(self):
        directory,session,config,limits,ledger,engine,bank=self.fixture('nested')
        expected=bank.descriptor_rows('b0',0,2)
        full_before=ledger.counts['imagebank_full_validation_entries']
        with bank.lease(('b0','b1')):
            token=bank.pass_token;snapshots=bank._pass_snapshots
            hashes=ledger.counts['full_hash_bytes']
            bank.validate()
            with bank.lease(('b0',)):
                self.assertEqual(bank.pass_case_ids,('b0',));self.assertEqual(bank.pass_token,token)
                self.assertIs(bank._pass_snapshots,snapshots)
                torch.testing.assert_close(bank.descriptor_rows('b0',0,2),expected,atol=0,rtol=0)
                bank.validate()
            with bank.lease():self.assertEqual(bank.pass_case_ids,('b0','b1'))
            self.assertEqual(bank.pass_token,token)
            self.assertEqual(ledger.counts['full_hash_bytes'],hashes)
            self.assertEqual(ledger.counts['imagebank_full_validation_entries']-full_before,1)
        self.assertEqual(ledger.counts['imagebank_full_validation_entries']-full_before,2)
        self.assert_closed(bank)

    def test_nested_roster_expansion_and_numeric_read_outside_top_roster_fail_closed(self):
        for mode in ('expand','read'):
            directory,session,config,limits,ledger,engine,bank=self.fixture('scope_'+mode)
            with self.assertRaisesRegex(ValueError,'subset|roster'):
                with bank.lease(('b0','b1')):
                    with bank.lease(('b0',)):
                        if mode=='expand':
                            with bank.lease(('b1',)):self.fail('Expanded an enclosing numeric roster')
                        else:bank.descriptor_rows('b1',0,1)
            self.assert_closed(bank);self.assertTrue(bank._invalid)
            with self.assertRaises(ValueError):bank.validate()

    def test_used_shard_digest_rejects_mutation_inside_pass_without_a_whole_bank_scan(self):
        directory,session,config,limits,ledger,engine,bank=self.fixture('used')
        with self.assertRaises(ValueError):
            with bank.lease(('b0',)):
                returns=ledger.counts.get('imagebank_read_returns',0)
                self.mutate(self.member(bank,'b0','local'))
                bank.rows('b0',0,1)
        self.assertEqual(ledger.counts.get('imagebank_read_returns',0),returns)
        self.assertTrue(bank._invalid);self.assert_closed(bank)

    def test_unused_out_of_roster_shard_mutation_is_rejected_by_live_whole_bank_stats(self):
        directory,session,config,limits,ledger,engine,bank=self.fixture('unused')
        with self.assertRaises(ValueError):
            with bank.lease(('b0',)):
                before=ledger.counts['full_hash_bytes']
                self.mutate(self.member(bank,'b2'))
                bank.validate()
        self.assertEqual(ledger.counts['full_hash_bytes'],before)
        self.assertGreater(ledger.counts['imagebank_live_validation_failures'],0)
        self.assertTrue(bank._invalid);self.assert_closed(bank)

    def test_checkpoint_forces_all_original_H_and_bank_hashes_inside_narrow_pass(self):
        directory,session,config,limits,ledger,engine,bank=self.fixture('checkpoint')
        expected=self.full_hash_bytes(bank)
        with bank.lease(('b0',)):
            token=bank.pass_token;snapshots=bank._pass_snapshots
            before=ledger.counts['full_hash_bytes'];full=ledger.counts['imagebank_full_validation_entries']
            bank.validate();self.assertEqual(ledger.counts['full_hash_bytes'],before)
            bank.verify_checkpoint()
            self.assertEqual(ledger.counts['full_hash_bytes']-before,expected)
            self.assertEqual(ledger.counts['imagebank_full_validation_entries']-full,1)
            self.assertEqual(ledger.counts['imagebank_checkpoint_entries'],1)
            self.assertEqual(ledger.counts['imagebank_checkpoint_returns'],1)
            self.assertEqual(bank.pass_token,token);self.assertIs(bank._pass_snapshots,snapshots)
        self.assert_closed(bank)

    def test_live_pass_rejects_changed_cached_metadata_binding(self):
        directory,session,config,limits,ledger,engine,bank=self.fixture('metadata')
        with self.assertRaisesRegex(ValueError,'binding'):
            with bank.lease(('b0',)):
                bank._meta['image_spec']['embedding_dim']+=1
                bank.validate()
        self.assertTrue(bank._invalid);self.assert_closed(bank)

    def test_live_pass_retains_original_H_guards_for_cases_outside_numeric_roster(self):
        directory,session,config,limits,ledger,engine,bank=self.fixture('original_H')
        with self.assertRaises(ValueError):
            with bank.lease(('b0',)):
                before=ledger.counts['full_hash_bytes']
                self.mutate(session.case('b2').image_path)
                bank.validate()
        self.assertEqual(ledger.counts['full_hash_bytes'],before)
        self.assertTrue(bank._invalid);self.assert_closed(bank)

    def test_real_direct_transaction_checkpoint_failure_rolls_back_before_commit(self):
        directory,session,config,limits,ledger,engine,bank=self.fixture('rollback')
        B=('b0','b2');fired=[]
        with self.assertRaises(ValueError):
            with bank.lease(B):
                prep=prepare_native(session,bank,B,config=config,limits=limits,ledger=ledger,deadline=math.inf)
                prepared={cid:prepare_H(session.case(cid),bank,prep,config=config,limits=limits,
                    ledger=ledger,deadline=math.inf) for cid in B}
                model=DirectPredictor(prep,config,engine);opt=_optimizer(model,config)
                before=_snapshot(model,opt)
                def backward():
                    return sum(_direct_case(model,prepared[cid],bank,session,prep,limits,ledger,
                        math.inf,backward=True) for cid in B)
                def inject(stage,index,active):
                    with torch.no_grad():active.output_layer.bias.add_(.01)
                    torch.rand(3);self.mutate(self.member(bank,'b1'));fired.append(True)
                _transaction(model,opt,prepared,bank,session,config,limits,ledger,math.inf,
                    stage='imagebank_checkpoint_failure',index=0,backward=backward,
                    verify=lambda:_risk(model,prepared,bank,session,limits,ledger,math.inf)[0],
                    failure_hook=inject)
        self.assertEqual(fired,[True]);after=_snapshot(model,opt)
        for key in ('parameters','buffers','gradients'):
            for name,value in before[key].items():
                self.assertEqual(value is None,after[key][name] is None)
                if value is not None:self.assertTrue(torch.equal(value,after[key][name]),(key,name))
        self.assertEqual(before['flags'],after['flags']);self.assertEqual(before['training'],after['training'])
        self.assertEqual(before['optimizer'],after['optimizer']);self.assertTrue(torch.equal(before['torch_rng'],after['torch_rng']))
        self.assertEqual(ledger.counts['imagebank_checkpoint_entries'],1)
        self.assertEqual(ledger.counts['imagebank_checkpoint_failures'],1)
        self.assertEqual(ledger.counts['optimizer_rollbacks'],1)
        self.assertEqual(ledger.counts.get('optimizer_commits',0),0)
        self.assertTrue(bank._invalid);self.assert_closed(bank)


if __name__=='__main__':unittest.main()
