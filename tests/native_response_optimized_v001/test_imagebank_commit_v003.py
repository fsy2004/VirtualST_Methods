"""A real native update must roll back when its forced bank checkpoint fails."""
import random
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from _fixtures import BASE,factory,make_session
from virtualst.native_response_optimized_v001.imaging import ImageEngine
from virtualst.native_response_optimized_v001.preparation import prepare_native,prepare_H
from virtualst.native_response_optimized_v001.model import DirectPredictor
from virtualst.native_response_optimized_v001.learning import (
    _snapshot,_transaction,_optimizer,_direct_case,_risk)


class ImageBankCommitContracts(unittest.TestCase):
    def test_forced_precommit_unused_shard_failure_rolls_back_real_native_update(self):
        torch.set_num_threads(1)
        directory,session,stores,config,limits,ledger=make_session('bank_checkpoint_rollback_v003')
        B=('b0','b1','b2');deadline=time.monotonic()+120
        engine=ImageEngine(factory,device='cpu',base_reference=BASE,limits=limits,ledger=ledger)
        bank=engine.prepare(session.H_only(),B+('c0',),directory/'bank',deadline)
        prep=prepare_native(session,bank,B,config=config,limits=limits,ledger=ledger,deadline=deadline)
        prepared={cid:prepare_H(session.case(cid),bank,prep,config=config,limits=limits,ledger=ledger,deadline=deadline) for cid in B}
        model=DirectPredictor(prep,config,engine);opt=_optimizer(model,config)
        before=_snapshot(model,opt);real_checkpoint=bank.verify_checkpoint;calls=[]
        def corrupt_at_checkpoint():
            calls.append(True)
            spec=bank._meta['shards']['c0'][0]['members']['local']
            path=(bank.directory/spec['file']).resolve()
            self.assertTrue(path.is_relative_to(bank.directory.resolve()))
            with path.open('r+b') as stream:
                stream.seek(-1,2);value=stream.read(1);stream.seek(-1,2);stream.write(bytes([value[0]^1]))
            torch.rand(2);random.random();np.random.random()
            return real_checkpoint()
        def backward():
            return sum(_direct_case(model,prepared[cid],bank,session,prep,limits,ledger,deadline,backward=True) for cid in B)
        with self.assertRaises(ValueError):
            with bank.lease(B):
                with patch.object(bank,'verify_checkpoint',side_effect=corrupt_at_checkpoint):
                    _transaction(model,opt,prepared,bank,session,config,limits,ledger,deadline,
                        stage='forced_bank_checkpoint',index=0,backward=backward,
                        verify=lambda:_risk(model,prepared,bank,session,limits,ledger,deadline)[0])
        self.assertEqual(len(calls),1);after=_snapshot(model,opt)
        for key in ('parameters','buffers','gradients'):
            for name,value in before[key].items():
                self.assertEqual(value is None,after[key][name] is None)
                if value is not None:self.assertTrue(torch.equal(value,after[key][name]),(key,name))
        self.assertEqual(before['flags'],after['flags']);self.assertEqual(before['training'],after['training'])
        self.assertEqual(before['optimizer'],after['optimizer'])
        self.assertTrue(torch.equal(before['torch_rng'],after['torch_rng']))
        self.assertEqual(before['python_rng'],after['python_rng'])
        self.assertEqual(before['numpy_rng'][0],after['numpy_rng'][0])
        self.assertTrue(np.array_equal(before['numpy_rng'][1],after['numpy_rng'][1]))
        self.assertEqual(before['numpy_rng'][2:],after['numpy_rng'][2:])
        self.assertEqual(ledger.counts.get('optimizer_commits',0),0)
        self.assertEqual(ledger.counts['optimizer_attempts'],1)
        self.assertEqual(ledger.counts['optimizer_rollbacks'],1)
        self.assertFalse(bank.in_pass)


if __name__=='__main__':unittest.main()
