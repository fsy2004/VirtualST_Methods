import json
from pathlib import Path
import tempfile
import unittest
import torch
from stream_fixture import setup_at,BASE_REFERENCE,backbone_factory
from virtualst.native_response_v002.persistence import save_h_only,load_h_only
from virtualst.native_response_stream_v001.learning import step_native,predict_native
from virtualst.native_response_stream_v001.contracts import PreparedSlide
from virtualst.native_response_stream_v001.prefix import PrefixStore

class StreamPublicIntegration(unittest.TestCase):
    def test_actual_rgb_prefix_full_B_step_and_same_model_export_reload_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);model,cases,stream,stores,limits=setup_at(root/'prefix',rgb=True)
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
            receipt=step_native(model,stream,stores,opt,limits=limits)
            self.assertTrue(receipt['complete'],receipt)
            (root/'step.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
            p=stream[0].prepared;actual=predict_native(model,p,stores[p.case_id],limits=limits,
                support_ids=tuple(reversed(p.support_ids)),gene_ids=tuple(reversed(model.gene_ids)))
            expected=model.predict_mean(cases[0].slide,support_ids=tuple(reversed(p.support_ids)),gene_ids=tuple(reversed(model.gene_ids)))
            torch.testing.assert_close(actual,expected,rtol=2e-7,atol=2e-8)
            save_h_only(model,root/'state');loaded,meta=load_h_only(root/'state',backbone_factory=backbone_factory)
            new_prepared=PreparedSlide.from_slide(cases[0].slide,loaded)
            new_store=PrefixStore.build(new_prepared.source,loaded.encoder,role='adaptive',directory=root/'reloadprefix',limits=limits)
            reloaded=predict_native(loaded,new_prepared,new_store,limits=limits,
                support_ids=tuple(reversed(p.support_ids)),gene_ids=tuple(reversed(model.gene_ids)))
            torch.testing.assert_close(actual,reloaded,rtol=0,atol=0)
            self.assertTrue(all(s.costs['max_materialized_supports']<=limits.support_block for s in [p.source]))

    def test_complete_case_solve_before_output_subset_and_no_target_prediction_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            model,cases,stream,stores,limits=setup_at(temporary)
            prepared=stream[0].prepared;full=predict_native(model,prepared,stores[prepared.case_id],limits=limits)
            piece=predict_native(model,prepared,stores[prepared.case_id],limits=limits,
                support_ids=(prepared.support_ids[-1],),gene_ids=(model.gene_ids[-1],))
            torch.testing.assert_close(piece,full[-1:,-1:],rtol=1e-10,atol=1e-10)
            with self.assertRaises(TypeError):predict_native(model,stream[0],stores[prepared.case_id],limits=limits)

if __name__=='__main__':unittest.main()
