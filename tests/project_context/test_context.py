import importlib.util
import json
from pathlib import Path
import unittest
import uuid
REPO=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('context',REPO/'tools/project_context.py')
context=importlib.util.module_from_spec(spec)
spec.loader.exec_module(context)
class ContextTests(unittest.TestCase):
    def setUp(self):
        self.root=REPO/'work/research_hub_20261016/project_reset_20261024/archive_tool_author'/('context_'+uuid.uuid4().hex)
        (self.root/'knowledge').mkdir(parents=True)
        (self.root/'archive').mkdir()
        (self.root/'knowledge/project.json').write_text(json.dumps(dict(phase='current',history=dict(decision_sources=['archive/DECISIONS.md']))))
        (self.root/'DECISIONS.md').write_text('## D2 / today / Current\n'+('current body\n'*30))
        (self.root/'archive/DECISIONS.md').write_text('## D1 / old / History\nold body\n')
    def test_history_manual_and_refresh(self):
        manual=dict(id='D9',path='manual.md',notes='retain',version='original')
        (self.root/context.INDEX).write_text(json.dumps(manual)+'\n')
        self.assertEqual(context.refresh_decisions(self.root),3)
        rows=context.index_rows(self.root)
        current=next(r for r in rows if r['id']=='D2'); current['manual_extra']='retain extra'
        (self.root/context.INDEX).write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (self.root/'DECISIONS.md').write_text('\n## D2 / today / Changed\nnew body\n')
        self.assertEqual(context.refresh_decisions(self.root),3)
        rows=context.index_rows(self.root)
        self.assertIn(manual,rows)
        refreshed=next(r for r in rows if r['id']=='D2')
        self.assertEqual(refreshed['line'],2)
        self.assertEqual(refreshed['manual_extra'],'retain extra')
        self.assertEqual(context.refresh_decisions(self.root),3)
    def test_bounded_lookup(self):
        context.refresh_decisions(self.root)
        hit=context.decision('D2',self.root,40)['matches'][0]
        self.assertEqual(len(hit['text']),40)
        self.assertTrue(hit['truncated'])
        self.assertTrue(hit['indexed_section_matches'])
        self.assertEqual(context.decision('D1',self.root)['matches'][0]['path'],'archive/DECISIONS.md')
    def test_current_pointers(self):
        (self.root/'PLAN.md').write_text('current plan')
        packet=context.context_packet(self.root)
        self.assertEqual([r['path'] for r in packet['pins']],['PLAN.md'])
        self.assertIn('PROJECT_MAP.md',packet['missing_pointers'])
        self.assertFalse(any('tissue_state' in p for p in context.POINTERS))
    def test_manual_before_derived_and_stale_hash(self):
        manual=dict(id='D1',path='archive/DECISIONS.md',notes='keep manual')
        (self.root/context.INDEX).write_text(json.dumps(manual)+'\n')
        self.assertIsNone(context.decision('D1',self.root)['matches'][0]['indexed_section_matches'])
        context.refresh_decisions(self.root)
        self.assertIn(manual,context.index_rows(self.root))
        hit=context.decision('D1',self.root)['matches'][0]
        self.assertTrue(hit['indexed_section_matches'])
        self.assertEqual(hit['manual_locator_count'],1)
        stale=dict(manual,section_text_sha256='0'*64)
        with (self.root/context.INDEX).open('a') as stream: stream.write(json.dumps(stale)+'\n')
        hit=context.decision('D1',self.root)['matches'][0]
        self.assertTrue(hit['indexed_section_matches'])
        self.assertEqual(hit['stale_hash_count'],1)
        (self.root/'archive/DECISIONS.md').write_text('## D1 / old / History\nchanged\n')
        hit=context.decision('D1',self.root)['matches'][0]
        self.assertFalse(hit['indexed_section_matches'])
        self.assertEqual(hit['stale_hash_count'],2)
    def test_runtime_current_method_pointers_and_safe_resolution(self):
        settings=context.project(self.root)
        settings['current_recommendation']=dict(spec='knowledge/new-method.md',manifest='knowledge/new-method.json')
        (self.root/'knowledge/new-method.md').write_text('active construction')
        def save_settings():
            (self.root/'knowledge/project.json').write_text(json.dumps(settings))
        save_settings()
        packet=context.context_packet(self.root)
        self.assertEqual(next(p for p in packet['pins'] if p['path']=='knowledge/new-method.md'),
                         context.pin('knowledge/new-method.md',self.root))
        self.assertIn('knowledge/new-method.json',packet['missing_pointers'])
        self.assertIn('knowledge/methods/stagewise_native_risk/METHOD.md',packet['missing_pointers'])
        settings['current_recommendation']['spec']='knowledge/replacement.md'; save_settings()
        packet=context.context_packet(self.root)
        self.assertIn('knowledge/replacement.md',packet['missing_pointers'])
        self.assertFalse(any(p['path']=='knowledge/new-method.md' for p in packet['pins']))
        settings['current_recommendation']['spec']='../outside.md'; save_settings()
        with self.assertRaises(ValueError): context.context_packet(self.root)
    def test_bounded_component_lookup_reports_duplicates_and_missing(self):
        registry=dict(active=[dict(id='mod:example',status='active')],
                      resources=[dict(id='other',purpose='irrelevant')],
                      source_components=[dict(id='mod:example',path='src/example.py')],
                      area_routes=[dict(id='area:src',path='src/')])
        (self.root/'knowledge/project_components.json').write_text(json.dumps(registry))
        found=context.component('mod:example',self.root)
        self.assertEqual([m['section'] for m in found['matches']],['active','source_components'])
        self.assertTrue(found['duplicate_id'])
        self.assertEqual(found['total_matches'],2)
        self.assertFalse(found['truncated'])
        self.assertEqual(context.component('missing',self.root)['matches'],[])
        limited=context.component('mod:example',self.root,10)
        self.assertTrue(limited['truncated'])
        self.assertLessEqual(sum(len(m.get('row_text','')) for m in limited['matches']),10)
if __name__=='__main__': unittest.main(verbosity=2)
