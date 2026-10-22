"""Deterministic discovery-boundary regression; stdlib only, no science/payload."""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

parser=argparse.ArgumentParser()
parser.add_argument('--supervisor',required=True)
args,remaining=parser.parse_known_args()
SOURCE=Path(args.supervisor)

class NoSuchProcess(Exception): pass
class AccessDenied(Exception): pass

class Proc:
    def __init__(self, children=(), error=None, pid=200, parent=100, ppid_error=None):
        self.pid=pid; self.rows=children; self.error=error; self.parent=parent
        self.ppid_error=ppid_error; self.children_calls=0
    def children(self, recursive):
        assert recursive is True
        self.children_calls+=1
        if self.error is not None: raise self.error
        return self.rows
    def ppid(self):
        if self.ppid_error is not None: raise self.ppid_error
        return self.parent


def seam(proc, *, root_present=True, alive=True):
    raw=SOURCE.read_text(encoding='utf-8')
    tree=ast.parse(raw,filename=str(SOURCE))
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    node=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='discover')
    root=dict(pid=100,create_time=1.25,kind='launched_child')
    owned={'100:1.25':root} if root_present else {}
    def track(p,parent_key,kind):
        key=str(p.pid)+':2.5'
        owned[key]=dict(pid=p.pid,create_time=2.5,parent_identity=parent_key,kind=kind)
        return key
    env=dict(owned=owned,alive=lambda row: proc if alive else None,track=track,
        psutil=SimpleNamespace(NoSuchProcess=NoSuchProcess))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(SOURCE),'exec'),env)
    return env['discover'],root,owned

class DiscoveryExitContracts(unittest.TestCase):
    def test_exit_between_identity_check_and_children_is_terminal_not_supervisor_failure(self):
        proc=Proc(error=NoSuchProcess('original observed exit race'))
        discover,root,owned=seam(proc)
        discover()
        self.assertEqual(root['status'],'EXITED_DURING_DESCENDANT_DISCOVERY')
        self.assertEqual(list(owned),['100:1.25'])
    def test_already_absent_or_reused_root_is_not_enumerated(self):
        proc=Proc(error=RuntimeError('must not enumerate'))
        discover,_,_=seam(proc,alive=False);discover()
        self.assertEqual(proc.children_calls,0)
    def test_no_launched_child_is_noop(self):
        proc=Proc(error=RuntimeError('must not enumerate'))
        discover,_,_=seam(proc,root_present=False);discover()
        self.assertEqual(proc.children_calls,0)
    def test_access_denied_is_not_silenced(self):
        discover,_,_=seam(Proc(error=AccessDenied('denied')))
        with self.assertRaises(AccessDenied):discover()
    def test_unexpected_error_is_not_silenced(self):
        discover,_,_=seam(Proc(error=RuntimeError('unrelated')))
        with self.assertRaisesRegex(RuntimeError,'unrelated'):discover()
    def test_live_descendant_keeps_bound_ancestry(self):
        discover,root,owned=seam(Proc(children=[Proc(pid=200,parent=100)]))
        discover();row=owned['200:2.5']
        self.assertEqual(row['parent_identity'],'100:1.25')
        self.assertEqual(row['observed_ancestor_identity'],'100:1.25')
        self.assertEqual(row['observed_parent_pid'],100)
        self.assertEqual(row['kind'],'observed_owned_descendant')
    def test_descendant_exit_during_ppid_is_ignored_without_registration(self):
        discover,_,owned=seam(Proc(children=[Proc(ppid_error=NoSuchProcess('gone'))]))
        discover();self.assertEqual(list(owned),['100:1.25'])

if __name__=='__main__':unittest.main(argv=[str(SOURCE),*remaining],verbosity=2)
