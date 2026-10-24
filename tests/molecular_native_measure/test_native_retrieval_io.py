"""One real Windows reader-deny-delete regression; old red/new green, no science."""
import ctypes
from ctypes import wintypes
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest

ROOT=Path(__file__).resolve().parents[2]


def load_writer():
    variant=os.environ.get('NATIVE_RETRIEVAL_WRITE_IMPL','new')
    names={'old':'run_native_retrieval_f_pilot.py','new':'continue_native_retrieval_f_pilot.py'}
    if variant not in names: raise ValueError('NATIVE_RETRIEVAL_WRITE_IMPL must be old or new')
    path=Path(__file__).with_name(names[variant])
    spec=importlib.util.spec_from_file_location('native_io_writer_'+variant,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.write


@unittest.skipUnless(os.name=='nt','Actual Windows deny-delete sharing contract')
class NativeRetrievalIOTests(unittest.TestCase):
    def test_reader_lock_release_allows_atomic_replacement(self):
        writer=load_writer()
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        create=kernel.CreateFileW
        create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,
                         wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        create.restype=wintypes.HANDLE
        close=kernel.CloseHandle; close.argtypes=[wintypes.HANDLE]; close.restype=wintypes.BOOL
        workspace=ROOT/'work'/'native_retrieval_io_regression'; workspace.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=workspace,prefix='reader_lock_') as directory:
            path=Path(directory)/'progress.json'; path.write_text('{"old":true}\n',encoding='utf8')
            # GENERIC_READ, FILE_SHARE_READ only: deliberately omit FILE_SHARE_DELETE.
            handle=create(str(path),0x80000000,0x00000001,None,3,0x80,None)
            if handle==ctypes.c_void_p(-1).value: raise ctypes.WinError(ctypes.get_last_error())
            released=threading.Event(); failures=[]
            def release():
                if not close(handle): failures.append(ctypes.get_last_error())
                released.set()
            timer=threading.Timer(.08,release); timer.start()
            try:
                writer(path,{'completed':True})
                self.assertTrue(released.wait(.2),'Replacement must wait for reader release')
                self.assertEqual(json.loads(path.read_text(encoding='utf8')),{'completed':True})
                self.assertFalse(path.with_suffix('.json.tmp').exists())
            finally:
                timer.join()
            self.assertEqual(failures,[])


if __name__=='__main__': unittest.main()
