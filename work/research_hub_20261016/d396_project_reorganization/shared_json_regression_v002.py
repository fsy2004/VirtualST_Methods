"""Exercise actual reader plus actual atomic publication helper, no research imports."""
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import uuid

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'tools/research_hub_20261016'))
from supervise_native_e0 import read_json
source=root/'src/virtualst/native_image_learning/study_controller.py'
function=next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
              if isinstance(n,ast.FunctionDef) and n.name=='atomic_json')
namespace=dict(Path=Path,json=json,os=os,time=time,uuid=uuid)
exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
atomic_json=namespace['atomic_json']
base=Path(__file__).parent.resolve()
errors=[]
counts={'writes':0,'reads':0}
with tempfile.TemporaryDirectory(prefix='shared_json_regression_',dir=base) as folder:
    folder=Path(folder).resolve()
    assert folder.is_relative_to(base)
    target=folder/'telemetry.json'
    atomic_json(target,{'value':0})
    def writer():
        try:
            for i in range(1000):
                atomic_json(target,{'value':i},replace=True)
                counts['writes']+=1
        except BaseException as error:
            errors.append(dict(type=type(error).__name__,message=str(error)))
    thread=threading.Thread(target=writer)
    thread.start()
    try:
        while thread.is_alive():
            assert isinstance(read_json(target)['value'],int)
            counts['reads']+=1
    except BaseException as error:
        errors.append(dict(type=type(error).__name__,message=str(error)))
    thread.join()
record=dict(scope='ACTUAL_SHARED_READER_AND_ACTUAL_BOUNDED_ATOMIC_WRITER',
            counts=counts,errors=errors,research_imports=False)
with Path(__file__).with_suffix('.json').open('x',encoding='utf-8') as stream:
    json.dump(record,stream,indent=2)
print(json.dumps(record))
assert counts['writes']==1000 and not errors
