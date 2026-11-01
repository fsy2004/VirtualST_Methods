"""Source/AST equivalence plus fresh lightweight imports; no old model import.

perform() is root-supervised only after fresh binding/admission. static_proof()
reads Git source text and compares ASTs without executing numerical code.
"""
import ast
import copy
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
OLD_COMMIT='cca1052d7f5f493818151a862edc12bb2a73e762'
PREFIX='work/research_hub_20261016/'
MODEL='d407_distribution_response_v045.py'
HELPER='d407_encoded_Hfield_v045.py'
RUNNER='d407_distribution_minimum_runner_v045.py'
MODEL_SHA='da7265dfca15bcc1047d7b900f96d7a34342dd64288473f7a6c0bee0f8ecd24b'
HELPER_SHA='0f103bd82b40c496c225832507bb1420df8bfb337f96cf880232c01b39d6e2f5'
RUNNER_SHA='9dd068f892c09eabfe684b73014f4a49d6bc1b833ad0defc9077d55010cce056'


def demand(value,message):
    if not value:
        raise AssertionError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def old_text(name):
    result=subprocess.run(['git','show',OLD_COMMIT+':'+PREFIX+name],cwd=ROOT,capture_output=True,check=True)
    return result.stdout.decode('utf8')


def definitions(source):
    return {node.name:node for node in ast.parse(source).body if isinstance(node,(ast.FunctionDef,ast.ClassDef))}


def tree(node):
    return ast.dump(node,include_attributes=False)


class DependencyAlias(ast.NodeTransformer):
    def visit_Name(self,node):
        if node.id=='P':
            node.id='E'
        return node


class HashQualifier(ast.NodeTransformer):
    def visit_Attribute(self,node):
        node=self.generic_visit(node)
        if isinstance(node.value,ast.Name) and node.value.id=='S' and node.attr=='array_sha':
            return ast.Name(id='array_sha',ctx=ast.Load())
        return node


def static_proof():
    old_source=old_text(MODEL)
    demand(digest(old_source.encode())=='243f1d46c53d9eb627ac83e5105c354d089c933ae2a5e5d890b95c853c3d57e5','old Git model exact bytes')
    texts={name:(ROOT/PREFIX/name).read_bytes() for name in (MODEL,HELPER,RUNNER)}
    for name,expected in ((MODEL,MODEL_SHA),(HELPER,HELPER_SHA),(RUNNER,RUNNER_SHA)):
        demand(digest(texts[name])==expected,'fresh exact source pin '+name)
    old=definitions(old_source);new=definitions(texts[MODEL].decode('utf8'));helper=definitions(texts[HELPER].decode('utf8'))
    demand(set(old)==set(new),'model definition inventory unchanged')
    exact=[];alias_only=[]
    for name in old:
        if name=='array_sha':
            continue
        if tree(old[name])==tree(new[name]):
            exact.append(name)
        else:
            demand(name in ('_fit','predict'),'unexpected changed numerical definition '+name)
            normalized=DependencyAlias().visit(copy.deepcopy(old[name]))
            demand(tree(normalized)==tree(new[name]),'only dependency qualifier may change '+name)
            alias_only.append(name)
    native=definitions(old_text('d407_native_program_v044d.py'))
    scene=definitions(old_text('d407_scene_transfer_v044c.py'))
    for name in ('encoding_contract','HField'):
        demand(tree(native[name])==tree(helper[name]),'encoded schema/type AST identical '+name)
    demand(tree(HashQualifier().visit(copy.deepcopy(native['make_Hfield'])))==tree(helper['make_Hfield']),'make_Hfield only hash qualifier change')
    demand(tree(scene['array_sha'])==tree(helper['array_sha']),'array hash dtype/shape/bytes law unchanged')
    # The sole model hash wrapper must directly delegate the copied hash law.
    demand(tree(new['array_sha'])==tree(ast.parse('def array_sha(value):\n    return E.array_sha(value)\n').body[0]),'new hash wrapper exact delegate')
    return dict(status='STATIC_AST_EQUIVALENCE_PASS',old_commit=OLD_COMMIT,exact_definitions=exact,
                alias_only_definitions=alias_only,encoded_schema_type_hash_equivalent=True,
                source_pins={name:digest(raw) for name,raw in texts.items()},old_model_imported=False,numeric_executed=False)


def perform(outputdir):
    out=Path(outputdir).resolve()
    demand(out.is_relative_to(ROOT/'work') and not out.exists(),'exclusive private output')
    out.mkdir(parents=True)
    receipt=dict(status='RUNNING',scope='DEPENDENCY_EQUIVALENCE_NO_OLD_MODEL_IMPORT')
    try:
        receipt['static']=static_proof()
        demand('torch' not in sys.modules,'fresh process already contains torch')
        model=importlib.import_module('work.research_hub_20261016.d407_distribution_response_v045')
        demand('torch' not in sys.modules,'new model imported unused torch')
        importlib.import_module('work.research_hub_20261016.d407_distribution_minimum_runner_v045')
        demand('torch' not in sys.modules,'new worker controller import introduced torch')
        demand(model.E.H is model.H,'original sealed NumPy bank loader preserved')
        receipt.update(status='PASS',torch_imported=False,old_model_imported=False)
    except BaseException as error:
        receipt.update(status='FAIL',error=type(error).__name__+': '+str(error))
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding='utf8')
    return receipt
