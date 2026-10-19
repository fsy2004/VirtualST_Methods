"""Explicit control kinds and exact own source closure; immutable core reused."""
from __future__ import annotations
import ast
from pathlib import Path
from hashlib import sha256

from virtualst.native_joint_operator_v001.contracts import (
    NativeHOnlyBatch,NativeTrainingCase,NativeImageEncoder,FittedPreprocessing,
    JointOperatorConfig,canonical,checked_ids,checked_sha,identity,tensor_identity,
    owned_array,array_identity,clean_metadata,deadline_check,SolverConfig,
)
from virtualst.native_relation_v002.training import FitConfig as ControlFitConfig

CONTROL_KINDS=('joint_regression','fixed_extra_read')
DICTIONARY_SCHEMA='virtualst.native_joint_controls.dictionary.v001'
PREDICTOR_SCHEMA='virtualst.native_joint_controls.h_only.v001'
NEW_SOURCES={'__init__.py','contracts.py','controls.py','calibration.py','persistence.py'}


def checked_kind(value,config=None):
    if value not in CONTROL_KINDS:raise ValueError('Explicit joint_regression or fixed_extra_read control required')
    if config is not None and (type(config) is not JointOperatorConfig or config.mode!='query'):
        raise ValueError('Control uses exact uncompiled query-family image/head architecture')
    return value


def source_pins():
    """Actual transitive local-import closure seeded by exactly these FIVE files."""
    package=Path(__file__).absolute().parent
    if {p.name for p in package.glob('*.py')}!=NEW_SOURCES:
        raise ValueError('Exact complete five-file explanation-control package required')
    root=package.parents[2];queue=[package/name for name in sorted(NEW_SOURCES)];seen={}
    def enqueue(module):
        if not module or module.split('.')[0]!='virtualst':return
        parts=module.split('.')
        for length in range(1,len(parts)+1):
            parent=root.joinpath('src',*parts[:length],'__init__.py')
            if parent.is_file() and parent not in seen:queue.append(parent)
        file=root.joinpath('src',*parts).with_suffix('.py')
        if file.is_file() and file not in seen:queue.append(file)
    while queue:
        path=queue.pop()
        if path in seen:continue
        if path.is_symlink():raise ValueError('Plain owned source files required')
        raw=path.read_bytes()
        if len(raw)>16*1024**2:raise ValueError('Source byte bound exceeded')
        seen[path]=dict(bytes=len(raw),sha256=sha256(raw).hexdigest())
        relative=path.relative_to(root/'src').with_suffix('').parts;parts=relative[:-1]
        for node in ast.walk(ast.parse(raw,filename=str(path))):
            if isinstance(node,ast.Import):
                for alias in node.names:enqueue(alias.name)
            elif isinstance(node,ast.ImportFrom):
                if node.level:
                    prefix=parts[:len(parts)-node.level+1]
                    module='.'.join((*prefix,*((node.module or '').split('.') if node.module else ())))
                else:module=node.module or ''
                enqueue(module)
                for alias in node.names:enqueue(module+'.'+alias.name)
        if len(seen)>128:raise ValueError('Unexpected unbounded control source closure')
    return {p.relative_to(root).as_posix():seen[p] for p in sorted(seen)}
