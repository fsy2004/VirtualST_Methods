"""NEW typed joint-operator axes and pure checked source/state contracts."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import ast
import json
from pathlib import Path

import torch

from virtualst.native_query_v001.contracts import (
    NativeHOnlyBatch,NativeTrainingCase,FittedPreprocessing,canonical,checked_ids,
)
from virtualst.native_query_v001.encoder import NativeImageEncoder,NativePrefixCache
from virtualst.native_envelope_v001.contracts import (
    identity,array_identity,owned_array,clean_metadata,deadline_check,SolverConfig,
)

MODEL_SCHEMA='virtualst.native_joint_operator_model.v001'
PREDICTOR_SCHEMA='virtualst.native_joint_operator.h_only.v001'
LEARNING_RECIPE='fullgram_partialpool_singlequery_v001'
OPERATOR_ID='joint_native_contrast'
NEW_SOURCES={'__init__.py','contracts.py','moments.py','operator.py','model.py',
             'training.py','dictionary.py','basis.py','calibration.py','persistence.py'}


@dataclass(frozen=True)
class JointOperatorConfig:
    width:int=32
    heads:int=4
    probe_width:int=8
    code_width:int=16
    seed:int=0
    mode:str='query'
    operator_ridge:float=.1
    operator_pooling:float=1.

    def __post_init__(self):
        import math
        if (type(self.width) is not int or not 1<=self.width<=4096
                or type(self.heads) is not int or not 1<=self.heads<=128
                or self.width%self.heads
                or type(self.probe_width) is not int or not 1<=self.probe_width<=64
                or type(self.code_width) is not int or not 1<=self.code_width<=4096
                or type(self.seed) is not int or not 0<=self.seed<2**63
                or self.mode not in ('query','readout','direct')):
            raise ValueError('Bounded joint widths, seed and explicit query/readout/direct mode required')
        for name in ('operator_ridge','operator_pooling'):
            value=getattr(self,name)
            if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                raise ValueError('Fixed finite positive operator ridge/pooling required')

    @property
    def dimension(self):return 3*self.probe_width


def checked_sha(value):
    if type(value) is not str or len(value)!=64 or any(x not in '0123456789abcdef' for x in value):
        raise ValueError('Explicit lowercase SHA256 required')
    return value


def tensor_identity(value):
    if not isinstance(value,torch.Tensor):raise TypeError('Tensor identity requires a tensor')
    cpu=value.detach().cpu().contiguous()
    return dict(shape=list(cpu.shape),dtype=str(cpu.dtype),sha256=sha256(cpu.numpy().tobytes()).hexdigest())


class CompiledJointState:
    """The joint operator axis is separate from its fitting-patient ancestry."""
    def __init__(self,operator_ids,training_patient_ids,gene_ids,codes,available,
                 model_identity,metadata):
        self.operator_ids=checked_ids(operator_ids,'operator IDs') if operator_ids else ()
        if self.operator_ids not in ((),(OPERATOR_ID,)):
            raise ValueError('Exactly one joint operator, or explicit direct empty axis, required')
        self.training_patient_ids=checked_ids(training_patient_ids,'B training patients')
        self.gene_ids=checked_ids(gene_ids,'compiled native genes')
        o,g=len(self.operator_ids),len(self.gene_ids)
        if (not isinstance(codes,torch.Tensor) or codes.device.type!='cpu'
                or codes.dtype!=torch.float64 or codes.ndim!=3
                or tuple(codes.shape[:2])!=(o,g) or not 1<=codes.shape[2]<=4096
                or codes.requires_grad or not bool(torch.isfinite(codes).all())
                or not isinstance(available,torch.Tensor) or available.device.type!='cpu'
                or available.dtype!=torch.bool or tuple(available.shape)!=(o,g)
                or bool((codes[~available]!=0).any())):
            raise ValueError('Detached finite CPU64[O,G,R] codes and bool[O,G] availability required')
        self.model_identity=checked_sha(model_identity)
        if not isinstance(metadata,Mapping):raise TypeError('Plain bounded deployment metadata required')
        raw=canonical(dict(metadata))
        if len(raw)>8*1024**2:raise ValueError('Compiled metadata bound exceeded')
        pending=[json.loads(raw)]
        forbidden={'counts','raw_counts','targets','images','local_views','context_views',
                   'optimizer','training_state','prefix_cache','cache','teacher','teachers',
                   'moments','raw_moments','moment_arrays','operator_gram','cross','beta','local_v'}
        while pending:
            item=pending.pop()
            if isinstance(item,dict):
                if any(key.casefold() in forbidden for key in item):
                    raise ValueError('Compiled operator metadata contains a fitting payload')
                pending.extend(item.values())
            elif isinstance(item,list):pending.extend(item)
        self._metadata_json=raw.decode('utf-8')
        self._codes=codes.detach().contiguous().clone()
        self._available=available.detach().contiguous().clone()

    @property
    def codes(self):return self._codes.clone()
    @property
    def available(self):return self._available.clone()
    @property
    def metadata(self):return json.loads(self._metadata_json)
    @property
    def identity(self):
        return identity(dict(operator_ids=self.operator_ids,training_patient_ids=self.training_patient_ids,
            gene_ids=self.gene_ids,model_identity=self.model_identity,metadata=self.metadata,
            codes=tensor_identity(self._codes),available=tensor_identity(self._available)))
    def copy(self):
        return type(self)(self.operator_ids,self.training_patient_ids,self.gene_ids,
            self._codes,self._available,self.model_identity,self.metadata)


def source_pins():
    """Pure AST traversal of the actual local import closure, before any factory."""
    package=Path(__file__).absolute().parent
    if {p.name for p in package.glob('*.py')}!=NEW_SOURCES:
        raise ValueError('Exact complete ten-file joint-operator package required')
    root=package.parents[2]
    queue=list(package/name for name in sorted(NEW_SOURCES));seen={}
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
        relative=path.relative_to(root/'src').with_suffix('').parts
        package_parts=relative[:-1]
        for node in ast.walk(ast.parse(raw,filename=str(path))):
            if isinstance(node,ast.Import):
                for alias in node.names:enqueue(alias.name)
            elif isinstance(node,ast.ImportFrom):
                if node.level:
                    prefix=package_parts[:len(package_parts)-node.level+1]
                    module='.'.join((*prefix,*((node.module or '').split('.') if node.module else ())))
                else:module=node.module or ''
                enqueue(module)
                for alias in node.names:enqueue(module+'.'+alias.name)
        if len(seen)>128:raise ValueError('Unexpected unbounded joint source closure')
    return {path.relative_to(root).as_posix():seen[path] for path in sorted(seen)}
