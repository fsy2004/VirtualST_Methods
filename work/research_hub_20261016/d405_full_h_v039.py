"""Explicit full197 H frontend and Walsh/native predictors; UNSELECTED.

Import performs NO data/weight/model loading. Prefix providers are separate
from static pooled descriptors. No old response/calibration model is reused.
"""
from dataclasses import asdict, dataclass
from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
import stat
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.virtualst.native_image_learning.pretrained_tail import (
    OriginalKaikoTail, OriginalTailProvenance, ORIGINAL_PREFIX_IDENTITY,
    tail_state_identity,
)
from src.virtualst.native_image_learning.cache_io import ROLE_SHAPES, ROLE_DTYPES
from work.research_hub_20261016.d405_joint_teacher_model import (
    ModelConfig, WholeHEncoder, relative_positions, neighborhood,
)
from work.research_hub_20261016.d405_overlap_model_v039 import OverlapConfig, OverlapPredictor

ROLES = ('local', 'context', 'weights', 'geometry', 'rgb')
F_IDS_HASH = dict(A1='de0fefc5d6b8ca4135ea8c6fe4b2ee82376c7d410457f2de7159225e1416d1d5',
    B1='8121c2b6a9b187ec3b2f949685eb88c3353baf015a694bb488d71da30e2d8483',
    C1='3f9339086c7aef000cc52d94349550381bfb305cf12e52e9185745a2f6348b98',
    D1='d9aa2549afab65c9eefcdb00daf6965d092c8aea6507b387b362a4037bf3826c')


def plain_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def tensor_hash(value):
    value = value.detach().cpu().contiguous()
    h = hashlib.sha256(repr((str(value.dtype), tuple(value.shape))).encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def ids_hash(ids):
    return hashlib.sha256(json.dumps(list(ids), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError('regular immutable input required')
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError('input changed during hash')
    return h.hexdigest()


def _raw_roles(values, n):
    if set(values) != set(ROLES):
        raise ValueError('all five actual full-H roles required; pooled descriptor forbidden')
    for name, x in values.items():
        dtype = torch.float32 if name in ('local', 'context') else torch.float64
        if (type(x) is not torch.Tensor or x.device.type != 'cpu' or x.dtype != dtype
                or tuple(x.shape) != (n,)+ROLE_SHAPES[name] or x.requires_grad
                or not bool(torch.isfinite(x).all())):
            raise ValueError('finite CPU raw role contract: '+name)
    w = values['weights']
    if not bool((w >= 0).all()) or not bool((w.sum(1) > 0).all()):
        raise ValueError('positive H-only patch mass')
    if not bool(((values['geometry'][:, 1] >= 0) & (values['geometry'][:, 1] <= 1)).all()):
        raise ValueError('valid-fraction side channel')


class TensorRoleProvider:
    """Invented-input provider; NEVER claims filesystem/original-image admission."""
    material_scope = 'CONSTRUCTED_TENSORS_ONLY'
    def __init__(self, values, *, recipe, support_ids):
        _raw_roles(values, len(support_ids))
        self.values = {k: v.detach().clone() for k, v in values.items()}
        self.recipe, self.support_ids = copy.deepcopy(recipe), tuple(support_ids)
        self._signature = self.signature()

    def signature(self):
        return plain_hash(dict(kind=self.material_scope, recipe=self.recipe, ids=list(self.support_ids),
                               roles={k: tensor_hash(v) for k, v in self.values.items()}))

    def verify_all(self):
        if self.signature() != self._signature:
            raise ValueError('constructed raw H mutated')

    def read_rows(self, start, stop):
        self.verify_all()
        return {k: v[start:stop] for k, v in self.values.items()}


class AliasRoleProvider:
    """Read-only F-only exact recovery mapping. No restore/fallback/remap.

    Constructor consumes supplied metadata only; first explicit verification or
    read hashes the named physical member. No arbitrary bank/path auto-discovery.
    """
    material_scope = 'EXACT_RETAINED_F_PREFIX'
    def __init__(self, *, repository_root, recovery, recovery_sha256, target_manifest,
                 case_id, support_ids):
        if case_id not in ('A1', 'B1', 'C1', 'D1'):
            raise ValueError('filesystem scope is F-only; held H remains sealed')
        if recovery.get('schema') != 'd405.full_information_recovery.v039':
            raise ValueError('exact reviewed recovery schema')
        self.root = Path(repository_root).resolve()
        self.support_ids = tuple(support_ids)
        if ids_hash(self.support_ids) != F_IDS_HASH[case_id]:
            raise ValueError('raw role rows cannot be renamed/reordered against audited F universe')
        banks = {b['path']: b for b in recovery['bank_metadata']}
        bank = banks[target_manifest]
        self.recipe = copy.deepcopy(bank['image_spec'])
        if self.recipe['frozen_prefix_identity'] != ORIGINAL_PREFIX_IDENTITY:
            raise ValueError('reviewed original prefix identity required')
        self.members = {r: [] for r in ROLES}
        for binding in recovery['bindings']:
            if binding['target_manifest'] == target_manifest and binding['case_id'] == case_id and binding['role'] in ROLES:
                if binding['status'] != 'VERIFIED_RETAINED_INPLACE_ALIAS' or not all(binding['recipe_matches'].values()):
                    raise ValueError('unverified or recipe-mismatched alias')
                self.members[binding['role']].append(copy.deepcopy(binding))
        for role, rows in self.members.items():
            rows.sort(key=lambda row: row['start'])
            cursor = 0
            for row in rows:
                if row['start'] != cursor or row['shape'] != [row['stop']-row['start'], *ROLE_SHAPES[role]] or row['dtype'] != ROLE_DTYPES[role]:
                    raise ValueError('exact contiguous raw-role universe required')
                cursor = row['stop']
            if cursor != len(self.support_ids):
                raise ValueError('missing native supports/role; no BCD-only reduction')
        self.ancestry = dict(recovery_sha256=recovery_sha256, target_bank_sha256=bank['sha256'],
                             target_bank_identity=bank['identity'], case_id=case_id,
                             ordered_support_ids_sha256=ids_hash(support_ids), image_spec=self.recipe,
                             members=[dict(role=r, start=m['start'], stop=m['stop'], bytes=m['bytes'], sha256=m['sha256'])
                                      for r in ROLES for m in self.members[r]])
        self._verified = {}

    def _path(self, row):
        relative = row['physical_path']
        if not isinstance(relative, str) or '\\' in relative or ':' in relative or '..' in Path(relative).parts:
            raise ValueError('canonical recovery path required')
        path = self.root/relative
        if not path.resolve().is_relative_to(self.root):
            raise ValueError('recovery escape')
        for p in (path, *path.parents):
            if p == self.root.parent:
                break
            info = p.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('reparse/symlink rejected')
        return path

    def _verify(self, row):
        path = self._path(row)
        info = path.stat()
        stamp = (info.st_size, info.st_mtime_ns, info.st_ino)
        previous = self._verified.get(str(path))
        if previous is not None and previous != stamp:
            raise ValueError('raw member mutated after admission')
        if previous is None:
            if info.st_size != row['bytes'] or file_hash(path) != row['sha256']:
                raise ValueError('raw member actual SHA/size differs; no fallback')
            self._verified[str(path)] = stamp
        return path

    def verify_all(self):
        for rows in self.members.values():
            for row in rows:
                self._verify(row)

    def signature(self):
        self.verify_all()
        return plain_hash(dict(kind=self.material_scope, ancestry=self.ancestry))

    def read_rows(self, start, stop):
        import numpy as np  # explicit provider invocation only; no module I/O
        if not 0 <= start < stop <= len(self.support_ids):
            raise ValueError('full raw row bounds')
        values = {}
        for role, rows in self.members.items():
            parts = []
            for row in rows:
                if row['stop'] <= start or row['start'] >= stop:
                    continue
                path = self._verify(row)
                array = np.load(path, mmap_mode='r', allow_pickle=False, max_header_size=16384)
                if list(array.shape) != row['shape'] or array.dtype.str != row['dtype'] or array.flags.f_contiguous and array.ndim > 1 and not array.flags.c_contiguous:
                    raise ValueError('raw NPY header changed')
                lo, hi = max(start, row['start'])-row['start'], min(stop, row['stop'])-row['start']
                # Owned writable CPU batch; never mutate original mmap bytes.
                parts.append(torch.from_numpy(np.array(array[lo:hi], copy=True)))
            values[role] = torch.cat(parts, 0)
        _raw_roles(values, stop-start)
        return values


@dataclass(frozen=True)
class FullHField:
    field_id: str
    support_ids: tuple[str, ...]
    positions: torch.Tensor
    provider: object

    def validate(self):
        n = len(self.support_ids)
        if (not self.field_id or n < 1 or len(set(self.support_ids)) != n
                or any(not isinstance(s, str) or not s for s in self.support_ids)
                or type(self.provider) not in (TensorRoleProvider, AliasRoleProvider)
                or self.provider.support_ids != self.support_ids):
            raise ValueError('explicit full raw provider/universe; no descriptor facade')
        if self.positions.dtype != torch.float64 or self.positions.device.type != 'cpu' or self.positions.shape != (n, 2) or self.positions.requires_grad or not bool(torch.isfinite(self.positions).all()):
            raise ValueError('recorded finite CPU64 native positions')
        if self.provider.recipe.get('frozen_prefix_identity') != ORIGINAL_PREFIX_IDENTITY:
            raise ValueError('full raw prefix recipe mismatch')

    def signature(self):
        self.validate()
        return plain_hash(dict(field_id=self.field_id, support_ids=list(self.support_ids),
                               positions=tensor_hash(self.positions), provider=self.provider.signature()))


def full_field_from_recovery(*, repository_root, recovery_path, expected_recovery_sha256,
                             F_audit_path, expected_F_audit_sha256, case_id, target_manifest):
    """Explicit invocation reads reviewed JSON and F ID/position arrays only.

    No pooled embeddings are read or used. Every raw role later resolves by its
    exact reviewed member SHA. Model artifacts never retain these file paths.
    """
    import numpy as np
    root = Path(repository_root).resolve()
    paths = [root/recovery_path, root/F_audit_path]
    if any(not p.resolve().is_relative_to(root) for p in paths):
        raise ValueError('metadata root escape')
    if any(p.stat().st_size > 32*1024**2 for p in paths):
        raise ValueError('reviewed metadata exceeds32MiB cap')
    if file_hash(paths[0]) != expected_recovery_sha256 or file_hash(paths[1]) != expected_F_audit_sha256:
        raise ValueError('reviewed metadata pin differs')
    recovery, audit = (json.loads(p.read_text(encoding='utf-8-sig')) for p in paths)
    if case_id not in ('A1', 'B1', 'C1', 'D1'):
        raise ValueError('held input remains sealed')
    record = next(x for x in audit['cases'] if x['case_id'] == case_id)
    source = root/record['files']['features']['path']
    if not source.resolve().is_relative_to(root) or file_hash(source) != record['files']['features']['sha256']:
        raise ValueError('native ID/coordinate ancestor differs')
    with np.load(source, allow_pickle=False) as archive:
        ids = tuple(archive['spot_ids'].tolist())
        positions = torch.from_numpy(archive['pixel_xy'].copy())
    if ids_hash(ids) != record['features']['ordered_ids_sha256']:
        raise ValueError('full support ID ancestor differs')
    provider = AliasRoleProvider(repository_root=root, recovery=recovery, recovery_sha256=expected_recovery_sha256,
                                 target_manifest=target_manifest, case_id=case_id, support_ids=ids)
    field = FullHField('full197:'+case_id, ids, positions, provider)
    field.validate()
    return field


@dataclass(frozen=True)
class FullHConfig:
    representation: int = 8
    unit_batch: int = 1
    checkpoint_tail: bool = True
    tail_trainable: bool = True
    allow_constructed: bool = False
    context_policy: str = 'shared_tail'
    device: str = 'cpu'
    attention_backend: str = 'sdpa'
    parameter_bound: float = 8.
    tail_delta_bound: float = .1
    scaler_floor: float = 1e-5
    std_epsilon: float = 1e-12

    def validate(self):
        if type(self.representation) is not int or not 1 <= self.representation <= 128 or type(self.unit_batch) is not int or not 1 <= self.unit_batch <= 64:
            raise ValueError('finite representation/batch cap')
        if self.device not in ('cpu', 'cuda:0') or self.context_policy != 'shared_tail' or self.attention_backend not in ('manual', 'sdpa'):
            raise ValueError('explicit CPU or cuda:0 functional tail staging; shared_tail original197')
        if any(type(getattr(self, k)) is not bool for k in ('checkpoint_tail', 'tail_trainable', 'allow_constructed')):
            raise ValueError('explicit boolean training/checkpoint policy')
        for name in ('parameter_bound', 'tail_delta_bound', 'scaler_floor', 'std_epsilon'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError('positive finite full frontend bounds')


class FullWholeContext(WholeHEncoder):
    """Same local+exact all-key H context, consuming learned actual full inputs.

    No HField(features=dummy) is ever constructed. Only actual computed
    bottleneck tensors and raw-universe geometry enter this context operation.
    """
    def forward(self, features, field, target_ids=None):
        x = self.projection(features)
        pos, neighbors = relative_positions(field), neighborhood(field, self.config)
        for block in self.blocks:
            x = block(x, pos, neighbors)
        ids = field.support_ids if target_ids is None else tuple(target_ids)
        lookup = {s: i for i, s in enumerate(field.support_ids)}
        if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(lookup):
            raise ValueError('query subset of canonical full native universe')
        ix = torch.tensor([lookup[s] for s in ids], dtype=torch.long)
        base = x[ix]
        cfg = self.config
        depth = cfg.width//cfg.heads
        q = self.cross_q(self.cross_norm(base)).reshape(len(ix), cfg.heads, depth)
        k, v = self.cross_kv(self.cross_norm(x)).chunk(2, -1)
        k, v = k.reshape(len(x), cfg.heads, depth), v.reshape(len(x), cfg.heads, depth)
        outputs = []
        for qb in range(0, len(q), cfg.query_chunk):
            qq = q[qb:qb+cfg.query_chunk]
            maximum = torch.full((len(qq), cfg.heads), -float('inf'), dtype=torch.float32)
            denominator = torch.zeros_like(maximum)
            numerator = torch.zeros((len(qq), cfg.heads, depth), dtype=torch.float32)
            for kb in range(0, len(k), cfg.key_chunk):
                scores = torch.einsum('qhd,khd->qhk', qq, k[kb:kb+cfg.key_chunk])/math.sqrt(depth)
                next_max = torch.maximum(maximum, scores.max(-1).values)
                old_scale = torch.exp(maximum-next_max)
                exponent = torch.exp(scores-next_max[..., None])
                numerator = numerator*old_scale[..., None]+torch.einsum('qhk,khd->qhd', exponent, v[kb:kb+cfg.key_chunk])
                denominator = denominator*old_scale+exponent.sum(-1)
                maximum = next_max
            outputs.append((numerator/denominator[..., None]).reshape(len(qq), cfg.width))
        mixed = base+self.cross_out(torch.cat(outputs))
        return torch.log_softmax(self.gate(mixed).to(torch.float64), -1)


class FullHEncoder(nn.Module):
    def __init__(self, config, original_state, provenance):
        super().__init__()
        config.validate()
        self.full_config = config
        self.origin = OriginalTailProvenance.from_dict(provenance)
        self.tail = OriginalKaikoTail(provenance=self.origin.to_dict(), attention_backend=config.attention_backend)
        self.tail.initialize_original(original_state, self.origin)
        self.original_state = {k: v.detach().cpu().clone() for k, v in original_state.items()}
        self.tail.requires_grad_(config.tail_trainable)
        self.register_buffer('derived_mean', torch.zeros(2312, dtype=torch.float64))
        self.register_buffer('derived_scale', torch.ones(2312, dtype=torch.float64))
        self.scaler_fitting_fields = ()
        self.scaler_fitting_raw_signatures = ()
        self.raw_recipe_hash = ''
        self.raw_recipe = {}
        self.projection = nn.Linear(2312, 768, dtype=torch.float32)
        self.context = FullWholeContext(ModelConfig(K=config.representation, parameter_bound=config.parameter_bound)).to(dtype=torch.float32)
        self.work = dict(raw_batches=0, tail_role_rows=0, current_front_forwards=0,
                         functional_tail_state_copy_bytes=0, tail_input_transfer_bytes=0)

    def _derive(self, local, context, weights, geometry, rgb, functional_state=None):
        self.work['tail_role_rows'] += 2*len(local)
        if functional_state is None:
            late = self.tail(local)[:, 1:].to(torch.float64)
            context_cls = self.tail(context)[:, 0].to(torch.float64)
        else:
            from torch.func import functional_call
            target = torch.device(self.full_config.device)
            self.work['tail_input_transfer_bytes'] += sum(x.numel()*x.element_size() for x in (local, context, weights, geometry, rgb))
            local, context, weights, geometry, rgb = (x.to(target) for x in (local, context, weights, geometry, rgb))
            late = functional_call(self.tail, functional_state, (local,), strict=True)[:, 1:].to(torch.float64)
            context_cls = functional_call(self.tail, functional_state, (context,), strict=True)[:, 0].to(torch.float64)
        w = weights/weights.sum(1, keepdim=True)
        mean = (late*w[..., None]).sum(1)
        variance = ((late-mean[:, None])**2*w[..., None]).sum(1)
        return torch.cat((mean, (variance.clamp_min(0)+self.full_config.std_epsilon).sqrt(), context_cls, geometry, rgb), -1).to('cpu')

    def derived(self, field):
        if type(field) is not FullHField:
            raise ValueError('actual FullHField required; pooled768 forbidden')
        field.validate()
        if field.provider.material_scope == 'CONSTRUCTED_TENSORS_ONLY' and not self.full_config.allow_constructed:
            raise ValueError('constructed provider not admitted as real prefix material')
        if field.provider.recipe['frozen_prefix_identity'] != self.origin.prefix_identity:
            raise ValueError('raw-prefix/tail original ancestor mismatch')
        if self.raw_recipe_hash and plain_hash(field.provider.recipe) != self.raw_recipe_hash:
            raise ValueError('query raw role/render/layout recipe differs from fitted full input')
        if any(p.device.type != 'cpu' for p in self.parameters()):
            raise ValueError('master frontend/body parameters must remain CPU; optional tail uses differentiable functional copies')
        functional_state = None
        if self.full_config.device == 'cuda:0':
            if not torch.cuda.is_available():
                raise ValueError('SOURCE_GAP: explicitly selected cuda:0 unavailable; no silent CPU/fp16 fallback')
            # Lifetime is ONE field forward/backward only. Never attach a
            # grad-bearing GPU copy graph to model/cache state across updates.
            functional_state = {name: p.to('cuda:0') for name, p in self.tail.named_parameters()}
            functional_state.update({name: b.to('cuda:0') for name, b in self.tail.named_buffers()})
            self.work['functional_tail_state_copy_bytes'] += sum(x.numel()*x.element_size() for x in functional_state.values())
        chunks = []
        for start in range(0, len(field.support_ids), self.full_config.unit_batch):
            stop = min(start+self.full_config.unit_batch, len(field.support_ids))
            roles = field.provider.read_rows(start, stop)
            _raw_roles(roles, stop-start)
            self.work['raw_batches'] += 1
            args = tuple(roles[r] for r in ROLES)
            derive = lambda *values: self._derive(*values, functional_state=functional_state)
            if self.full_config.checkpoint_tail and torch.is_grad_enabled() and self.full_config.tail_trainable:
                chunks.append(checkpoint(derive, *args, use_reentrant=False, preserve_rng_state=True))
            else:
                chunks.append(derive(*args))
        return torch.cat(chunks)

    @torch.no_grad()
    def fit_normalization(self, fields):
        recipes = {plain_hash(t.h.provider.recipe) for t in fields}
        if len(recipes) != 1:
            raise ValueError('fitting raw role/normalization/layout recipes differ')
        self.raw_recipe_hash = next(iter(recipes))
        self.raw_recipe = copy.deepcopy(fields[0].h.provider.recipe)
        sources = sorted({t.source_id for t in fields})
        means, seconds = [], []
        for source in sources:
            first = self.derived_mean.new_zeros(2312)
            second, count = first.clone(), 0
            for t in fields:
                if t.source_id == source:
                    x = self.derived(t.h)
                    first += x.sum(0); second += x.square().sum(0); count += len(x)
            means.append(first/count); seconds.append(second/count)
        mean = torch.stack(means).mean(0)
        variance = torch.stack(seconds).mean(0)-mean.square()
        self.derived_mean.copy_(mean)
        self.derived_scale.copy_(variance.clamp_min(self.full_config.scaler_floor**2).sqrt())
        self.scaler_fitting_fields = tuple(t.h.field_id for t in fields)
        self.scaler_fitting_raw_signatures = tuple(t.h.signature() for t in fields)

    def forward(self, field, target_ids=None):
        if not self.scaler_fitting_fields:
            raise ValueError('initial full-frontend fitting-only normalization not fitted')
        self.work['current_front_forwards'] += 1
        x = (self.derived(field)-self.derived_mean)/self.derived_scale
        bottleneck = torch.tanh(self.projection(x.to(torch.float32)))
        return self.context(bottleneck, field, target_ids)

    @torch.no_grad()
    def project_(self):
        for name, p in self.named_parameters():
            if name.startswith('tail.'):
                initial = self.original_state[name[len('tail.'):]]
                p.copy_(torch.maximum(initial-self.full_config.tail_delta_bound,
                                      torch.minimum(initial+self.full_config.tail_delta_bound, p)))
            else:
                p.clamp_(-self.full_config.parameter_bound, self.full_config.parameter_bound)


class _FullCacheMixin:
    def _versions(self):
        return (tuple((name, p._version) for name, p in self.named_parameters() if name not in self._mutable_native_names()),
                tuple((name, id(b), b._version) for name, b in self.named_buffers()),
                plain_hash(asdict(self.config)), plain_hash(asdict(self.encoder.full_config)),
                self.encoder.raw_recipe_hash, plain_hash(self.encoder.raw_recipe),
                self.encoder.scaler_fitting_fields, self.encoder.scaler_fitting_raw_signatures)

    @staticmethod
    def _field_versions(field):
        provider = field.provider
        raw = (tuple((name, id(v), v._version, tuple(v.shape), str(v.dtype)) for name,v in provider.values.items())
               if type(provider) is TensorRoleProvider else plain_hash(dict(ancestry=provider.ancestry, members=provider.members)))
        return (field.field_id, field.support_ids, id(field.positions), field.positions._version,
                tuple(field.positions.shape), id(provider), plain_hash(provider.recipe), raw)

    @contextmanager
    def fixed_H_cache(self, fields):
        if getattr(self, '_H_cache', None) is not None:
            raise ValueError('nested H cache forbidden')
        with torch.no_grad():
            cache = {id(t.h): self._uncached_maps(t.h) for t in fields}
        self._H_cache, self._H_versions = cache, self._versions()
        self._H_fields = {id(t.h): self._field_versions(t.h) for t in fields}
        try:
            yield
        finally:
            self._H_cache, self._H_versions = None, None
            self._H_fields = None

    def _cached(self, field):
        if getattr(self, '_H_cache', None) is None:
            return None
        if (self._versions() != self._H_versions or id(field) not in self._H_cache
                or self._field_versions(field) != self._H_fields[id(field)]):
            raise ValueError('H/prior changed during fixed-H native block')
        return self._H_cache[id(field)]


class FullWalshPredictor(_FullCacheMixin, OverlapPredictor):
    def __init__(self, config, panel, auxiliary, front):
        if config.representation != front.full_config.representation:
            raise ValueError('shared full frontend representation differs')
        super().__init__(config, panel, auxiliary, None)
        self.encoder = front
        self._H_cache = None

    def _mutable_native_names(self):
        return ('b', 'W', 'flat_lograte')

    def _uncached_maps(self, field):
        f = self.encoder(field).exp()
        B = self.config.potential_bound
        eta = B*torch.tanh(self.node_head(f)/B)
        J = B*torch.tanh(self.edge_head(f)/B) if self.edge_head is not None else f.new_zeros((len(f), self.edge_statistics.shape[1]))
        energy = eta@self.spins.T+J@self.edge_statistics.T
        if self.flat_gate is not None:
            high = self.config.residual_bound*torch.tanh(self.flat_gate(f)/self.config.residual_bound)
            energy += high@self.walsh_basis[:, self.walsh_degrees >= 3].T
        d = self.config.total_lower+(self.config.total_upper-self.config.total_lower)*torch.sigmoid(self.total_head(f).squeeze(-1))
        return f, torch.log_softmax(energy, 1), d

    def maps(self, field, target_ids=None):
        value = self._cached(field)
        value = self._uncached_maps(field) if value is None else value
        if target_ids is None:
            return value
        ids = tuple(target_ids)
        if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(field.support_ids):
            raise ValueError('full-universe query subset')
        ix = torch.tensor([field.support_ids.index(s) for s in ids], dtype=torch.long)
        return tuple(x[ix] for x in value)

    @torch.no_grad()
    def project_(self):
        fixed = self._H_cache is not None
        if not fixed:
            self.encoder.project_()
        for name, p in self.named_parameters():
            if name.startswith('encoder.') or fixed and name not in self._mutable_native_names():
                continue
            p.clamp_(-self.bound_for(name), self.bound_for(name))


class FullPGFPredictor(_FullCacheMixin, nn.Module):
    def __init__(self, config, panel, front):
        super().__init__()
        config.validate()
        if config.K != front.full_config.representation or not panel or len(set(panel)) != len(panel):
            raise ValueError('PGF/native shared frontend and panel')
        self.config, self.panel, self.encoder = config, tuple(panel), front
        self.A = nn.Parameter(torch.ones(len(panel), config.K, dtype=torch.float64))
        self._H_cache = None

    def _mutable_native_names(self):
        return ('A',)

    def _uncached_maps(self, field):
        return self.encoder(field)

    def gate_logprob(self, field, target_ids=None):
        value = self._cached(field)
        value = self.encoder(field) if value is None else value
        if target_ids is None:
            return value
        ids = tuple(target_ids)
        if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(field.support_ids):
            raise ValueError('full-universe native query subset')
        return value[[field.support_ids.index(s) for s in ids]]

    def forward(self, field, target_ids=None):
        return self.gate_logprob(field, target_ids).exp()@self.A.T

    @torch.no_grad()
    def project_(self):
        if self._H_cache is None:
            self.encoder.project_()
        self.A.clamp_(0., self.config.A_upper)


def prediction_state(model, ancestry):
    if not ancestry or getattr(model, '_H_cache', None) is not None:
        raise ValueError('terminal uncached state and explicit full ancestry required')
    front = model.encoder
    kind = 'walsh' if type(model) is FullWalshPredictor else 'native_pgf' if type(model) is FullPGFPredictor else None
    if kind is None:
        raise ValueError('explicit complete full-H predictor type')
    return dict(schema='d405.full197.predictor.v039', kind=kind, body_config=asdict(model.config),
        full_config=asdict(front.full_config), panel=list(model.panel),
        auxiliary=list(model.auxiliary) if kind == 'walsh' else None,
        body_degree_contract=model.degree_contract() if kind == 'walsh' else None,
        original_tail_provenance=front.origin.to_dict(),
        original_tail_tensors={k: v.detach().clone() for k, v in front.original_state.items()},
        scaler_fitting_fields=list(front.scaler_fitting_fields),
        scaler_fitting_raw_signatures=list(front.scaler_fitting_raw_signatures),
        raw_recipe_hash=front.raw_recipe_hash,
        raw_recipe=copy.deepcopy(front.raw_recipe),
        frontend_contract=dict(raw_roles=list(ROLES), context_policy='shared_tail', raw_normalization='NONE_before_original_tail',
            derived_order='local196 weighted mean768,std768,context lateCLS768,geometry2,localRGBmeans3,contextRGBmeans3',
            derived_width=2312, bottleneck=768, body_context='all native nodes, local16 plus exact all-key softmax',
            numeric='CPU master parameters/projection/context32; moments/scaler/native64; optional functional cuda:0 tail32, no AMP/fp16',
            tail_compute=front.full_config.device),
        ancestry=copy.deepcopy(ancestry),
        predictor_tensors={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})


def predictor_from_state(state):
    keys = {'schema','kind','body_config','full_config','panel','auxiliary','body_degree_contract','original_tail_provenance',
            'original_tail_tensors','scaler_fitting_fields','scaler_fitting_raw_signatures','raw_recipe_hash','raw_recipe','frontend_contract','ancestry','predictor_tensors'}
    if not isinstance(state, dict) or set(state) != keys or state['schema'] != 'd405.full197.predictor.v039':
        raise ValueError('strict full197 predictor schema; pooled/old bank artifacts rejected')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        front = FullHEncoder(FullHConfig(**state['full_config']), state['original_tail_tensors'], state['original_tail_provenance'])
        if state['kind'] == 'walsh':
            model = FullWalshPredictor(OverlapConfig(**state['body_config']), state['panel'], state['auxiliary'], front)
        elif state['kind'] == 'native_pgf':
            model = FullPGFPredictor(ModelConfig(**state['body_config']), state['panel'], front)
        else:
            raise ValueError('full-H body kind')
    expected = model.state_dict()
    actual = state['predictor_tensors']
    if set(actual) != set(expected) or not state['ancestry'] or not state['scaler_fitting_fields']:
        raise ValueError('complete state/ancestry closure')
    params = dict(model.named_parameters())
    for name, target in expected.items():
        x = actual[name]
        if type(x) is not torch.Tensor or x.device.type != 'cpu' or x.dtype != target.dtype or x.shape != target.shape or not bool(torch.isfinite(x).all()):
            raise ValueError('saved dtype/shape/finiteness '+name)
        if name.startswith('encoder.tail.') and name in params:
            initial = front.original_state[name[len('encoder.tail.'):]]
            if not bool(((x-initial).abs() <= front.full_config.tail_delta_bound+1e-7).all()):
                raise ValueError('tail delta bound differs')
        elif name in params:
            bound = front.full_config.parameter_bound if name.startswith('encoder.') else model.bound_for(name) if state['kind']=='walsh' else model.config.A_upper
            if not bool((x.abs() <= bound).all()) or name == 'A' and not bool((x >= 0).all()):
                raise ValueError('parameter outside bound '+name)
        elif name == 'encoder.derived_scale':
            if not bool((x > 0).all()):
                raise ValueError('invalid derived scaler')
        elif name != 'encoder.derived_mean' and not torch.equal(x, target):
            raise ValueError('deterministic buffer changed '+name)
    model.load_state_dict(actual, strict=True)
    front.scaler_fitting_fields = tuple(state['scaler_fitting_fields'])
    front.scaler_fitting_raw_signatures = tuple(state['scaler_fitting_raw_signatures'])
    front.raw_recipe_hash = state['raw_recipe_hash']
    front.raw_recipe = copy.deepcopy(state['raw_recipe'])
    if (not isinstance(front.raw_recipe_hash, str) or len(front.raw_recipe_hash) != 64
            or len(front.scaler_fitting_fields) != len(front.scaler_fitting_raw_signatures)):
        raise ValueError('full raw recipe/scaler ancestry missing')
    if plain_hash(front.raw_recipe) != front.raw_recipe_hash:
        raise ValueError('saved exact raw recipe/hash mismatch')
    if state['frontend_contract'] != prediction_state(model, state['ancestry'])['frontend_contract']:
        raise ValueError('saved full frontend computation contract differs')
    if state['kind']=='walsh' and state['body_degree_contract'] != model.degree_contract():
        raise ValueError('Walsh degree schema differs')
    return model.eval()


@torch.no_grad()
def predict_from_state(state, full_h_field, target_ids=None):
    return predictor_from_state(state)(full_h_field, target_ids)


def save_prediction(path, state):
    """Explicit caller-invoked tensor/plain-data file write; no import-time I/O."""
    import os
    import uuid
    predictor_from_state(state)  # validate complete original/learned schema
    path = Path(path)
    if path.exists():
        raise FileExistsError('immutable prediction output already exists')
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temporary.open('xb') as handle:
            torch.save(state, handle)
            handle.flush(); os.fsync(handle.fileno())
        os.rename(temporary, path)  # Windows refuses an existing target.
    except BaseException:
        # Preserve an interrupted publication, never delete unknown artifacts.
        raise


def load_prediction(path, *, maximum_bytes=256*1024**2):
    path = Path(path)
    if type(maximum_bytes) is not int or maximum_bytes <= 0 or path.stat().st_size > maximum_bytes:
        raise ValueError('bounded explicit prediction artifact required')
    state = torch.load(path, map_location='cpu', weights_only=True)
    predictor_from_state(state)
    return state
