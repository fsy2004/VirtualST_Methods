"""Full-sequence frozen-prefix replay and selected image/fusion state."""
from dataclasses import dataclass
import hashlib
import inspect
import json
import time
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType

import torch
from torch import nn

from .contracts import ImageInput, charge, identity
from .render import render_window, render_workspace_bytes, transform_metadata


BOUNDARY = 'complete_local_context_sequences_immediately_before_block11'


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _tensor_digest(tensor):
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(_json([str(value.dtype), list(value.shape)]).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class PrefixCache:
    """Sealed metadata and checked private tensors; public reads return copies."""
    _metadata_json: str
    _entries: tuple
    _digests: tuple
    nbytes: int

    @property
    def metadata(self):
        return json.loads(self._metadata_json)

    @property
    def identity(self):
        return identity({'metadata': self.metadata, 'tensor_digests': list(self._digests)})

    @property
    def sequences(self):
        return MappingProxyType({key: value.clone() for key, value in self._entries})


@dataclass(eq=False)
class _ValidationToken:
    encoder: object
    image: object
    cache: object
    prefix_versions: tuple
    selected_versions: tuple
    selected_identity: str
    entries: object
    digests: object
    metadata_json: str
    nbytes: int
    sequence_versions: dict
    window_indices: dict
    windows: dict
    active: bool = True


class WindowEncoder(nn.Module):
    """GPU32 image path (explicit CPU32 constructed mode) to CPU64 affine h."""
    def __init__(self, backbone, *, hidden=4, device='cpu', seed=20261017, base_reference=None,
                 token_retention='patch', adapt_late=True):
        super().__init__()
        if type(hidden) is not int or hidden < 1 or type(seed) is not int or seed < 0:
            raise ValueError('Positive hidden and nonnegative integer seed required')
        if token_retention not in ('patch', 'cls_broadcast') or type(adapt_late) is not bool:
            raise ValueError('Explicit patch/cls_broadcast retention and boolean late adaptation required')
        self.token_retention, self.adapt_late = token_retention, adapt_late
        required = ('patch_embed', '_pos_embed', 'patch_drop', 'norm_pre', 'norm', 'forward_features')
        if (not isinstance(backbone, nn.Module) or any(not callable(getattr(backbone, k, None)) for k in required)
                or not isinstance(getattr(backbone, 'blocks', None), (nn.ModuleList, nn.Sequential))
                or len(backbone.blocks) != 12 or getattr(backbone, 'num_prefix_tokens', None) != 1
                or type(getattr(backbone, 'embed_dim', None)) is not int or backbone.embed_dim < 1
                or not isinstance(backbone.norm, nn.Module)
                or any(not isinstance(b, nn.Module) for b in backbone.blocks)):
            raise ValueError('Exact timm-style 12 blocks, one prefix token and complete feature API required')
        if getattr(backbone.patch_embed, 'num_patches', 196) != 196:
            raise ValueError('Exactly 196 spatial patches are required')
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Explicit CPU constructed mode or CUDA required')
        if self.device.type == 'cuda' and self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        self.hidden, self.seed, self.embed_dim = hidden, seed, backbone.embed_dim
        self.backbone = backbone.to(device=self.device, dtype=torch.float32)
        parameter_roles = {}
        for name, parameter in self.backbone.named_parameters(remove_duplicate=False):
            parameter_roles.setdefault(id(parameter), set()).add(name.startswith(('blocks.11.', 'norm.')))
        if any(len(roles) != 1 for roles in parameter_roles.values()):
            raise ValueError('Selected and frozen backbone parameters must not alias')
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for module in (self.backbone.blocks[11], self.backbone.norm):
            for p in module.parameters():
                p.requires_grad_(adapt_late)
        # Use a local generator: construction does not alter the caller RNG.
        with torch.random.fork_rng(devices=[]):
            self.fusion = nn.Sequential(nn.Linear(2*self.embed_dim, hidden), nn.SiLU())
        self.fusion.to(device=self.device, dtype=torch.float32)
        generator = torch.Generator(device='cpu').manual_seed(seed)
        with torch.no_grad():
            self.fusion[0].weight.copy_(torch.randn(hidden, 2*self.embed_dim, generator=generator, dtype=torch.float32)*0.08)
            self.fusion[0].bias.copy_(torch.randn(hidden, generator=generator, dtype=torch.float32)*0.02)
        if base_reference is None:
            if not getattr(backbone, 'constructed_fake', False):
                raise ValueError('Explicit pinned base_reference required for a non-fake backbone')
            base_reference = {'kind': 'constructed_fake', 'identifier': getattr(backbone, 'fake_id', type(backbone).__name__),
                              'weights_claim': 'invented_no_actual_base_weight_load'}
        if not isinstance(base_reference, Mapping) or not base_reference:
            raise ValueError('Nonempty JSON base reference mapping required')
        self._base_reference_json = _json(dict(base_reference))
        self.eval()

    @property
    def base_reference(self):
        return json.loads(self._base_reference_json)

    @property
    def feature_width(self):
        return self.hidden+1

    def train(self, mode=True):
        super().train(False)
        return self

    def architecture(self):
        return {'schema': 'virtualst.native_learner.encoder.v001', 'base_reference': self.base_reference,
                'source_identity': self._source_identity(),
                'embedding_dim': self.embed_dim, 'hidden': self.hidden, 'feature_width': self.feature_width,
                'seed': self.seed, 'transform': transform_metadata(), 'blocks': 12, 'prefix_tokens': 1,
                'spatial_tokens': 196, 'cache_boundary': BOUNDARY,
                'token_retention': self.token_retention, 'adapt_late': self.adapt_late,
                'selected_policy': ('backbone.blocks.11+backbone.norm+fusion; all eval; frozen prefix' if self.adapt_late
                                    else 'fusion only trainable; all backbone including block11/norm frozen; all eval'),
                'fusion': 'SiLU(Linear(concat(local_token,mapped_context_token)))',
                'image_dtype': 'float32', 'image_device': str(self.device),
                'execution_kind': 'constructed_cpu' if self.device.type == 'cpu' else 'cuda_image_path',
                'future_actual_image_policy': 'CUDA float32; requires separately pinned base and release',
                'terminal_dtype': 'float64', 'terminal_device': 'cpu', 'intercept': 'exact last constant one'}

    def _source_identity(self, ledger=None):
        """Bind implementation bytes, independently from the frozen weight bytes."""
        started, total = time.perf_counter(), 0
        try:
            backbone_file = inspect.getsourcefile(type(self.backbone))
        except (TypeError, OSError):
            backbone_file = None
        if backbone_file is None:
            code = getattr(type(self.backbone).__init__, '__code__', None)
            backbone_file = getattr(code, 'co_filename', None)
        paths = {'encoder': Path(__file__), 'renderer': Path(__file__).with_name('render.py')}
        if backbone_file and Path(backbone_file).is_file():
            paths['backbone_definition'] = Path(backbone_file)
        elif getattr(self.backbone, 'constructed_fake', False):
            raise ValueError('Constructed fake requires an inspectable source definition')
        elif not self.base_reference.get('implementation_sha256'):
            raise ValueError('Uninspectable backbone requires pinned implementation_sha256 in base reference')
        files = {}
        for role, path in paths.items():
            raw = path.read_bytes()
            files[role] = {'name': path.name, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
            total += len(raw)
        result = {'schema': 'virtualst.native_learner.encoder_source.v001',
                  'backbone_class': type(self.backbone).__module__+'.'+type(self.backbone).__qualname__,
                  'files': files, 'pinned_external_implementation': self.base_reference.get('implementation_sha256')}
        charge(ledger, 'encoder_source_hash_calls')
        charge(ledger, 'encoder_source_hash_bytes', total)
        charge(ledger, 'encoder_source_hash_host_seconds', time.perf_counter()-started)
        return result

    def selected_named_parameters(self):
        return tuple((name, p) for name, p in self.named_parameters()
                     if p.requires_grad and name.startswith(('backbone.blocks.11.', 'backbone.norm.', 'fusion.')))

    def _selected_state(self):
        return {name: value for name, value in self.state_dict().items()
                if name.startswith(('backbone.blocks.11.', 'backbone.norm.', 'fusion.'))}

    def selected_state_dict(self):
        return {name: value.detach().cpu().clone() for name, value in self._selected_state().items()}

    def load_selected_state_dict(self, state):
        expected = self._selected_state()
        if type(state) is not dict or set(state) != set(expected):
            raise ValueError('Exact selected block11/norm/fusion tensor names required')
        for name, target in expected.items():
            value = state[name]
            if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                    or value.dtype != target.dtype or value.shape != target.shape
                    or torch.is_inference(value) or not bool(torch.isfinite(value).all())):
                raise ValueError('Invalid selected tensor: '+name)
        with torch.no_grad():
            for name, target in expected.items():
                target.copy_(state[name])
        self.eval()
        return self

    def _prefix_identity(self, ledger=None):
        started, total = time.perf_counter(), 0
        digest = hashlib.sha256(b'virtualst.native_learner.frozen_prefix.v001')
        for name, value in sorted(self.backbone.state_dict().items()):
            if name.startswith(('blocks.11.', 'norm.')):
                continue
            cpu = value.detach().cpu().contiguous()
            digest.update(_json([name, str(cpu.dtype), list(cpu.shape)]).encode())
            raw = cpu.numpy().tobytes()
            digest.update(raw); total += len(raw)
            if value.device.type != 'cpu':
                charge(ledger, 'frozen_prefix_hash_d2h_transfers')
                charge(ledger, 'frozen_prefix_hash_d2h_bytes', len(raw))
        charge(ledger, 'frozen_prefix_hash_calls')
        charge(ledger, 'frozen_prefix_hash_bytes', total)
        charge(ledger, 'frozen_prefix_hash_host_seconds', time.perf_counter()-started)
        return digest.hexdigest()

    def _binding(self, image, ledger=None):
        if type(image) is not ImageInput or image.geometry.tokens_per_side != 14:
            raise ValueError('ImageInput with exactly 14x14 spatial tokens required')
        started = time.perf_counter()
        result = {'schema': 'virtualst.native_learner.prefix_cache.v001',
                  'base_reference': self.base_reference, 'image': image.metadata(),
                  'token_retention': self.token_retention, 'adapt_late': self.adapt_late,
                  'source_identity': self._source_identity(ledger),
                  'geometry': image.geometry.to_jsonable(), 'transform': transform_metadata(),
                  'frozen_prefix_sha256': self._prefix_identity(ledger),
                  'dtype': 'float32', 'storage_device': 'cpu', 'boundary': BOUNDARY,
                  'windows': [{'window_yx': list(w.window_yx), 'nominal_box': list(w.nominal_box),
                               'context_box': list(w.context_box), 'global_cols': list(w.global_cols),
                               'local_indices': list(w.local_token_indices),
                               'context_indices': list(w.context_token_indices)} for w in image.geometry.windows]}
        charge(ledger, 'cache_binding_calls')
        charge(ledger, 'source_pixel_hash_bytes', image.rgb.nbytes)
        charge(ledger, 'cache_binding_host_seconds', time.perf_counter()-started)
        return result

    def _prefix(self, views):
        x = self.backbone.norm_pre(self.backbone.patch_drop(self.backbone._pos_embed(self.backbone.patch_embed(views))))
        if tuple(x.shape) != (2, 197, self.embed_dim) or x.dtype != torch.float32 or x.device != self.device:
            raise ValueError('Complete [2,197,D] CPU/CUDA32 sequence required before blocks')
        for block in self.backbone.blocks[:11]:
            x = block(x)
        return x

    def _check_sequence(self, tensor):
        if (tuple(tensor.shape) != (2, 197, self.embed_dim) or tensor.dtype != torch.float32
                or tensor.requires_grad or tensor.grad_fn is not None or torch.is_inference(tensor)
                or not bool(torch.isfinite(tensor).all())):
            raise ValueError('Ordinary finite no-grad complete prefix sequence required')

    def prefix_cache(self, image, *, budget, ledger=None):
        if torch.is_inference_mode_enabled():
            raise ValueError('Prefix construction must use ordinary no_grad, never inference_mode')
        self.eval()
        binding, entries, digests, nbytes = self._binding(image, ledger), [], [], 0
        tensor_bytes = 2*197*self.embed_dim*4
        # Retained cache plus conservative live renderer/prefix workspace guard.
        max_workspace = max(render_workspace_bytes(image, w) for w in image.geometry.windows)
        budget.check(tensor_bytes*len(image.geometry.windows)+max_workspace)
        started = time.perf_counter()
        with torch.no_grad():
            for window in image.geometry.windows:
                workspace = render_workspace_bytes(image, window)
                budget.consume('prefix_calls')
                budget.check(nbytes+workspace+tensor_bytes)
                views = render_window(image, window, ledger=ledger)
                moved = views.to(self.device, dtype=torch.float32)
                charge(ledger, 'render_to_prefix_transfers')
                charge(ledger, 'render_to_prefix_transfer_bytes', views.numel()*views.element_size())
                seq = self._prefix(moved)
                self._check_sequence(seq)
                stored = seq.detach().cpu().contiguous().clone()
                charge(ledger, 'prefix_to_cache_transfers')
                charge(ledger, 'prefix_to_cache_transfer_bytes', tensor_bytes)
                entries.append((tuple(window.window_yx), stored)); digests.append(_tensor_digest(stored))
                nbytes += tensor_bytes
                charge(ledger, 'prefix_calls')
                charge(ledger, 'local_prefix_views')
                charge(ledger, 'context_prefix_views')
                charge(ledger, 'prefix_cache_writes')
                charge(ledger, 'prefix_cache_write_bytes', tensor_bytes)
                budget.check(nbytes+workspace)
        charge(ledger, 'prefix_cache_host_seconds', time.perf_counter()-started)
        return PrefixCache(_json(binding), tuple(entries), tuple(digests), nbytes)

    def _validate_cache(self, image, cache, ledger=None):
        started = time.perf_counter()
        if type(cache) is not PrefixCache or _json(self._binding(image, ledger)) != cache._metadata_json:
            raise ValueError('Stale prefix cache: image/source/geometry/base/transform/frozen prefix differs')
        expected = tuple(tuple(w.window_yx) for w in image.geometry.windows)
        if tuple(key for key, _ in cache._entries) != expected or len(cache._digests) != len(expected):
            raise ValueError('Missing/reordered prefix cache windows')
        nbytes = 0
        for (_, tensor), digest in zip(cache._entries, cache._digests):
            self._check_sequence(tensor)
            if tensor.device.type != 'cpu' or _tensor_digest(tensor) != digest:
                raise ValueError('Mutated prefix cache tensor')
            nbytes += tensor.numel()*tensor.element_size()
        if nbytes != cache.nbytes:
            raise ValueError('Prefix cache byte identity differs')
        charge(ledger, 'prefix_cache_validations')
        charge(ledger, 'prefix_cache_validation_read_bytes', nbytes)
        charge(ledger, 'prefix_cache_validation_host_seconds', time.perf_counter()-started)
        return cache

    def validate_cache(self, image, cache, ledger=None):
        return self._validate_cache(image, cache, ledger)

    def _versions(self, selected):
        return tuple((name, id(tensor), tensor._version)
                     for name, tensor in tuple(self.named_parameters())+tuple(self.named_buffers())
                     if name.startswith(('backbone.blocks.11.', 'backbone.norm.', 'fusion.')) == selected)

    def _selected_identity(self, ledger=None):
        started, total = time.perf_counter(), 0
        digest = hashlib.sha256(b'virtualst.native_learner.selected_pass_state.v001')
        for name, value in sorted(self._selected_state().items()):
            cpu = value.detach().cpu().contiguous()
            raw = cpu.numpy().tobytes()
            digest.update(_json([name, str(cpu.dtype), list(cpu.shape)]).encode())
            digest.update(raw); total += len(raw)
            if value.device.type != 'cpu':
                charge(ledger, 'controlled_pass_selected_hash_d2h_transfers')
                charge(ledger, 'controlled_pass_selected_hash_d2h_bytes', len(raw))
        charge(ledger, 'controlled_pass_selected_hash_calls')
        charge(ledger, 'controlled_pass_selected_hash_bytes', total)
        charge(ledger, 'controlled_pass_selected_hash_host_seconds', time.perf_counter()-started)
        return digest.hexdigest()

    def _validate_token(self, image, cache, token, window=None, ledger=None):
        started = time.perf_counter()
        if (type(token) is not _ValidationToken or not token.active or token.encoder is not self
                or token.image is not image or token.cache is not cache
                or token.entries is not cache._entries or token.digests is not cache._digests
                or token.metadata_json != cache._metadata_json or token.nbytes != cache.nbytes):
            raise ValueError('Invalid, expired or modified controlled-pass validation token')
        if self._versions(False) != token.prefix_versions:
            raise ValueError('Frozen prefix changed during controlled pass')
        if self._versions(True) != token.selected_versions:
            raise ValueError('Selected image parameters changed during controlled pass')
        charge(ledger, 'controlled_pass_version_checks')
        if window is not None:
            key = tuple(window.window_yx)
            index = token.window_indices.get(key)
            if index is None or token.windows.get(key) is not window:
                raise ValueError('Window not in controlled cache')
            sequence = cache._entries[index][1]
            self._check_sequence(sequence)
            if (sequence._version != token.sequence_versions[tuple(window.window_yx)]
                    or _tensor_digest(sequence) != cache._digests[index]):
                raise ValueError('Current prefix cache tensor mutated during controlled pass')
            charge(ledger, 'controlled_pass_window_checks')
            charge(ledger, 'controlled_pass_window_hash_bytes', sequence.numel()*sequence.element_size())
        charge(ledger, 'controlled_pass_light_validation_host_seconds', time.perf_counter()-started)

    @contextmanager
    def controlled_pass(self, image, cache, *, budget, ledger=None):
        """One read-only image pass: two full validations plus one digest/window.

        Selected parameter updates are forbidden until the context exits. Full
        end validation also detects raw-storage writes bypassing tensor versions.
        An interrupted context does not grant any reusable validation token.
        """
        budget.check(cache.nbytes)
        self._validate_cache(image, cache, ledger)
        token = _ValidationToken(self, image, cache, self._versions(False), self._versions(True),
            self._selected_identity(ledger),
            cache._entries, cache._digests, cache._metadata_json, cache.nbytes,
            {key: value._version for key, value in cache._entries},
            {key: index for index, (key, _) in enumerate(cache._entries)},
            {tuple(window.window_yx): window for window in image.geometry.windows})
        charge(ledger, 'controlled_pass_starts')
        try:
            yield token
            self._validate_token(image, cache, token, ledger=ledger)
            self._validate_cache(image, cache, ledger)
            if self._selected_identity(ledger) != token.selected_identity:
                raise ValueError('Selected image raw-storage state changed during controlled pass')
            budget.check()
            charge(ledger, 'controlled_pass_completions')
        except BaseException:
            charge(ledger, 'controlled_pass_interruptions')
            raise
        finally:
            token.active = False

    def features(self, image, window, cache, *, grad=True, budget, ledger=None, validation_token=None):
        if type(grad) is not bool:
            raise ValueError('Explicit boolean graph mode required')
        if grad and torch.is_inference_mode_enabled():
            raise ValueError('Trainable replay cannot run in inference_mode')
        self.eval()
        if validation_token is None:
            self._validate_cache(image, cache, ledger)
        else:
            self._validate_token(image, cache, validation_token, window, ledger)
        if validation_token is None and not any(w is window for w in image.geometry.windows):
            raise ValueError('Window must belong to the supplied immutable geometry')
        budget.check(cache.nbytes+2*197*self.embed_dim*4*4)
        budget.consume('late_calls')
        started = time.perf_counter()
        sequence = (dict(cache._entries)[tuple(window.window_yx)] if validation_token is None
                    else cache._entries[validation_token.window_indices[tuple(window.window_yx)]][1])
        with torch.enable_grad() if grad else torch.no_grad():
            x = sequence.to(self.device, dtype=torch.float32)
            charge(ledger, 'cache_to_late_transfers')
            charge(ledger, 'cache_to_late_transfer_bytes', sequence.numel()*sequence.element_size())
            # Both complete197 sequences, including CLS and unselected tokens,
            # survive attention and norm. Gather occurs only after the last block.
            x = self.backbone.norm(self.backbone.blocks[11](x))
            if tuple(x.shape) != (2, 197, self.embed_dim) or x.dtype != torch.float32:
                raise ValueError('Final complete [2,197,D] sequence required')
            if self.token_retention == 'cls_broadcast':
                local = x[0, 0].expand(len(window.global_cols), -1)
                context = x[1, 0].expand(len(window.global_cols), -1)
            else:
                local = x[0, torch.tensor(window.local_token_indices, device=self.device)+1]
                context = x[1, torch.tensor(window.context_token_indices, device=self.device)+1]
            fused = self.fusion(torch.cat((local, context), dim=1))
            h = fused.to(device='cpu', dtype=torch.float64)
            h = torch.cat((h, torch.ones((h.shape[0], 1), dtype=torch.float64)), dim=1)
        if not bool(torch.isfinite(h).all()):
            raise ValueError('Nonfinite affine image feature')
        charge(ledger, 'late_calls')
        charge(ledger, 'local_late_views')
        charge(ledger, 'context_late_views')
        charge(ledger, 'prefix_cache_reads')
        charge(ledger, 'prefix_cache_read_bytes', sequence.numel()*sequence.element_size())
        charge(ledger, 'feature_to_cpu64_transfers')
        charge(ledger, 'feature_to_cpu64_transfer_bytes', fused.numel()*8)
        charge(ledger, 'late_host_seconds', time.perf_counter()-started)
        budget.check()
        return h
