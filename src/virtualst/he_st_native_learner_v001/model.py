"""One shared image path and actual CPU64 terminal parameters for all examples."""
import hashlib
import time
from contextlib import nullcontext
import numpy as np
import torch
from torch import nn
from virtualst.he_st_measure_v001.operator import frozen_array
from .contracts import ImageInput, GlobalBatch, charge, identity


def _positive(value, label):
    if value.device.type != 'cpu' or value.dtype != torch.float64:
        raise ValueError(label + ' must stay CPU64')
    if not bool(torch.isfinite(value).all()) or bool((value <= 0).any()):
        raise ValueError(label + ' overflow/underflow/nonpositive; no clipping')
    return value


class ProfileHead(nn.Module):
    def __init__(self, d, K, G, seed):
        super().__init__()
        generator = torch.Generator(device='cpu').manual_seed(seed)
        self.alpha = nn.Parameter(torch.randn(d, dtype=torch.float64, generator=generator) * .04)
        self.W = nn.Parameter(torch.randn(d, K, dtype=torch.float64, generator=generator) * .08)
        self.eta = nn.Parameter(torch.randn(K, G, dtype=torch.float64, generator=generator) * .2)

    def fields(self, h, gene_slice=None):
        if h.device.type != 'cpu' or h.dtype != torch.float64:
            raise ValueError('Terminal h must be CPU64')
        if any(p.device.type != 'cpu' or p.dtype != torch.float64 for p in (self.alpha, self.W)):
            raise ValueError('Terminal alpha/W must stay CPU64')
        return _positive((h @ self.alpha).exp()[:, None] * (h @ self.W).softmax(1), 'V')

    def profiles(self):
        return _positive(self.eta.softmax(1), 'B')


class MILHead(nn.Module):
    def __init__(self, d, G, seed):
        super().__init__()
        generator = torch.Generator(device='cpu').manual_seed(seed)
        self.D = nn.Parameter(torch.randn(d, G, dtype=torch.float64, generator=generator) * .06)

    def fields(self, h, gene_slice=None):
        if h.device.type != 'cpu' or h.dtype != torch.float64:
            raise ValueError('Terminal h must be CPU64')
        if self.D.device.type != 'cpu' or self.D.dtype != torch.float64:
            raise ValueError('Terminal unrestricted D must stay CPU64')
        matrix = self.D if gene_slice is None else self.D[:, gene_slice]
        return _positive((h @ matrix).exp(), 'Lambda')

    def profiles(self):
        return None


class NativeLearner(nn.Module):
    def __init__(self, encoder, gene_ids, *, arm='profile', K=2, seed=20261017):
        super().__init__()
        genes = tuple(gene_ids)
        if (not isinstance(encoder, nn.Module) or not genes or any(type(g) is not str or not g for g in genes)
                or len(set(genes)) != len(genes) or arm not in ('profile', 'mil')
                or type(K) is not int or K < 1 or type(seed) is not int or seed < 0):
            raise ValueError('Explicit encoder/common panel/arm/K/seed required')
        self.encoder, self.gene_ids, self.arm, self.K, self.seed = encoder, genes, arm, K, seed
        self.head = (ProfileHead(encoder.feature_width, K, len(genes), seed) if arm == 'profile'
                     else MILHead(encoder.feature_width, len(genes), seed))
        self.eval()

    def train(self, mode=True):
        super().train(False)
        return self

    def architecture(self):
        return {'schema': 'virtualst.native_learner.model.v001', 'arm': self.arm,
                'gene_ids': list(self.gene_ids), 'K': self.K, 'seed': self.seed,
                'feature_width': self.encoder.feature_width, 'head_dtype': 'float64',
                'head_device': 'cpu', 'encoder': self.encoder.architecture()}

    def selected_state_dict(self):
        state = {'encoder.' + name: value.detach().cpu().clone()
                 for name, value in self.encoder.selected_state_dict().items()}
        state.update({'head.' + name: p.detach().cpu().clone() for name, p in self.head.named_parameters()})
        return state

    def load_selected_state_dict(self, state):
        expected = self.selected_state_dict()
        if type(state) is not dict or set(state) != set(expected):
            raise ValueError('Exact selected image/fusion/CPU64 head state names required')
        for name, target in expected.items():
            value = state[name]
            if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                    or value.dtype != target.dtype or value.shape != target.shape
                    or not bool(torch.isfinite(value).all())):
                raise ValueError('Invalid selected state: ' + name)
        # Validate the entire bundle before either module is mutated.
        self.encoder.load_selected_state_dict({n[len('encoder.'):]: v for n, v in state.items() if n.startswith('encoder.')})
        with torch.no_grad():
            for name, parameter in self.head.named_parameters():
                parameter.copy_(state['head.' + name])
        self.eval()
        return self

    def state_identity(self, ledger=None):
        started = time.perf_counter()
        state = self.selected_state_dict()
        digest = hashlib.sha256(identity(self.architecture()).encode())
        total = 0
        for name, value in sorted(state.items()):
            array = value.numpy()
            digest.update(identity([name, array.dtype.str, list(array.shape)]).encode())
            digest.update(array.tobytes())
            total += array.nbytes
        charge(ledger, 'selected_state_hash_calls')
        charge(ledger, 'selected_state_hash_bytes', total)
        charge(ledger, 'selected_state_hash_host_seconds', time.perf_counter() - started)
        return digest.hexdigest()

    def state_version(self, ledger=None):
        """Lightweight mutation check inside a controlled fixed-parameter pass.

        Full byte hashes at pass boundaries still detect raw-storage mutations
        that deliberately bypass PyTorch's in-place version counters.
        """
        charge(ledger, 'selected_state_version_checks')
        return tuple((name, id(p), p._version, str(p.dtype), str(p.device), tuple(p.shape))
                     for name, p in self.named_parameters() if p.requires_grad)

    def make_caches(self, batch, *, budget, ledger=None):
        if type(batch) is not GlobalBatch or batch.gene_ids != self.gene_ids:
            raise ValueError('Shared batch panel mismatch')
        budget.check(sum(e.image.rgb.nbytes + e.targets.nbytes + e.observed.nbytes + e.weights.nbytes for e in batch.examples))
        caches = []
        for example in batch.examples:
            caches.append(self.encoder.prefix_cache(example.image, budget=budget, ledger=ledger))
            budget.check(sum(getattr(c, 'nbytes', 0) for c in caches))
        return tuple(caches)

    def iter_chunks(self, batch, caches, *, grad, budget, ledger=None):
        if type(batch) is not GlobalBatch or batch.gene_ids != self.gene_ids or len(caches) != len(batch.examples):
            raise ValueError('Global image/cache/panel alignment mismatch')
        for example, (_, atom_offset), cache in zip(batch.examples, batch.offsets, caches):
            controlled = getattr(self.encoder, 'controlled_pass', None)
            manager = controlled(example.image, cache, budget=budget, ledger=ledger) if controlled else nullcontext(None)
            with manager as token:
                for window in example.image.geometry.windows:
                    budget.check()
                    options = {} if token is None else {'validation_token': token}
                    h = self.encoder.features(example.image, window, cache, grad=grad, budget=budget, ledger=ledger, **options)
                    if (h.dtype != torch.float64 or h.device.type != 'cpu'
                            or tuple(h.shape) != (len(window.global_cols), self.encoder.feature_width)
                            or not bool(torch.isfinite(h).all()) or not torch.equal(h[:, -1], torch.ones_like(h[:, -1]))):
                        raise ValueError('Window feature CPU64 shape/constant-intercept contract differs')
                    yield np.asarray(window.global_cols, dtype=np.int64) + atom_offset, h
                    budget.check()

    def predict(self, image, *, budget, ledger=None, gene_chunk=32):
        """A genuinely new H-only image/geometry, with no training Example or RNA."""
        if type(image) is not ImageInput or type(gene_chunk) is not int or gene_chunk < 1:
            raise ValueError('H-only input and positive gene chunk required')
        cache = self.encoder.prefix_cache(image, budget=budget, ledger=ledger)
        n, G = image.geometry.operator.n_supports, len(self.gene_ids)
        budget.check(n * (self.K if self.arm == 'profile' else G) * 8 + cache.nbytes)
        native = torch.zeros((n, self.K if self.arm == 'profile' else G), dtype=torch.float64)
        controlled = getattr(self.encoder, 'controlled_pass', None)
        manager = controlled(image, cache, budget=budget, ledger=ledger) if controlled else nullcontext(None)
        with torch.no_grad(), manager as token:
            for window in image.geometry.windows:
                options = {} if token is None else {'validation_token': token}
                h = self.encoder.features(image, window, cache, grad=False, budget=budget, ledger=ledger, **options)
                rows = torch.tensor(window.coo_rows.copy(), dtype=torch.int64)
                cols = torch.tensor(window.coo_gather_cols.copy(), dtype=torch.int64)
                values = torch.tensor(window.coo_values.copy(), dtype=torch.float64)[:, None]
                if self.arm == 'profile':
                    V = self.head.fields(h)
                    native.index_add_(0, rows, V.index_select(0, cols) * values)
                else:
                    for start in range(0, G, gene_chunk):
                        sl = slice(start, min(G, start + gene_chunk))
                        fields = self.head.fields(h, sl)
                        native[:, sl].index_add_(0, rows, fields.index_select(0, cols) * values)
                        charge(ledger, 'MIL_prediction_gene_chunks')
            mu = native @ self.head.profiles() if self.arm == 'profile' else native
            _positive(mu, 'native prediction')
        charge(ledger, 'H_only_prediction_calls')
        budget.check()
        return frozen_array(mu.numpy())
