"""Count-free preparation/query and bounded no-pickle numerical persistence."""
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import json
from math import prod
import zipfile
import numpy as np
import torch

from .contract import HOnlySection, Quartet
from .kernel import prepare_overlap_kernel
from .model import ArrangementNet, AntisymmetricDirectNet
from .scaler import HScaler
from .utils import readonly, array_hash, digest, frozen, plain


def _network(architecture):
    args = {k: architecture[k] for k in ('input_dim', 'n_genes', 'width', 'seed')}
    if architecture['mode'] == 'direct_pair':
        return AntisymmetricDirectNet(**args)
    if architecture['mode'] not in ('field', 'mean_only'):
        raise ValueError('Unknown arrangement architecture')
    return ArrangementNet(**args, rank=architecture['rank'])


def _validate_architecture(architecture, scaler):
    if set(architecture) != {'input_dim', 'n_genes', 'width', 'seed', 'mode', 'rank'}:
        raise ValueError('Exact declared architecture keys required')
    if (any(type(architecture[k]) is not int for k in ('input_dim', 'n_genes', 'width', 'seed', 'rank'))
            or architecture['width'] != 64 or not 0 <= architecture['seed'] < 2 ** 63
            or architecture['input_dim'] != scaler.descriptor_dim
            or architecture['n_genes'] != len(scaler.metadata['gene_ids'])
            or architecture['mode'] not in ('field', 'mean_only', 'direct_pair')
            or architecture['rank'] != (4 if architecture['mode'] == 'field' else 0)):
        raise ValueError('Architecture differs from the finite declared model family')
    D, G, W, rank = (architecture[k] for k in ('input_dim', 'n_genes', 'width', 'rank'))
    shared = (D + 1) * W + (W + 1) * W
    count = shared + ((2 * W + 2 * G + 2) * W + W + 1 if architecture['mode'] == 'direct_pair'
                      else (W + 1) * G * (1 + rank))
    if D < 1 or G < 2 or 8 * (count + 2 * scaler.input_dim) > 64 * 1024 ** 2:
        raise ValueError('Declared numerical network exceeds allocation bound before construction')


def _validate_npy_members(path, expected, cap):
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (len(members) != len(expected) or not 1 <= len(members) <= 32
                or {m.filename for m in members} != expected or sum(m.file_size for m in members) > cap):
            raise ValueError('Deployment expanded allocation/member mismatch')
        for member in members:
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=16384)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=16384)
                else:
                    raise ValueError('Unsupported bounded numerical header version')
                if (dtype != np.dtype(np.float64) or fortran or len(shape) > 3
                        or any(type(d) is not int or d < 0 for d in shape)
                        or prod(shape) > cap // 8 or stream.tell() + 8 * prod(shape) != member.file_size):
                    raise ValueError('Numerical header shape/dtype exceeds actual bounded member bytes')


def _source_pins():
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}


@dataclass(frozen=True, slots=True, eq=False)
class ArrangementPrediction:
    T: np.ndarray
    p: np.ndarray
    quartet_ids: tuple[str, ...]
    model_identity: str
    prepared_identity: str

    def __post_init__(self):
        T, p = np.asarray(self.T), np.asarray(self.p)
        if (T.ndim != 1 or T.shape != p.shape or len(T) != len(self.quartet_ids)
                or not np.isfinite(T).all() or not np.isfinite(p).all()
                or np.any(p < 0) or np.any(p > 1)):
            raise ValueError('Finite arrangement log odds/propensity required')
        object.__setattr__(self, 'T', readonly(T)); object.__setattr__(self, 'p', readonly(p))


@dataclass(frozen=True, slots=True, eq=False)
class PreparedArrangement:
    image: HOnlySection
    kernel: object
    model: object = field(repr=False)
    a: np.ndarray | None = field(repr=False)
    u: np.ndarray | None = field(repr=False)
    encoded: np.ndarray | None = field(repr=False)
    _network: object = field(repr=False)
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)
    _parameter_binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        self.image.validate_binding(); self.kernel.validate_binding(); self.model.validate_binding()
        if self.kernel.image is not self.image:
            raise ValueError('Kernel must use the exact complete H context')
        for name in ('a', 'u', 'encoded'):
            value = getattr(self, name)
            if value is not None:
                if not np.isfinite(value).all():
                    raise ValueError('Finite prepared H-only outputs required')
                object.__setattr__(self, name, readonly(value))
        object.__setattr__(self, 'identity', digest({'model': self.model.identity,
            'H': self.image.identity, 'kernel': self.kernel.identity,
            'prepared_arrays': {n: array_hash(getattr(self, n)) for n in ('a', 'u', 'encoded')
                                if getattr(self, n) is not None}}))
        names = ('image', 'kernel', 'model', 'a', 'u', 'encoded', '_network', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))
        object.__setattr__(self, '_parameter_binding', tuple((p, p._version) for p in self._network.parameters()))

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Prepared H context/output field was replaced')
        self.image.validate_binding(); self.kernel.validate_binding(); self.model.validate_binding()
        current = tuple(self._network.parameters())
        if (len(current) != len(self._parameter_binding)
                or any(p is not saved or p._version != version for p, (saved, version)
                       in zip(current, self._parameter_binding))):
            raise ValueError('Private prepared network was modified after H-only preparation')


@dataclass(frozen=True, slots=True, eq=False)
class DeploymentModel:
    parameters: dict
    architecture: dict
    scaler: HScaler
    fit_info: dict
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.scaler) is not HScaler:
            raise TypeError('Explicit fit-only HScaler required')
        self.scaler.validate_binding()
        _validate_architecture(self.architecture, self.scaler)
        if (self.architecture['input_dim'] != self.scaler.descriptor_dim
                or self.architecture['n_genes'] != len(self.scaler.metadata['gene_ids'])):
            raise ValueError('Network and fit-only H/catalogue dimensions differ')
        if (self.fit_info.get('schema') == 'h_only_arrangement_ppml_fit.v1'
                and self.fit_info.get('status') != 'RESOLVED'):
            raise ValueError('Unresolved/nonfinite/no-shape PPML fit cannot deploy')
        if any(np.iscomplexobj(v) for v in self.parameters.values()):
            raise ValueError('Real numerical model parameters required')
        parameters = {k: readonly(v) for k, v in self.parameters.items()}
        if not parameters or any(not np.isfinite(v).all() for v in parameters.values()):
            raise ValueError('Finite declared numerical network state required')
        network = _network(self.architecture)
        expected = network.state_dict()
        if set(parameters) != set(expected) or any(parameters[k].shape != tuple(v.shape) for k, v in expected.items()):
            raise ValueError('Network numerical schema/parameter shape mismatch')
        object.__setattr__(self, 'parameters', frozen(parameters))
        object.__setattr__(self, 'architecture', frozen(plain(self.architecture)))
        object.__setattr__(self, 'fit_info', frozen(plain(self.fit_info)))
        object.__setattr__(self, 'identity', digest({'parameters': {k: array_hash(v) for k, v in parameters.items()},
            'architecture': self.architecture, 'scaler': self.scaler.identity, 'fit_info': self.fit_info}))
        names = ('parameters', 'architecture', 'scaler', 'fit_info', 'identity')
        object.__setattr__(self, '_binding', (names, tuple(getattr(self, n) for n in names)))

    @classmethod
    def from_network(cls, network, architecture, scaler, fit_info):
        return cls({k: v.detach().cpu().numpy() for k, v in network.state_dict().items()},
                   architecture, scaler, fit_info)

    @property
    def cost(self):
        return self.fit_info['cost']

    def validate_binding(self):
        if any(getattr(self, n) is not v for n, v in zip(*self._binding)):
            raise ValueError('Deployment state replaced after immutable binding')
        self.scaler.validate_binding()

    def prepare(self, image):
        """Complete H-only support context once, with no count/label argument."""
        self.validate_binding()
        if type(image) is not HOnlySection:
            raise TypeError('A count-free typed HOnlySection is required')
        kernel = prepare_overlap_kernel(image)
        X = torch.tensor(np.array(self.scaler.transform(image, kernel)), dtype=torch.float64)
        network = _network(self.architecture)
        network.load_state_dict({k: torch.tensor(np.array(v), dtype=torch.float64) for k, v in self.parameters.items()}, strict=True)
        network.eval()
        for param in network.parameters():
            param.requires_grad_(False)
        with torch.no_grad():
            if self.architecture['mode'] == 'direct_pair':
                encoded = network.encode(X).numpy(); a = u = None
            else:
                a, u = (v.numpy() for v in network(X)); encoded = None
        return PreparedArrangement(image, kernel, self, a, u, encoded, network)

    def query(self, prepared, quartets):
        """Return the declared per-pair T/p; queries never accept target RNA."""
        self.validate_binding()
        if type(prepared) is not PreparedArrangement or prepared.model is not self:
            raise ValueError('Exact prepared context from this model required')
        prepared.validate_binding()
        if type(quartets) is Quartet:
            quartets = (quartets,)
        quartets = tuple(quartets)
        if any(type(q) is not Quartet for q in quartets):
            raise TypeError('Typed oriented Quartet queries required')
        sites = {v: i for i, v in enumerate(prepared.image.support_ids)}
        genes = {v: g for g, v in enumerate(prepared.image.gene_ids)}
        try:
            indices = np.asarray([(sites[q.i], sites[q.j], genes[q.g], genes[q.h]) for q in quartets], dtype=np.int64).reshape(-1, 4)
        except KeyError as exc:
            raise ValueError('Query outside exact support/gene catalogue') from exc
        i, j, g, h = indices.T
        k = np.asarray(prepared.kernel.values(i, j))
        if self.architecture['mode'] == 'direct_pair':
            with torch.no_grad():
                T, p = prepared._network.scores_from_encoded(torch.tensor(np.array(prepared.encoded), dtype=torch.float64),
                    torch.tensor(indices, dtype=torch.long), torch.tensor(np.array(k), dtype=torch.float64))
                T, p = T.numpy(), p.numpy()
        else:
            a, u = prepared.a, prepared.u
            T = a[i, g] + a[j, h] - a[i, h] - a[j, g]
            T = T + k * ((u[i, g] * u[j, h]).sum(axis=1) - (u[i, h] * u[j, g]).sum(axis=1))
            p = np.empty_like(T); positive = T >= 0
            p[positive] = 1 / (1 + np.exp(-T[positive]))
            e = np.exp(T[~positive]); p[~positive] = e / (1 + e)
        return ArrangementPrediction(T, p, tuple(q.identity for q in quartets), self.identity, prepared.identity)

    def save(self, directory):
        self.validate_binding()
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        keys = sorted(self.parameters)
        arrays = {'scaler_mean': self.scaler.mean, 'scaler_scale': self.scaler.scale}
        arrays.update({f'parameter_{i}': self.parameters[k] for i, k in enumerate(keys)})
        path = directory / 'state.npz'
        with path.open('xb') as stream:
            np.savez(stream, **arrays)
        metadata = {'schema': 'h_only_arrangement_deployment.v1', 'architecture': plain(self.architecture),
            'scaler_metadata': plain(self.scaler.metadata), 'scaler_identity': self.scaler.identity,
            'fit_info': plain(self.fit_info), 'parameter_keys': keys, 'identity': self.identity,
            'array_hashes': {k: array_hash(v) for k, v in arrays.items()},
            'npz_sha256': sha256(path.read_bytes()).hexdigest(), 'source_pins': _source_pins()}
        metadata['metadata_hash'] = digest(metadata)
        meta = directory / 'model.json'
        meta.write_text(json.dumps(metadata, sort_keys=True, allow_nan=False), encoding='utf-8')
        if self.load(directory).identity != self.identity:
            raise RuntimeError('No-pickle roundtrip changed deployment identity')
        return meta

    @classmethod
    def load(cls, directory):
        directory = Path(directory); meta, path = directory / 'model.json', directory / 'state.npz'
        cap = 64 * 1024 ** 2
        if meta.stat().st_size > 8 * 1024 ** 2 or path.stat().st_size > cap:
            raise ValueError('Deployment artifact exceeds explicit allocation cap')
        metadata = json.loads(meta.read_text(encoding='utf-8'))
        if (metadata.pop('metadata_hash', None) != digest(metadata)
                or metadata['schema'] != 'h_only_arrangement_deployment.v1'
                or metadata['source_pins'] != _source_pins()
                or metadata['npz_sha256'] != sha256(path.read_bytes()).hexdigest()):
            raise ValueError('Deployment schema/source/metadata/array integrity failure')
        _validate_npy_members(path, {k + '.npy' for k in metadata['array_hashes']}, cap)
        with np.load(path, allow_pickle=False, max_header_size=16384) as archive:
            arrays = {k: archive[k] for k in metadata['array_hashes']}
        if any(v.dtype != np.float64 or array_hash(v) != metadata['array_hashes'][k] for k, v in arrays.items()):
            raise ValueError('Deployment numerical dtype/content integrity failure')
        scaler = HScaler(arrays.pop('scaler_mean'), arrays.pop('scaler_scale'), metadata['scaler_metadata'])
        if scaler.identity != metadata['scaler_identity']:
            raise ValueError('Scaler identity changed on recovery')
        parameters = {k: arrays[f'parameter_{i}'] for i, k in enumerate(metadata['parameter_keys'])}
        result = cls(parameters, metadata['architecture'], scaler, metadata['fit_info'])
        if result.identity != metadata['identity']:
            raise ValueError('Deployment identity changed on recovery')
        return result
