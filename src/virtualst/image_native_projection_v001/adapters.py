"""Public H-only preparation and self-contained projection restoration."""
import json
import torch
from pathlib import Path
from .contracts import ProjectionConfig, Scene
from .features import ProjectionFeatures
from .training import fit_native
from . import persistence
from ..image_context_measure_v002.geometry import build_graph
from ..native_response_optimized_v001.imaging import ImageEngine


class System:
    def __init__(self, engine, config, architecture='retained_kaiko'):
        config.validate()
        engine._check_foundation(full=True)
        if engine.embedding_dim != config.embedding_dim:
            raise ValueError('Embedding dimension mismatch')
        self.ancestry = {k:v.detach().cpu().clone() for k,v in engine._backbone.state_dict().items()}
        self.engine, self.config, self.architecture = engine, config, architecture
        self.image_spec, self.limits, self.ledger = engine.image_spec, engine.limits, engine.ledger
        self.base_reference = self.image_spec['base_reference']
        tail = engine.new_tail(trainable=True)
        self.features = ProjectionFeatures(tail.block, tail.norm, config, ledger=self.ledger, image_spec=self.image_spec)
        self.predictor = None
        self.graph_k = None
        self.ledger.add('owned_ancestry_bytes', sum(v.numel()*v.element_size() for v in self.ancestry.values()))

    def prepare(self, session_H, case_ids, directory, deadline, k=None):
        k = self.graph_k if k is None and self.graph_k is not None else (8 if k is None else k)
        if type(k) is not int or k < 1 or (self.graph_k is not None and k != self.graph_k):
            raise ValueError('Bound graph k mismatch')
        self.graph_k = k
        case_ids = tuple(case_ids)
        geometries = {}
        with session_H.lease(case_ids):
            for cid in case_ids:
                case = session_H.require_lease(cid)
                geometries[cid] = (case.centers_xy, case.component_ids, case.support_ids)
        bank = self.engine.prepare(session_H, case_ids, directory, deadline)
        return [Scene(bank, cid, build_graph(*geometries[cid], k=k), tuple(geometries[cid][2])) for cid in case_ids]

    def fit(self, cases, deadline=None, frozen_representation=False):
        cases = tuple(cases)
        for case in cases:
            self._check_graph(case.scene)
        self.predictor = fit_native(self.features, cases, deadline=deadline, frozen_representation=frozen_representation)
        return self.predictor

    def predict(self, scene, **kwargs):
        if self.predictor is None:
            raise ValueError('Fit or load before predict')
        self._check_graph(scene)
        return self.predictor.predict_h(scene, **kwargs)

    def _check_graph(self, scene):
        if self.graph_k is None:
            raise ValueError('Graph construction not bound')
        scene.validate()
        with scene.bank._source.lease([scene.case_id]):
            case = scene.bank._source.require_lease(scene.case_id)
            expected = build_graph(case.centers_xy, case.component_ids, case.support_ids, k=self.graph_k)
        if not torch.equal(scene.graph.indices, expected.indices) or not torch.equal(scene.graph.weights, expected.weights):
            raise ValueError('Scene graph differs from bound construction')

    def save(self, directory, provenance=None):
        if self.predictor is None:
            raise ValueError('Fit or load before save')
        if self.graph_k is None:
            raise ValueError('Graph construction not bound')
        provenance = {} if provenance is None else dict(provenance)
        if 'projection_graph' in provenance:
            raise ValueError('Reserved provenance key')
        provenance['projection_graph'] = {'recipe':'build_graph.v001', 'k':self.graph_k}
        return persistence.save(self.predictor, directory, provenance=provenance, ancestry=self.ancestry,
                                image_spec=self.image_spec, architecture=self.architecture, limits=self.limits)


def load_system(directory, *, backbone_factory, expected_image_spec, limits, ledger,
                device='cpu', architecture='retained_kaiko'):
    """Factory must construct trusted untrained structure without fetching base weights."""
    root = Path(directory)
    persistence._safe(root)
    path = root / 'bundle.json'
    if persistence._safe(path).st_size > min(16 << 20, limits.max_artifact_bytes):
        raise ValueError('Metadata cap')
    meta = json.loads(path.read_text(encoding='utf8'), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    persistence._validate(meta, limits)
    if (meta['image_spec'] != expected_image_spec or meta['architecture'] != architecture
            or expected_image_spec['device'] != str(device) or not expected_image_spec['base_reference']):
        raise ValueError('Expected image/base/device/architecture identity mismatch')
    cfg = dict(meta['config']); cfg['genes'] = tuple(cfg['genes'])
    config = ProjectionConfig(**cfg).validate()
    if config.embedding_dim != expected_image_spec['embedding_dim']:
        raise ValueError('Expected embedding dimension')
    graph = (meta.get('provenance') or {}).get('projection_graph')
    if (type(graph) is not dict or set(graph) != {'recipe','k'} or graph['recipe'] != 'build_graph.v001'
            or type(graph['k']) is not int or graph['k'] < 1):
        raise ValueError('Saved graph construction required')
    layout = {}
    for name, record in expected_image_spec['tail_state_spec'].items():
        branch, suffix = name.split('.', 1)
        if branch not in ('block', 'norm'):
            raise ValueError('Tail layout')
        for prefix in ('frozen_', 'tail_'):
            layout[prefix + branch + '.' + suffix] = record
    width = 1 + 24 * config.embedding_dim
    for name, shape in {'C':[config.frozen_width,width], 'd':[config.frozen_width],
                        'E':[config.learned_width,width], 'b':[config.learned_width]}.items():
        layout[name] = {'shape':shape, 'dtype':'float64'}
    def block_norm_factory():
        ledger.add('image_factory_requests'); ledger.add('image_factory_attempts')
        model = backbone_factory()
        ledger.add('image_factory_returns')
        model.eval()
        return model.blocks[11], model.norm
    block_norm_factory.architecture = architecture
    block_norm_factory.expected_feature_layout = layout
    predictor = persistence.load(root, block_norm_factory=block_norm_factory, ledger=ledger, limits=limits)
    def prefix_factory():
        model = backbone_factory()
        model.load_state_dict(predictor._ancestry, strict=True)
        return model.eval()
    engine = ImageEngine(prefix_factory, device=device, base_reference=expected_image_spec['base_reference'], limits=limits, ledger=ledger)
    if engine.image_spec != expected_image_spec:
        raise ValueError('Restored prefix identity mismatch')
    system = System(engine, config, architecture)
    system.predictor, system.features = predictor, predictor.features
    system.graph_k = graph['k']
    return system

