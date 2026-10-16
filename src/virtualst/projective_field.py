"""Projective count means on an explicit canonical tree and resolution bands.

Observed rows are a prefix-free frontier of canonical unions of finest atoms.
All node means are conserved sums. In isolated mode, separate trainable modules
per band ensure a coarse-only step cannot change a deeper conditional allocation
function, including on other H inputs. A shared trainable path supplies an
explicit control. Absolute fine means can change through ancestor mass. Explicit geometry metadata is a caller contract; this
prototype does not turn an arbitrary tree into physical resolution evidence.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from .allocation_field import AllocationField, AllocationFieldOptions, conserved_tree_flow
from .compiled_circuit import compile_tree
from .feature_identity import feature_identity
from .model import Prediction
from .observation import ImageCase, native_count_score
from .operator_features import FullImageDictionary


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _ids(values, name):
    if (not isinstance(values, (tuple, list)) or not values
            or any(not isinstance(value, str) or not value for value in values)
            or len(set(values)) != len(values)):
        raise ValueError('explicit ordered nonempty unique '+name+' required')
    return tuple(values)


@dataclass(frozen=True)
class CanonicalTree:
    parent: torch.Tensor
    leaf_nodes: torch.Tensor  # Native ImageCase row order, not sorted node order.
    node_ids: tuple[str, ...]
    leaf_support_ids: tuple[str, ...]
    node_band: tuple[int, ...]  # Internal split band; finest leaves use -1.
    band_definitions: tuple[str, ...]
    geometry_source: str

    def compile(self, image=None):
        topology = compile_tree(self.parent, self.leaf_nodes)
        node_ids = _ids(self.node_ids, 'canonical node IDs')
        support_ids = _ids(self.leaf_support_ids, 'canonical finest support IDs')
        definitions = _ids(self.band_definitions, 'ordered resolution band definitions')
        if (len(node_ids) != len(self.parent) or len(support_ids) != len(self.leaf_nodes)
                or not isinstance(self.geometry_source, str) or not self.geometry_source
                or not isinstance(self.node_band, (tuple, list))
                or len(self.node_band) != len(self.parent)
                or any(type(band) is not int for band in self.node_band)):
            raise ValueError('canonical tree geometry/band/native support dimensions differ')
        leaves = set(self.leaf_nodes.tolist())
        for node, band in enumerate(self.node_band):
            if ((node in leaves and band != -1)
                    or (node not in leaves and not 0 <= band < len(definitions))):
                raise ValueError('internal split bands and finest leaf sentinel differ')
            if node and node not in leaves:
                ancestor_band = self.node_band[int(self.parent[node])]
                if band <= ancestor_band:
                    raise ValueError('descendant internal bands must strictly increase')
        if image is not None:
            if not isinstance(image, ImageCase):
                raise ValueError('canonical image requires ImageCase')
            image.validate()
            if image.support_ids != support_ids:
                raise ValueError('canonical finest leaf/image native ordering differs')
        sizes = torch.zeros(len(self.parent), dtype=torch.float64)
        for leaf in self.leaf_nodes.tolist():
            node = leaf
            while node >= 0:
                sizes[node] += 1
                node = int(self.parent[node])
        if torch.any(sizes <= 0):
            raise ValueError('positive descendant finest-atom count required at every node')
        return CanonicalLayout(topology, sizes, tuple(self.node_band), node_ids,
                               support_ids, definitions, self.identity(validate=False))

    def identity(self, *, validate=True):
        if validate:
            self.compile()
        return sha256(_json(dict(parent=self.parent.tolist(), leaf_nodes=self.leaf_nodes.tolist(),
            node_ids=list(self.node_ids), leaf_support_ids=list(self.leaf_support_ids),
            node_band=list(self.node_band), band_definitions=list(self.band_definitions),
            geometry_source=self.geometry_source)).encode()).hexdigest()


@dataclass(frozen=True)
class CanonicalLayout:
    topology: object
    sizes: torch.Tensor
    node_band: tuple[int, ...]
    node_ids: tuple[str, ...]
    support_ids: tuple[str, ...]
    band_definitions: tuple[str, ...]
    tree_id: str


@dataclass(frozen=True)
class ProjectiveImageCase:
    image: ImageCase
    tree: CanonicalTree

    def validate(self):
        if not isinstance(self.tree, CanonicalTree):
            raise ValueError('explicit canonical tree required')
        return self.tree.compile(self.image)


@dataclass(frozen=True)
class FrontierCountObservation:
    case_id: str
    source_group: str
    tree_id: str
    node_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    counts: torch.Tensor
    observed: torch.Tensor
    assay: str
    support: str  # Finest-atom support contract; node IDs specify its unions.
    source: str

    def validate(self, case, *, layout=None):
        layout = case.validate() if layout is None else layout
        image = case.image
        nodes = _ids(self.node_ids, 'frontier node IDs')
        _ids(self.gene_ids, 'frontier gene IDs')
        if (self.case_id != image.case_id or self.source_group != image.source_group
                or self.tree_id != layout.tree_id or self.assay != image.assay
                or self.support != image.support or not isinstance(self.source, str) or not self.source):
            raise ValueError('frontier case/source/tree/assay/support binding differs')
        index = {node: row for row, node in enumerate(layout.node_ids)}
        if any(node not in index for node in nodes):
            raise ValueError('unknown frontier canonical node')
        selected_nodes = {index[node] for node in nodes}
        for node in selected_nodes:
            ancestor = int(layout.topology.parent[node])
            while ancestor >= 0:
                if ancestor in selected_nodes:
                    raise ValueError('frontier must be prefix-free; nested count labels overlap')
                ancestor = int(layout.topology.parent[ancestor])
        shape = (len(nodes), len(self.gene_ids))
        if (not isinstance(self.counts, torch.Tensor) or self.counts.shape != shape
                or self.counts.dtype != torch.float64 or self.counts.device.type != 'cpu'
                or not isinstance(self.observed, torch.Tensor) or self.observed.shape != shape
                or self.observed.dtype != torch.bool or self.observed.device.type != 'cpu'):
            raise ValueError('CPU float64 frontier counts and aligned boolean mask required')
        selected = self.counts[self.observed]
        if (selected.numel() == 0 or not torch.isfinite(selected).all()
                or torch.any(selected < 0) or torch.any(selected != selected.round())):
            raise ValueError('nonempty finite nonnegative native integer frontier counts required')
        return tuple(index[node] for node in nodes)


@dataclass(frozen=True)
class ProjectiveFieldOptions:
    programs: int = 4
    hidden_width: int = 24
    fourier_width: int = 32
    bandwidth: float = 1.
    seed: int = 20261016
    steps: int = 40
    learning_rate: float = .002
    weight_decay: float = .0001
    mean_floor: float = 1e-8
    sharing: str = 'isolated'

    def validate(self):
        values = asdict(self)
        values.pop('sharing')
        AllocationFieldOptions(**values).validate()
        if self.sharing not in ('isolated', 'shared'):
            raise ValueError('isolated or shared trainable band path required')


def _validate_pairs(training_cases):
    pairs = tuple(training_cases)
    if not pairs:
        raise ValueError('declared canonical image/frontier fitting pairs required')
    first, reference = pairs[0]
    seen = set()
    for case, observation in pairs:
        if not isinstance(case, ProjectiveImageCase) or not isinstance(observation, FrontierCountObservation):
            raise ValueError('ProjectiveImageCase and FrontierCountObservation required')
        layout = case.validate()
        observation.validate(case, layout=layout)
        image = case.image
        if image.case_id in seen:
            raise ValueError('duplicate fitting case')
        seen.add(image.case_id)
        if (image.features.device.type != 'cpu' or image.features.dtype != torch.float64
                or observation.gene_ids != reference.gene_ids or image.assay != first.image.assay
                or image.support != first.image.support
                or image.features.shape[1] != first.image.features.shape[1]
                or feature_identity(image) != feature_identity(first.image)
                or case.tree.band_definitions != first.tree.band_definitions):
            raise ValueError('one CPU float64 panel/assay/finest support/producer/band contract required')
    return pairs


def _active_bands(layout, observation, frontier_rows):
    """Only strict observed-node ancestors can identify a conditional split."""
    active = set()
    for row, node in enumerate(frontier_rows):
        if not bool(observation.observed[row].any()):
            continue
        ancestor = int(layout.topology.parent[node])
        while ancestor >= 0:
            active.add(layout.node_band[ancestor])
            ancestor = int(layout.topology.parent[ancestor])
    return tuple(sorted(active))


def _mean_offset(pairs, floor):
    groups = Counter(case.image.source_group for case, _ in pairs)
    numerator = torch.zeros(len(pairs[0][1].gene_ids), dtype=torch.float64)
    denominator = torch.zeros_like(numerator)
    for case, observation in pairs:
        layout = case.validate()
        rows = observation.validate(case, layout=layout)
        mask = observation.observed
        measure = (mask.to(torch.float64)*layout.sizes[list(rows), None]).sum()
        weight = 1/(len(groups)*groups[case.image.source_group]*float(measure))
        safe = torch.zeros_like(observation.counts).masked_scatter(mask, observation.counts[mask])
        numerator += weight*safe.sum(0)
        denominator += weight*(mask.to(torch.float64)*layout.sizes[list(rows), None]).sum(0)
    if torch.any(denominator <= 0):
        raise ValueError('each trained gene needs observed frontier supervision in fitting cases')
    offset = (numerator/denominator).clamp_min(floor).log()
    if not torch.isfinite(offset).all():
        raise FloatingPointError('nonfinite fitting-only finest-atom mean offset')
    return offset


def _pool_fixed_dictionary(phi, layout):
    topology = layout.topology
    sums = [None]*len(topology.nodes_by_depth)
    for depth in reversed(range(len(sums))):
        values = phi.new_zeros((len(topology.nodes_by_depth[depth]), phi.shape[1]))
        values = values.index_add(0, topology.leaf_positions[depth], phi[topology.leaf_rows[depth]])
        if depth+1 < len(sums):
            values = values.index_add(0, topology.parent_positions[depth+1], sums[depth+1])
        sums[depth] = values
    return torch.cat(sums, 0)[topology.restore_nodes]/layout.sizes[:, None]


class _BandSplit(torch.nn.Module):
    def __init__(self, width, genes, options, *, shared_width=None):
        super().__init__()
        self.program = (torch.nn.Sequential(
            torch.nn.Linear(2*width+2, options.hidden_width, dtype=torch.float64), torch.nn.SiLU(),
            torch.nn.Linear(options.hidden_width, options.programs, bias=False, dtype=torch.float64))
            if shared_width is None else torch.nn.Linear(shared_width, options.programs, bias=False, dtype=torch.float64))
        self.gene_contrasts = torch.nn.Parameter(.05*torch.randn(genes, options.programs, dtype=torch.float64))
        with torch.no_grad():
            (self.program[-1] if shared_width is None else self.program).weight.zero_()


@dataclass(frozen=True)
class ProjectiveQueryState:
    case_id: str
    support_ids: tuple[str, ...]
    node_ids: tuple[str, ...]
    leaf_nodes: torch.Tensor
    node_log_mean: torch.Tensor
    node_log_mass: torch.Tensor
    log_total: torch.Tensor
    log_child_probability: torch.Tensor
    node_program_scores: torch.Tensor
    tree_id: str
    model_id: str


class ProjectiveField(AllocationField):
    """Frontier-supervised count mean with globally protected finer splits.

Only fitted identity/sealing/save utilities are inherited from AllocationField;
the adapter, neural computation, fitting, queries and load are defined here.
    In isolated mode fixed dictionary features feed independent per-band scorers
    and gene contrasts. The shared control has one trainable image path feeding
    independent per-band projection heads and gene contrasts; it has no global
    protection of fine conditional functions during coarse training.
"""
    schema = 'virtualst-projective-frontier-count-field-v1'

    def __init__(self, feature_width, gene_ids, *, assay, support, feature_source,
                 band_definitions, options, fit_case_ids=(), fit_groups=()):
        torch.nn.Module.__init__(self)
        options.validate()
        self.gene_ids = _ids(gene_ids, 'trained gene IDs')
        self.band_definitions = _ids(band_definitions, 'ordered resolution band definitions')
        if not all(isinstance(value, str) and value for value in (assay, support, feature_source)):
            raise ValueError('explicit assay/finest support/image producer required')
        self.assay, self.support, self.feature_source = assay, support, feature_source
        self.options = options
        self.fit_case_ids, self.fit_groups = tuple(fit_case_ids), tuple(fit_groups)
        self.fit_feature_sources, self.fit_tree_ids, self.fit_case_groups = {}, {}, {}
        self.report, self.model_id = {}, None
        self.dictionary = FullImageDictionary(feature_width, fourier_width=options.fourier_width,
            bandwidth=options.bandwidth, seed=options.seed, dtype=torch.float64)
        width, genes = self.dictionary.output_width, len(self.gene_ids)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(options.seed)
            self.total_head = torch.nn.Sequential(
                torch.nn.Linear(width, options.hidden_width, dtype=torch.float64), torch.nn.SiLU(),
                torch.nn.Linear(options.hidden_width, genes, dtype=torch.float64))
            shared_width = len(self.band_definitions)*options.hidden_width if options.sharing == 'shared' else None
            self.shared_hidden = (None if shared_width is None else torch.nn.Sequential(
                torch.nn.Linear(2*width+2, shared_width, dtype=torch.float64), torch.nn.SiLU()))
            self.bands = torch.nn.ModuleList([_BandSplit(width, genes, options, shared_width=shared_width)
                                             for _ in self.band_definitions])
        with torch.no_grad():
            self.total_head[-1].weight.zero_()
            self.total_head[-1].bias.zero_()
        self.register_buffer('offset', torch.zeros(genes, dtype=torch.float64))
        self._gene_index = {gene: index for index, gene in enumerate(self.gene_ids)}

    @classmethod
    def _initialized(cls, pairs, options):
        first, observation = pairs[0]
        model = cls(first.image.features.shape[1], observation.gene_ids, assay=first.image.assay,
            support=first.image.support, feature_source=feature_identity(first.image),
            band_definitions=first.tree.band_definitions, options=options,
            fit_case_ids=tuple(case.image.case_id for case, _ in pairs),
            fit_groups=tuple(sorted({case.image.source_group for case, _ in pairs})))
        model.dictionary.fit(tuple(case.image for case, _ in pairs))
        model.fit_feature_sources = {case.image.case_id: case.image.feature_source for case, _ in pairs}
        model.fit_tree_ids = {case.image.case_id: case.tree.identity() for case, _ in pairs}
        model.fit_case_groups = {case.image.case_id: case.image.source_group for case, _ in pairs}
        with torch.no_grad():
            model.offset.copy_(_mean_offset(pairs, options.mean_floor))
        return model

    def _field(self, phi, layout):
        topology = layout.topology
        pooled = _pool_fixed_dictionary(phi, layout)
        log_total = math.log(len(phi))+self.offset+self.total_head(pooled[0])
        edge_count, genes = len(topology.parent)-1, len(self.gene_ids)
        scores = phi.new_zeros((edge_count, genes))
        node_programs = phi.new_zeros((len(topology.parent), self.options.programs))
        for band, module in enumerate(self.bands):
            children = [node for node in range(1, len(topology.parent))
                        if layout.node_band[int(topology.parent[node])] == band]
            if not children:
                continue
            indices = torch.tensor(children, dtype=torch.long)
            parents = topology.parent[indices]
            ratios = torch.stack(((layout.sizes[indices]/layout.sizes[parents]).log(),
                                  (layout.sizes[indices]/len(phi)).log()), 1)
            inputs = torch.cat((pooled[indices], pooled[parents], ratios), 1)
            programs = module.program(inputs if self.shared_hidden is None else self.shared_hidden(inputs))
            logits = layout.sizes[indices, None].log()+programs@module.gene_contrasts.T
            scores = scores.index_copy(0, indices-1, logits)
            node_programs = node_programs.index_copy(0, indices, programs)
        flow = conserved_tree_flow(topology.parent, topology.leaf_nodes, scores, topology=topology)
        node_log_mean = log_total[None, :]+flow.node_log_mass
        mean = node_log_mean.exp()
        if (not torch.isfinite(log_total).all() or not torch.isfinite(node_log_mean).all()
                or not torch.isfinite(mean).all() or torch.any(mean <= 0)):
            raise FloatingPointError('nonfinite/nonpositive projective count means; not clipped')
        return log_total, flow, node_log_mean, node_programs

    def _case_layout(self, case):
        if not isinstance(case, ProjectiveImageCase):
            raise ValueError('canonical ProjectiveImageCase required')
        layout = case.validate()
        image = case.image
        if (image.assay != self.assay or image.support != self.support
                or feature_identity(image) != self.feature_source
                or image.features.device.type != 'cpu' or image.features.dtype != torch.float64
                or layout.band_definitions != self.band_definitions):
            raise ValueError('projective image/finest support/producer/band contract differs')
        if image.case_id in self.fit_tree_ids and (
                layout.tree_id != self.fit_tree_ids[image.case_id]
                or image.source_group != self.fit_case_groups[image.case_id]
                or image.feature_source != self.fit_feature_sources[image.case_id]):
            raise ValueError('known fitting case tree/source/image provenance changed')
        return layout

    def _prepare(self, pairs):
        prepared = []
        for case, observation in pairs:
            layout = self._case_layout(case)
            rows = observation.validate(case, layout=layout)
            if observation.gene_ids != self.gene_ids:
                raise ValueError('stage frontier gene panel/order differs from fitted estimator')
            measure = float((observation.observed.to(torch.float64)*layout.sizes[list(rows), None]).sum())
            prepared.append((case, observation, self.dictionary(case.image).detach(), layout,
                             rows, _active_bands(layout, observation, rows), measure))
        return tuple(prepared)

    def _optimize(self, pairs, *, steps, optimizer=None, guard=None):
        """An explicit stage; reuses optimizer state without moving inactive modules.

The dictionary and offset are never refitted here. Callers of this internal
stage method must record/seal any changed fitting ancestry before deployment.
Only isolated mode protects entire inactive-band conditional functions; the
shared control can change them through its active common image path.
"""
        if type(steps) is not int or steps < 1:
            raise ValueError('positive integer stage steps required')
        prepared = self._prepare(pairs)
        active = tuple(sorted({band for item in prepared for band in item[5]}))
        groups = Counter(case.image.source_group for case, _ in pairs)
        optimizer = optimizer or torch.optim.AdamW(self.parameters(), lr=self.options.learning_rate,
                                                  weight_decay=self.options.weight_decay)
        expected_parameters = {id(parameter) for parameter in self.parameters()}
        actual_parameters = {id(parameter) for group in optimizer.param_groups for parameter in group['params']}
        if expected_parameters != actual_parameters:
            raise ValueError('stage optimizer must own exactly this estimator parameter set')
        history, start = [], time.perf_counter()
        for step in range(steps):
            if guard is not None:
                guard()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for case, observation, phi, layout, rows, _, measure in prepared:
                if guard is not None:
                    guard()
                eta = self._field(phi, layout)[2][list(rows)]
                score = native_count_score(eta, observation)*int(observation.observed.sum())/measure
                losses.append(score/
                    (len(groups)*groups[case.image.source_group]))
            objective = torch.stack(losses).sum()
            if not torch.isfinite(objective):
                raise FloatingPointError('nonfinite raw frontier fitting objective')
            objective.backward()
            # A zero tensor gradient is insufficient: AdamW momentum and decay
            # could still move a protected band. None causes a true skipped step.
            for band, module in enumerate(self.bands):
                if band not in active:
                    for parameter in module.parameters():
                        parameter.grad = None
            if not active and self.shared_hidden is not None:
                for parameter in self.shared_hidden.parameters():
                    parameter.grad = None
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in self.parameters()):
                raise FloatingPointError('nonfinite projective fitting gradient')
            optimizer.step()
            history.append(dict(step=step+1, objective_before_update=float(objective.detach())))
            if guard is not None:
                guard()
        return dict(steps=steps, seconds=time.perf_counter()-start, history=history,
            active_bands=list(active), inactive_bands=[i for i in range(len(self.bands)) if i not in active],
            inactive_optimizer_action='grad=None; AdamW skips momentum, decay and step counter',
            sharing=self.options.sharing,
            global_fine_conditional_protection=self.options.sharing == 'isolated',
            objective='raw masked prefix-free frontier Poisson mean score',
            weighting='equal sources, equal sections per source, score divided by observed descendant-atom count',
            section_denominators={case.image.case_id: measure for case, _, _, _, _, _, measure in prepared})

    @classmethod
    def fit(cls, training_cases, *, options=None, guard=None):
        options = options or ProjectiveFieldOptions()
        options.validate()
        pairs = _validate_pairs(training_cases)
        if guard is not None:
            guard()
        model = cls._initialized(pairs, options)
        trace = model._optimize(pairs, steps=options.steps, guard=guard)
        model._seal(dict(kind='H-only projective native-count mean', training=trace,
            native_target='captured-count means on canonical unions of finest atoms',
            observation_contract='global prefix-free frontier, partial coverage and gene masks permitted',
            geometry='explicit immutable node-band/geometry contract; no inferred physical resolution',
            node_measure='positive descendant finest-atom count; not physical area or capture exposure',
            preprocessing='dictionary/scaler/offset fitted only on declared fitting sources',
            band_parameters=('independent per-band scorer and gene contrasts' if options.sharing == 'isolated'
                else 'shared trainable image path, independent per-band heads and gene contrasts'),
            parameter_count=sum(parameter.numel() for parameter in model.parameters()),
            shared_hidden_width=(len(model.band_definitions)*options.hidden_width if options.sharing == 'shared' else 0),
            protection=('coarse-only stage preserves inactive finer conditional functions globally; absolute fine means may change'
                if options.sharing == 'isolated' else 'shared image path permits coarse gradients to change fine conditional functions'),
            fine_identification='coarse observations identify ancestors only; unsupported finer allocation remains unidentified',
            teaching=False, joint_term=False, soft_targets=False, efficacy='unmeasured',
            source_independence='declared groups; unknown patient aliases remain unknown'))
        return model

    def configuration(self):
        return dict(schema=self.schema, feature_width=self.dictionary.feature_width,
            gene_ids=list(self.gene_ids), assay=self.assay, support=self.support,
            feature_source=self.feature_source, band_definitions=list(self.band_definitions),
            options=asdict(self.options), dictionary=self.dictionary.configuration(),
            fit_case_ids=list(self.fit_case_ids), fit_groups=list(self.fit_groups),
            fit_feature_sources=self.fit_feature_sources, fit_tree_ids=self.fit_tree_ids,
            fit_case_groups=self.fit_case_groups, report=self.report)

    @torch.no_grad()
    def infer(self, case):
        self._fitted()
        layout = self._case_layout(case)
        image = case.image
        total, flow, means, programs = self._field(self.dictionary(image), layout)
        return ProjectiveQueryState(image.case_id, image.support_ids, layout.node_ids,
            layout.topology.leaf_nodes, means, flow.node_log_mass, total,
            flow.log_child_probability, programs, layout.tree_id, self.model_id)

    @torch.no_grad()
    def query(self, state, gene_queries, *, node_queries=None):
        self._fitted()
        if not isinstance(state, ProjectiveQueryState) or state.model_id != self.model_id:
            raise ValueError('projective query state belongs to another fitted model')
        genes = _ids(gene_queries, 'ordered gene queries')
        if any(gene not in self._gene_index for gene in genes):
            raise ValueError('gene query outside fitted panel')
        if (state.node_log_mean.shape != (len(state.node_ids), len(self.gene_ids))
                or state.node_program_scores.shape != (len(state.node_ids), self.options.programs)
                or not torch.isfinite(state.node_log_mean).all()
                or not torch.isfinite(state.node_program_scores).all()):
            raise ValueError('projective query state node/panel alignment differs')
        if node_queries is None:
            rows, support_ids = state.leaf_nodes.tolist(), state.support_ids
            unit = 'native captured-count mean'
        else:
            support_ids = _ids(node_queries, 'ordered canonical node queries')
            lookup = {node: index for index, node in enumerate(state.node_ids)}
            if any(node not in lookup for node in support_ids):
                raise ValueError('query outside canonical tree nodes')
            rows = [lookup[node] for node in support_ids]
            unit = 'native captured-count mean on canonical finest-atom union'
        columns = [self._gene_index[gene] for gene in genes]
        return Prediction(state.case_id, support_ids, genes, state.node_log_mean[rows][:, columns],
            state.node_program_scores[rows], dict(model_id=self.model_id, tree_id=state.tree_id,
                inputs='H-only fixed canonical tree', band_definitions=list(self.band_definitions),
                normalization='one complete canonical tree per gene; queries never renormalize',
                fine_identification='unsupported fine allocations remain unidentified',
                state='incoming-band program contrasts per queried node; root zeros'), units=unit)

    def predict(self, case, gene_queries, *, node_queries=None):
        return self.query(self.infer(case), gene_queries, node_queries=node_queries)

    @classmethod
    def load(cls, path, *, expected_sha256):
        path, limit = Path(path), 64*1024*1024
        if path.stat().st_size > limit or sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError('projective artifact identity/size differs')
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if (len({member.filename for member in members}) != len(members)
                    or sum(member.file_size for member in members) > limit):
                raise ValueError('projective archive member/byte limit')
        with np.load(path, allow_pickle=False, max_header_size=16384) as saved:
            if saved['metadata_json'].nbytes > 2*1024*1024:
                raise ValueError('projective metadata limit')
            meta = json.loads(str(saved['metadata_json']))
            if meta['schema'] != cls.schema:
                raise ValueError('unknown projective schema')
            model = cls(meta['feature_width'], meta['gene_ids'],
                options=ProjectiveFieldOptions(**meta['options']),
                **{key: meta[key] for key in ('assay', 'support', 'feature_source', 'band_definitions', 'fit_case_ids', 'fit_groups')})
            expected = model.state_dict()
            if set(saved.files) != {*expected, 'metadata_json', 'model_id'}:
                raise ValueError('projective artifact members differ')
            restored = {}
            for name, tensor in expected.items():
                array = saved[name]
                if array.shape != tuple(tensor.shape) or array.dtype != tensor.numpy().dtype:
                    raise ValueError('projective array shape/dtype differs')
                if not np.isfinite(array).all():
                    raise ValueError('nonfinite projective artifact')
                restored[name] = torch.from_numpy(array.copy())
            model.load_state_dict(restored)
            model.fit_feature_sources, model.fit_tree_ids = meta['fit_feature_sources'], meta['fit_tree_ids']
            model.fit_case_groups = meta['fit_case_groups']
            model.dictionary.set_fit_ancestry(meta['fit_groups'], meta['fit_case_ids'])
            if model.dictionary.configuration() != meta['dictionary']:
                raise ValueError('projective dictionary conventions differ')
            model._seal(meta['report'])
            model._fitted()
            if model.model_id != str(saved['model_id']):
                raise ValueError('projective content identity differs')
        return model
