"""Image-conditioned molecular trees and out-of-source count teaching.

Exact circuit inference is separated from nonconvex neural fitting. Teacher RNA
messages are training supervision; deployment always uses the H-only prior.
"""
from collections import Counter, deque
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from .model import Prediction
from .molecular_circuit import (CircuitState, prior_marginals, prior_log_marginals,
                               masked_log_prob, conditional_mean)
from .operator_features import FullImageDictionary
from .feature_identity import feature_identity
from .compiled_circuit import CompiledTree, compile_tree


@dataclass(frozen=True)
class MolecularFieldOptions:
    states: int = 3
    hidden_width: int = 24
    fourier_width: int = 32
    bandwidth: float = 1.0
    seed: int = 20261016
    teacher_steps: int = 40
    student_steps: int = 60
    learning_rate: float = .002
    weight_decay: float = .0001
    raw_fraction: float = .5
    joint_weight: float = .25
    mean_floor: float = 1e-8
    gene_blocks: int = 2

    def validate(self):
        for name in ('states', 'hidden_width', 'teacher_steps', 'student_steps', 'gene_blocks'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError('positive integer '+name+' required')
        if type(self.fourier_width) is not int or self.fourier_width < 0:
            raise ValueError('nonnegative integer Fourier width required')
        if type(self.seed) is not int or not 0 <= self.seed < 2**63-10000:
            raise ValueError('bounded nonnegative seed required')
        for name in ('bandwidth', 'learning_rate', 'mean_floor', 'joint_weight'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError('finite positive '+name+' required')
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError('nonnegative finite weight decay required')
        if not math.isfinite(self.raw_fraction) or not 0 < self.raw_fraction <= 1:
            raise ValueError('raw-count fraction in (0,1] required')


@dataclass(frozen=True)
class RegionTree:
    parent: torch.Tensor
    leaf_nodes: torch.Tensor
    members: tuple[tuple[int, ...], ...]
    topology: CompiledTree | None = None
    sizes: torch.Tensor | None = None


def image_region_tree(image):
    """Balanced binary regions from native graph BFS order, with stable ID ties.

    These computational regions are neither cell segmentation nor physical area.
    Disconnected components are visited by native-ID order. Every spot occurs
    once as a leaf; internal membership depends only on H-only IDs/graph.
    """
    image.validate()
    n = len(image.support_ids)
    adjacency = [set() for _ in range(n)]
    for i, j in image.edges.tolist():
        adjacency[i].add(j)
        adjacency[j].add(i)
    key = lambda i: image.support_ids[i]
    parents, members, leaves = [], [], [-1]*n

    def order(indices):
        remaining, answer = set(indices), []
        while remaining:
            start = min(remaining, key=key)
            remaining.remove(start)
            pending = deque([start])
            while pending:
                node = pending.popleft()
                answer.append(node)
                neighbors = sorted(adjacency[node] & remaining, key=key)
                for neighbor in neighbors:
                    remaining.remove(neighbor)
                    pending.append(neighbor)
        return answer

    def build(indices, parent):
        index = len(parents)
        parents.append(parent)
        members.append(tuple(sorted(indices, key=key)))
        if len(indices) == 1:
            leaves[indices[0]] = index
            return
        sequence = order(indices)
        cut = len(sequence)//2
        build(sequence[:cut], index)
        build(sequence[cut:], index)

    build(list(range(n)), -1)
    parent = torch.tensor(parents, dtype=torch.long)
    leaf_nodes = torch.tensor(leaves, dtype=torch.long)
    return RegionTree(parent, leaf_nodes, tuple(members), compile_tree(parent,leaf_nodes),
                      torch.tensor([len(indices) for indices in members],dtype=torch.float64))


@dataclass(frozen=True)
class FieldQueryState:
    case_id: str
    support_ids: tuple[str, ...]
    circuit: CircuitState
    model_id: str


@dataclass(frozen=True)
class SoftCountTargets:
    """Fractional training pseudo-counts, never a native CountObservation."""
    values: torch.Tensor
    observed: torch.Tensor
    source_group: str
    case_id: str
    teacher_fit_groups: tuple[str, ...]
    teacher_fit_cases: tuple[str, ...]
    query_gene_blocks: tuple[tuple[int, ...], ...]
    raw_fraction: float


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _validate_pairs(training_cases):
    pairs = tuple(training_cases)
    if not pairs:
        raise ValueError('declared fitting pairs required')
    first, reference = pairs[0]
    seen = set()
    for image, observation in pairs:
        observation.validate(image)
        if image.case_id in seen:
            raise ValueError('duplicate fitting case')
        seen.add(image.case_id)
        if (image.features.device.type != 'cpu' or image.features.dtype != torch.float64
                or observation.counts.dtype != torch.float64):
            raise ValueError('this prototype fits CPU float64 cases')
        if (observation.gene_ids != reference.gene_ids or image.assay != first.assay
                or image.support != first.support or feature_identity(image) != feature_identity(first)
                or image.features.shape[1] != first.features.shape[1]):
            raise ValueError('one ordered gene panel/assay/support/image producer required')
    return pairs


def _mean_offset(pairs, floor):
    groups = Counter(image.source_group for image, _ in pairs)
    genes = len(pairs[0][1].gene_ids)
    numerator = torch.zeros(genes, dtype=torch.float64)
    denominator = torch.zeros_like(numerator)
    for image, observation in pairs:
        mask = observation.observed
        weight = 1/(len(groups)*groups[image.source_group]*int(mask.sum()))
        safe = torch.zeros_like(observation.counts)
        safe[mask] = observation.counts[mask]
        numerator += weight*safe.sum(0)
        denominator += weight*mask.sum(0).to(torch.float64)
    if torch.any(denominator <= 0):
        raise ValueError('every trained gene needs observations inside each fitting fold')
    offset = (numerator/denominator).clamp_min(floor).log()
    if not torch.isfinite(offset).all():
        raise FloatingPointError('nonfinite fitting mean offset')
    return offset


def gene_complement_blocks(gene_ids, blocks, seed):
    """Fixed ID-hash partitions, independent of gene expression/outcomes."""
    count = min(blocks, len(gene_ids))
    ordered = sorted(range(len(gene_ids)),
        key=lambda i: sha256(f'{seed}:{gene_ids[i]}'.encode()).hexdigest())
    return tuple(tuple(sorted(ordered[j::count])) for j in range(count))


class MolecularField(torch.nn.Module):
    """A complete count-field learner with image priors and exact tree inference.

    Every spot emits all genes jointly through its latent state. Region states
    couple spot states. They are statistical programs, not identified cell types,
    regulatory directions or causal intervention responses.
    """
    schema = 'virtualst-molecular-field-v2'

    def __init__(self, feature_width, gene_ids, *, assay, support, feature_source,
                 options, fit_case_ids=(), fit_groups=()):
        super().__init__()
        options.validate()
        if not gene_ids or len(set(gene_ids)) != len(gene_ids):
            raise ValueError('unique nonempty trained gene panel required')
        self.gene_ids = tuple(gene_ids)
        self.assay, self.support, self.feature_source = assay, support, feature_source
        self.options = options
        self.fit_case_ids, self.fit_groups = tuple(fit_case_ids), tuple(fit_groups)
        self.report = {}
        self.fit_feature_sources = {}
        self.model_id = None
        self.dictionary = FullImageDictionary(feature_width,
            fourier_width=options.fourier_width, bandwidth=options.bandwidth,
            seed=options.seed, dtype=torch.float64)
        d, k = options.hidden_width, options.states
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(options.seed)
            self.encoder = torch.nn.Sequential(
                torch.nn.Linear(self.dictionary.output_width, d, dtype=torch.float64),
                torch.nn.SiLU(), torch.nn.Linear(d, d, dtype=torch.float64), torch.nn.SiLU())
            self.root_gate = torch.nn.Linear(d, k, dtype=torch.float64)
            self.edge_gate = torch.nn.Linear(2*d+2, k*k, dtype=torch.float64)
            self.readout = torch.nn.Linear(d, len(gene_ids), dtype=torch.float64)
            self.state_offsets = torch.nn.Parameter(.05*torch.randn(k, len(gene_ids), dtype=torch.float64))
        self.register_buffer('offset', torch.zeros(len(gene_ids), dtype=torch.float64))
        with torch.no_grad():
            self.readout.weight.mul_(.1)
            self.readout.bias.zero_()
            self.edge_gate.weight.mul_(.1)
            self.edge_gate.bias.copy_(.3*torch.eye(k, dtype=torch.float64).reshape(-1))
        self._gene_index = {gene: index for index, gene in enumerate(self.gene_ids)}

    @classmethod
    def _initialized(cls, pairs, options):
        first, observation = pairs[0]
        model = cls(first.features.shape[1], observation.gene_ids,
            assay=first.assay, support=first.support, feature_source=feature_identity(first),
            options=options, fit_case_ids=tuple(image.case_id for image, _ in pairs),
            fit_groups=tuple(sorted({image.source_group for image, _ in pairs})))
        model.dictionary.fit(tuple(image for image, _ in pairs))
        model.fit_feature_sources = {image.case_id:image.feature_source for image,_ in pairs}
        with torch.no_grad():
            model.offset.copy_(_mean_offset(pairs, options.mean_floor))
        return model

    def _circuit(self, phi, tree):
        hidden = self.encoder(phi)
        topology = tree.topology if tree.topology is not None else compile_tree(tree.parent,tree.leaf_nodes)
        sizes = tree.sizes if tree.sizes is not None else hidden.new_tensor([len(indices) for indices in tree.members])
        # Sum leaf features bottom-up in depth batches. Region pooling has the
        # same mean as membership indexing, without one autograd op per node.
        sums = [None]*len(topology.nodes_by_depth)
        for depth in reversed(range(len(sums))):
            values = hidden.new_zeros((len(topology.nodes_by_depth[depth]),hidden.shape[1]))
            values = values.index_add(0,topology.leaf_positions[depth],hidden[topology.leaf_rows[depth]])
            if depth+1<len(sums):
                values = values.index_add(0,topology.parent_positions[depth+1],sums[depth+1])
            sums[depth]=values
        pooled = torch.cat(sums,0)[topology.restore_nodes]/sizes[:,None]
        log_root = self.root_gate(pooled[0]).log_softmax(0)
        if len(tree.parent) > 1:
            child = pooled[1:]
            parent = pooled[tree.parent[1:]]
            ratios = torch.stack(((sizes[1:]/sizes[tree.parent[1:]]).log(),
                                  (sizes[1:]/len(hidden)).log()), 1)
            logits = self.edge_gate(torch.cat((child, parent, ratios), 1))
            log_transition = logits.reshape(-1, self.options.states, self.options.states).log_softmax(2)
        else:
            log_transition = hidden.new_empty((0, self.options.states, self.options.states))
        log_rate = self.offset[None, None, :] + self.readout(hidden)[:, None, :] + self.state_offsets[None, :, :]
        return CircuitState(log_root, log_transition, log_rate, tree.parent, tree.leaf_nodes,topology)

    def _prepare(self, pairs):
        return tuple((image, observation, self.dictionary(image).detach(), image_region_tree(image))
                     for image, observation in pairs)

    @staticmethod
    def _mean(state):
        log_weights = prior_log_marginals(state)[state.leaf_nodes]
        log_mean = torch.logsumexp(log_weights[:, :, None]+state.log_rate, 1)
        mean = log_mean.exp()
        if not torch.isfinite(mean).all() or torch.any(mean <= 0):
            raise FloatingPointError('nonfinite/nonpositive H-only count mean; not clipped')
        return log_mean, mean

    def _optimize(self, pairs, *, steps, soft_targets=None, joint_only=False, guard=None):
        prepared = self._prepare(pairs)
        groups = Counter(image.source_group for image, _ in pairs)
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.options.learning_rate,
                                     weight_decay=self.options.weight_decay)
        history = []
        start = time.perf_counter()
        for step in range(steps):
            if guard is not None:
                guard()
            optimizer.zero_grad()
            losses = []
            for image, observation, phi, tree in prepared:
                state = self._circuit(phi, tree)
                mask = observation.observed
                observed_cells = int(mask.sum())
                joint = -masked_log_prob(state, observation.counts, mask)/observed_cells
                if joint_only:
                    loss = joint
                else:
                    log_mean, mean = self._mean(state)
                    targets = observation.counts if soft_targets is None else soft_targets[image.case_id].values
                    selected = targets[mask]
                    if not torch.isfinite(selected).all() or torch.any(selected < 0):
                        raise ValueError('finite nonnegative observed soft targets required')
                    score = (mean[mask]-selected*log_mean[mask]).mean()
                    loss = score+self.options.joint_weight*joint
                losses.append(loss/(len(groups)*groups[image.source_group]))
            objective = torch.stack(losses).sum()
            if not torch.isfinite(objective):
                raise FloatingPointError('nonfinite molecular fitting objective; no clipping/retry')
            objective.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in self.parameters()):
                raise FloatingPointError('nonfinite molecular fitting gradient')
            optimizer.step()
            history.append(dict(step=step+1, objective_before_update=float(objective.detach())))
            if guard is not None:
                guard()
        return dict(steps=steps, seconds=time.perf_counter()-start, history=history,
                    objective='native joint count log likelihood' if joint_only
                    else 'soft/raw mean score + declared raw joint term')

    @classmethod
    def fit(cls, training_cases, *, options=None, teaching=True, guard=None):
        options = options or MolecularFieldOptions()
        options.validate()
        pairs = _validate_pairs(training_cases)
        if guard is not None:
            guard()
        if type(teaching) is not bool:
            raise ValueError('explicit boolean teaching mode required')
        sources = tuple(sorted({image.source_group for image, _ in pairs}))
        if teaching and len(sources) < 2:
            raise ValueError('out-of-source teaching requires at least two declared sources')
        soft_targets, fold_report = ({}, [])
        if teaching:
            for source in sources:
                if guard is not None:
                    guard()
                fitting = tuple(pair for pair in pairs if pair[0].source_group != source)
                held = tuple(pair for pair in pairs if pair[0].source_group == source)
                teacher = cls._initialized(fitting, options)
                trace = teacher._optimize(fitting, steps=options.teacher_steps, joint_only=True, guard=guard)
                teacher._seal(dict(kind='out-of-source teacher', training=trace))
                for image, observation in held:
                    if guard is not None:
                        guard()
                    soft_targets[image.case_id] = make_soft_targets(teacher, image, observation,
                        raw_fraction=options.raw_fraction, blocks=options.gene_blocks,
                        seed=options.seed)
                fold_report.append(dict(excluded_source=source,
                    teacher_fit_groups=list(teacher.fit_groups),
                    teacher_fit_cases=list(teacher.fit_case_ids), teacher_model_id=teacher.model_id,
                    training=trace))
                del teacher
        student = cls._initialized(pairs, options)
        trace = student._optimize(pairs, steps=options.student_steps,
                                 soft_targets=soft_targets if teaching else None, guard=guard)
        reports = []
        for image, observation in pairs:
            target = soft_targets.get(image.case_id)
            reports.append(dict(case_id=image.case_id, source_group=image.source_group,
                observed_cells=int(observation.observed.sum()),
                teacher_fit_groups=list(target.teacher_fit_groups) if target else [],
                query_gene_blocks=[list(block) for block in target.query_gene_blocks] if target else [],
                soft_target_sha256=sha256(target.values.numpy().tobytes()).hexdigest() if target else None))
        student._seal(dict(kind='H-only student', teaching=teaching, training=trace,
            teacher_folds=fold_report, targets=reports,
            native_target='assay captured-count mean on declared supports',
            graph_regions='H-only graph-BFS computational regions, not physical segmentation',
            efficacy='unmeasured', source_independence='declared groups; unknown patient aliases remain unknown'))
        return student

    def configuration(self):
        return dict(schema=self.schema, feature_width=self.dictionary.feature_width,
            gene_ids=list(self.gene_ids), assay=self.assay, support=self.support,
            feature_source=self.feature_source, options=asdict(self.options),
            dictionary=self.dictionary.configuration(), fit_case_ids=list(self.fit_case_ids),
            fit_groups=list(self.fit_groups), fit_feature_sources=self.fit_feature_sources, report=self.report)

    def _identity(self):
        digest = sha256(_json(self.configuration()).encode())
        for name, tensor in sorted(self.state_dict().items()):
            array = tensor.detach().cpu().contiguous().numpy()
            digest.update(name.encode())
            digest.update(_json(dict(shape=list(array.shape), dtype=str(array.dtype))).encode())
            digest.update(array.tobytes())
        return digest.hexdigest()

    def _seal(self, report):
        self.report = json.loads(_json(report))
        self.model_id = self._identity()
        self.eval()

    def _fitted(self):
        if (not self.model_id or not self.fit_groups or not self.fit_case_ids
                or self._identity() != self.model_id):
            raise ValueError('fit identity/ancestry missing or fitted parameters changed')

    @torch.no_grad()
    def infer(self, image):
        self._fitted()
        image.validate()
        if (image.assay != self.assay or image.support != self.support
                or feature_identity(image) != self.feature_source
                or image.features.device.type != 'cpu' or image.features.dtype != torch.float64):
            raise ValueError('image deployment contract differs')
        state = self._circuit(self.dictionary(image), image_region_tree(image))
        return FieldQueryState(image.case_id, image.support_ids, state, self.model_id)

    @torch.no_grad()
    def query(self, state, gene_queries):
        self._fitted()
        genes = tuple(gene_queries)
        if state.model_id != self.model_id:
            raise ValueError('query state belongs to another fitted model')
        if not genes or len(set(genes)) != len(genes) or any(g not in self._gene_index for g in genes):
            raise ValueError('unique nonempty trained-panel gene queries required')
        log_mean, _ = self._mean(state.circuit)
        indices = [self._gene_index[gene] for gene in genes]
        node_prior = prior_marginals(state.circuit)[state.circuit.leaf_nodes]
        return Prediction(state.case_id, state.support_ids, genes, log_mean[:, indices],
            node_prior, dict(model_id=self.model_id, inputs='H-only prior',
                assay=self.assay, support=self.support, statistical_states=self.options.states))

    def predict(self, image, gene_queries):
        return self.query(self.infer(image), gene_queries)

    def save(self, path):
        self._fitted()
        arrays = {name: value.detach().cpu().numpy() for name, value in self.state_dict().items()}
        arrays['metadata_json'] = np.asarray(_json(self.configuration()))
        arrays['model_id'] = np.asarray(self.model_id)
        with Path(path).open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        return sha256(Path(path).read_bytes()).hexdigest()

    @classmethod
    def load(cls, path, *, expected_sha256):
        path = Path(path)
        limit = 64*1024*1024
        if path.stat().st_size > limit or sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError('molecular artifact identity/size differs')
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if len({m.filename for m in members}) != len(members) or sum(m.file_size for m in members) > limit:
                raise ValueError('molecular archive member/byte limit')
        with np.load(path, allow_pickle=False, max_header_size=16384) as saved:
            if saved['metadata_json'].nbytes > 2*1024*1024:
                raise ValueError('molecular metadata limit')
            meta = json.loads(str(saved['metadata_json']))
            if meta['schema'] != cls.schema:
                raise ValueError('unknown molecular schema')
            options = MolecularFieldOptions(**meta['options'])
            model = cls(meta['feature_width'], meta['gene_ids'], options=options,
                **{key:meta[key] for key in ('assay','support','feature_source','fit_case_ids','fit_groups')})
            expected = model.state_dict()
            if set(saved.files) != {*expected, 'metadata_json', 'model_id'}:
                raise ValueError('molecular artifact members differ')
            restored = {}
            for name, tensor in expected.items():
                array = saved[name]
                if array.shape != tuple(tensor.shape) or array.dtype != tensor.numpy().dtype:
                    raise ValueError('molecular array shape/dtype differs')
                if not np.isfinite(array).all():
                    raise ValueError('nonfinite molecular artifact')
                restored[name] = torch.from_numpy(array.copy())
            model.load_state_dict(restored)
            model.fit_feature_sources=meta['fit_feature_sources']
            model.dictionary.set_fit_ancestry(meta['fit_groups'], meta['fit_case_ids'])
            if model.dictionary.configuration() != meta['dictionary']:
                raise ValueError('molecular dictionary conventions differ')
            model._seal(meta['report'])
            if model.model_id != str(saved['model_id']):
                raise ValueError('molecular content identity differs')
        return model


@torch.no_grad()
def make_soft_targets(teacher, image, observation, *, raw_fraction, blocks=2, seed=20261016):
    """Use complementary fitting RNA only as an out-of-source training teacher.

    Query genes are excluded at every spot from each evidence pass. Returned
    values remain NaN outside actual observed supervision; no missing-zero labels.
    """
    observation.validate(image)
    teacher._fitted()
    if image.source_group in teacher.fit_groups or image.case_id in teacher.fit_case_ids:
        raise ValueError('teacher was fitted on the target source/case')
    if observation.gene_ids != teacher.gene_ids:
        raise ValueError('teacher gene panel/order differs')
    if not math.isfinite(raw_fraction) or not 0 < raw_fraction <= 1:
        raise ValueError('raw-count fraction in (0,1] required')
    if type(blocks) is not int or blocks < 1:
        raise ValueError('positive integer complementary gene blocks required')
    state = teacher.infer(image).circuit
    partition = gene_complement_blocks(observation.gene_ids, blocks, seed)
    values = torch.full_like(observation.counts, float('nan'))
    for indices in partition:
        columns = torch.zeros(len(teacher.gene_ids), dtype=torch.bool)
        columns[list(indices)] = True
        query = observation.observed & columns[None, :]
        if not query.any():
            continue
        evidence = observation.observed & ~columns[None, :]
        expectation = conditional_mean(state, observation.counts, evidence, query)
        selected = raw_fraction*observation.counts[query]+(1-raw_fraction)*expectation[query]
        if not torch.isfinite(selected).all() or torch.any(selected < 0):
            raise FloatingPointError('invalid complementary conditional soft target')
        values[query] = selected
    if not torch.isfinite(values[observation.observed]).all():
        raise ValueError('gene partition did not cover observed target entries')
    return SoftCountTargets(values, observation.observed.clone(), image.source_group,
        image.case_id, teacher.fit_groups, teacher.fit_case_ids, partition, float(raw_fraction))
