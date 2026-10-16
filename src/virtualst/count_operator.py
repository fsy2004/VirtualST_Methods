"""Full-image, rank-adaptive native-count operator with image-only deployment.

The dictionary is fixed after training-only scaling. The coefficient problem is
convex; no convexity/generalization claim is made for learned image encoders.
This prototype fits a finite training-mean offset, independently of old models.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import torch

from .model import Prediction
from .operator_features import FullImageDictionary
from .operator_solver import OperatorBlock, fit_operator
from .feature_identity import feature_identity


@dataclass(frozen=True)
class OperatorOptions:
    radius: float
    steps: int
    temperature: float
    aggregation: str = 'entropic'
    ridge: float = 0.0
    fourier_width: int = 64
    bandwidth: float = 1.0
    seed: int = 20261014
    mean_floor: float = 1e-8
    correction_steps: int = 2
    inner_steps: int = 12
    gap_tolerance: float = 1e-9
    line_tolerance: float = 1e-10
    line_steps: int = 40
    armijo: float = 1e-4
    backtracking_steps: int = 30
    damping: float = 1e-8

    def validate(self):
        for name in ('radius', 'temperature', 'bandwidth', 'mean_floor',
                     'gap_tolerance', 'line_tolerance', 'damping'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'finite positive {name} required')
        if not math.isfinite(self.ridge) or self.ridge < 0:
            raise ValueError('finite nonnegative ridge required')
        if not math.isfinite(self.armijo) or not 0 < self.armijo < 1:
            raise ValueError('Armijo constant must lie in (0,1)')
        for name in ('steps', 'fourier_width', 'correction_steps', 'inner_steps',
                     'line_steps', 'backtracking_steps'):
            number = getattr(self, name)
            if type(number) is not int or number < (0 if name in
                    ('steps', 'fourier_width', 'correction_steps') else 1):
                raise ValueError(f'invalid integer {name}')
        if type(self.seed) is not int or self.aggregation not in ('mean', 'entropic'):
            raise ValueError('integer seed and mean/entropic aggregation required')


@dataclass(frozen=True)
class OperatorQueryState:
    case_id: str
    support_ids: tuple[str, ...]
    latent: torch.Tensor
    model_id: str
    assay: str
    support: str


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


class SourceRegretCountOperator(torch.nn.Module):
    """Fitted panel operator; infer/query accept only image-derived information.

    Rank-one atoms and their simplex weights are retained without SVD truncation.
    Zero/small atoms may be redundant, so stored atom count is a rank upper bound.
    Source weights affect fitting only. Section context makes predictions depend
    on the declared image support; this is not a pointwise crop-only predictor.
    """
    schema = 'virtualst-source-regret-count-operator-v2'

    def __init__(self, dictionary, gene_ids, intercept, left_atoms, right_atoms,
                 coefficients, *, assay, support, feature_source, options,
                 fit_case_ids, fit_source_groups, training_sections, fit_report):
        super().__init__()
        self.dictionary = dictionary
        self.gene_ids = tuple(gene_ids)
        self.options = options
        options.validate()
        self.assay, self.support, self.feature_source = assay, support, feature_source
        self.fit_case_ids = tuple(fit_case_ids)
        self.fit_source_groups = tuple(fit_source_groups)
        # Canonicalize tuples in nested solver diagnostics before persistence.
        self.training_sections = json.loads(_json(training_sections))
        self.fit_report = json.loads(_json(fit_report))
        k, p = left_atoms.shape
        if (not self.gene_ids or len(set(self.gene_ids)) != len(self.gene_ids)
                or intercept.shape != (len(self.gene_ids),)
                or p != dictionary.output_width
                or right_atoms.shape != (k, len(self.gene_ids))
                or coefficients.shape != (k,)):
            raise ValueError('operator factor/panel dimensions differ')
        for name, tensor in (('intercept', intercept), ('left_atoms', left_atoms),
                             ('right_atoms', right_atoms), ('coefficients', coefficients)):
            if tensor.device.type != 'cpu' or tensor.dtype != torch.float64 or not torch.isfinite(tensor).all():
                raise ValueError('this prototype requires finite CPU float64 factors')
            self.register_buffer(name, tensor.detach().clone())
        if torch.any(coefficients < 0) or float(coefficients.sum()) > 1 + 1e-10:
            raise ValueError('infeasible atom simplex')
        if not all((assay, support, feature_source, self.fit_case_ids,
                    self.fit_source_groups, dictionary.fit_groups)):
            raise ValueError('fitting/data ancestry required')
        if tuple(dictionary.fit_groups) != self.fit_source_groups:
            raise ValueError('dictionary/operator fitting groups differ')
        self._gene_index = {gene: i for i, gene in enumerate(self.gene_ids)}
        self.model_id = self._identity()

    @classmethod
    @torch.no_grad()
    def fit(cls, training_cases, *, options, guard=None):
        """Fit from declared (ImageCase, CountObservation) pairs, never held RNA.

        The intercept minimizes the equal-source/section/observed-cell mean
        score among constants, with an explicit positive floor for all-zero
        genes. Entropic optimization then uses excess risk about this offset.
        """
        options.validate()
        if guard is not None:
            guard()
        pairs = tuple(training_cases)
        if not pairs:
            raise ValueError('declared fitting cases required')
        images, observations = zip(*pairs)
        if len({image.case_id for image in images}) != len(images):
            raise ValueError('duplicate fitting case')
        first, obs0 = pairs[0]
        for image, observation in pairs:
            observation.validate(image)
            if (image.features.device.type != 'cpu'
                    or image.features.dtype != torch.float64
                    or observation.counts.dtype != torch.float64):
                raise ValueError('this prototype fits CPU float64 cases')
            if (observation.gene_ids != obs0.gene_ids or image.assay != first.assay
                    or image.support != first.support or feature_identity(image) != feature_identity(first)
                    or image.features.shape[1] != first.features.shape[1]):
                raise ValueError('one trained panel/assay/support/feature producer required')
        groups = Counter(image.source_group for image in images)
        numerator = torch.zeros(len(obs0.gene_ids), dtype=torch.float64)
        denominator = torch.zeros_like(numerator)
        sections = []
        for image, observation in pairs:
            mask = observation.observed
            observed_cells = int(mask.sum())
            weight = 1 / (len(groups) * groups[image.source_group] * observed_cells)
            # Index/copy before arithmetic: missing NaN is never a zero label.
            selected = torch.zeros_like(observation.counts)
            selected[mask] = observation.counts[mask]
            numerator.add_(selected.sum(0), alpha=weight)
            denominator.add_(mask.sum(0).to(torch.float64), alpha=weight)
            sections.append(dict(case_id=image.case_id, source_group=image.source_group,
                observed_cells=observed_cells, source_equal_cell_weight=weight,
                observation_source=observation.source, feature_case_source=image.feature_source))
        if torch.any(denominator <= 0):
            raise ValueError('each queried gene needs fitting observations')
        mean = (numerator / denominator).clamp_min(options.mean_floor)
        intercept = mean.log()
        if not torch.isfinite(intercept).all():
            raise FloatingPointError('nonfinite fitted intercept')
        dictionary = FullImageDictionary(first.features.shape[1],
            fourier_width=options.fourier_width, bandwidth=options.bandwidth,
            seed=options.seed, dtype=torch.float64)
        dictionary.fit(images)
        blocks = [OperatorBlock(features=dictionary(image),
            base_log_mean=intercept.expand(len(image.support_ids), -1).clone(),
            counts=observation.counts, observed=observation.observed,
            source_group=image.source_group, case_id=image.case_id)
            for image, observation in pairs]
        keys = ('radius', 'steps', 'aggregation', 'temperature', 'ridge',
                'correction_steps', 'inner_steps', 'gap_tolerance', 'line_tolerance',
                'line_steps', 'armijo', 'backtracking_steps', 'damping')
        result = fit_operator(blocks, guard=guard, **{name: getattr(options, name) for name in keys})
        report = dict(history=result.history, last_gap=result.last_gap,
            requested_steps=result.requested_steps, completed_steps=result.completed_steps,
            stop_reason=result.stop_reason, stored_atoms=len(result.coefficients),
            rank_upper_bound=len(result.coefficients), baseline='training source-balanced gene mean',
            baseline_floor=options.mean_floor, baseline_floor_genes=int((mean == options.mean_floor).sum()),
            optimization_certificate='exact SVD gap for this finite convex fitting problem',
            scientific_efficacy='unmeasured')
        return cls(dictionary, obs0.gene_ids, intercept, result.left_atoms,
            result.right_atoms, result.coefficients, assay=first.assay,
            support=first.support, feature_source=feature_identity(first),
            options=options, fit_case_ids=result.fit_case_ids,
            fit_source_groups=result.source_groups, training_sections=sections,
            fit_report=report)

    def configuration(self):
        return dict(schema=self.schema, feature_width=len(self.dictionary.scaler.center),
            dictionary=self.dictionary.configuration(), gene_ids=list(self.gene_ids),
            assay=self.assay, support=self.support, feature_source=self.feature_source,
            options=asdict(self.options), fit_case_ids=list(self.fit_case_ids),
            fit_source_groups=list(self.fit_source_groups), training_sections=self.training_sections,
            fit_report=self.fit_report)

    def _identity(self):
        digest = sha256(_json(self.configuration()).encode('utf-8'))
        for name, tensor in sorted(self.state_dict().items()):
            array = tensor.detach().cpu().contiguous().numpy()
            digest.update(name.encode('utf-8'))
            digest.update(_json(dict(shape=list(array.shape), dtype=str(array.dtype))).encode('utf-8'))
            digest.update(array.tobytes())
        return digest.hexdigest()

    def _unchanged(self):
        if self._identity() != self.model_id:
            raise ValueError('fitted operator changed; refit/load before inference')

    @property
    def coefficient_matrix(self):
        return (self.left_atoms.T * self.coefficients) @ self.right_atoms

    @torch.no_grad()
    def infer(self, image):
        self._unchanged()
        image.validate()
        if (image.assay != self.assay or image.support != self.support
                or feature_identity(image) != self.feature_source
                or image.features.device.type != 'cpu' or image.features.dtype != torch.float64):
            raise ValueError('image deployment contract differs from fitted operator')
        latent = self.dictionary(image) @ self.left_atoms.T
        if not torch.isfinite(latent).all():
            raise FloatingPointError('nonfinite image-conditioned operator state')
        return OperatorQueryState(image.case_id, image.support_ids, latent,
                                  self.model_id, self.assay, self.support)

    @torch.no_grad()
    def query(self, state, gene_queries):
        self._unchanged()
        genes = tuple(gene_queries)
        if not genes or len(set(genes)) != len(genes) or any(g not in self._gene_index for g in genes):
            raise ValueError('unique nonempty queries from the trained gene panel required')
        if (state.model_id != self.model_id or state.assay != self.assay
                or state.support != self.support
                or state.latent.shape != (len(state.support_ids), len(self.coefficients))
                or not torch.isfinite(state.latent).all()):
            raise ValueError('state does not belong to this fitted operator')
        indices = [self._gene_index[g] for g in genes]
        eta = self.intercept[indices] + (state.latent * self.coefficients) @ self.right_atoms[:, indices]
        if not torch.isfinite(eta).all() or not torch.isfinite(eta.exp()).all() or torch.any(eta.exp() <= 0):
            raise FloatingPointError('native mean outside finite positive representable range')
        return Prediction(state.case_id, state.support_ids, genes, eta, state.latent,
            dict(model_id=self.model_id, assay=self.assay, support=self.support,
                 fit_source_groups=self.fit_source_groups, stored_atoms=len(self.coefficients),
                 inference='image dictionary and shared spectral atoms; no target RNA/root solve'))

    def predict(self, image, gene_queries):
        return self.query(self.infer(image), gene_queries)

    def save(self, path):
        """Exclusive no-pickle artifact, containing no training counts/images."""
        self._unchanged()
        arrays = {name: tensor.detach().cpu().numpy() for name, tensor in self.state_dict().items()}
        arrays['metadata_json'] = np.asarray(_json(self.configuration()))
        arrays['model_id'] = np.asarray(self.model_id)
        with Path(path).open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        return sha256(Path(path).read_bytes()).hexdigest()

    @classmethod
    def load(cls, path, *, expected_sha256):
        """Load only an identity-checked own artifact, with bounded NPZ members."""
        path = Path(path)
        limit = 64 * 1024 * 1024
        if path.stat().st_size > limit or sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError('operator artifact identity/size differs')
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if (len({member.filename for member in members}) != len(members)
                    or sum(member.file_size for member in members) > limit
                    or any(member.file_size > limit for member in members)):
                raise ValueError('operator archive member/byte limit')
        with np.load(path, allow_pickle=False, max_header_size=16384) as saved:
            if saved['metadata_json'].nbytes > 2 * 1024 * 1024:
                raise ValueError('operator metadata limit')
            metadata = json.loads(str(saved['metadata_json']))
            if metadata['schema'] != cls.schema:
                raise ValueError('unsupported operator schema')
            options = OperatorOptions(**metadata['options'])
            options.validate()
            # Shapes must match saved arrays before constructor allocations.
            expected_shapes = {
                'intercept': (len(metadata['gene_ids']),),
                'coefficients': (metadata['fit_report']['stored_atoms'],),
                'left_atoms': (metadata['fit_report']['stored_atoms'],
                               1 + 3 * metadata['feature_width'] + options.fourier_width),
                'right_atoms': (metadata['fit_report']['stored_atoms'], len(metadata['gene_ids']))}
            for name, shape in expected_shapes.items():
                if saved[name].shape != shape or saved[name].dtype != np.float64:
                    raise ValueError('operator artifact factor shape/dtype differs')
            dictionary = FullImageDictionary(metadata['feature_width'],
                fourier_width=options.fourier_width, bandwidth=options.bandwidth,
                seed=options.seed, dtype=torch.float64)
            dictionary.set_fit_ancestry(metadata['fit_source_groups'], metadata['fit_case_ids'])
            feature_state = dictionary.state_dict()
            expected = {*expected_shapes, 'metadata_json', 'model_id',
                        *('dictionary.' + name for name in feature_state)}
            if set(saved.files) != expected:
                raise ValueError('operator artifact members differ')
            restored = {}
            for name, buffer in feature_state.items():
                array = saved['dictionary.' + name]
                if array.shape != tuple(buffer.shape) or array.dtype != buffer.numpy().dtype:
                    raise ValueError('dictionary artifact shape/dtype differs')
                restored[name] = torch.from_numpy(array.copy())
            dictionary.load_state_dict(restored)
            if dictionary.configuration() != metadata['dictionary']:
                raise ValueError('dictionary conventions differ')
            model = cls(dictionary, metadata['gene_ids'],
                *(torch.from_numpy(saved[name].copy()) for name in
                  ('intercept', 'left_atoms', 'right_atoms', 'coefficients')),
                **{name: metadata[name] for name in ('assay', 'support', 'feature_source',
                    'fit_case_ids', 'fit_source_groups', 'training_sections', 'fit_report')},
                options=options)
            if model.model_id != str(saved['model_id']):
                raise ValueError('operator content identity differs')
        return model
