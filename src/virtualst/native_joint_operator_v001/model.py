"""One joint native-response query with bounded H-only product coordinates.

The immutable v001 image/read implementation is reused explicitly. NEW state
validation, code axes and inference identities never pass through its schema.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.native_relation_v001 import model as _image
from virtualst.native_envelope_v001.contracts import (
    MIXTURE_RECIPE, coefficient_array, mix_native,
)
from .contracts import (
    MODEL_SCHEMA, PREDICTOR_SCHEMA, LEARNING_RECIPE, OPERATOR_ID,
    JointOperatorConfig, CompiledJointState, NativeHOnlyBatch, canonical,
    checked_ids, checked_sha, clean_metadata, array_identity, identity,
    source_pins, deadline_check,
)

INITIALIZATION_NAMESPACE = "virtualst.native_joint_operator_v001.private_init.v1"


def _named_seed(seed, stream):
    return int.from_bytes(sha256(canonical(dict(namespace=INITIALIZATION_NAMESPACE,
        seed=seed, stream=stream))).digest()[:8], "little") % (2**63)


def _architecture_dimensions(architecture):
    """Pure NEW architecture validation; safe before any caller factory."""
    keys = {"schema", "learning_recipe", "config", "gene_ids", "preprocessing_identity",
            "preprocessing_metadata", "global_scale_squared", "encoder",
            "input_recipe_id", "geometry_feature_names"}
    if (not isinstance(architecture, Mapping) or set(architecture) != keys
            or len(canonical(dict(architecture))) > 16 * 1024**2
            or architecture["schema"] != MODEL_SCHEMA
            or architecture["learning_recipe"] != LEARNING_RECIPE):
        raise ValueError("Exact NEW joint-operator architecture and recipe required")
    config = architecture["config"]
    if not isinstance(config, Mapping) or set(config) != set(JointOperatorConfig.__dataclass_fields__):
        raise ValueError("Exact joint-operator configuration keys required")
    config = JointOperatorConfig(**config)
    genes = checked_ids(architecture["gene_ids"], "saved native genes")
    names = checked_ids(architecture["geometry_feature_names"], "saved geometry")
    metadata, encoder = architecture["preprocessing_metadata"], architecture["encoder"]
    recipe, scale = architecture["input_recipe_id"], architecture["global_scale_squared"]
    checked_sha(architecture["preprocessing_identity"])
    if (len(genes) > 65536 or len(names) > 1024 or "log_native_mass" not in names
            or type(recipe) is not str or not recipe or len(recipe) > 512
            or not isinstance(metadata, Mapping) or metadata.get("gene_ids") != list(genes)
            or metadata.get("input_recipe_id") != recipe
            or metadata.get("geometry_feature_names") != list(names)
            or type(scale) not in (int, float) or not math.isfinite(scale) or scale < 1
            or not isinstance(encoder, Mapping)
            or type(encoder.get("embedding_dim")) is not int
            or not 1 <= encoder["embedding_dim"] <= 65536):
        raise ValueError("Inconsistent fitted genes, recipe, geometry or dimensions")
    return config, len(genes), len(names), encoder["embedding_dim"]


def prediction_state_spec(architecture):
    """Exact NEW head inventory, using only bounded architecture dimensions."""
    config, genes, geometry, embedding = _architecture_dimensions(architecture)
    width, heads, code = config.width, config.heads, config.code_width
    spec = {}
    def add(name, shape, dtype="float64"):
        spec[name] = dict(shape=list(shape), dtype=dtype)
    def linear(name, output, input_, bias=False):
        add(name + ".weight", (output, input_))
        if bias: add(name + ".bias", (output,))
    def norm(name):
        add(name + ".weight", (width,)); add(name + ".bias", (width,))
    def attention(name):
        for part in ("query", "key", "value", "output"): linear(name + "." + part, width, width)
    def feedforward(name):
        linear(name + ".0", 2 * width, width, True)
        linear(name + ".2", width, 2 * width, True)
    def read(name):
        attention(name + ".attention")
        linear(name + ".attention.geometry_bias.0", width, geometry + 2, True)
        linear(name + ".attention.geometry_bias.2", heads, width, True)
        norm(name + ".norm1"); norm(name + ".norm2"); feedforward(name + ".feedforward")
    add("group_index", (genes,), "int64")
    add("scales", (genes,)); add("initial_means", (genes,))
    add("gene_embedding.weight", (genes, width)); add("gene_skip", (genes, embedding))
    add("count_bias", (genes,))
    linear("local_projection", width, embedding); linear("local_query", width, embedding)
    linear("context_query", width, width)
    linear("geometry_query.0", width, geometry, True); linear("geometry_query.2", width, width, True)
    linear("context_encoder.project", width, embedding, True)
    linear("context_encoder.geometry", width, geometry, True)
    add("context_encoder.summary_query", (1, 1, width))
    attention("context_encoder.attention"); attention("context_encoder.summary")
    for name in ("norm1", "norm2", "summary_norm"): norm("context_encoder." + name)
    feedforward("context_encoder.feedforward")
    for name in ("initial_read", "direct_read", "relation_read", "probe_read"): read(name)
    linear("direct_readout", 1, width)
    linear("relation_projection", width, code); linear("relation_readout", 1, width)
    linear("readout_adapter.0", width, width + config.dimension + code, True)
    linear("readout_adapter.2", width, width, True)
    linear("direct_adapter.0", width, width + config.dimension, True)
    linear("direct_adapter.2", 1, width, True)
    add("probe_query", (1, 1, width))
    linear("probe_context", width, width); linear("probe_geometry", width, geometry)
    linear("probe_output", config.probe_width, width, True)
    linear("context_probe", config.probe_width, width + geometry, True)
    linear("phi.0", width, config.dimension, True); linear("phi.2", code, width, True)
    return spec


def prediction_identity_from_state(architecture, heads, selected_image):
    """Validate exact head/selected-image tensors and hash their raw CPU bytes."""
    expected = prediction_state_spec(architecture)
    selected = architecture["encoder"].get("selected_state_spec")
    if not isinstance(selected, Mapping) or not selected:
        raise ValueError("Explicit selected-image array inventory required")
    tensors = {}
    for prefix, state, spec in (("head.", heads, expected), ("image.", selected_image, selected)):
        if not isinstance(state, Mapping) or set(state) != set(spec):
            raise ValueError("Exact NEW prediction array names required")
        for name, record in sorted(spec.items()):
            value = state[name]
            if (not isinstance(record, Mapping) or set(record) != {"shape", "dtype"}
                    or not isinstance(value, torch.Tensor) or list(value.shape) != record["shape"]
                    or str(value.dtype).removeprefix("torch.") != record["dtype"]
                    or not bool(torch.isfinite(value).all())):
                raise ValueError("Invalid NEW prediction tensor: " + name)
            cpu = value.detach().cpu().contiguous()
            tensors[prefix + name] = dict(shape=list(cpu.shape), dtype=record["dtype"],
                sha256=sha256(cpu.numpy().tobytes()).hexdigest())
    return identity(dict(architecture=architecture, tensors=tensors))


@dataclass(frozen=True, eq=False)
class EncodedJoint(_image.EncodedRelation):
    z: torch.Tensor


class NativeJointOperatorModel(_image.NativeRelationModel):
    def __init__(self, encoder, preprocessing, *, config):
        if type(config) is not JointOperatorConfig:
            raise TypeError("Exact JointOperatorConfig required")
        # This constructor uses only frozen initialization/read primitives.
        super().__init__(encoder, preprocessing, config=_image.RelationConfig(**{
            key: getattr(config, key) for key in _image.RelationConfig.__dataclass_fields__}))
        self.config = config
        width, dimension = config.width, config.dimension
        modules = {
            "context_probe": lambda: nn.Linear(width + len(self.geometry_feature_names),
                config.probe_width, dtype=torch.float64),
            "direct_adapter": lambda: nn.Sequential(nn.Linear(width + dimension, width, dtype=torch.float64),
                nn.GELU(), nn.Linear(width, 1, dtype=torch.float64)),
            "readout_adapter": lambda: nn.Sequential(nn.Linear(width + dimension + config.code_width,
                width, dtype=torch.float64), nn.GELU(), nn.Linear(width, width, dtype=torch.float64)),
            "phi": lambda: nn.Sequential(nn.Linear(dimension, width, dtype=torch.float64),
                nn.GELU(), nn.Linear(width, config.code_width, dtype=torch.float64)),
        }
        for name, factory in modules.items():
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(_named_seed(config.seed, name))
                module = factory()
            setattr(self, name, module.to(device=self.encoder.compute_device))
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_named_seed(config.seed, "relation_readout.weight"))
        weight = torch.empty((1, width), dtype=torch.float64)
        nn.init.uniform_(weight, -1 / math.sqrt(width), 1 / math.sqrt(width), generator=generator)
        if not bool(torch.isfinite(weight).all()) or not bool(weight.square().sum() > 0):
            raise RuntimeError("Finite nonzero private fan-in relation readout required")
        with torch.no_grad(): self.relation_readout.weight.copy_(weight.to(self.encoder.compute_device))

    def architecture(self):
        pp = self.preprocessing
        result = dict(schema=MODEL_SCHEMA, learning_recipe=LEARNING_RECIPE, config=asdict(self.config),
            gene_ids=list(self.gene_ids), preprocessing_identity=pp.identity,
            preprocessing_metadata=pp.metadata, global_scale_squared=self.global_scale_squared,
            encoder=self.encoder.architecture(), input_recipe_id=self.input_recipe_id,
            geometry_feature_names=list(self.geometry_feature_names))
        _architecture_dimensions(result)
        return json.loads(canonical(result))

    def prediction_identity(self):
        heads = {name: value for name, value in self.state_dict().items() if not name.startswith("encoder.")}
        return prediction_identity_from_state(self.architecture(), heads, self.encoder.selected_state_dict())

    def relation_parameters(self):
        yield from super().relation_parameters()
        yield from self.context_probe.parameters()

    def probe_from_encoded(self, encoded):
        if not isinstance(encoded, _image._ImageState):
            raise TypeError("Current H-only image state required")
        query = (self.probe_query.expand(encoded.tokens.shape[0], -1, -1)
                 + self.local_query(encoded.summary).unsqueeze(1)
                 + self.probe_context(encoded.context).unsqueeze(1)
                 + self.probe_geometry(encoded.geometry).unsqueeze(1))
        local = torch.tanh(self.probe_output(self.probe_read(query, *self._read_args(encoded)).squeeze(1)))
        context = torch.tanh(self.context_probe(torch.cat((encoded.context, encoded.geometry), dim=-1)))
        z = torch.cat((local, local.square(), local * context), dim=-1)
        if not bool(torch.isfinite(z).all()): raise FloatingPointError("Nonfinite bounded H-only probe")
        self._charge("probe_calls"); self._charge("probe_reads"); self._charge("probe_supports", len(z))
        self._charge("context_probe_calls"); self._charge("probe_product_coordinates", local.numel())
        return z

    def probe(self, batch, *, prefix_cache=None):
        return self.probe_from_encoded(self._image_state(batch, prefix_cache))

    def encode(self, batch, *, prefix_cache=None):
        encoded = _image.NativeRelationModel.encode(self, batch, prefix_cache=prefix_cache)
        z = self.probe_from_encoded(encoded)
        features = torch.cat((encoded.hD, z[:, None, :].expand(-1, len(self.gene_ids), -1)), dim=-1)
        ellD = encoded.ellD + self.direct_adapter(features).squeeze(-1)
        self._charge("direct_adapter_calls")
        return EncodedJoint(encoded.tokens, encoded.weights, encoded.positions, encoded.geometry,
            encoded.context, encoded.summary, encoded.h0, encoded.hD, ellD, z)

    def codes_from_beta(self, beta):
        if (not isinstance(beta, torch.Tensor) or tuple(beta.shape) != (len(self.gene_ids), self.config.dimension)
                or beta.dtype != torch.float64 or beta.device != self.encoder.compute_device
                or not bool(torch.isfinite(beta).all())):
            raise ValueError("Finite current-device64 beta[G,3r] required")
        argument = torch.asinh(beta / math.sqrt(self.global_scale_squared))
        codes = self.phi(argument) - self.phi(torch.zeros_like(argument))
        if not bool(torch.isfinite(codes).all()): raise FloatingPointError("Nonfinite joint code")
        self._charge("phi_calls", 2); self._charge("code_batches")
        return codes.unsqueeze(0)

    def means_from_codes(self, encoded, codes):
        if not isinstance(encoded, EncodedJoint): raise TypeError("Current H-only EncodedJoint required")
        expected_o = 0 if self.config.mode == "direct" else 1
        if (not isinstance(codes, torch.Tensor)
                or tuple(codes.shape) != (expected_o, len(self.gene_ids), self.config.code_width)
                or codes.dtype != torch.float64 or codes.device != encoded.ellD.device
                or not bool(torch.isfinite(codes).all())):
            raise ValueError("Exact current-device64[O,G,R] joint operator axis required")
        direct = self.direct_mean(encoded)
        if self.config.mode == "direct": return direct, direct
        code = codes[0]
        if self.config.mode == "query":
            null = self.relation_read(encoded.h0, *self._read_args(encoded))
            conditioned = self.relation_read(encoded.h0 + self.relation_projection(code)[None, :, :],
                *self._read_args(encoded))
            self._charge("null_reads"); self._charge("conditional_reads")
        else:
            features = torch.cat((encoded.hD, encoded.z[:, None, :].expand(-1, len(self.gene_ids), -1)), dim=-1)
            zeros = features.new_zeros((*features.shape[:2], self.config.code_width))
            null = self.readout_adapter(torch.cat((features, zeros), dim=-1))
            conditioned = self.readout_adapter(torch.cat((features, code[None, :, :].expand(len(features), -1, -1)), dim=-1))
            self._charge("readout_null_calls"); self._charge("readout_conditional_calls")
        delta = self.relation_readout(conditioned - null).squeeze(-1)
        return F.softplus(encoded.ellD + delta), direct

    def _versions(self):
        base = super()._versions()
        return base + (tuple((name, parameter.requires_grad) for name, parameter in self.named_parameters()),)

    def _code_versions(self):
        state = self._compiled_state
        return (state.operator_ids, state.training_patient_ids, state.gene_ids, state.model_identity,
                state._metadata_json, id(state._codes), state._codes._version,
                id(state._available), state._available._version)

    def install_codes(self, state):
        if type(state) is not CompiledJointState: raise TypeError("Exact CompiledJointState required")
        patients = checked_ids(self.preprocessing.metadata.get("training_patient_ids", ()), "original B patients")
        operators = () if self.config.mode == "direct" else (OPERATOR_ID,)
        if (state.operator_ids != operators or state.training_patient_ids != patients
                or state.gene_ids != self.gene_ids or state.codes.shape[2] != self.config.code_width
                or (len(patients) < 2 and operators) or state.model_identity != self.prediction_identity()):
            raise ValueError("Joint codes must bind full original B ancestry, operator axis and exact model")
        self._compiled_state = state.copy()
        self._compiled_versions = self._versions()
        self._compiled_code_versions = self._code_versions()
        return self

    @property
    def operator_ids(self): return self.compiled_state.operator_ids

    def _check_compiled(self):
        if self._compiled_state is None: raise ValueError("No complete joint operator installed")
        if self._compiled_versions != self._versions() or self._compiled_code_versions != self._code_versions():
            raise ValueError("Stale or mutated joint prediction/flags/codes; recompile current state")


def canonical_flags_check(model):
    """The immutable base loader must reconstruct the exact compilation flags."""
    selected = {id(parameter) for parameter in model.image_parameters()}
    for name, parameter in model.named_parameters():
        expected = (model.encoder.adapt_late and id(parameter) in selected
                    if name.startswith("encoder.") else True)
        if parameter.requires_grad != expected:
            raise ValueError("Joint dictionary flags differ from canonical reconstructible execution recipe")


def _model_check(model):
    if type(model) is not NativeJointOperatorModel: raise TypeError("Exact NEW joint model required")
    canonical_flags_check(model)
    model._check_compiled()
    state = model.compiled_state
    if state.model_identity != model.prediction_identity(): raise ValueError("Compiled/model identity mismatch")
    return state


def _provenance(value):
    value = clean_metadata(value)
    if set(value) != {"mode", "B_patient_ids", "C_patient_ids", "B_case_ids", "C_case_ids", "calibration_receipt_id"}:
        raise ValueError("Exact ID/hash-only joint provenance required")
    if value["mode"] not in ("REFERENCE_ENVELOPE", "DIRECT_LOW_PATIENT_MODE", "DIRECT_NO_CALIBRATION_MODE"):
        raise ValueError("Declared complete envelope/direct mode required")
    for key in ("B_patient_ids", "C_patient_ids", "B_case_ids", "C_case_ids"):
        if type(value[key]) is not list: raise ValueError("Plain ordered provenance IDs required")
        if value[key]: checked_ids(value[key], key)
    if (not value["B_patient_ids"] or not value["B_case_ids"]
            or set(value["B_patient_ids"]) & set(value["C_patient_ids"])
            or set(value["B_case_ids"]) & set(value["C_case_ids"])
            or type(value["calibration_receipt_id"]) is not str
            or not value["calibration_receipt_id"] or len(value["calibration_receipt_id"]) > 512):
        raise ValueError("Disjoint B/C ancestry and explicit calibration receipt required")
    return value


def _checked_architecture(value):
    value = clean_metadata(value)
    keys = {"schema", "mixture_recipe", "base_schema", "base_learning_recipe", "base_prediction_identity",
            "canonical_identity", "gene_ids", "operator_ids", "training_patient_ids", "input_recipe_id",
            "basis", "coefficients", "provenance", "source_pins"}
    if (set(value) != keys or value["schema"] != PREDICTOR_SCHEMA or value["mixture_recipe"] != MIXTURE_RECIPE
            or value["base_schema"] != MODEL_SCHEMA or value["base_learning_recipe"] != LEARNING_RECIPE):
        raise ValueError("Exact NEW predictor schema and recipes required")
    for key in ("base_prediction_identity", "canonical_identity"): checked_sha(value[key])
    for key in ("gene_ids", "operator_ids", "training_patient_ids"):
        if type(value[key]) is not list: raise ValueError("Plain ordered deployment axes required")
        if value[key]: checked_ids(value[key], key)
    if (not value["gene_ids"] or not value["training_patient_ids"]
            or value["operator_ids"] not in ([], [OPERATOR_ID])
            or type(value["input_recipe_id"]) is not str or not value["input_recipe_id"]):
        raise ValueError("One operator/empty direct, separate B patients and native genes required")
    b = value["basis"]
    if (type(b) is not dict or set(b) != {"K", "dimension", "metadata", "identity"}
            or type(b["K"]) is not int or not 1 <= b["K"] <= 65536
            or type(b["dimension"]) is not int or not 3 <= b["dimension"] <= 192
            or b["dimension"] % 3 or type(b["metadata"]) is not dict
            or b["metadata"].get("dictionary_identity") != value["canonical_identity"]
            or b["metadata"].get("model_identity") != value["base_prediction_identity"]
            or b["metadata"].get("actual_anchors") != b["K"]
            or b["metadata"].get("probe_width") != b["dimension"]):
        raise ValueError("Full-3r basis must bind canonical operator and model")
    checked_sha(b["identity"])
    coef = value["coefficients"]
    if (type(coef) is not dict or set(coef) != {"shape", "dtype", "sha256"}
            or coef["shape"] != [b["K"], len(value["operator_ids"]), len(value["gene_ids"])]
            or coef["dtype"] != "float64"):
        raise ValueError("Exact coefficients[K,O,G] required")
    checked_sha(coef["sha256"])
    prov = _provenance(value["provenance"])
    if prov["B_patient_ids"] != value["training_patient_ids"]:
        raise ValueError("Training patients and provenance disagree")
    if prov["mode"] == "REFERENCE_ENVELOPE" and (value["operator_ids"] != [OPERATOR_ID]
            or len(prov["B_patient_ids"]) < 2 or not prov["C_patient_ids"]):
        raise ValueError("Joint envelope requires B>=2 and excluded C")
    if prov["mode"] == "DIRECT_LOW_PATIENT_MODE" and (value["operator_ids"]
            or len(prov["B_patient_ids"]) >= 3 or prov["C_patient_ids"]):
        raise ValueError("Low-patient direct requires empty operator/C axes and F<3")
    pins = value["source_pins"]
    if type(pins) is not dict or not pins: raise ValueError("Actual source closure pins required")
    for path, row in pins.items():
        if (type(path) is not str or not path.startswith("src/virtualst/") or ".." in path.split("/")
                or type(row) is not dict or set(row) != {"bytes", "sha256"}
                or type(row["bytes"]) is not int or not 0 <= row["bytes"] <= 16 * 1024**2):
            raise ValueError("Bounded actual source closure records required")
        checked_sha(row["sha256"])
    return value


def architecture_state_spec(architecture):
    value = _checked_architecture(architecture); b = value["basis"]
    return {"coefficients": dict(shape=value["coefficients"]["shape"], dtype="float64"),
            "basis.mean": dict(shape=[b["dimension"]], dtype="float64"),
            "basis.scale": dict(shape=[b["dimension"]], dtype="float64"),
            "basis.anchors": dict(shape=[b["K"], b["dimension"]], dtype="float64")}


def envelope_identity_from_state(architecture, coefficients, basis):
    from .basis import BasisState
    architecture = _checked_architecture(architecture)
    if type(basis) is not BasisState: raise TypeError("Exact NEW BasisState required")
    k, o, g = architecture["coefficients"]["shape"]
    coef = coefficient_array(coefficients, k, o, g)
    if (array_identity(coef) != architecture["coefficients"] or basis.identity != architecture["basis"]["identity"]
            or basis.metadata != architecture["basis"]["metadata"] or basis.K != k
            or basis.dimension != architecture["basis"]["dimension"]):
        raise ValueError("Saved joint basis/coefficients do not match architecture")
    return identity(dict(architecture=architecture, coefficients=array_identity(coef), basis_identity=basis.identity))


def _prediction_state_bytes(model):
    heads = sum(value.numel() * value.element_size() for name, value in model.state_dict().items()
                if not name.startswith("encoder."))
    image = sum(value.numel() * value.element_size() for value in model.encoder.selected_state_dict().values())
    compiled = model._compiled_state
    return heads + image + compiled._codes.numel() * compiled._codes.element_size() + compiled._available.numel()


def _read_branches(model, encoded, codes, *, active=None, deadline=math.inf):
    direct_t = model.direct_mean(encoded)
    direct = direct_t.detach().cpu().numpy().copy()
    s, o, g, r = codes.shape; n = len(direct)
    if o != (0 if model.config.mode == "direct" else 1): raise ValueError("Exact one-operator axis required")
    branches = np.broadcast_to(direct, (s, o, n, g)).copy()
    active = np.ones((o, g), dtype=np.bool_) if active is None else np.asarray(active, dtype=np.bool_)
    if active.shape != (o, g): raise ValueError("Active operator/gene axes disagree")
    needed = np.any(np.any(codes != 0, axis=3) & active[None, :, :], axis=2)
    costs = dict(conditional_reads=0, null_reads=0, readout_conditional_calls=0,
        readout_null_calls=0, conditional_gene_supports=0, null_gene_supports=0,
        dense_key_projection_rows=0, dense_value_projection_rows=0,
        cpu_bridge_bytes=direct.nbytes, code_bridge_bytes=0,
        reused_branches=0, exact_null_branches=int((~needed).sum()))
    if not np.any(needed): return direct, branches, costs
    # Keep full G to preserve the exact GEMM/attention float chain used for C.
    if model.config.mode == "query":
        null = model.relation_read(encoded.h0, *model._read_args(encoded))
        costs["null_reads"] += 1
        costs["dense_key_projection_rows"] += n * encoded.tokens.shape[1]
        costs["dense_value_projection_rows"] += n * encoded.tokens.shape[1]
    else:
        features = torch.cat((encoded.hD, encoded.z[:, None, :].expand(-1, g, -1)), dim=-1)
        null = model.readout_adapter(torch.cat((features, features.new_zeros((n, g, r))), dim=-1))
        costs["readout_null_calls"] += 1
    costs["null_gene_supports"] = n * g
    seen = {}
    for scenario in range(s):
        deadline_check(deadline)
        if not needed[scenario, 0]: continue
        key = codes[scenario, 0].tobytes()
        if key in seen:
            branches[scenario, 0] = seen[key]; costs["reused_branches"] += 1; continue
        code = torch.from_numpy(codes[scenario, 0].copy()).to(encoded.ellD.device)
        costs["code_bridge_bytes"] += code.numel() * code.element_size()
        if model.config.mode == "query":
            conditioned = model.relation_read(encoded.h0 + model.relation_projection(code)[None, :, :],
                *model._read_args(encoded))
            costs["conditional_reads"] += 1
            costs["dense_key_projection_rows"] += n * encoded.tokens.shape[1]
            costs["dense_value_projection_rows"] += n * encoded.tokens.shape[1]
        else:
            conditioned = model.readout_adapter(torch.cat((features, code[None, :, :].expand(n, -1, -1)), dim=-1))
            costs["readout_conditional_calls"] += 1
        value = F.softplus(encoded.ellD + model.relation_readout(conditioned - null).squeeze(-1))
        branch = value.detach().cpu().numpy().copy()
        branches[scenario, 0] = branch; seen[key] = branch
        costs["conditional_gene_supports"] += n * g; costs["cpu_bridge_bytes"] += branch.nbytes
    return direct, branches, costs


def _forward_parts(model, batch, codes, basis, *, active=None, prefix_cache=None, deadline=math.inf):
    from .basis import basis_values
    started = time.monotonic(); deadline_check(deadline)
    if not isinstance(batch, NativeHOnlyBatch): raise TypeError("Only NativeHOnlyBatch prediction inputs")
    before, encoder_before = dict(model.costs), dict(model.encoder.costs)
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            encoded = model.encode(batch, prefix_cache=prefix_cache)
            direct, branches, costs = _read_branches(model, encoded, codes, active=active, deadline=deadline)
            z = encoded.z.detach().cpu().numpy().copy()
            pi = basis_values(basis, z)
            costs["cpu_bridge_bytes"] += z.nbytes
            costs.update(basis_probe_calls=0, basis_distance_coordinates=0 if basis.K == 1 else len(z) * basis.K * basis.dimension,
                basis_softmax_entries=0 if basis.K == 1 else len(z) * basis.K,
                local_projection_rows=len(z) * 196, owned_branch_array_bytes=branches.nbytes,
                owned_basis_array_bytes=pi.nbytes)
            # Context self/summary plus initial/direct/local-probe image reads.
            costs["dense_key_projection_rows"] += len(z) * (2 * 197 + 3 * 196)
            costs["dense_value_projection_rows"] += len(z) * (2 * 197 + 3 * 196)
            for label, old, new in (("base", before, model.costs), ("encoder", encoder_before, model.encoder.costs)):
                delta = {key: value - old.get(key, 0) for key, value in new.items()
                         if type(value) in (int, float) and value != old.get(key, 0)}
                costs[label + "_model_counters"] = delta
                costs.update({label + "_" + key: value for key, value in delta.items()})
            costs["seconds"] = time.monotonic() - started; deadline_check(deadline)
            return direct, branches, pi, costs
    finally:
        for module, mode in modes: module.training = mode
        model.encoder.eval()


def decompose_joint_batch(model, H_batch, bank, basis, *, prefix_cache=None, deadline=math.inf):
    from .basis import BasisState
    from .dictionary import JointScenarioBank
    compiled = _model_check(model)
    if type(bank) is not JointScenarioBank or type(basis) is not BasisState:
        raise TypeError("Exact NEW scenario bank and basis required")
    bank.validate(); basis.validate()
    if (bank.canonical_identity != compiled.identity or bank.model_identity != compiled.model_identity
            or bank.operator_ids != compiled.operator_ids or bank.training_patient_ids != compiled.training_patient_ids
            or bank.gene_ids != compiled.gene_ids or not np.array_equal(bank._codes[0], compiled.codes.numpy())
            or not np.array_equal(bank._available[0], compiled.available.numpy())
            or basis.metadata["dictionary_identity"] != compiled.identity
            or basis.metadata["model_identity"] != compiled.model_identity or basis.dimension != model.config.dimension):
        raise ValueError("Decomposition requires exactly frozen joint dictionary and full-z basis")
    versions = model._versions()
    result = _forward_parts(model, H_batch, bank._codes, basis, prefix_cache=prefix_cache, deadline=deadline)
    if versions != model._versions() or model.compiled_state.identity != compiled.identity:
        raise ValueError("Joint dictionary changed during H-only decomposition")
    result[3]["owned_bank_validation_bytes"] = bank._codes.nbytes + bank._available.nbytes
    result[3]["identity_tensor_bytes"] = _prediction_state_bytes(model)
    return result


class NativeJointOperatorPredictor:
    def __init__(self, base_model, basis, coefficients, *, provenance):
        from .basis import BasisState
        compiled = _model_check(base_model)
        if type(basis) is not BasisState: raise TypeError("Exact NEW BasisState required")
        self._base, self._basis = base_model, basis.copy()
        self._coefficients = coefficient_array(coefficients, basis.K, len(compiled.operator_ids), len(compiled.gene_ids))
        prov, metadata = _provenance(provenance), basis.metadata
        expected = [{key: row[key] for key in ("case_id", "patient_id", "support_ids", "image_sha256")}
                    for row in sorted(base_model.preprocessing.metadata["training_cases"],
                                      key=lambda row: (row["patient_id"], row["case_id"]))]
        if (metadata["dictionary_identity"] != compiled.identity or metadata["model_identity"] != compiled.model_identity
                or basis.dimension != base_model.config.dimension or metadata["B_images"] != expected
                or set(prov["B_case_ids"]) != {row["case_id"] for row in expected}
                or prov["B_patient_ids"] != list(compiled.training_patient_ids)):
            raise ValueError("Basis/provenance must bind exact B training ancestry")
        if prov["mode"] != "REFERENCE_ENVELOPE" and np.any(self._coefficients):
            raise ValueError("Declared direct modes require exact zero coefficients")
        architecture = _checked_architecture(dict(schema=PREDICTOR_SCHEMA, mixture_recipe=MIXTURE_RECIPE,
            base_schema=MODEL_SCHEMA, base_learning_recipe=LEARNING_RECIPE,
            base_prediction_identity=compiled.model_identity, canonical_identity=compiled.identity,
            gene_ids=list(compiled.gene_ids), operator_ids=list(compiled.operator_ids),
            training_patient_ids=list(compiled.training_patient_ids), input_recipe_id=base_model.input_recipe_id,
            basis=dict(K=basis.K, dimension=basis.dimension, metadata=metadata, identity=basis.identity),
            coefficients=array_identity(self._coefficients), provenance=prov, source_pins=source_pins()))
        self._architecture_json = json.dumps(architecture, sort_keys=True)
        self._identity = envelope_identity_from_state(architecture, self._coefficients, self._basis)
        self._base_versions, self._costs = base_model._versions(), {}

    @property
    def base_model(self): return self._base
    @property
    def basis(self): return self._basis.copy()
    @property
    def coefficients(self): return self._coefficients.copy()
    @property
    def gene_ids(self): return tuple(self.architecture()["gene_ids"])
    @property
    def operator_ids(self): return tuple(self.architecture()["operator_ids"])
    @property
    def training_patient_ids(self): return tuple(self.architecture()["training_patient_ids"])
    @property
    def provenance(self): return self.architecture()["provenance"]
    @property
    def costs(self): return json.loads(json.dumps(self._costs))

    def _check(self):
        compiled = _model_check(self._base); architecture = json.loads(self._architecture_json)
        if (self._base_versions != self._base._versions() or compiled.identity != architecture["canonical_identity"]
                or compiled.model_identity != architecture["base_prediction_identity"]
                or source_pins() != architecture["source_pins"]
                or envelope_identity_from_state(architecture, self._coefficients, self._basis) != self._identity):
            raise ValueError("Stale/mutated joint base, canonical codes, basis, coefficients or source")
        return compiled, architecture

    def architecture(self):
        self._check(); return json.loads(self._architecture_json)

    def prediction_identity(self):
        self._check(); return self._identity

    def predict_mean(self, H_batch, *, gene_ids=None):
        compiled, architecture = self._check()
        requested = compiled.gene_ids if gene_ids is None else checked_ids(gene_ids, "requested genes")
        order = {gene: index for index, gene in enumerate(compiled.gene_ids)}
        if any(gene not in order for gene in requested): raise ValueError("Unknown native gene query")
        active = np.any(self._coefficients != 0, axis=0)
        direct, branches, pi, costs = _forward_parts(self._base, H_batch,
            compiled.codes.numpy()[None, :, :, :], self._basis, active=active)
        result = mix_native(direct, branches[0], pi, self._coefficients)
        self._check()
        costs.update(prediction_calls=1, mixture_coefficient_entries=self._coefficients.size,
            mixture_weight_products=len(result) * self._coefficients.size if np.any(active) else 0,
            joint_identity_state_checks=2, identity_tensor_bytes=2 * _prediction_state_bytes(self._base),
            source_bytes_read=2 * sum(row["bytes"] for row in architecture["source_pins"].values()))
        for key, value in costs.items():
            if type(value) in (int, float): self._costs[key] = self._costs.get(key, 0) + value
        self._costs["last_prediction"] = costs
        return torch.from_numpy(result[:, [order[gene] for gene in requested]].copy()).to(dtype=torch.float64)
