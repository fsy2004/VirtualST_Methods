"""Global image atoms and explicitly normalized IMAGE-BAG AVERAGES.

There is no capture kernel, calibrated physical scale, pixel renderer, RNA input,
panel selection or fitting here. Feature views use nominal boxes and white
padding; measurement intersections use image-clipped boxes only. Coefficients
are computed directly, checked, and NEVER post-normalized.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Integral
from types import MappingProxyType

import numpy as np

from virtualst.he_st_measure_v001.operator import SupportOperator, frozen_array


GEOMETRY_SCHEMA = "virtualst.he_st_native_geometry.image_bag.v1"
ARRAY_SCHEMA = "virtualst.he_st_native_geometry.arrays.v1"
CONVENTION = "global_pitch_square_clipped_image_bag_average_v001"
ORDER = "supports=input order; atoms=numeric(gy,gx); windows=numeric(wy,wx); COO=(row,col)"
CALLER_RULE = (
    "No pixel interpolation is implemented. Before a real card, the caller must freeze "
    "pixel-center convention, nominal-box sampling, output size, interpolation backend/version, "
    "white padding before sampling and identical local/context transforms in all arms. "
    "Spatial token indices exclude any prefix/CLS; encode each COMPLETE window/context sequence."
)


def _integer(value, label, upper):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not 1 <= value <= upper:
        raise ValueError(f"{label} must be an integer in [1,{upper}]")
    return int(value)


def _label(value, name):
    if not isinstance(value, str) or not value or len(value) > 4096:
        raise ValueError(f"{name} must be a nonempty bounded identity string")
    return value


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class GeometryLimits:
    max_supports: int = 4096
    max_atoms: int = 250_000
    max_windows: int = 4096
    max_nnz: int = 1_000_000
    max_candidate_intersections: int = 2_000_000
    max_array_bytes: int = 128 * 1024**2
    max_json_bytes: int = 32 * 1024**2

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            _integer(getattr(self, name), name, 2**53-1)


def _limits(value):
    if value is None:
        return GeometryLimits()
    if type(value) is not GeometryLimits:
        raise TypeError("limits must be GeometryLimits")
    return value


def _clip(box, width, height):
    return (max(0., box[0]), max(0., box[1]), min(float(width), box[2]), min(float(height), box[3]))


def _padding(box, width, height):
    return (max(0., -box[0]), max(0., -box[1]), max(0., box[2]-width), max(0., box[3]-height))


def _area(box):
    return max(0., box[2]-box[0]) * max(0., box[3]-box[1])


def _intersection_area(a, b):
    return max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))


@dataclass(frozen=True)
class Atom:
    global_yx: tuple
    window_yx: tuple
    local_token_index: int
    context_token_index: int
    nominal_box: tuple
    valid_box: tuple

    @property
    def identity(self):
        return f"gy{self.global_yx[0]}:gx{self.global_yx[1]}"


@dataclass(frozen=True, eq=False)
class WindowGather:
    window_yx: tuple
    global_cols: tuple
    local_token_indices: tuple
    context_token_indices: tuple
    spatial_token_count: int
    nominal_box: tuple
    context_box: tuple
    local_valid_box: tuple
    context_valid_box: tuple
    local_padding_ltrb: tuple
    context_padding_ltrb: tuple
    coo_rows: np.ndarray
    coo_gather_cols: np.ndarray
    coo_values: np.ndarray
    feature_padding_rgb: tuple = (255, 255, 255)

    def __post_init__(self):
        # A window's partial native rows MAY be empty: this is not a SupportOperator.
        object.__setattr__(self, "coo_rows", frozen_array(self.coo_rows, np.int64))
        object.__setattr__(self, "coo_gather_cols", frozen_array(self.coo_gather_cols, np.int64))
        object.__setattr__(self, "coo_values", frozen_array(self.coo_values))


@dataclass(frozen=True, eq=False)
class ImageBagGeometry:
    source_id: str
    image_id: str
    image_width: int
    image_height: int
    window_side: int
    tokens_per_side: int
    support_ids: tuple
    centers_xy: np.ndarray
    nominal_bags: np.ndarray
    clipped_bags: np.ndarray
    bag_areas: np.ndarray
    atoms: tuple
    windows: tuple
    operator: SupportOperator
    row_sum_tolerance: float
    cost: object
    limits: GeometryLimits

    def __post_init__(self):
        for name in ("centers_xy", "nominal_bags", "clipped_bags", "bag_areas"):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))
        object.__setattr__(self, "cost", MappingProxyType(dict(self.cost)))

    def inputs(self):
        return dict(source_id=self.source_id, image_id=self.image_id,
                    image_width=self.image_width, image_height=self.image_height,
                    support_ids=list(self.support_ids), centers_xy=self.centers_xy.tolist(),
                    window_side=self.window_side, tokens_per_side=self.tokens_per_side,
                    context_scale=2, row_sum_tolerance=self.row_sum_tolerance)

    def arrays(self):
        """Immutable numeric array schema; all other fields reconstruct from inputs."""
        return dict(
            centers_xy=self.centers_xy, nominal_bags=self.nominal_bags,
            clipped_bags=self.clipped_bags, bag_areas=self.bag_areas,
            atom_global_yx=frozen_array([a.global_yx for a in self.atoms], np.int64),
            atom_window_yx=frozen_array([a.window_yx for a in self.atoms], np.int64),
            local_token_indices=frozen_array([a.local_token_index for a in self.atoms], np.int64),
            context_token_indices=frozen_array([a.context_token_index for a in self.atoms], np.int64),
            atom_nominal_boxes=frozen_array([a.nominal_box for a in self.atoms]),
            atom_valid_boxes=frozen_array([a.valid_box for a in self.atoms]),
            coo_rows=self.operator.rows, coo_cols=self.operator.cols, coo_values=self.operator.values,
        )

    @property
    def array_identity(self):
        digest = hashlib.sha256(ARRAY_SCHEMA.encode())
        for name, value in sorted(self.arrays().items()):
            # Explicit little endian, shape and dtype are identity-bearing.
            arr = value.astype(value.dtype.newbyteorder("<"), copy=False)
            digest.update(_canonical([name, arr.dtype.str, list(arr.shape)]).encode())
            digest.update(arr.tobytes(order="C"))
        return digest.hexdigest()

    def _payload(self):
        return dict(schema=GEOMETRY_SCHEMA, array_schema=ARRAY_SCHEMA, inputs=self.inputs(),
                    ordering=ORDER, convention=CONVENTION, feature_padding_rgb=[255, 255, 255],
                    context_is_feature_only=True, physical_capture_claim=False,
                    backend_interpolation_contract=CALLER_RULE,
                    operator_identity=self.operator.identity, array_identity=self.array_identity)

    @property
    def identity(self):
        return hashlib.sha256(_canonical(self._payload()).encode()).hexdigest()

    def to_jsonable(self):
        payload = self._payload()
        return {**payload, "identity": hashlib.sha256(_canonical(payload).encode()).hexdigest()}

    def to_json(self):
        result = _canonical(self.to_jsonable())
        if len(result.encode("utf-8")) > self.limits.max_json_bytes:
            raise ValueError("geometry JSON exceeds resource guard")
        return result


def build_geometry(*, source_id, image_id, image_width, image_height, support_ids,
                   centers_xy, window_side, tokens_per_side=14, context_scale=2,
                   row_sum_tolerance=1e-12, limits=None):
    """Construct only positively intersecting global atoms and sparse A.

    Centers are raw image (x,y), not integer-grid affine predictions. Bag side L
    is an explicit image convention. A_ij = intersection / CLIPPED BAG AREA,
    so outputs are image-bag averages, not integrated molecule mass.
    """
    limits = _limits(limits)
    source_id, image_id = _label(source_id, "source_id"), _label(image_id, "image_id")
    width, height = _integer(image_width, "image_width", 2**31-1), _integer(image_height, "image_height", 2**31-1)
    side, p = _integer(window_side, "window_side", 2**31-1), _integer(tokens_per_side, "tokens_per_side", 64)
    if isinstance(context_scale, (bool, np.bool_)) or not isinstance(context_scale, Integral) or context_scale != 2:
        raise ValueError("context_scale is fixed at integer 2")
    if isinstance(row_sum_tolerance, (bool, np.bool_)) or not isinstance(row_sum_tolerance, (float, int)) or not math.isfinite(row_sum_tolerance) or not 0 < row_sum_tolerance <= 1e-8:
        raise ValueError("row_sum_tolerance must be finite in (0,1e-8]")
    if isinstance(support_ids, (str, bytes)):
        raise ValueError("support_ids must be a sequence of distinct strings")
    ids = tuple(support_ids)
    if not ids or len(ids) > limits.max_supports or any(not isinstance(v, str) or not v or len(v) > 4096 for v in ids) or len(set(ids)) != len(ids):
        raise ValueError("support IDs must be nonempty, distinct and resource bounded")
    centers = np.asarray(centers_xy, dtype=np.float64)
    if centers.shape != (len(ids), 2) or not np.isfinite(centers).all():
        raise ValueError("finite N x 2 centers aligned to support_ids required")
    if np.any(centers < 0) or np.any(centers[:, 0] >= width) or np.any(centers[:, 1] >= height):
        raise ValueError("centers must lie inside [0,width) x [0,height)")
    # The huge image grid is represented by two integer bounds, never materialized.
    nx, ny = (width*p+side-1)//side, (height*p+side-1)//side
    half = side/2.
    nominal_bags, clipped_bags, areas = [], [], []
    atom_boxes, owners, entries = {}, set(), []
    candidates = 0
    for row, (x, y) in enumerate(centers):
        nominal = (x-half, y-half, x+half, y+half)
        bag = _clip(nominal, width, height)
        area = _area(bag)
        if not math.isfinite(area) or area <= 0:
            raise ValueError("empty or nonfinite clipped bag")
        nominal_bags.append(nominal); clipped_bags.append(bag); areas.append(area)
        # Expand by one candidate on both sides, then filter zero intersections;
        # this avoids relying on a floating quotient landing exactly on a grid edge.
        x0, x1 = max(0, math.floor(bag[0]*p/side)-1), min(nx, math.ceil(bag[2]*p/side)+1)
        y0, y1 = max(0, math.floor(bag[1]*p/side)-1), min(ny, math.ceil(bag[3]*p/side)+1)
        candidates += (x1-x0)*(y1-y0)
        if candidates > limits.max_candidate_intersections:
            raise ValueError("candidate intersection guard exceeded")
        row_values = []
        for gy in range(y0, y1):
            for gx in range(x0, x1):
                nominal_atom = (gx*side/p, gy*side/p, (gx+1)*side/p, (gy+1)*side/p)
                overlap = _intersection_area(nominal_atom, bag)
                if overlap <= 0:
                    continue
                coeff = overlap/area
                if not math.isfinite(coeff) or coeff <= 0:
                    raise ValueError("intersection coefficient is nonfinite or underflowed")
                key = (gy, gx)
                if key not in atom_boxes:
                    if len(atom_boxes) >= limits.max_atoms:
                        raise ValueError("unique atom guard exceeded")
                    atom_boxes[key] = nominal_atom
                    owners.add((gy//p, gx//p))
                    if len(owners) > limits.max_windows:
                        raise ValueError("active window guard exceeded")
                if len(entries) >= limits.max_nnz:
                    raise ValueError("sparse nnz guard exceeded")
                entries.append((row, key, coeff)); row_values.append(coeff)
                # Conservative retained numeric-array estimate, including per-window COO.
                if 136*len(atom_boxes)+48*len(entries)+88*len(ids) > limits.max_array_bytes:
                    raise ValueError("retained numeric array guard exceeded")
        if not row_values or abs(math.fsum(row_values)-1.) > row_sum_tolerance:
            raise ValueError("computed coefficients fail declared row sum; no renormalization allowed")
    keys = sorted(atom_boxes)
    columns = {key: col for col, key in enumerate(keys)}
    atoms = []
    owner_cols = {owner: [] for owner in sorted(owners)}
    for col, (gy, gx) in enumerate(keys):
        ty, tx = gy % p, gx % p
        atom = Atom((gy, gx), (gy//p, gx//p), ty*p+tx,
                    ((p+2*ty+1)//4)*p+(p+2*tx+1)//4,
                    tuple(atom_boxes[(gy, gx)]), _clip(atom_boxes[(gy, gx)], width, height))
        if _area(atom.valid_box) <= 0:
            raise ValueError("needed atom has no valid image area")
        atoms.append(atom); owner_cols[atom.window_yx].append(col)
    rows = np.array([r for r, _, _ in entries], dtype=np.int64)
    cols = np.array([columns[key] for _, key, _ in entries], dtype=np.int64)
    values = np.array([v for _, _, v in entries], dtype=np.float64)
    operator = SupportOperator(rows, cols, values, (len(ids), len(atoms)), ids,
                               tuple(a.identity for a in atoms), CONVENTION)
    windows = []
    window_entries = {owner: ([], [], []) for owner in owner_cols}
    lookup = {col: pos for owner in owner_cols for pos, col in enumerate(owner_cols[owner])}
    for row, col, value in zip(operator.rows, operator.cols, operator.values):
        wr, wc, wv = window_entries[atoms[int(col)].window_yx]
        wr.append(int(row)); wc.append(lookup[int(col)]); wv.append(float(value))
    for (wy, wx), selected in owner_cols.items():
        local_box = (float(wx*side), float(wy*side), float((wx+1)*side), float((wy+1)*side))
        context_box = (local_box[0]-half, local_box[1]-half, local_box[2]+half, local_box[3]+half)
        wr, wc, wv = window_entries[(wy, wx)]
        windows.append(WindowGather((wy, wx), tuple(selected), tuple(atoms[c].local_token_index for c in selected),
                                    tuple(atoms[c].context_token_index for c in selected), p*p,
                                    local_box, context_box, _clip(local_box, width, height),
                                    _clip(context_box, width, height), _padding(local_box, width, height),
                                    _padding(context_box, width, height), wr, wc, wv))
    cost = dict(builder_calls=1, support_rows=len(ids), unique_atoms=len(atoms), active_windows=len(windows),
                candidate_intersections=candidates, positive_intersections=len(entries),
                support_operator_constructions=1, dense_allocations=0, model_constructions=0,
                optimizer_constructions=0, optimizer_updates=0, pixel_decodes=0, RNA_decodes=0,
                retained_array_bytes_upper=136*len(atoms)+48*len(entries)+88*len(ids))
    return ImageBagGeometry(source_id, image_id, width, height, side, p, ids, centers,
                            nominal_bags, clipped_bags, areas, tuple(atoms), tuple(windows),
                            operator, float(row_sum_tolerance), cost, limits)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def geometry_from_json(text, *, limits=None):
    """Reconstruct all derived arrays/maps from H-only inputs; verify identities."""
    limits = _limits(limits)
    if not isinstance(text, str) or len(text.encode("utf-8")) > limits.max_json_bytes:
        raise ValueError("bounded JSON string required")
    def reject_constant(value):
        raise ValueError(f"nonfinite JSON constant {value}")
    state = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=reject_constant)
    expected = {"schema", "array_schema", "inputs", "ordering", "convention", "feature_padding_rgb",
                "context_is_feature_only", "physical_capture_claim", "backend_interpolation_contract",
                "operator_identity", "array_identity", "identity"}
    inputs = {"source_id", "image_id", "image_width", "image_height", "support_ids", "centers_xy",
              "window_side", "tokens_per_side", "context_scale", "row_sum_tolerance"}
    if type(state) is not dict or set(state) != expected or type(state["inputs"]) is not dict or set(state["inputs"]) != inputs:
        raise ValueError("unknown or missing geometry schema fields")
    if state["schema"] != GEOMETRY_SCHEMA or state["array_schema"] != ARRAY_SCHEMA:
        raise ValueError("unsupported geometry/array schema")
    obj = build_geometry(**state["inputs"], limits=limits)
    if _canonical(state) != _canonical(obj.to_jsonable()):
        raise ValueError("reconstructed geometry identity or declared conventions differ")
    return obj
