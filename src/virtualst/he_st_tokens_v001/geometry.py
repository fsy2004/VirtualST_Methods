"""Fixed positioned image atoms and honest local/context source geometry."""
from dataclasses import dataclass, field
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F
from virtualst.he_st_measure_v001.operator import SupportOperator


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_canvas(canvas):
    value = np.asarray(canvas)
    if value.dtype != np.uint8 or value.shape != (448, 448, 3):
        raise ValueError("canvas must be uint8 RGB with shape (448,448,3)")
    return value


@dataclass(frozen=True, eq=False)
class TokenGeometry:
    """This v001 contract accepts exactly the prospective standard448 geometry.

    Boxes are (x0,y0,x1,y1), with exclusive upper bounds in source pixels.
    They identify patch positions, not disjoint attention receptive fields.
    """
    canvas_hw: tuple = (448, 448)
    local_crop: tuple = (112, 112, 336, 336)
    input_hw: tuple = (224, 224)
    patch_hw: tuple = (16, 16)
    grid_hw: tuple = (14, 14)
    _operator: SupportOperator = field(init=False, repr=False)

    def __post_init__(self):
        required = {"canvas_hw": (448, 448), "local_crop": (112, 112, 336, 336),
                    "input_hw": (224, 224), "patch_hw": (16, 16), "grid_hw": (14, 14)}
        for name, expected in required.items():
            value = tuple(getattr(self, name))
            if value != expected:
                raise ValueError(f"v001 requires fixed {name}={expected}")
            object.__setattr__(self, name, value)
        rows, cols = [], []
        for r in range(14):
            for c in range(14):
                rows.append(2 * (r // 7) + c // 7)
                cols.append(14 * r + c)
        object.__setattr__(self, "_operator", SupportOperator(
            np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64),
            np.full(196, 1. / 49., dtype=np.float64), (4, 196),
            ("top_left", "top_right", "bottom_left", "bottom_right"),
            tuple(f"local_r{r:02d}_c{c:02d}" for r in range(14) for c in range(14)),
            "synthetic_local7x7_quadrant_image_bag_v001"))

    @classmethod
    def standard448(cls):
        return cls()

    @property
    def local_boxes(self):
        return tuple((112 + 16*c, 112 + 16*r, 128 + 16*c, 128 + 16*r)
                     for r in range(14) for c in range(14))

    @property
    def context_boxes(self):
        return tuple((32*c, 32*r, 32*(c+1), 32*(r+1)) for r in range(14) for c in range(14))

    @property
    def local_to_context(self):
        centers = tuple(((b[0]+b[2])/2, (b[1]+b[3])/2) for b in self.context_boxes)
        return tuple(min(range(196), key=lambda j: ((b[0]+b[2])/2-centers[j][0])**2
                         + ((b[1]+b[3])/2-centers[j][1])**2) for b in self.local_boxes)

    @property
    def operator(self):
        return self._operator

    def _state(self):
        return {"schema": "virtualst.he_st_tokens.geometry.v001", "canvas_hw": list(self.canvas_hw),
                "local_crop": list(self.local_crop), "input_hw": list(self.input_hw),
                "patch_hw": list(self.patch_hw), "grid_hw": list(self.grid_hw),
                "view_order": ["local", "context"], "box_coordinates": "source_pixels_xyxy_exclusive",
                "local_boxes": [list(x) for x in self.local_boxes],
                "context_boxes": [list(x) for x in self.context_boxes],
                "local_to_context": list(self.local_to_context),
                "mapping_rule": "nearest_source_pixel_center_rowmajor_tiebreak",
                "unique_mapped_context_tokens": len(set(self.local_to_context)),
                "context_support_mass": 0, "position_boxes_are_attention_receptive_fields": False,
                "operator_identity": self.operator.identity,
                "transform": {"input_dtype": "uint8", "output_dtype": "torch.float32", "output_device": "cpu",
                    "normalization": "(uint8/255-0.5)/0.5", "context_resize": "bicubic",
                    "align_corners": False, "antialias": True, "stochastic": False}}

    @property
    def identity(self):
        return _identity(self._state())

    def metadata(self):
        return {**self._state(), "identity": self.identity}

    @classmethod
    def from_metadata(cls, metadata):
        obj = cls.standard448()
        if metadata != obj.metadata():
            raise ValueError("geometry metadata differs from exact v001 contract")
        return obj

    def views(self, canvas):
        rgb = validate_canvas(canvas)
        # Copy immutable source bytes deliberately; no warning-prone nonwritable sharing.
        full = torch.tensor(rgb.copy(), dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.
        local = full[:, :, 112:336, 112:336]
        context = F.interpolate(full, size=self.input_hw, mode="bicubic", align_corners=False, antialias=True)
        return (torch.cat((local, context), dim=0) - .5) / .5
