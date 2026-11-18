"""Optional whole-ROI enclosed-bright-cavity prior, without segmentation labels.

Topology and Euclidean distance transforms run once on the registered native
image grid per call; their discrete decisions are detached from differentiation.
The cue concerns enclosed low-OD spaces, including possible gland lumina, tears
or vessels. It does not identify epithelial cells or establish apical polarity.
Brightness cutoffs are explicit construction parameters, not stain calibration.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
import torch
from torch import Tensor


def enclosed_cavity_cue(image: Tensor, tissue: Tensor,
                        pixel_size_um: float | Tensor, *,
                        range_um: float = 16., max_mean_od: float = .12,
                        min_area_um2: float = 4.) -> dict[str, Tensor]:
    """Return cavity mask, signed distance, proximity and inward vector/confidence.

    Image is HWC RGB [0,1], tissue HW Boolean/fractional valid tissue. Bright
    components touching an image edge or exterior of the filled tissue envelope
    are removed. Enclosed holes in a tissue mask remain eligible. Components
    smaller than min_area_um2 are discarded. Distances are positive outside and
    negative inside a cavity, in um. A tissue island receives a cue only from
    cavities touching that island. Direction is the negative symmetric gradient
    of distance, rather than a tie-broken nearest-point index. Equal opposed
    cavities cancel at symmetry. Spatial confidence decays over range_um.

    Outputs outside relevant tissue/cavities are zero. Vectors are zero outside
    tissue and inside cavity pixels. Distance is Euclidean, not a route through
    tissue; downstream transport still obeys its tissue/permeability boundary.
    """
    rgb = image.detach().to(device="cpu", dtype=torch.float64).numpy()
    mask = tissue.detach().to(device="cpu").numpy() > 0
    spacing = float(torch.as_tensor(pixel_size_um).detach())
    if range_um <= 0 or spacing <= 0:
        raise ValueError("range_um and pixel_size_um must be positive")
    structure = np.ones((3, 3), dtype=bool)
    bright = -np.log(np.maximum(rgb, 1e-4)).mean(-1) <= max_mean_od
    labels, count = ndimage.label(bright, structure=structure)
    envelope = ndimage.binary_fill_holes(mask, structure=structure)
    rejected = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0],
                                        labels[:, -1], labels[~envelope])))
    areas = np.bincount(labels.ravel(), minlength=count + 1) * spacing**2
    keep = areas >= min_area_um2
    keep[0] = False
    keep[rejected] = False
    cavities = keep[labels]
    distance = np.zeros(mask.shape, dtype=np.float64)
    proximity = np.zeros_like(distance)
    vectors = np.zeros((2, *mask.shape), dtype=np.float64)
    # Negative distance is well-defined inside each enclosed candidate, even
    # when a tissue mask has explicitly excluded the cavity interior.
    if cavities.any():
        distance[cavities] = -ndimage.distance_transform_edt(cavities,
                                                            sampling=spacing)[cavities]
        proximity[cavities] = np.exp(distance[cavities] / range_um)
        islands, island_count = ndimage.label(mask, structure=structure)
        for island_id in range(1, island_count + 1):
            island = islands == island_id
            adjacent = ndimage.binary_dilation(island, structure=structure)
            cavity_ids = np.unique(labels[cavities & adjacent])
            if not cavity_ids.size:
                continue
            local_cavities = np.isin(labels, cavity_ids)
            outside = ndimage.distance_transform_edt(~local_cavities, sampling=spacing)
            signed = outside - ndimage.distance_transform_edt(local_cavities, sampling=spacing)
            gx = np.zeros_like(signed)
            gy = np.zeros_like(signed)
            if signed.shape[1] > 1:
                gx[:, 1:-1] = (signed[:, 2:] - signed[:, :-2]) / (2 * spacing)
                gx[:, 0] = (signed[:, 1] - signed[:, 0]) / spacing
                gx[:, -1] = (signed[:, -1] - signed[:, -2]) / spacing
            if signed.shape[0] > 1:
                gy[1:-1] = (signed[2:] - signed[:-2]) / (2 * spacing)
                gy[0] = (signed[1] - signed[0]) / spacing
                gy[-1] = (signed[-1] - signed[-2]) / spacing
            decay = np.exp(-outside / range_um)
            active = island & ~cavities
            distance[active] = signed[active]
            proximity[active] = decay[active]
            norm = np.sqrt(gx**2 + gy**2 + .01**2)
            vectors[0, active] = -gx[active] / norm[active] * decay[active]
            vectors[1, active] = -gy[active] / norm[active] * decay[active]
    confidence = np.sqrt((vectors**2).sum(0))
    values = {"cavity_mask": cavities, "signed_distance_um": distance,
              "proximity": proximity, "polarity": vectors, "confidence": confidence}
    return {key: torch.as_tensor(value, device=image.device,
                                  dtype=torch.bool if key == "cavity_mask" else image.dtype)
            for key, value in values.items()}
