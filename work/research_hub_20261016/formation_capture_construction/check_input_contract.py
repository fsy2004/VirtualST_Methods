"""Invented input-contract assertions only; run after all source writers freeze."""
from dataclasses import replace
import torch
from virtualst.formation_capture.inputs import (
    SceneMetadata, QueryInputs, TrainingScene, rectangular_microdomains,
    rectangular_capture, fit_feature_scaler,
)


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("invalid contract unexpectedly accepted")


def main():
    geo = rectangular_microdomains(width_px=5, height_px=2, tile_width_px=3,
        tile_height_px=2, reference_area_px2=6, coordinate_id="invented-pixels",
        recipe_id="invented-grid")
    assert torch.allclose(geo.areas, torch.tensor([1., 2/3], dtype=torch.float64))
    kwargs = dict(bin_ids=("bin0", "bin1"), efficiencies=(1., .5),
        coordinate_id="invented-pixels", convention_id="invented-rectangles",
        sensitivity_id="invented-fixed", capture_kind="probability", max_work=1000)
    cap = rectangular_capture(geo, boxes_xyxy=((0, 0, 4, 2), (4, 0, 5, 2)), **kwargs)
    assert torch.allclose(cap.capture.to_dense(), torch.tensor([[1., .5], [0., .25]], dtype=torch.float64))
    # Atom-integrated uniform density: partial boundary atom carries 2/3 mass.
    assert torch.allclose(torch.sparse.mm(cap.capture, geo.areas[:, None]).flatten(),
                          torch.tensor([4/3, 1/6], dtype=torch.float64))
    rejects(lambda: rectangular_capture(geo, boxes_xyxy=((0, 0, 4, 2), (3, 0, 5, 2)), **kwargs))
    rejects(lambda: rectangular_capture(geo, boxes_xyxy=((0, 0, 4, 2), (4, 0, 5, 2)),
                                        **{**kwargs, "max_work": 1}))
    weighted = rectangular_capture(geo, boxes_xyxy=((0, 0, 4, 2), (3, 0, 5, 2)),
                                    **{**kwargs, "capture_kind": "dimensionless_weight"})
    assert weighted.capture._nnz() == 3
    meta = SceneMetadata(scene_id="invented-scene", source_id="invented-source", assay_id="invented-assay",
        coordinate_id="invented-pixels", coordinate_transform_id="explicit-identity",
        atom_recipe_id="invented-grid", mask_recipe_id="all-tiles",
        feature_recipe_id="invented-features", extractor_id="invented-supplied",
        pretraining_id="none-invented", capture_convention_id="invented-rectangles",
        sensitivity_id="invented-fixed", reference_area_px2=6,
        provenance=("invented-only",), unverified_flags=("physical-calibration",), capture_kind="probability")
    query = QueryInputs(torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64), geo.areas,
        geo.edge_index, geo.edge_weight, geo.contact, cap.capture, geo.atom_ids,
        cap.bin_ids, ("invented-gene",), meta)
    rejects(lambda: replace(query, metadata=replace(meta, feature_unit="spot")))
    counts = torch.tensor([[0.], [0.]], dtype=torch.float64)
    mask = torch.tensor([[True], [False]])
    training = TrainingScene(query, counts, mask, "invented-source-group")
    assert training.mask.sum() == 1 and query.metadata.patient_id is None
    rejects(lambda: replace(training, counts=torch.tensor([[.5], [0.]], dtype=torch.float64)))
    rejects(lambda: replace(training, counts=torch.tensor([[0.], [1.]], dtype=torch.float64)))
    scaler = fit_feature_scaler((training,), scaler_id="invented-fit")
    assert scaler.fit_scene_ids == ("invented-scene",)
    assert torch.allclose(scaler.transform(query.features), torch.tensor([[-1., -1.], [1., 1.]], dtype=torch.float64))
    assert not hasattr(query, "counts") and not hasattr(query, "mask")
    print("invented input contract checks passed; no scientific efficacy or real-input availability claim")


if __name__ == "__main__":
    main()
