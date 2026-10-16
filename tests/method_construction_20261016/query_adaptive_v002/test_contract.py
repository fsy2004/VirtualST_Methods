"""Invented native IDs/H/counts only; no scientific input or fitting."""
from dataclasses import FrozenInstanceError, replace
import unittest

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.inference import HOnlyQueryContext, SIX_GENE_IDS
from virtualst.method_construction_20261016.query_adaptive_v002.contract import (
    AdaptiveCounts, PreparedContext, validate_counts)


def context(points=((0, 0), (1, 0), (2, 0), (3, 0), (3, 1))):
    xy = np.asarray(points, dtype=np.int64).reshape(-1, 2)
    design = compile_geometry(tuple(f"{x}x{y}" for x, y in xy), xy,
        query_id="invented-query", source_group="invented-source", geometry_input_id="invented-catalogue")
    image = HOnlyQueryContext(design.fingerprint, design.support_ids,
        np.arange(len(points) * 8, dtype=float).reshape(-1, 8), "invented-PCA8", "invented-H")
    return PreparedContext(design, image)


def observed(prepared, ids=None, *, stage="final", values=None, **changes):
    ids = prepared.active_endpoint_ids[:prepared.support_budget] if ids is None else tuple(ids)
    values = np.ones((len(ids), 6)) if values is None else values
    arguments = dict(geometry_fingerprint=prepared.design.fingerprint, endpoint_ids=ids,
        gene_ids=SIX_GENE_IDS, counts=values, context_identity=prepared.identity,
        request_identity="invented-request", stage=stage)
    arguments.update(changes)
    return AdaptiveCounts(**arguments)


class ContractChecks(unittest.TestCase):
    def test_input_copies_have_immutable_bytes_owners(self):
        p = context()
        raw = np.ones((4, 6))
        obs = observed(p, values=raw)
        raw[:] = 7
        np.testing.assert_array_equal(obs.counts, np.ones((4, 6)))
        for array in (obs.counts, p.image_context.features, p.design.native_grid_xy, p.design.edges):
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaises(FrozenInstanceError):
            obs.stage = "pilot"
        with self.assertRaises(FrozenInstanceError):
            p.identity = "other"

    def test_preparation_snapshots_original_H_and_geometry_once(self):
        p = context()
        original_base, original_h = p.design, p.image_context
        snap = PreparedContext(original_base, original_h)
        self.assertIsNot(snap.design, original_base)
        self.assertIsNot(snap.image_context, original_h)
        object.__setattr__(original_base, "edges", np.zeros_like(original_base.edges))
        object.__setattr__(original_h, "features", np.zeros_like(original_h.features))
        snap.validate_binding()
        self.assertFalse(np.array_equal(snap.design.edges, original_base.edges))
        self.assertFalse(np.array_equal(snap.image_context.features, original_h.features))

    def test_replaced_exposed_bound_fields_are_detected_without_rehashing(self):
        p = context()
        object.__setattr__(p.design, "edge_ids", tuple(reversed(p.design.edge_ids)))
        with self.assertRaisesRegex(ValueError, "after binding"):
            p.validate_binding()
        p = context()
        obs = observed(p)
        object.__setattr__(obs, "counts", np.ones((4, 6)) * .5)
        with self.assertRaisesRegex(ValueError, "after immutable binding"):
            validate_counts(p, obs, stage="final")

    def test_exact_geometry_H_order_and_PCA8_are_required(self):
        p = context()
        for changes in ({"support_ids": tuple(reversed(p.design.support_ids))},
                        {"geometry_fingerprint": "different"},
                        {"features": np.ones((5, 7))}):
            with self.assertRaises(ValueError):
                PreparedContext(p.design, replace(p.image_context, **changes))
        damaged = replace(p.image_context)
        object.__setattr__(damaged, "features", np.zeros((5, 8)))
        with self.assertRaisesRegex(ValueError, "frozen identity"):
            PreparedContext(p.design, damaged)

    def test_exact_gene_order_stage_and_native_coordinate_IDs(self):
        p = context()
        for changes in ({"gene_ids": tuple(reversed(SIX_GENE_IDS))}, {"stage": "untyped"},
                        {"endpoint_ids": ("00x0", "1x0", "2x0", "3x0")},
                        {"endpoint_ids": ("0x0", "0x0", "2x0", "3x0")},
                        {"gene_ids": "CXCL9"}):
            with self.assertRaises(ValueError):
                observed(p, **changes)
        pilot = observed(p, p.design.edge_ids[0], stage="pilot")
        validate_counts(p, pilot, stage="pilot", pilot_index=0)
        with self.assertRaisesRegex(ValueError, "ordered original edge"):
            validate_counts(p, replace(pilot, endpoint_ids=pilot.endpoint_ids[::-1]), stage="pilot", pilot_index=0)
        with self.assertRaises(ValueError):
            validate_counts(p, pilot, stage="final")

    def test_missing_fractional_negative_nonfinite_and_inexact_counts_fail(self):
        p = context()
        bad = [np.full((4, 6), v) for v in (-1, .5, np.nan, np.inf, 2 ** 54)]
        bad += [np.ones((4, 5)), np.ones((4, 6), dtype=bool),
                np.ones((4, 6), dtype=complex), np.full((4, 6), "1")]
        for values in bad:
            with self.subTest(dtype=values.dtype, shape=values.shape), self.assertRaises(ValueError):
                observed(p, values=values)

    def test_final_exact_B_active_catalogue_and_context_binding(self):
        p = context(((0, 0), (1, 0), (2, 0), (3, 3)))
        self.assertEqual(p.active_endpoint_ids, ("0x0", "1x0", "2x0"))
        self.assertEqual(p.support_budget, 3)
        validate_counts(p, observed(p), stage="final")
        for changes in ({"context_identity": p.image_context.identity},
                        {"geometry_fingerprint": "another-geometry"}):
            with self.assertRaisesRegex(ValueError, "binding differs"):
                validate_counts(p, observed(p, **changes), stage="final")
        with self.assertRaisesRegex(ValueError, "active"):
            validate_counts(p, observed(p, ("0x0", "1x0", "3x3")), stage="final")
        with self.assertRaisesRegex(ValueError, "exactly B"):
            validate_counts(p, observed(p, ("0x0", "1x0")), stage="final")

    def test_native_permutation_preserves_edge_order_with_strict_new_binding(self):
        points = ((0, 0), (1, 0), (2, 0), (3, 0), (3, 1))
        p, reverse = context(points), context(points[::-1])
        self.assertEqual(p.design.edge_ids, reverse.design.edge_ids)
        self.assertEqual(p.active_endpoint_ids, reverse.active_endpoint_ids)
        self.assertNotEqual(p.identity, reverse.identity)
        with self.assertRaises(ValueError):
            validate_counts(reverse, observed(p), stage="final")


if __name__ == "__main__":
    unittest.main()
