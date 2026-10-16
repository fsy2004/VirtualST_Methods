"""Only invented helper checks; never execute main() or open the actual output."""
from collections import defaultdict
import gzip
from hashlib import sha256
import importlib.util
from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SCRIPT = Path(__file__).resolve().parent.parent / "verify_joint_actual_v001.py"
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("independent_joint_verifier_helpers", SCRIPT)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)
WORK = Path(__file__).resolve().parent


def metadata(points):
    ids = tuple(f"{x}x{y}" for x, y in points)
    position = dict(zip(ids, points))
    edges = tuple((a, b) for a, b in combinations(sorted(ids), 2)
                  if sum(abs(x-y) for x, y in zip(position[a], position[b])) == 1)
    active = sorted({v for e in edges for v in e}); budget = min(4, len(active))
    rows = [tuple(e for e in edges if set(e) <= set(s)) for s in combinations(active, budget)]
    rows = [r for r in rows if r]
    return dict(support_ids=ids, native_grid_xy=points, edge_ids=edges,
                endpoint_budget=budget, n_states=len(rows), n_variables=sum(map(len, rows)))


class IndependentHelperChecks(unittest.TestCase):
    def temporary(self):
        directory = tempfile.TemporaryDirectory(prefix="invented_only_", dir=WORK)
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def test_completion_gate_rejects_absent_nonzero_and_unfinished_before_numeric_access(self):
        root = self.temporary()
        with patch.object(verifier, "numeric_archive", side_effect=AssertionError("numeric file before gate")):
            with self.assertRaises(ValueError):
                verifier.completion_gate(root)
            process = root/verifier.PROCESS_PATH; process.parent.mkdir(parents=True)
            process.write_text(json.dumps({"exit_code":1}))
            with self.assertRaisesRegex(ValueError, "terminal-success"):
                verifier.completion_gate(root)
            process.write_text(json.dumps({"exit_code":0,"outer_seconds":1.0}))
            result = root/verifier.RUN_PATH/"result.json"; result.parent.mkdir(parents=True)
            result.write_text(json.dumps({"status":"JOINT_ACTUAL_COMPLETE","scientific_evidence":False}))
            with self.assertRaisesRegex(ValueError, "exact completed"):
                verifier.completion_gate(root)
            payload = dict(status="JOINT_ACTUAL_COMPLETE", scientific_evidence=True,
                           execution_kind="actual_scientific", release_identity={"config_sha256":verifier.CONFIG_SHA})
            result.write_text(json.dumps(payload))
            self.assertEqual(verifier.completion_gate(root)[1], payload)
            # Windows PowerShell may emit its terminal receipt with UTF-8 BOM.
            process.write_text(json.dumps({"exit_code":0,"outer_seconds":1.0}),encoding="utf-8-sig")
            self.assertEqual(verifier.completion_gate(root)[1], payload)

    def test_raw_original_column_selection_never_converts_unused_text(self):
        root = self.temporary(); path = root/"invented_counts.gz"
        genes = ("CD8B","UNUSED","CD3D","CXCL10","CD3E","CXCL9","CD8A")
        content = "spot\t"+"\t".join(genes)+"\n1x0\t6\tNOT_NUMERIC\t3\t2\t4\t1\t5\n0x0\t0\tUNUSED\t0\t0\t0\t0\t0\n"
        path.write_bytes(gzip.compress(content.encode(),mtime=0))
        source = dict(header_columns=7, ordered_gene_ids_sha256=sha256(json.dumps(genes,separators=(",", ":")).encode()).hexdigest())
        result = verifier.read_six_gene_counts(path,source,("0x0","1x0"))
        np.testing.assert_array_equal(result["1x0"],[1,2,3,4,5,6])
        np.testing.assert_array_equal(result["0x0"],np.zeros(6))
        with self.assertRaisesRegex(ValueError,"Missing original"):
            verifier.read_six_gene_counts(path,source,("0x0","2x0"))
        with self.assertRaisesRegex(ValueError,"header SHA"):
            verifier.read_six_gene_counts(path,{**source,"ordered_gene_ids_sha256":"0"*64},("0x0",))

    def test_independent_native_geometry_full_tile_and_isolated_census(self):
        full = verifier.enumerate_population(metadata(tuple((x,y) for y in range(4) for x in range(4))))
        self.assertEqual((len(full["edges"]),len(full["states"]),len(full["edge_indices"])),(24,1415,2184))
        self.assertEqual(sum(len(row)**2 for row in full["edge_lists"]),3984)
        small = verifier.enumerate_population(metadata(((0,0),(1,0),(2,0),(3,3))))
        self.assertEqual((small["budget"],len(small["states"])),(3,1))
        self.assertNotIn("3x3",small["active"])
        bad = metadata(((0,0),(1,0))); bad["edge_ids"] = (("0x0","0x0"),)
        with self.assertRaisesRegex(ValueError,"edge graph"):
            verifier.enumerate_population(bad)

    def test_joint_cover_arithmetic_conservation_and_floor_rejection(self):
        pop = verifier.enumerate_population(metadata(((0,0),(1,0),(2,0),(2,1),(3,1))))
        q = pop["cover"].copy(); p = np.bincount(pop["state_indices"],weights=q)
        arrays = dict(q=q,p=p,a=q/p[pop["state_indices"]],reference_q=q.copy())
        truth = np.asarray([1.,4.,9.,16.])
        values, errors = verifier.joint_predictions(pop,arrays,truth)
        independent = [float(np.mean(truth[list(edges)])) for edges in pop["edge_lists"]]
        np.testing.assert_allclose(values,independent,atol=1e-15)
        self.assertAlmostEqual(float(p@values),float(truth.mean()),places=14)
        self.assertLess(errors["edge_mass_max_abs"],1e-15)
        damaged = {k:v.copy() for k,v in arrays.items()}; damaged["q"][0] += .01
        with self.assertRaises(ValueError):
            verifier.joint_predictions(pop,damaged,truth)

    def test_native_program_target_uses_both_original_orientations(self):
        pop = verifier.enumerate_population(metadata(((0,0),(1,0))))
        counts = {"0x0":np.asarray([1,2,3,4,5,6.]),"1x0":np.asarray([2,3,4,5,6,7.])}
        expected = (3*22+5*18)/2
        np.testing.assert_array_equal(verifier.edge_truth(pop,counts),[expected])
        with self.assertRaisesRegex(ValueError,"endpoint is missing"):
            verifier.edge_truth(pop,{"0x0":counts["0x0"]})

    def test_probability_weighted_duplicate_final_S_RB_and_own_helper(self):
        pop = verifier.enumerate_population(metadata(((0,0),(1,0),(2,0),(2,1),(3,1))))
        histories = ((0,),(0,),(1,),(2,),(3,)); p = np.asarray([1/16,3/16,1/4,1/4,1/4])
        candidates = [[s for s in pop["states"] if set(pop["edges"][e])<=set(s)] for e in range(4)]
        final = (candidates[0][0],candidates[0][1])+tuple(candidates[e][0] for e in range(1,4))
        ordinary = np.zeros((5,4))
        for h,state in enumerate(histories):ordinary[h,list(state)] = 1
        groups = defaultdict(list)
        for h,s in enumerate(final):groups[s].append(h)
        rb = np.zeros_like(ordinary)
        for indices in groups.values():rb[indices] = (p[indices]/p[indices].sum())@ordinary[indices]
        source = dict(observed_endpoint_sets=final,states_edge_indices=histories)
        helper = np.asarray([3.,-2.,5.,7.]); truth = np.asarray([1.,4.,9.,16.])
        _, molecular, assisted, _ = verifier.control_predictions(pop,source,
            dict(probabilities=p,rb_weights=rb,ordinary_weights=ordinary),helper,truth)
        self.assertAlmostEqual(float(p@molecular),float(truth.mean()),places=14)
        self.assertAlmostEqual(float(p@assisted),float(truth.mean()),places=14)
        damaged = rb.copy(); damaged[0,0] += .1
        with self.assertRaises(ValueError):
            verifier.control_predictions(pop,source,dict(probabilities=p,rb_weights=damaged,ordinary_weights=ordinary),helper,truth)

    def test_risk_bias_variance_and_zero_baseline_screen_are_finite(self):
        values = np.asarray([1.,3.]); p = np.asarray([.25,.75])
        stats = verifier.risk_statistics(values,p,2.)
        self.assertEqual(stats,dict(design_expected_mse=1.,design_bias=.5,design_variance=.75))
        risks = {c:{a:1. for a in verifier.ARMS} for c in verifier.EVAL_CASES}
        for row in risks.values():row["full_joint_molecular"] = .5
        _, screen = verifier.expansion_screen(risks)
        self.assertTrue(screen["expansion_pass"])
        for row in risks.values():row["full_joint_molecular"] = .8
        self.assertTrue(verifier.expansion_screen(risks)[1]["expansion_pass"])
        risks["E1"]["packet_molecular"] = 0
        _, screen = verifier.expansion_screen(risks)
        self.assertFalse(screen["expansion_pass"])
        self.assertIsNone(screen["contrasts"]["packet_molecular"]["sources"]["E1"]["relative_reduction"])
        json.dumps(screen,allow_nan=False)

    def test_byte_pin_and_residual_failures_are_detected(self):
        root = self.temporary(); path = root/"invented.bin"; path.write_bytes(b"invented")
        record = dict(path="invented.bin",bytes=8,sha256=sha256(b"invented").hexdigest())
        self.assertEqual(verifier.verify_pin(root,record),path)
        path.write_bytes(b"altered!")
        with self.assertRaisesRegex(ValueError,"SHA"):
            verifier.verify_pin(root,record)
        audit = verifier.Residuals(); audit.close("invented",[1.,2.],[1.,2.])
        with self.assertRaisesRegex(ValueError,"arithmetic mismatch"):
            audit.close("invented",[1.,2.],[1.,3.])


if __name__ == "__main__":unittest.main()
