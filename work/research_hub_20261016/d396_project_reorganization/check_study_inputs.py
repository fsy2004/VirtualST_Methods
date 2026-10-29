"""AUTHORED UNEXECUTED invented input contract; include in root frozen check.

run_checks accepts an exclusive new fixture directory. It never reads real
sources/weights/prefixes. No imports of the scientific package until invocation.
"""
from pathlib import Path
from dataclasses import replace
import gzip
import hashlib
import json


def run_checks(directory):
    from virtualst.native_image_learning.study_inputs import (
        CaseInputPlan, SourcePin, CountReadAuthorization, read_native_counts,
        read_native_geometry, OBSERVATION, StudyInputs, F_CASES, H_CASES)
    from virtualst.native_image_learning.study_identity import StudySourceIdentity
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=False)
    ids = tuple(f"{x}x{y}" for y in range(3) for x in range(4))
    selection = "x\ty\tpixel_x\tpixel_y\n" + "".join(
        f"{x}\t{y}\t{x * 100 + 50}\t{y * 100 + 70}\n" for y in range(3) for x in range(4))
    count_text = "\tg1\tg0\n" + "".join(f"{ident}\t{index}\t0\n" for index, ident in enumerate(ids[:-1]))
    def pin(name, raw):
        (root / name).write_bytes(raw)
        return SourcePin(name, len(raw), hashlib.sha256(raw).hexdigest())
    selected = pin("selection.tsv", selection.encode())
    counted = pin("counts.tsv.gz", gzip.compress(count_text.encode(), mtime=0))
    plan = CaseInputPlan(str(root), "A1", "group-A", "invented", selected, counted, ids, ("g0", "absent", "g1"))
    auth = CountReadAuthorization("invented-only", (("A1", plan.admission_digest),), "fitting")
    geometry = read_native_geometry(plan)
    assert geometry.native_ids == ids and geometry.coordinate_scale == 100
    assert geometry == read_native_geometry(plan)
    assert all(i < j for i, j in geometry.edges) and len(set(geometry.edges)) == len(geometry.edges)
    actual = read_native_counts(plan, auth)
    assert actual.counts.shape == (12, 3)
    assert actual.counts[1].tolist() == [0, 0, 1]
    assert actual.observed[1].tolist() == [True, False, True]
    assert actual.observed[-1].tolist() == [False, False, False]
    assert actual.counts[-1].tolist() == [0, 0, 0]
    def rejects(call):
        try:
            call()
        except (ValueError, RuntimeError):
            return
        raise AssertionError("invalid boundary accepted")
    rejects(lambda: read_native_geometry(replace(plan, native_ids=ids[::-1])))
    rejects(lambda: read_native_counts(plan, replace(auth, max_decompressed_bytes=8)))
    rejects(lambda: read_native_counts(replace(plan, case_id="E1"), auth))
    bad = pin("fraction.tsv.gz", gzip.compress(b"\tg0\n0x0\t1.5\n", mtime=0))
    bad_plan = replace(plan, counts=bad)
    bad_auth = replace(auth, admission_digests=(("A1", bad_plan.admission_digest),))
    rejects(lambda: read_native_counts(bad_plan, bad_auth))
    identity = StudySourceIdentity("invented-source", "invented-admission", ("mpp_UNKNOWN",), OBSERVATION)
    assert set(identity.function_identity()) == {"source_id", "input_admission_id", "calibration_flags", "observation_contract"}
    assert identity.native_identity()["observation_contract"] == OBSERVATION.to_dict()
    plans = {case: replace(plan, case_id=case) for case in F_CASES + H_CASES}
    fa = replace(auth, admission_digests=tuple((c, p.admission_digest) for c, p in plans.items() if c in F_CASES))
    ha = replace(auth, phase="sealed_truth", admission_digests=tuple((c, p.admission_digest) for c, p in plans.items() if c in H_CASES))
    def blocked(_):
        raise ValueError("unsealed")
    inputs = StudyInputs(plans=plans, fitting_authorization=fa, truth_authorization=ha,
        evidence_loader=blocked, tail_loader=lambda: (None, None), seal_verifier=blocked)
    rejects(lambda: inputs.supervision("E1"))
    rejects(lambda: inputs.release_truth_once({}))
    assert inputs.attempt_receipts == ()
    inputs._seal_verifier = lambda _: None  # invented successful independent verifier
    truth = inputs.release_truth_once({"status": "INVENTED_VERIFIED"})
    assert tuple(truth) == H_CASES
    rejects(lambda: inputs.release_truth_once({}))
    return {"status": "INVENTED_INPUT_BOUNDARY_PASS", "scientific_efficacy": "NOT_TESTED",
            "real_payload_reads": 0, "checks": ["exact_ids", "observed_zero_missing", "8NN_full_scene",
            "nominal_scale", "caps", "integer_tokens", "F_only", "seal_first", "truth_once", "family_identity"]}
