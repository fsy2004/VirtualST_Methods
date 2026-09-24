"""One registered artificial check of a source-reviewed, hash-pinned function.

No UTOPIA pipeline install, training, data loading or author-code modification.
The original module remains an ignored cache and is not redistributed here.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import time


def main():
    started = time.perf_counter()
    cpu = time.process_time()
    root = Path(__file__).resolve().parents[2]
    target = root / "experiments/N3_UTOPIA_CORRESPONDENCE/fixture_result.json"
    if target.exists():
        raise FileExistsError("The registered fixture result already exists.")
    cfg = json.loads((target.parent / "registration.json").read_text(encoding="utf-8"))
    source = root / "work/b02_benchmarks/UTOPIA_conformal_1649fbd.py"
    body = source.read_bytes()
    git_blob = hashlib.sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest()
    assert git_blob == "e80921b73ff32553f140efd611ce0659db383f4c"
    spec = importlib.util.spec_from_file_location("utopia_pinned_conformal", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    np = module.np
    f = cfg["fixture"]
    adjusted = module.get_adj_pvals(
        calib_yhats=np.full(f["n_calibration"], f["all_predictions"]),
        calib_ys=np.full(f["n_calibration"], f["all_labels"]),
        test_yhats=np.full(f["n_test"], f["all_predictions"]),
        calib_he_cls=np.zeros(f["n_calibration"], dtype=int),
        test_he_cls=np.zeros(f["n_test"], dtype=int),
        null_number=f["null_threshold"],
        calib_he_clusters=range(1),
    )
    expected = 1 / (f["n_calibration"] + 1)
    rejected = int(np.sum(adjusted <= f["bh_level"]))
    assert np.allclose(adjusted, expected, rtol=0, atol=1e-15)
    assert rejected == f["n_test"]
    elapsed_cpu = time.process_time() - cpu
    assert elapsed_cpu <= cfg["limits"]["artificial_cpu_seconds"]
    result = {
        "status": "completed_counterexample_reproduced",
        "executed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_path": str(source.relative_to(root)),
        "source_sha256": hashlib.sha256(body).hexdigest(),
        "source_git_blob_sha1": git_blob,
        "current_verified_commit": "1649fbd3f480ef7c5a09eb09ab10e247be104a0c",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "registration_sha256": hashlib.sha256((target.parent / "registration.json").read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "function": "get_adj_pvals",
        "original_function_calls": 1,
        "original_defaults_retained": ["correct_batch_effect=True", "correct_batch_effect_magnitude=medium", "verbose=False", "min_calib_pts=None"],
        "fixture": f,
        "adjusted_pvalues": adjusted.tolist(),
        "expected_exact_fraction": "1/1001",
        "rejected_true_nulls": rejected,
        "fdp": rejected / max(1, rejected),
        "cpu_seconds": elapsed_cpu,
        "wall_seconds": time.perf_counter() - started,
        "scope": "Artificial isolated original-function execution; not full pipeline or patient evidence. All-null degenerate exchangeable construction defeats both marginal-null and conditional-null validity. Inclusive ties would fix this fixture only; no repaired full pipeline theorem is asserted.",
    }
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["status", "adjusted_pvalues", "fdp", "cpu_seconds", "wall_seconds"]}))


if __name__ == "__main__":
    main()
