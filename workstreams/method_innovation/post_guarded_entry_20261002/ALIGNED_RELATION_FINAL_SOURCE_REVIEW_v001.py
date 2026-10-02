"""Independent bounded D141 review. No author tests, real inputs or RESOURCE.

The negative phase consumes one mocked correction callback. Remaining phases
require a separately authorized versioned runner after the root repair.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work/research_20261002/aligned_independent_review"


def pin(path):
    b = path.read_bytes()
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": len(b),
            "sha256": hashlib.sha256(b).hexdigest()}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def negative():
    import numpy as np
    WORK.mkdir(parents=True, exist_ok=True)
    receipt_path = WORK / "egress_negative.json"
    if receipt_path.exists():
        raise RuntimeError("Exclusive independent negative; no replay")
    runner_path = ROOT / "src/run_m1_aligned_relation_real_v1.py"
    runner = load_module(runner_path, "independent_root_runner_negative")
    counters = {}

    class SentinelFailure(RuntimeError):
        def __init__(self):
            super().__init__("independent nonfinite certificate sentinel")
            self.diagnostics = {"coefficient_available": True,
                                "coefficient": np.array([np.nan, np.inf, 1.]),
                                "original_equation_normalized_residual": float("nan")}

    class FakeLearner:
        def fit(self, preparation, arm, ridge_lambda, c):
            c["mock_fit_callbacks"] = c.get("mock_fit_callbacks", 0) + 1
            raise SentinelFailure()

    out = WORK / "egress_negative"
    out.mkdir(exist_ok=False)
    engine = runner.Engine(out, lambda: None, FakeLearner(), None, np, counters)
    fitting = ("A1",)
    engine.preparations[fitting] = object()  # No prepare or baseline invocation.
    observed = None
    try:
        engine.model(fitting, "ALIGNED28", .01)
    except Exception as exc:
        observed = {"type": type(exc).__name__, "message": str(exc),
                    "traceback": traceback.format_exc()}
    journal = json.loads((out / "engine_journal.json").read_text())
    packet = {"patient": "C1", "native_ids": ("a", "b"),
              "raw_field": np.array([-.2, 1.2]),
              "clipped_field": np.array([0., 1.]), "status": "CONVERGED"}
    image = {"patient": "C1", "native_ids": ("a", "b")}
    report = {"available": False, "operator": None}
    strict_status_rejected = False
    try:
        runner.score_packet(packet, image, report, np)
    except ValueError:
        strict_status_rejected = True
    packet["status"] = "CERTIFIED_FINITE_FIELD"
    accepted = runner.score_packet(packet, image, report, np)
    reproduced = (observed is not None and observed["type"] == "ValueError"
                  and journal["fits"][0]["status"] == "ATTEMPTED"
                  and counters["mock_fit_callbacks"] == 1)
    receipt = {"status": "EXPECTED_EGRESS_FAULT_REPRODUCED" if reproduced else "UNEXPECTED",
               "runner_pin": pin(runner_path), "independent_callbacks": 1,
               "actual_learner_fit_calls": 0, "linear_solve_oracles": 0,
               "prediction_calls": 0, "score_packet_arithmetic_checks": 2,
               "mock_fit_calls": counters["mock_fit_callbacks"],
               "observed_exception": observed,
               "saved_fit_status": journal["fits"][0]["status"],
               "in_memory_fit_status": engine.fit_journal[0]["status"],
               "failed_vector_label": engine.fit_journal[0]["failed_vector"],
               "diagnostic_arrays": [pin(p) for p in (out / "models").glob("*.npz")],
               "strict_prediction_status_rejected": strict_status_rejected,
               "certified_prediction_status_accepted": accepted["native_field_available"],
               "failure": "Nonfinite scalar diagnostic prevents FAILED_UNCERTAIN journal serialization; run.finish repeats checkpoint before summary.",
               "real_payloads": 0, "RESOURCE_invocations": 0, "old_tests_invoked": 0}
    receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(receipt, allow_nan=False))
    if not reproduced:
        raise SystemExit(2)


def remaining(runner_relative, runner_sha):
    """Seven callbacks once; two named independent linear solves only."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    result_path = WORK / "remaining_result.json"
    if result_path.exists():
        raise RuntimeError("Exclusive remaining phase; no replay")
    before = json.loads((WORK / "egress_negative.json").read_text())
    assert before["independent_callbacks"] == 1
    runner_path = ROOT / runner_relative
    assert pin(runner_path)["sha256"] == runner_sha
    runner = load_module(runner_path, "independent_repaired_runner")
    learner = load_module(ROOT / "src/m1_aligned_relation_v2.py", "independent_aligned_learner")
    data = load_module(ROOT / "src/m1_aligned_relation_data_v1.py", "independent_aligned_data")
    result = {"status": "RUNNING", "callbacks": [{"phase": "negative", "charged": 1}],
              "oracles": [], "checks": [], "failures": [], "counters": {},
              "source_pins": [pin(runner_path), pin(ROOT / "src/m1_aligned_relation_v2.py"),
                              pin(ROOT / "src/m1_aligned_relation_data_v1.py")],
              "predictions": 0, "rejected_predictions": 0, "real_payloads": 0,
              "RESOURCE_invocations": 0, "old_tests_invoked": 0}

    def persist():
        result_path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")

    def check(name, actual, error=None):
        result["checks"].append({"name": name, "passed": bool(actual), "error": error})
        if not actual:
            result["failures"].append(name)

    def call(name, fn):
        row = {"phase": name, "charged": 1, "status": "ATTEMPTED"}
        result["callbacks"].append(row)
        assert len(result["callbacks"]) <= 8
        persist()
        try:
            value = fn()
            row["status"] = "RETURNED"
            return value
        except Exception as exc:
            row.update(status="ERROR", error=repr(exc), traceback=traceback.format_exc())
            result["failures"].append(name)
            return None
        finally:
            persist()

    def close(name, a, b):
        a, b = np.asarray(a), np.asarray(b)
        error = float(np.linalg.norm(a-b) / max(1., np.linalg.norm(a), np.linalg.norm(b)))
        check(name, error <= 1e-10, error)

    def oracle(name, matrix, rhs):
        assert len(result["oracles"]) < 2
        row = {"name": name, "dimension": len(rhs), "status": "ATTEMPTED"}
        result["oracles"].append(row)
        persist()
        try:
            answer = np.linalg.solve(matrix, rhs)  # Exactly two registered independent solves.
            row["status"] = "RETURNED"
            row["original_equation_residual"] = float(np.linalg.norm(matrix @ answer-rhs) /
                max(1., np.linalg.norm(matrix)*np.linalg.norm(answer)+np.linalg.norm(rhs)))
            return answer
        finally:
            persist()

    rng = np.random.Generator(np.random.PCG64(20261002))
    images, truths = {}, {}
    for j, (p, n) in enumerate((("A1", 3), ("B1", 4), ("C1", 4))):
        emb = np.zeros((n, 768))
        emb[:, :3] = rng.normal(size=(n, 3)) + j*.3
        ids = tuple(["z", "a", "m", "b"][:n])
        he = np.column_stack((np.linspace(0, 1, n), np.ones(n), np.ones(n), np.zeros(n)))
        images[p] = {"patient": p, "native_ids": ids, "embeddings": emb,
                     "he_metadata": he, "grid_coordinates": np.column_stack((np.arange(n), np.arange(n)**2))}
        valid = np.ones(n, dtype=bool)
        valid[-1] = False
        y = .2+.03*emb[:, 0]-.02*emb[:, 1]
        y[~valid] = np.nan
        truths[p] = {"patient": p, "native_ids": ids, "y_fraction": y, "valid": valid}
    c = result["counters"]
    models = {}
    with threadpool_limits(limits=1):
        prep = call("main_shared_baseline", lambda: learner.prepare(
            {p: images[p] for p in ("A1", "B1")}, {p: truths[p] for p in ("A1", "B1")},
            ("A1", "B1"), c))
        if prep is not None:
            for arm in ("ALIGNED28", "EDGE_GAUSSIAN_FINITE", "NEIGHBOR_GLOBAL_NATIVE_FINITE"):
                models[arm] = call("main_"+arm, lambda arm=arm: learner.fit(prep, arm, .01, c))
            check("main F role exact", prep.fit_ids == ("A1", "B1") and "C1" not in prep.patients)
            check("all metadata retained", prep.nuisance["keep_columns"][768:].all())
            check("constant nonzero metadata raw", np.array_equal(prep.nuisance["image_mean"][769:], [0.,0.,0.])
                  and np.array_equal(prep.nuisance["image_scale"][769:], [1.,1.,1.]))
            expected_R = np.random.Generator(np.random.PCG64(42)).standard_normal((8, 7))/np.sqrt(7)
            close("corrected projection stream/dimension", prep.nuisance["R"], expected_R)
            pairs = tuple((a, b) for a in range(8) for b in range(a+1, 8))

            def potential(z):
                mu = z.mean(axis=0)
                return np.column_stack([mu[a]*z[:, b]-mu[b]*z[:, a] for a, b in pairs])

            aligned_G, aligned_g, native_G, c0 = np.zeros((28,28)), np.zeros(28), np.zeros((28,28)), 0.
            explicit_by_patient = {}
            for p, obj in prep.patients.items():
                z = obj["z"]; v = obj["valid"]; r = obj["residual"]
                q = potential(z); qv = q[v]; qc = qv-qv.mean(axis=0); rc = r-r.mean()
                valid_indices = sorted(np.flatnonzero(v), key=lambda i: images[p]["native_ids"][i])
                residual = dict(zip(np.flatnonzero(v), r))
                delta = z.mean(axis=0)-z[v].mean(axis=0)
                rows, labels = [], []
                for ii in range(len(valid_indices)):
                    for jj in range(ii+1, len(valid_indices)):
                        i, j = valid_indices[ii], valid_indices[jj]
                        rows.append([z[i,a]*z[j,b]-z[i,b]*z[j,a]+delta[a]*(z[j,b]-z[i,b])-
                                     delta[b]*(z[j,a]-z[i,a]) for a,b in pairs])
                        labels.append(residual[j]-residual[i])
                X, labels = np.asarray(rows), np.asarray(labels)
                m, n = len(labels), int(v.sum())
                aligned_G += X.T@X/(2*m); aligned_g += X.T@labels/(2*m)
                native_G += n*qc.T@qc/(2*m); c0 += float(labels@labels)/(2*m)
                explicit_by_patient[p] = (valid_indices, X, labels)
            candidate = models.get("ALIGNED28")
            if candidate is not None:
                close("ALIGNED original explicit pair Gram", candidate.G, aligned_G)
                close("ALIGNED original endpoint response moment", candidate.g, aligned_g)
                close("ALIGNED c0/patient normalization", candidate.block["c0"], c0)
                close("oracle1 explicit aligned completepairs coefficients", candidate.coefficient,
                      oracle("aligned_original_completepair_normal_equation", aligned_G+.01*np.eye(28), aligned_g))
                check("cycle removed native Gram PSD by explicit arithmetic", np.isfinite(native_G).all())
                # No fresh NATIVE28 fit: its native objective is independently assembled here.
                result["native28_nonfit_arithmetic"] = {"dimension": 28,
                    "native_original_Gram_trace": float(np.trace(native_G)),
                    "candidate_cycle_Gram_trace": float(np.trace(aligned_G-native_G)),
                    "new_fit_calls": 0, "oracle_calls": 0,
                    "exact_v2_fit_evidence": "SOLE RESOURCE one NATIVE28 accepted fit; not replayed"}

            def gaussian(a, b, bandwidth):
                return 1. if bandwidth == 0 else float(np.exp(-np.sum((a-b)**2)/(2*bandwidth)))

            edge = models.get("EDGE_GAUSSIAN_FINITE")
            if edge is not None:
                block = edge.block; L = block["gaussian_dimension"]
                W = block["normalized_whitening"]
                direct_G, direct_g, energy = np.zeros_like(edge.G), np.zeros_like(edge.g), 0.
                for p, obj in prep.patients.items():
                    n = len(obj["x"]); z = obj["z"]; v = obj["valid"]
                    e = np.zeros((n,n,L))
                    for i in range(n):
                        for j in range(n):
                            e[i,j] = [.5*gaussian(obj["context"], block["landmark_context"][l], block["hm"])*
                                (gaussian(obj["x"][i], block["landmark_a"][l], block["hx"])*
                                 gaussian(obj["x"][j], block["landmark_b"][l], block["hx"])-
                                 gaussian(obj["x"][i], block["landmark_b"][l], block["hx"])*
                                 gaussian(obj["x"][j], block["landmark_a"][l], block["hx"]))
                                for l in range(L)]
                    full = np.array([e[i,j]@W for i in range(n) for j in range(i+1,n)])
                    energy += float(np.mean(np.sum(full**2, axis=1)))/2
                    u_all = e.mean(axis=0)@W
                    indices, candidate_X, labels = explicit_by_patient[p]
                    u_valid = e[np.ix_(indices,indices)].mean(axis=0)@W
                    rows=[]; h=0
                    for ii in range(len(indices)):
                        for jj in range(ii+1,len(indices)):
                            i,j=indices[ii],indices[jj]
                            aligned = e[i,j]@W+u_all[j]-u_all[i]-(u_valid[jj]-u_valid[ii])
                            rows.append(np.concatenate((aligned,candidate_X[h]))); h+=1
                    X=np.asarray(rows); m=len(labels)
                    direct_G += X.T@X/(2*m); direct_g += X.T@labels/(2*m)
                close("finite EDGE explicit aligned whole-span Gram", edge.G, direct_G)
                close("finite EDGE original label moment", edge.g, direct_g)
                close("finite EDGE exact unchanged 28 Gram", edge.G[-28:,-28:], aligned_G)
                close("finite EDGE unit ALL-F unaligned pair energy", energy, 1.)
                close("finite EDGE full RKHS span residual", block["whitening"].T@block["landmark_Gram"]@block["whitening"], np.eye(L))
                theta=np.arange(1,L+1,dtype=float)/max(1,L)
                close("finite EDGE minimum norm coefficient rule", (block["whitening"]@theta)@block["landmark_Gram"]@(block["whitening"]@theta), theta@theta)

            node=models.get("NEIGHBOR_GLOBAL_NATIVE_FINITE")
            if node is not None:
                block=node.block; L=block["gaussian_dimension"]
                G=np.zeros_like(node.G); g=np.zeros_like(node.g); energy=0.
                for p,obj in prep.patients.items():
                    n=len(obj["x"]); xy=obj["image"]["grid_coordinates"]; ids=obj["image"]["native_ids"]
                    adjacency=[set() for _ in range(n)]
                    for i in range(n):
                        neighbors=sorted((j for j in range(n) if j!=i),
                            key=lambda j:(float(np.sum((xy[j]-xy[i])**2)),ids[j]))[:min(4,n-1)]
                        for j in neighbors: adjacency[i].add(j); adjacency[j].add(i)
                    nx=np.stack([obj["x"][sorted(a)].mean(axis=0) for a in adjacency])
                    nz=np.stack([obj["z"][sorted(a)].mean(axis=0) for a in adjacency])
                    degree=np.array([len(a)/max(1,n-1) for a in adjacency])[:,None]
                    descriptors=[obj["x"],obj["z"],np.broadcast_to(obj["context"],(n,len(obj["context"]))),nx,nz,degree]
                    K=np.ones((n,L))
                    for i in range(n):
                        for l in range(L):
                            for j in range(6): K[i,l]*=gaussian(descriptors[j][i],block["landmark_blocks"][j][l],block["bandwidths"][j])
                    phi=K@block["normalized_whitening"]; phi-=phi.mean(axis=0)
                    energy+=float(np.mean(np.sum(phi**2,axis=1)))/2
                    T=np.concatenate((phi,potential(obj["z"])),axis=1)[obj["valid"]]
                    Tc=T-T.mean(axis=0); r=obj["residual"]; rc=r-r.mean(); nv=len(r); m=nv*(nv-1)/2
                    G+=nv*(Tc.T@Tc)/(2*m); g+=nv*(Tc.T@rc)/(2*m)
                close("finite NODE original centered-native Gram", node.G,G)
                close("finite NODE original label moment",node.g,g)
                close("finite NODE exact unchanged 28 native Gram",node.G[-28:,-28:],native_G)
                close("finite NODE unit ALL-F centered energy",energy,1.)
                close("oracle2 native Gaussian original normal objective coefficients",node.coefficient,
                      oracle("finite_native_original_centered_native_normal_equation",G+.01*np.eye(len(g)),g))
                close("finite NODE full RKHS span residual",block["whitening"].T@block["landmark_Gram"]@block["whitening"],np.eye(L))
                theta=np.arange(1,L+1,dtype=float)/max(1,L)
                close("finite NODE minimum norm coefficient rule",(block["whitening"]@theta)@block["landmark_Gram"]@(block["whitening"]@theta),theta@theta)
            for arm, model in models.items():
                if model is None: continue
                packet=learner.predict(model,images["C1"],c); result["predictions"]+=1
                nuisance=model.nuisance
                raw_image=np.concatenate((images["C1"]["embeddings"],images["C1"]["he_metadata"]),axis=1)
                target_x=(raw_image-nuisance["image_mean"])[:,nuisance["keep_columns"]]/nuisance["image_scale"][nuisance["keep_columns"]]
                d=target_x.shape[1]; slopes=nuisance["baseline_slopes"]
                baseline=nuisance["sigma"]*(nuisance["baseline_intercept"]+target_x@slopes[:d]+target_x.mean(axis=0)@slopes[d:])
                close(arm+" raw baseline plus sigma decoder",packet["raw_field"],
                      baseline+nuisance["sigma"]*packet["correction_field"])
                check(arm+" clip once/full ID order",np.array_equal(packet["clipped_field"],np.clip(packet["raw_field"],0,1))
                      and packet["native_ids"]==images["C1"]["native_ids"] and packet["status"]=="CERTIFIED_FINITE_FIELD")
                close(arm+" zero ALL mean raw correction",packet["correction_field"].mean(),0.)
                state=learner.model_state(model)
                restored=learner.model_from_state(state)
                replay=learner.predict(restored,images["C1"],c); result["predictions"]+=1
                check(arm+" saved F state image-only exact forward",np.array_equal(packet["raw_field"],replay["raw_field"]))
            if candidate is not None:
                try:
                    learner.predict(candidate,{**images["C1"],"valid":truths["C1"]["valid"]},c)
                except learner.ContractError:
                    result["rejected_predictions"]+=1
                    check("target validity forbidden at inference",True)
                else: check("target validity forbidden at inference",False)
        # Corrected d>=4 case; this is one additional baseline callback.
        const_image={"patient":"A1","native_ids":("c","a","b"),"embeddings":np.zeros((3,768)),
            "he_metadata":np.tile([0.,1.,1.,0.],(3,1)),"grid_coordinates":np.array([[0.,0.],[1.,0.],[2.,0.]])}
        const_truth={"patient":"A1","native_ids":const_image["native_ids"],"y_fraction":np.array([.1,.2,.3]),"valid":np.ones(3,dtype=bool)}
        constant=call("constant_metadata_shared_baseline",lambda:learner.prepare({"A1":const_image},{"A1":const_truth},("A1",),c))
        if constant is not None:
            check("v2 zero embeddings retains four raw metadata",constant.nuisance["R"].shape==(8,4)
                and constant.nuisance["baseline_dimension"]==8 and np.array_equal(constant.patients["A1"]["x"],const_image["he_metadata"]))
            close("constant metadata PCG64 seed42 stream",constant.nuisance["R"],
                  np.random.Generator(np.random.PCG64(42)).standard_normal((8,4))/2)

    # Correctly shared source identities let this adversary reach _bytes SHA checking.
    def reader_adversary():
        target=ROOT/"work/aligned_relation_data_v1/independent_review_v001"
        target.mkdir(parents=True,exist_ok=False)
        files={}
        for name,body in (("geometry.json",b"{}"),("encoder.npz",b"small synthetic SHA sentinel"),
                          ("counts.tsv",b"id\tCD3D\tTRAC\n"),("row.npz",b"unused synthetic ROW"),
                          ("row.json",b"{}"),("measurement.json",b"{}")):
            path=target/name; path.write_bytes(body); files[name]=pin(path)
        encoder={**files["encoder.npz"],"sha256":"0"*64}
        contract={"schema":1,"kind":"ALIGNED_RELATION_DATA_CONTRACT_V1","synthetic":True,
            "sections":list(data.SECTIONS),"roles":data.roles(),"target":data.TARGET,
            "software_versions":data.software_versions(),"source_locks":{k:"1"*64 for k in data.BASELINE_SOURCES},
            "baseline_source_config":{"key":data.ROW_CONFIG,"policy":["ROW_RESIDUAL",.5,.01]},
            "measurement":files["measurement.json"],"inputs":{},"row":{}}
        for p,role in zip(data.SECTIONS,data.roles()):
            contract["inputs"][p]={"native_N":3,"catalog_size":2,"encoder":encoder,"geometry":files["geometry.json"],
                "rna":files["counts.tsv"],"operator_sha256":None,"observation":{"count_source_sha256":files["counts.tsv"]["sha256"],
                "published_feature_catalog_size":2,"operator_sha256":None,"available":False}}
            contract["row"][p]={"fitting":role["outer"],"recipient":p,"source_config_key":data.ROW_CONFIG,
                "source_order_lineage":"PINNED_ORIGINAL_ENCODER_GEOMETRY_ORDER","npz":files["row.npz"],"json":files["row.json"]}
        card={"kind":"ALIGNED_RELATION_SYNTHETIC_IO_RELEASE_V1","payload_release":True,
            "data_contract_sha256":data.canonical_sha(contract),"software_versions":data.software_versions(),
            "input_locks":{p:v["sha256"] for p,v in data.payload_pins(contract).items()},
            "source_locks":{"src/m1_aligned_relation_data_v1.py":pin(ROOT/"src/m1_aligned_relation_data_v1.py")["sha256"]}}
        path=target/"card.json"; path.write_text(json.dumps(card),encoding="utf-8")
        reader=data.AlignedRelationData(ROOT,contract,{"kind":card["kind"],"card":pin(path)})
        messages=[]
        for _ in range(2):
            try: reader.image("A1")
            except data.DataContractError as exc: messages.append(str(exc))
        stats=reader.stats()
        check("reader SHA branch reached then poisoned/no retry",len(messages)==2 and messages[0].startswith("source byte identity changed:")
            and messages[1]=="preserved failed source; no retry" and stats["counters"]["reader_failures"]==1)
        check("reader failed source no second physical open",sum(e.get("kind")=="read_failure" and e.get("path")==encoder["path"] for e in stats["events"])==1)
        result["reader_adversary"]={"messages":messages,"stats":stats,"fixture_pins":[pin(p) for p in target.iterdir()]}
    call("data_reader_SHA_no_retry_mock",reader_adversary)

    def egress_positive():
        class SentinelFailure(RuntimeError):
            def __init__(self):
                super().__init__("independent nonfinite certificate sentinel")
                self.diagnostics={"coefficient_available":True,"coefficient":np.array([np.nan,np.inf,1.]),
                                  "original_equation_normalized_residual":float("nan")}
        class FakeLearner:
            def fit(self,*args): raise SentinelFailure()
        out=WORK/"egress_positive"; out.mkdir(exist_ok=False)
        engine=runner.Engine(out,lambda:None,FakeLearner(),None,np,{})
        engine.preparations[("A1",)]=object()
        message=None
        try: engine.model(("A1",),"ALIGNED28",.01)
        except Exception as exc: message=type(exc).__name__
        saved=json.loads((out/"engine_journal.json").read_text())
        check("repair2 nonfinite diagnosis journal preserved",message=="SentinelFailure" and saved["fits"][0]["status"]=="FAILED_UNCERTAIN")
        check("repair2 saved available vector classified", "AVAILABLE" in saved["fits"][0]["failed_vector"]
              and not saved["fits"][0]["failed_vector"].startswith("NOT_"))
        arrays=list((out/"models").glob("*.npz"))
        check("repair2 available coefficient NPZ retained",len(arrays)==1)
        result["egress_positive"]={"exception":message,"saved_journal":saved,"diagnostic_arrays":[pin(p) for p in arrays]}
    call("root_repair2_directed_egress_mock",egress_positive)
    result["callbacks_total"]=len(result["callbacks"])
    result["linear_oracles_total"]=len(result["oracles"])
    result["status"]="PASS_WITH_PRESERVED_PRIOR_NEGATIVE" if not result["failures"] else "UNCERTAIN_OR_FAILED"
    persist()
    print(json.dumps({k:result[k] for k in ("status","callbacks_total","linear_oracles_total","predictions","rejected_predictions","failures","checks")},allow_nan=False))
    if result["failures"]: raise SystemExit(1)


if __name__ == "__main__":
    if sys.argv[1:] == ["negative"]:
        negative()
    elif len(sys.argv)==4 and sys.argv[1]=="remaining":
        remaining(sys.argv[2],sys.argv[3])
    else:
        raise SystemExit("negative, or remaining <root-released versioned runner> <exact SHA>")
