"""Negative admission tests using a local image and substitute opaque files for later roles."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from fixture_inputs import HERE, ROOT
from virtualst.baselines.atlas_state_krr import fit_state_krr, state_krr_image
from virtualst.data.atlas_roles import FileRef, Frozen, source_mount


here, root = HERE, ROOT
st = json.loads((root / "DATA_MANIFEST.json").read_text())["datasets"]["STNet"]
images = root / st["kaiko_embeddings_dir"]
source = FileRef("source-he","STNet","he",images,"BC23209_C1.npz")
query = FileRef("query-he","Meylan","he",images,"BC23268_C1.npz")
checks = []
def denied(label, fn):
    try:
        fn()
    except (ValueError, RuntimeError, PermissionError, AttributeError):
        checks.append(label)
        return
    raise AssertionError(label)
def fit_source(mount):
    with mount.open("source-he") as f, np.load(f) as z:
        x = torch.from_numpy(z["embeddings"][:48,:12]).double()
    target = x[:,:3].softmax(1)  # H&E-derived proxy checks deterministic parameter ancestry only.
    fit = fit_state_krr(x,target,x.new_ones(len(x)),x[:16],.25,.01)
    return b"".join(i.numpy().tobytes() for i in (fit[0],fit[2],fit[3])),fit


torch.set_num_threads(2)
with TemporaryDirectory(dir=here) as tmp:
    tmp = Path(tmp)
    (tmp/"meta").write_bytes(b"fixture, known ID")
    (tmp/"truth").write_bytes(b"stage only")
    denied("three-organ coverage",lambda:source_mount([source]))
    mount = source_mount([source],require_three_organs=False)
    denied("strict renal request",lambda:mount.open("renal"))
    denied("duplicate physical resource",lambda:source_mount([source,FileRef("different-key","STNet","he",images,source.relative)],require_three_organs=False))
    denied("wrong strict origin before missing path",lambda:source_mount([FileRef("renal","GSE159115","sc-counts",tmp,"absent")],require_three_organs=False))
    denied("traversal",lambda:source_mount([FileRef("escape","STNet","he",images,"../R0_frozen_kaiko_v1/BC23209_C1.npz")],require_three_organs=False))
    s,fit = fit_source(mount)  # Stage-2 file does not exist.
    (tmp/"bank").write_bytes(b"changed excluded fixture")
    s2,fit2 = fit_source(mount)
    assert s == s2
    rows,genes = list(range(15)),["s1","s2","s3"]
    fr = Frozen(s,mount,[query],rows,genes)
    denied("replace public frozen state",lambda:setattr(fr,"source_state",b"replacement"))
    denied("source/query file collision",lambda:Frozen(s,mount,[FileRef("dup","Meylan","he",images,source.relative)],rows,genes))
    with fr.query.open("query-he") as f,np.load(f) as z:
        h = torch.from_numpy(z["embeddings"][:15,:12]).double()
    p = state_krr_image(fit,h).numpy()
    assert np.array_equal(p,state_krr_image(fit2,h).numpy())
    maps = {a:(rows,genes,p.copy()) for a in ("candidate","atlas-krr")}
    refs = [FileRef("renal","GSE159115","cleared-ccRCC-counts",tmp,"bank",("mock-sc",)),
            FileRef("anno","GSE159115","cleared-ccRCC-annotations",tmp,"meta",("mock-sc",))]
    truth = [FileRef("truth","Meylan","scorer-st",tmp,"truth")]
    denied("renal before strict seal",lambda:fr.guide(refs,["mock-sc"],["mock-target"]))
    denied("truth before both seals",lambda:fr.scorer(truth))
    denied("missing strict KRR",lambda:fr.seal_strict({"candidate":maps["candidate"]}))
    denied("reordered prediction IDs",lambda:fr.seal_strict({**maps,"atlas-krr":(rows[::-1],genes,p)}))
    fr.seal_strict(maps)
    saved = fr.strict["candidate"][1]
    maps["candidate"][2][0] = 0
    assert fr.strict["candidate"][1] == saved
    denied("re-seal strict",lambda:fr.seal_strict(maps))
    denied("truth between seals",lambda:fr.scorer(truth))
    denied("canonical atlas-target overlap",lambda:fr.guide(refs,["mock-sc"],["mock-sc"]))
    denied("uncleared reference donor",lambda:fr.guide(refs,["other"],["mock-target"]))
    denied("eligible reference with source file alias",lambda:fr.guide([FileRef("renal","GSE159115","cleared-ccRCC-counts",images,source.relative,("mock-sc",)),refs[1]],["mock-sc"],["mock-target"]))
    bank = fr.guide(refs,["mock-sc"],["mock-target"])
    with bank.open("renal") as f:
        assert f.read() == b"changed excluded fixture"
    denied("target truth from guided role",lambda:bank.open("truth"))
    fr.seal_guided(maps)
    denied("scorer file aliased to source",lambda:fr.scorer([FileRef("truth","Meylan","scorer-st",images,source.relative)]))
    with fr.scorer(truth).open("truth") as f:
        assert f.read() == b"stage only"
    assert fr.source_state == s
result = dict(negative_admissions_rejected=checks, tests=len(checks), unchanged_state_and_predictions=True,
              fixture="Real STNet H&E, simulated canonical donors, roles and stage-two/truth resources")
(here/"guard_receipt.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result))
