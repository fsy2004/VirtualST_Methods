"""One independent literal source check, no neural model, fit, root or CG call.

Run only after the source worker's ALLSTOP receipt and exact pin acceptance.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_native_solver_v001 import HeadProblem, HeadState

torch.set_num_threads(1)
R = Path(__file__).resolve().parents[2]
A = np.array([[.6, .4, 0., 0.], [0., .2, .3, .5], [.25, 0., .75, 0.]], dtype=np.float64)
h = np.array([[.2, -.4, 1.], [1.2, .7, 1.], [-.5, .3, 1.], [.6, .9, 1.]], dtype=np.float64)
Y = np.array([[0., 3., 1.], [4., np.nan, 0.], [np.nan, np.nan, np.nan]], dtype=np.float64)
M = np.isfinite(Y)
weights = np.array([.3, .5, .2], dtype=np.float64)
alpha = np.array([.1, -.2, .4], dtype=np.float64)
W = np.array([[.1, -.1], [.05, .15], [.2, -.2]], dtype=np.float64)
eta = np.array([[.5, -.2, .1], [-.3, .2, .4]], dtype=np.float64)
state = HeadState(alpha, W, eta)
reference = HeadState(alpha*.5, W*.8, eta)
ra, rw, beta, kappa = np.array([.02, .04, .1]), .02, .03, 2.
problem = HeadProblem(h, SupportOperator.from_dense(A), Y, M, weights, kappa, beta,
                      ridge_alpha=ra, ridge_W=rw, reference=reference)
ev = problem.evaluate(state)
q = torch.tensor(state.pack(), dtype=torch.float64, requires_grad=True)
ht = torch.tensor(h); at = torch.tensor(A)
yt = torch.tensor(np.where(M, Y, 0.)); mt = torch.tensor(M); wt = torch.tensor(weights)
def ref_mu(value):
    aa, ww, ee = value[:3], value[3:9].reshape(3, 2), value[9:].reshape(2, 3)
    return at @ ((ht @ aa).exp()[:, None] * (ht @ ww).softmax(1)) @ ee.softmax(1)
mu = ref_mu(q)
observed_total = torch.where(mt, mu, torch.zeros_like(mu)).sum(1)
row = (kappa+yt.sum(1)) * torch.log(kappa+observed_total) - (yt*mu.log()).sum(1)
data = (wt*torch.where(mt.any(1), row, torch.zeros_like(row))).sum()
bb = q[9:].reshape(2, 3).softmax(1)
loss = data - beta*bb.log().sum() + (torch.tensor(ra)*(q[:3]-torch.tensor(reference.alpha.copy()))**2).sum() + rw*((q[3:9]-torch.tensor(reference.W.copy().ravel()))**2).sum()
loss.backward()
errors = {"native_mean": float(np.max(np.abs(ev.mu-mu.detach().numpy()))),
          "objective": abs(float(loss.detach())-ev.objective),
          "head_gradient": float(np.max(np.abs(q.grad.numpy()-problem.gradient(state).pack())))}
direction = state.with_vector(np.linspace(-.13, .17, q.numel()))
eps = 1e-6
with torch.no_grad():
    fd = (ref_mu(q+eps*torch.tensor(direction.pack()))-ref_mu(q-eps*torch.tensor(direction.pack())))/(2*eps)
analytic = problem.jvp(state, direction)
errors["jvp_central_difference"] = float(np.max(np.abs(analytic-fd.numpy())))
# A literal masked cotangent, independent of the score, checks the full head adjoint.
Z = np.array([[.2, -.3, .4], [.1, 0., -.2], [0., 0., 0.]], dtype=np.float64)
q2 = q.detach().clone().requires_grad_()
(ref_mu(q2)*torch.tensor(Z)).sum().backward()
errors["head_adjoint"] = float(np.max(np.abs(q2.grad.numpy()-problem.adjoint(state, Z).pack())))
assert errors["native_mean"] < 2e-15
assert errors["objective"] < 2e-14
assert errors["head_gradient"] < 2e-14
assert errors["head_adjoint"] < 2e-14
assert errors["jvp_central_difference"] < 5e-9
assert np.array_equal(ev.g_mu[2], np.zeros(3))
pins=[]
for rel in sorted((R/"src/virtualst/he_st_native_solver_v001").glob("*.py")):
    raw=rel.read_bytes(); pins.append(dict(path=rel.relative_to(R).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
out={"schema":"virtualst.root_native_solver_independent.v001","status":"PASS_LITERAL_NONFITTING",
     "source_pins":pins,"errors":errors,"observed_entries":int(M.sum()),"observed_zeros":int(np.sum(M & (Y==0))),
     "all_missing_row_positive_weight":.2,"last_intercept":1.,"actual_nonzero_ridge_anchor":True,
     "work":{"invocations":1,"literal_autograd_backwards":2,"reference_directional_forward_evaluations":2,
             "nn_model_constructions":0,"fits":0,"optimizer_updates":0,"root_or_CG_calls":0,"biological_reads":0},
     "limits":"Literal derivative/source check only; not a solver trajectory, optimization certificate or real prediction evidence"}
(R/"knowledge/research_hub_20261016/native_solver_independent_v001.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
print(json.dumps(out))
