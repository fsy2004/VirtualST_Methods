# TR_SOFT_R1 correctness implementation v001

2026-10-01 Asia/Shanghai. Owner: /root/discovery_readonly. D117/PLAN4.53 authorizes the second correctness package only. Root owns core/Git/cards/real data and independent review. Only new src/m1_soft_transport.py, tests/test_m1_soft_transport.py and this MD/JSON receipt are owned. The original SOFT_TRANSPORT_NUMERICAL_SPEC_v001 pair remains unchanged. No outer capacity/cost head, reference preparation, encoder,80-LBFGS fit, scientific teacher/card/evaluation or RNA read is implemented or executed.

The primitive directly specializes established semi-unbalanced entropic scaling; no novel theorem or useful-efficacy claim. Primary methods/version/read-depth receipts are retained in the frozen numerical-spec JSON: [arXiv1607.05816v2](https://arxiv.org/html/1607.05816v2),22 May2017; publication2018. No new source download/cache was needed.

## Interface and mathematical contract

`solve_soft_transport(cost,mu,nu,tau,kappa,maxiter=10000,tol=1e-9)` receives finite[N,K] costs, strictly positive normalized mu and nu, finite positive tau, finite nonnegative kappa or a separate positive-infinity hard control. It never normalizes, floors or deletes zero inputs. Return is a dictionary containing coupling/log coupling, fresh column mass, original objective, row/column/stationarity residuals, dual/gap status, actual iterations/objective evaluations/row projections, convergence and failure reason. Invalid input raises ValueError; valid but numerically unavailable solves return explicit failure.

`transport_objective` and `transport_gradient` expose the original generalized-KL arithmetic independently. `direct_row_coupling` is the kappa0 weighted-row identity. `fixed_point_row_coupling` reconstructs the finite solution from its numerical q through the global bias, and is labelled an algebraic identity rather than an efficacy rival. `barycentric_readout(coupling,mu,reference_values)` gives unscaled fractions[N] within the reference range; scale s is applied externally. `predict_transport_field` solves once and releases one query-independent field only on numerical convergence; otherwise field=None. No target RNA/count/query or posterior argument is accepted. Lawful reference provenance is an external data contract, not established by omitting a count argument.

Original objective: `J=<Pi,c>+tau KL(Pi||mu nu')+kappa KL(q||nu)`, q=Pi'1. Every KL retains its `-a+b` terms. Entropy uses logmu+lognu and total base mass `(sum mu)(sum nu)`, so materializing mu*nu is unnecessary. One repair addressed underflow of that product when optimal coupling entries were still representable.

Log-domain kernel is logmu+lognu minus a row-centered cost/tau. One full sweep updates row scaling then column scaling with gamma=kappa/(tau+kappa); kappa0 uses v=1 and hard control uses gamma1. Every sweep recomputes an output row projection, then fresh q, original J and KKT diagnostics. Row-centering cost is an exact constraint-invariant numerical adjustment; original costs remain in the reported objective.

Finite stationarity is row-centered `c+tau log(Pi/(mu nu'))+kappa log(q/nu)`. Rrow is maximum relative row-mass error; Rcol is maximum absolute column difference and is diagnostic for finite kappa. Finite acceptance requires Rrow<=min(tol,1e-12), Rstat<=tol*(1+max row-centered cost+tau+kappa), available nonnegative-within-roundoff dual gap<=tol*(1+abs(J)). Hard control additionally requires relative column error<=min(tol,1e-12) and gradient row/column separability. No iterate-change-only rule, line search, epsilon annealing or restart exists. Maximum10000 sweeps is enforced.

Finite dual uses fresh `beta=-kappa log(q/nu)` and row logsumexp potentials, preserving generalized-KL constants. The API retains raw gap and floors a small negative gap only within256*float64-epsilon*(1+abs(J)+abs(D)); a larger negative gap is invalid. This is a floating numerical diagnostic, not a rigorous interval certificate. Hard returned plans are marginally feasible within tolerance; their base objective/dual are numerical diagnostics and gap is explicitly `UNAVAILABLE_HARD_APPROXIMATE_FEASIBILITY`. A finite certified hard primal gap is not claimed.

`MAXITER_EXHAUSTED`, `NUMERICAL_UNDERFLOW` and `NUMERICAL_FAILURE` never set converged=True or release a field. Conservative materialization policy rejects active log mass below the normal float64 range (including subnormal positive mass), without replacing it by zero/epsilon. This is an explicit applicability limitation; a mathematical optimum can exist outside reliable materialization. Cost/tau arithmetic outside the float64 log range also fails explicitly.

## Actual verification, attempts and repair

Unittest command: `C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe -B -m unittest discover -s tests -p test_m1_soft_transport.py -v`. No pytest/install/cache is needed.

| Attempt | Actual outcome |
|---|---|
| TDD red1 | Missing src.m1_soft_transport; expected import failure; no primitive execution |
| First implementation |12 behavior tests passed in0.372s |
| Targeted regression red | mu=nu=(1,1e-200), identical costs(0,-500),tau1/kappa0 exposed product-base underflow; NUMERICAL_FAILURE instead of finite analytic objective |
| Repair1 | Entropy/base-total evaluation changed to logarithmic/factored quantities; no objective/domain/teacher redesign |
| Post-repair check |13 tests passed in0.342s |
| Final source/fixture check |13 tests passed in0.294s |
| Separately invoked resource | Exactly one literal primitive; CONVERGED; no report/accuracy endpoint |

Computational repairs used1/2. SLSQP correctness oracle fixtures ran twice per complete green suite (six total invocations across three green suites), never as model fits/scientific cohorts. Tests cover analytic one-row(.9,.1) and kappa0(27/28,1/28), zero cost/one atom, scalar original objective and finite-difference gradient, two independent direct-SLSQP objectives/analytic gradients with inactive artificial lower bounds, fresh KKT/dual diagnostics, exact global-bias identity, hard marginal/separability/large-kappa behavior, row/column permutations and mass-preserving duplication, row cost offsets, strict zero/invalid rejection, budget failure, materialization failure, stable log entropy base and bounded RNA-excluding field API. All literal solver states are correctness fixtures; no scientific law or accuracy comparison was constructed.

## One measured literal resource fixture

`run_resource_fixture()` in the owned test file is invoked separately, outside unittest. It uses a literal8x3 cost matrix, mu_i=1/8,nu=(.5,.3,.2),tau.75/kappa1/tol1e-9/maxiter10000. Concatenated float64 cost/mu/nu SHA256 is `a3c981a412213034a1d2aa719884763c4588522e00a7bfb2333c8e08e04ab8c4`. No reference values, truth, learner or report operator appears. One invocation, zero resource reruns.

| Actual measurement/diagnostic | Value |
|---|---:|
| Full sweeps / objective evaluations / row projections |6 /6 /12 |
| Solver wall / measured process CPU |.005311599998s /0.0s |
| RSS samples / sampling interval |2 /0.005s |
| RSS start |76951552 bytes |
| RSS end / maximum sampled |77242368 /77242368 bytes |
| Original dummy objective |.4874810043344704 |
| Rrow / Rstat |2.220446049250313e-16 /4.852379609232571e-10 |
| Rcol, finite-soft diagnostic |.009279208676408357 |
| Numerical gap / status |0.0 /AVAILABLE; CONVERGED |

CPU0.0 is the observed coarse timer reading, not a claim of no CPU work. RSS contains start/end samples only, not a continuous peak. Time excludes Python/SciPy imports and sampler setup. Single-process CPU float64; BLAS thread counts were not independently measured/enforced by this tiny resource fixture. NumPy2.4.6,SciPy1.16.3,psutil7.2.2,Python3.12. The gap is a rounded floating diagnostic; its exact-zero value is not a mathematical optimality certificate. This tiny fixed-input measurement cannot establish an outer learner's resource cap, convergence or efficacy.

## Delivery limit

Root independent review follows delivery. Source and tests may then freeze for downstream construction; no new outer learner, card or real RNA access follows automatically. Same-nu row/hard/mean-matching, independently learned same-information global row bias, context/direct/reference controls remain future efficacy obligations. Strong-control absorption, real measured-report feasibility, patient-disjoint reference/learner roles, missing-state bias and physical acquisition cost are unresolved by a primitive correctness pass. ncal0 and all old negative evidence remain unchanged.
