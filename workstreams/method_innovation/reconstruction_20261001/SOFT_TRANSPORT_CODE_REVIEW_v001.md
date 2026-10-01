# TR_SOFT_R1 independent numerical-code review v001

2026-10-01 Asia/Shanghai. Review owner: 01a0f52d-26f0-7f52-af1a-cae17eef822b; gpt-6.1-sol / ultra requested/accepted, no fallback; independent runtime telemetry unavailable. Sole repository: C:/Users/fsy/Desktop/VirtualST_Methods. Root01a0f525 owns core/cards/Git and acceptance. This review owns only its new MD/JSON pair.

**Result: PASS_FIXED_INPUT_NUMERICAL_CORRECTNESS_AFTER_REPAIR2.** The reviewed objective, finite scaling exponent, fresh-q stationarity and finite dual arithmetic are consistent. One P2 hard-objective label was corrected by the author through the root-authorized remaining repair. No unresolved numerical blocker was found within the declared conservative float64 domain. This supports a fixed-input computational primitive only; it releases no outer learner, scientific card, RNA access or efficacy claim.

## Scope, source and independence

Entire active mandate and PLAN4.53 were reread, then current STATE/D117, live dirty Git and ownership reconciled. Full PLAN4.54 and STATE/D118 were subsequently read as root advanced its separate real-pilot construction. HEAD at entry was d92d0b034d52062ef316e0b0f8c47254d27edd3b. Entire source, tests, numerical-spec pair and implementation pair were read; repair-v002 and its exact diff were subsequently reviewed. JSON binds every reviewed version and actual test output. Current source/test hashes: 68e12aba49fb29e360d369c6f9ee7fdb254e3cb46f42b609e286ea6252ecfab9 / 6d0fac38edbcdcf188af989bc83b21c5d36e3aec71c7188cf689202d57c8ded1.

The previous six CS deliverables and original numerical-spec/implementation pairs remain frozen. The original implementation's source hashes and resource evidence are historical lineage; repair-v002 binds the final current code. The reviewer previously derived the global-bias identity and same-mean analytic adversary. Read-only auditor /root/legacy_absorption_audit also contributed that adversary. Neither wrote this primitive/tests. Independence is from code authorship; shared concept exposure is disclosed. The author's tests are rerun evidence, supplemented by separately written mathematical oracles, not a blinded scientific experiment.

## Mathematical review

For transported MASS and M=mu nu', the code retains
J=<Pi,c>+tau KL(Pi||M)+kappa KL(q||nu), q=Pi'1,
including every generalized-KL -a+b term. Entropy uses logmu+lognu and factored total base mass, avoiding product-base underflow. The positive-coupling gradient is c+tau log(Pi/M)+kappa log(q/nu). Per-row cost centering is constraint invariant; original costs remain in reported J.

The correct column exponent is gamma=kappa/(tau+kappa), because q=v(K'u), not K'u. Source implements its reciprocal-ratio equivalent. Every full sweep ends with a fresh row projection; returned q, objective and row-centered KKT residual come from that returned coupling. Finite columns need not equal nu. Acceptance requires row feasibility, scaled stationarity and available small numerical gap.

For finite kappa>0, choose beta=-kappa log(q/nu) from fresh q and
alpha_i=-tau logsumexp_k[lognu_k+(beta_k-c_ik)/tau].
The row-optimal dual reduces to
D=alpha'mu-tau(A-AB)-kappa(Q-B),
with A=sum mu, B=sum nu, Q=sum q. These terms reproduce the generalized-KL constants. The code's original row-cost restoration is correct. Independent evaluation agrees even on a nonstationary one-sweep output. A small negative raw gap is rounded only within the explicit floating allowance; this is not a rigorous interval certificate.

Kappa0 gives exactly nu-weighted row softmax and finishes in one sweep. Kappa infinity is a separately labelled balanced control, with gamma1, fresh relative row/column checks and gradient row/column separability. It avoids infinity-times-log arithmetic. Its tolerance-feasible base value is diagnostic; a certified hard primal gap remains explicitly unavailable.

Strict positivity, unit-mass tolerance, finite complete costs and positive tau are enforced without epsilon, support deletion or silent normalization. Zero coupling is permitted for objective evaluation but excluded from gradients. The fraction readout checks row mass and reference range; scale is external. The wrapper withholds a field on numerical failure or exhaustion. The primitive accepts no counts/query, but an upstream cost/reference could still contain impermissible information: lawful provenance remains an external obligation.

## Found issue and accepted repair

Original source line137 labelled every hard iterate BASE_VALUE_OF_NUMERICALLY_FEASIBLE_HARD_PLAN. On the existing 2x2 literal case, tau.5/kappaInf/maxiter1, column absolute residual was .195077474688 and relative residual .650258248960 while that role claimed feasibility. The number was the finite base objective; the hard constrained objective is infinite off its margins. Converged=false and field=None were already correct.

Root accepted the P2 diagnostic finding. Author repair2 changes the role to BASE_VALUE_OF_HARD_ITERATE, adds one hard-budget regression and clarifies current-iterate underflow. Original implementation/spec receipts remain unchanged. Exact diff review found no objective, scaling, domain, tolerance or resource-fixture change. Computational repairs are exhausted at2/2; no numerical rescue was performed.

## Actual tests and independent arithmetic

| Review evidence | Actual outcome |
|---|---|
| Original frozen-source unittest |13 pass in0.360s |
| Repaired-source unittest |14 pass in0.310s, including the hard-budget role regression |
| Separate finite 3x3 dual-gradient root |Converged; gradient max2.11e-15; coupling difference3.22e-14; J=.48945712727206814 |
| Fresh one-sweep finite gap |Own equation and source both .0006643800264397592; correctly exhausted |
| Balanced 2x2 scalar stationarity oracle |Coupling difference2.92e-13; hard gap unavailable |
| Symmetric three-atom analytic identity |q difference2.22e-16; native fractions(.315931428481,.684068571519) |

Reviewer unittest suites execute two authored SLSQP oracle problems each. Separate oracles use an independently written negative-dual gradient/Hessian and a scalar balanced stationarity equation. The initial trust-exact attempt returned “A bad approximation caused failure to predict improvement” at its1e-11 gradient request and was retained as unavailable, rather than accepted. An alternative hybr root on the unchanged literal equation then passed explicit gradient/coupling/objective checks. These are bounded numerical correctness computations, not model fits or scientific cohorts. Numerical-oracle evidence on the old hash is reused for the repaired version because the exact diff preserves arithmetic; final tests bind the repaired hash.

The N8/K3 resource fixture was NOT rerun. Its single author-recorded invocation remains bound to the original source/test hashes: six sweeps, wall.0053116s, measured process CPU0 and two RSS samples. CPU0 is timer resolution; sampled RSS is not a peak. Imports/setup are excluded, thread count unverified, and this primitive timing supplies no outer-learner cap.

## Conservative numerical boundary and delivery limit

Underflow reports the current iterate. A literal hard case mu=nu=(.5,.5), c=[[0,900],[0,0]], tau1 has exact offdiagonal t=.5/(1+exp450)=1.84694e-196, so all optimal entries are normal float64. The first projected iterate instead has minimum log mass about-899.595 and is rejected. Independent execution confirmed iteration1 NUMERICAL_UNDERFLOW, coupling=None and field=None. Thus a representable optimum can be rejected by the conservative policy; failure is not proof of optimum unrepresentability. Continuing in log space would be a separate numerical improvement, outside this repair.

This finite API omits infinite-cost masks, zero-capacity support extension and differentiation/outer learning. Floating residuals/gaps and finite budgets are not exact certificates. Reference-range restrictions and the mean identity mu'F=q'r persist; q'r generally differs from nominal nu'r. Real report benefit, legal fit-only references, patient transfer, strong global-bias/context/actual-mean controls and physical measurement cost remain untested by this review. Root alone accepts downstream work. No scientific arrays, RNA, model, card/runner outcomes, Git/core edit or resource rerun occurred here.

