# TR_SOFT_R1 numerical specification v001

2026-10-01 Asia/Shanghai. Owner: /root/discovery_readonly. Design only, CONCEPTUAL_UNSELECTED. This specifies the already recorded slot2 child; it creates no additional candidate, selection, correctness package or scientific card. Parent reports the once-completed REG card negative at144 main fits; this branch neither replays nor changes it. No code, numerical solver invocation, model fit, scientific law, RNA read, source/core/Git mutation or paper download was performed. Only this new MD/JSON pair is owned.

## Frozen equation and direct-method status

Exact parent equation, AI_DISCOVERY_LOOP_v001.md lines90-96:

`Pi* = argmin_{Pi>=0, Pi1=mu} <Pi,c_theta> + tau KL(Pi || mu nu_theta') + kappa KL(Pi'1 || nu_theta)`, `tau>0`, finite `kappa>=0`.

Readout is `F = s diag(mu)^-1 Pi* r`, supplied before queries. Here Pi contains transported MASS, not a density with extra quadrature factors. mu is the native spatial-area probability vector, nu the image-derived atom-capacity probability vector, r the fitting-reference fraction vector, s a declared output scale. Eligible count totals are not mu. Use N native sites and K reference atoms; this K is unrelated to a registration-shift bank.

This primitive is entropic semi-unbalanced transport: exact source marginal, KL-relaxed target marginal. It is a direct instance of Chizat et al.'s scaling framework, with the equality-indicator proximal operator on rows and KL proximal operator on columns. A matched implementation is an identity control, not a method required to be beaten. The primary version is arXiv1607.05816v2,22 May2017; publication Math.Comp.87(2018),2563-2609, DOI10.1090/mcom/3303. Methods read: generalized KL, entropy/reference measure, scaling, discrete/log-domain algorithms and Table1. No v3 is claimed. [Primary methods](https://arxiv.org/html/1607.05816v2), [published metadata](https://www.ams.org/mcom/2018-87-314/S0025-5718-2018-03303-8/S0025-5718-2018-03303-8.pdf).

The following algebra specializes the parent equation; the finite estimator and fixtures below are prospective design choices. Neither constitutes a novel theorem or efficacy evidence.

## Domain, zeros and objective

Require finite costs on the declared complete support, finite tau>0 and finite kappa>=0; the prospective public numerical API requires STRICTLY POSITIVE mu and nu, each summing to1 without silent normalization. Zero mass, NaN, negative mass, negative kappa and nonpositive tau are rejected without epsilon replacement. Mathematically, zero-mu rows and zero-nu columns can be removed before an active-support solve and restored with zero mass, but that is an explicitly different preprocessing/domain extension, not this first API. Zero-mu native readout is undefined and must be explicitly unavailable, not filled arbitrarily. Positive atom capacities can be implemented with a finite-logit softmax.

Generalized KL is `KL(a||b)=sum_j [a_j log(a_j/b_j)-a_j+b_j]`. The term at a=0,b>=0 equals b; a>0,b=0 has infinite value. Both zero has value0. Since tau>0, nu_k=0 already forces the ENTIRE column Pi_ik=0 even when kappa=0. Finite KL relaxation cannot revive an excluded reference atom. Adding a floor changes nu and the estimator; it must be separately declared. Do not clip a positive capacity to zero because of exp underflow. Log-domain capacities must preserve its finite log value.

On active support let `M_ik=mu_i nu_k`, `q_k=sum_i Pi_ik`, and `K_ik=M_ik exp(-c_ik/tau)`. Then

`J(Pi)=tau KL(Pi||K)+kappa KL(q||nu)+tau(sum M - sum K)`.

The last constant matters when reporting the original objective; it depends on learned cost/capacity and cannot be discarded from a different outer objective that includes J. No extra mu_i nu_k quadrature weights multiply this MASS representation. Using plain negative entropy instead of KL(Pi||mu nu') changes the effective cost by a column-dependent `-tau log nu_k` when columns are soft. It is not an innocuous constant.

With positive active masses and finite costs, the feasible row simplex is compact and nonempty. Entropic strict convexity gives a unique fixed-input optimum; its active entries are positive. This does not make outer parameter fitting convex or identify biological capacities. Infinite-cost structural masks require a separately declared domain/feasibility procedure and are excluded from this first specification.

## Stationarity and correct scaling

The derivative at an active positive Pi is

`g_ik = c_ik + tau log(Pi_ik/(mu_i nu_k)) + kappa log(q_k/nu_k)`.

The equality constraint supplies a row multiplier alpha_i, so stationarity is `g_ik+alpha_i=0`. Thus `Pi_ik=u_i K_ik v_k`, where `u_i=exp(-alpha_i/tau)` and `v_k=(nu_k/q_k)^(kappa/tau)` in one multiplier gauge. Since q_k=v_k(K'u)_k, the correct alternating updates are

`u <- mu/(K v)`;

`v <- [nu/(K' u)]^gamma`, `gamma=kappa/(tau+kappa)`.

Initialize v=1. A power kappa/tau applied to `(nu/(K'u))` is WRONG; that denominator omits the v in q. Fully balanced Sinkhorn (power1) is also wrong for finite kappa.

For float64 log-domain operation use `logK_ik=logmu_i+lognu_k-c_ik/tau`,

`logu_i=logmu_i-logsumexp_k(logK_ik+logv_k)`;

`logv_k=gamma[lognu_k-logsumexp_i(logK_ik+logu_i)]`.

Each full sweep updates rows then columns. The just-updated Pi generally no longer has exact row mass. For output, recompute logu from the final logv and construct a row-feasible Pi; then recompute q and ALL residuals from that actual returned Pi. This last projection is not evidence of convergence. Keep logPi for stationarity even if very small Pi cannot be materialized accurately; compute KL through stable log quantities and flag lost positive mass/numerical limitations. Subtracting a fixed per-row cost offset is permissible because row mass is fixed; arbitrary per-column offsets change a soft-column estimator.

## Residual and finite numerical stopping contract

For each active row define `gbar_i=sum_k (Pi_ik/mu_i) g_ik`. Record

`R_row=max_i abs(sum_k Pi_ik-mu_i)/mu_i`;

`R_stat=max_ik abs(g_ik-gbar_i)`;

`R_col=max_k abs(q_k-nu_k)` (diagnostic only for finite kappa).

Zero row-centered stationarity plus row feasibility is the fixed-input optimality condition. A nonzero R_col is ordinarily correct for finite kappa. Small change between scaling iterates, feasible rows alone or an optimizer success flag cannot substitute for these checks. R_stat can equivalently be computed by row-centering `tau logv_k+kappa log(q_k/nu_k)`; no false demand that a particular scaling gauge vanish.

Proposed primitive fixtures: CPU float64, deterministic v=1, maximum10000 full sweeps, no random restarts, no epsilon annealing or adaptive parameter rescue. Accept only R_row<=1e-12 and R_stat<=`1e-9*(1+max abs(c)+tau+kappa)`, with finite objective and readout. Record actual sweeps, residuals and original objective. Cap exhaustion returns an explicit numerical failure. These limits are a toy-correctness proposal, not a measured resource cap or a released scientific card. A hard-column solver uses both row and column feasibility criteria; finite large kappa is not silently substituted for infinity.

## Exact limits and irreducible reference restrictions

Prospective primitive interface is `solve_soft_transport(cost,mu,nu,tau,kappa,maxiter,tol)`, with no labels/counts/reference values/queries; return coupling plus original objective, q, sweep count, residuals and numerical status. Reference readout is a separate immutable operation. Kappa=+infinity may select a separately labelled hard-column CONTROL branch; the finite-kappa stationarity formula must never multiply infinity by log(q/nu). The hard branch uses gamma1, both row/column residuals, and base gradient `g0=c+tau log(Pi/M)` with a row/column-separability check. One possible diagnostic is `max_ik abs(g0_ik-g0_i1-g0_1k+g0_11)`. Final row projection still requires fresh column checking. Input/source provenance remains an external contract even though the primitive API omits RNA.

At kappa0, v=1 and

`Pi_ik/mu_i = nu_k exp(-c_ik/tau)/sum_l nu_l exp(-c_il/tau)`.

This is independently applied, nu-weighted row softmax. Omitting nu defines another control, not the collapse identity. At kappa->infinity, with equal unit masses and full finite-cost support, the limit is the unique balanced entropic coupling with q=nu. Compactness and comparison with a balanced feasible point force KL(q||nu)->0; no new theorem is claimed.

For every kappa, `F_i/s` is a convex combination of active reference values. Missing states outside `[min r,max r]` cannot be recovered. The patient mean is `mu'F/s=q'r`. Hard columns force nu'r; soft columns permit a different mean but do not remove convex-range bias. In particular `abs((q-nu)'r)<=(max r-min r)||q-nu||_1/2`. If costs differ only by row offsets, rows have the same normalized reference mixture: global mass relaxation does not create spatial localization. One reference atom also gives a constant field.

## Deterministic correctness fixtures, all NOT RUN

These are solver/identity fixtures, not scientific fields, patients or efficacy endpoints.

1. Zero cost, mu=(.4,.6),nu=(.7,.3),tau=.5 and kappa0/1: unique optimum Pi=mu nu', objective0 and residual0. Checks the base measure and mass representation.
2. One row, mu=1,nu=(.75,.25),tau1,kappa1,c=(0,2 log3): analytic solution q=(.9,.1), objective `2 log(6/5)`; g has identical entries `2 log(6/5)`. At kappa0 on the SAME inputs q=(27/28,1/28). This decisively catches the wrong scaling exponent and missing nu.
3. One atom, nu=1: Pi_i1=mu_i for every finite kappa, objective `sum_i mu_i c_i1`, constant readout s*r1.
4. Soft/hard difference bound from the frozen child: mu=(.5,.5),nu=(.75,.25), diagonal cost0/off-diagonal10,tau.1,kappa1. Diagonal feasible Pi has J=`.1*.5 log(16/3)+.5 log(4/3)`=.227539857904474; every hard-column coupling costs at least2.5. Therefore the soft optimum cannot obey hard columns. The diagonal plan is an upper-bound witness, NOT the positive entropic optimum or an accuracy result.
5. Independent SLSQP oracle on two fixed positive problems: (a) mu=(.4,.6),nu=(.7,.3),c=[[0,1],[2,.25]],tau=.5,kappa1; (b) mu=(.2,.3,.5),nu=(.6,.4),c=[[.25,1.5],[1,.125],[.5,.75]],tau=.75,kappa.4. Minimize the ORIGINAL J over Pi, equality row constraints, analytic g, initial Pi=mu nu', maxiter1000/ftol1e-12. Tiny positive lower bound1e-12 is permitted only if the returned entries exceed1e-8, certifying inactive bounds; otherwise that oracle is unavailable. Compare |J_scaling-J_oracle|<=1e-9*(1+|J_oracle|), max absolute Pi difference<=1e-8 and independent residuals. Do not clip KL arguments into a modified objective or accept success=True alone.
6. Metamorphic/rejection checks: patient-independent solve; simultaneous row/column permutation; per-row cost-offset invariance; reject zero/bad masses/costs/tau/kappa without epsilon; positive-capacity log underflow stress; identical r gives constant readout; all outputs within the active reference convex range; readout excludes target RNA; hard solver matches its direct fixed-input identity. A mathematical zero-column extension must separately certify zero transport rather than being confused with this rejecting API. No optimizations have been executed for these fixtures.

## What a finite learned estimator still requires

One concrete SMALL parameterization, proposed only for review: fix K=4 H&E-only prototypes and a fixed descriptor dimension D. Cost `c_ik=sum_d softmax(beta)_d (x_id-a_kd)^2`, with beta_D=0. Capacity `nu=softmax(log nu_ref+B g+b)`, where `g=sum_i mu_i x_i`, last row B,b fixed0. Free parameter count `(D-1)+(K-1)(D+1)=4D+2` (D4 gives18). No learned encoder or field head is added. Finite-logit capacity uses a positive reference base, not outcome-dependent flooring. All controls receive the same descriptors, global context, reference atoms/values, masses and capacity-head opportunity. Nu is a predictive regularizer, not an identified biological mixture label.

Reference preparation needs a patient-disjoint reference subset R within fitting roles and a separate supervised learner subset L; tuning and checking patients never enter R. For this first design use fixed H&E prototype construction on R only: deterministic farthest-point initialization (first lexicographic descriptor, ties by stable source/native IDs), K4,20 Lloyd steps, spatial-area-weighted cluster updates, lexicographic center order, and scaling fitted on R+L only. Atom values pool the declared fitting-reference numerator/denominator in each cluster with fixed Jeffreys smoothing `(sum C+.5)/(sum L+1)`; require positive total eligible counts per atom. This is a reference predictor summary, not biological ground truth. Nu_ref is the positive spatial-area cluster fraction, with reference-patient-equal total spatial mass, not sequencing-depth mass. Reject duplicate/empty/invalid atoms; do not silently change K. All assay/gene/eligible denominator/scale/support/patient identities, duplicate sources and pretraining overlap need audit. Every evaluated patient's entire source lineage is excluded from reference construction. A one-patient No2A packet cannot by itself provide multi-patient reference/learner roles.

Proposed outer fit is patient-equal site-average binomial negative loglikelihood at `f_i=F_i/s`, plus lambda mean(parameter squared), counts from L only. This remains depth-weighted within a patient. A finite review menu could fix kappa1 and tau(.1,1) x ridge(0,.01), single zero initialization and LBFGS80 objective calls, no line search. This is not a released or executed menu. Differentiation must be specified: for a converged primitive, implicit KKT differentiation uses Hessian `H_(ik,jl)=tau delta_ij delta_kl/Pi_ik + kappa delta_kl/q_k`, the row-constraint block and `partial_theta g = partial_theta c-(tau+kappa) partial_theta lognu` holding Pi fixed. The tau contribution from the learned entropy base must not disappear. Verify against independent finite differences before any fit. A truncated differentiated scaling loop is a different finite estimator unless its derivative agreement is checked. Nonconverged inner solves make that outer slot unavailable; parameter/solver searches and all reference/preprocessing costs count.

## Opposing controls and selection dependency

For finite kappa the exact solution also satisfies `Pi_ik/mu_i=softmax_k(lognu_k-c_ik/tau+b_k)`, with patient-global `b_k=-(kappa/tau) log(q_k/nu_k)`. A row-softmax using that EXACT fixed-point bias is an identity check, not an efficacy rival. An independently learned global column-bias row-softmax is mandatory: it receives the same native cost/descriptor bank, global H&E context, nu/reference rights and counted fitting opportunities, with its function/capacity fixed before science. Equality to one fixed-point bias does not make every freely learned bias the same estimator, and flexible global-context information cannot be reduced to a weak local row baseline.

Mandatory: direct semi-unbalanced Sinkhorn on identical inputs (identity); same-nu weighted row softmax; same-nu hard capacities; same-nu mean-matched row field; independently learned same-information global row bias; a same-context/reference flexible field and native/direct augmented-report learner with equivalent total tuning opportunities. Fixed-input matched controls use the SAME learned cost and nu to isolate the transport operation; independently fitted competing estimators additionally get the same capacity/cost-head menu and source information. Both comparison types must be distinguished and budgeted. Mean matching can be the unique weighted squared-distance projection of the row field to `mu'f=nu'r`, f within the reference convex range: `f_i=clip(f_row_i+b,min r,max r)` with a deterministic scalar b solve. It tests what global mean correction explains without an atom allocation. A finite soft scalar mean-shrinkage control can additionally challenge finite-kappa global adjustment, with its opportunities counted.

Reference-aware kNN/feature-OT and bank permutations challenge representation/reference quality. Wrong nu, wrong donor state/scale, missing reference range, locally informative morphology and globally ambiguous morphology challenge the proposed corrective mechanism. These are evaluation requirements; this branch constructs no scientific teacher. A later independently authored evaluator/card must freeze usable observed report truth, strong controls, roles/menus/caps, signed patient differences and missing slots before outcomes. Primitive validity, a soft/hard inequality and an outer training loss decrease do not establish useful regional-query prediction. Root's independent CS selection and real reference/data contract remain pending.
