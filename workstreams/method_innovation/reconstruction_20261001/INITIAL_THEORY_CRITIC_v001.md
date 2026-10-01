# TH2 versus V2: separate transport critique

2026-10-01 Asia/Shanghai. Owner /root/theory_readonly; required inherited gpt-6.1-sol/ultra, no fallback. This author generated TH2, so this is an internal adversarial audit of TH2 and an independent cross-branch critique of V2, not an independent review of TH2 authorship. No code, experiment, count generation, scoring, fit, download or Git mutation.

Original TH1/TH2/TH3 were frozen before V2 was received: INITIAL_THEORY_v001.md SHA256 8e2aa2ef88308bea7872e5618a8c5064ccaa24210659f54781d5edac1b248f77; JSON e819b699f0753c388d86bee4d14889273359e320e1789b2dc167bf7642234e24. After that freeze, the parent's exact V2 tuple was received and the entire new INITIAL_VIRTUALST_v001.md was read; MD SHA256 7c9386b51be10e4bfa5f521b6c0bf25f92050ae00594d4eed526a7c9bd8a882e; JSON 070d17796fd0761f2b672627bde162159f18d97ce5f561d4882b7297449aca16. The original files are not revised.

## Assessment

Whole-donor structure and predicted target capacities are genuinely different finite-sample restrictions. Neither restriction creates additional information. TH2 has a credible conditional hypothesis when an RNA-blind structural correspondence transfers coherent donor patterns more efficiently than learning a graph-to-expression map. Its fixed donor column masses are a strong liability under changes in tissue composition. V2 can adapt those masses from target H&E, but the estimated target mixture is itself a scarce-patient prediction problem; imposing a wrong mixture redistributes error across the whole slide.

TH2 should remain unselected unless a small fair screen defeats graph-aware contextual fields and ordinary reference transfer. It must not be merged into V2 by renaming. Root has now selected registration for the first correctness package; this document supplies a possible later transport screen only.

## Canonical differences and exact overlap

| Property | TH2 original | V2 original |
|---|---|---|
| Values | Complete fitting-patient native fields, preserved donor by donor | Patient-balanced fitting-only expression atoms |
| Spatial assignment | Feature plus pairwise structural distortion, FGW | Entropic feature transport |
| Column masses | Each donor's recorded support masses m_p | H&E-predicted target atom masses nu(X) |
| Patient structure | Coupling preserves a donor-relative arrangement restriction | No pairwise structural term in the stated objective |
| Global native mean | Convex combination of donor means | sum_k nu_k(X) r_k; within the atom-value hull |
| Computation | Nonconvex quadratic coupling; stated CG solver can be stationary, not global | Fixed positive marginals/entropy give a convex coupling problem; learning its metric/masses remains nonconvex |

For TH2 with row masses m and column masses m_p,
f^(p)=diag(m)^(-1)T_p y_p implies m^T f^(p)=m_p^T y_p exactly. Therefore its global mean cannot escape the donor-mean convex hull. A pure constant mean bias cancels for A1=0; that fact alone does not prove a regional-contrast failure. Capacity restrictions can nevertheless distort contrast shape, as the counterexample below shows.

At alpha=0, TH2 reduces to balanced feature transport. Adding entropy changes the original TH2 objective and must be a prospective labelled variant; it is not silently present in the frozen TH2 formula. If V2 uses one donor's native atoms, nu=m_p, the same entropy and the same feature cost, its coupling/output is exactly that entropic feature-only TH2 variant. With nonzero structural cost the objectives are different. An identically constrained attention/FGW implementation is an identity check, not a distinct opponent to outperform.

The direct FGW source establishes joint feature/structure transport and barycentric operations, not anatomical correspondence, count-model validity or N3 usefulness. Mere class inclusion by a graph/context network does not equate finite-sample estimators. Conversely, exact matching of objective, inputs, constraints, optimizer and fitting rules must close a claimed new estimator.

## A useful adverse counterexample

Every fitting donor has two H&E states A/B with masses (1/2,1/2) and native fractions (a,b), a>b. The target has H&E masses (3/4,1/4), with the same correct fractions a,b. A query compares the target A-state mean with its B-state mean.

Balanced donor transfer has only 1/2 mass of a available. Even an assignment maximizing the query allocates all of it to the target A region and all target B mass to b. Thus
mean_A <= (2a+b)/3, mean_B >= b,
and the predicted contrast is at most 2(a-b)/3, although truth is a-b. This survives any convex donor ensemble when every donor has the same composition. Structural coupling cannot supply missing column capacity.

A V2 oracle mass (3/4,1/4) can reproduce the truth. This is an existence/correctness contrast, not a prediction advantage for the learned nu head. Row retrieval can also reproduce the truth when the local states are distinguishable. Therefore the actual rival must receive the same predicted nu and global context. The example tests a lawful H&E-defined report and a zero-sum operator; no target RNA defines the regions.

Repeated exemplar counts do not themselves justify capacity constraints. Equal-patient priors, deduplication and row-softmax with atom priors can already correct reference frequency. The residual question is whether exact joint column allocation improves report estimation over those equally informed estimators.

## Compact possible later screen: proposed, not an experiment card

Use 8 fitting donors, 3 tuning patients, 16 evaluation patients and 16 native sites per patient. A separate card author must assign one new seed before outputs. No seed or scientific invocation is released here. All arms receive identical native H&E feature arrays, global descriptors, pairwise structural distances, donor C/L fields, fitting patients and operators. Native support/masses and two operators are frozen without RNA: contrast between H&E-landmark-near/far sites and a normalized spatial slope. Assess observed linear report MSE primarily; latent report error is a separate artificial diagnostic.

An independent teacher uses graph response equations, not candidate outputs or transport plans. Let G_p be a connected H&E-derived graph with a visible landmark and legal structural distances. Let
u_p=(I+ell L(G_p))^(-1)e_landmark,
rescaled by a fixed rule to [0,1]. Graph construction, ell and rescaling are specified by the evaluator before outcomes. Permute node IDs, rotate/relabel physical layouts, and vary independently generated graph geometry; all models receive those legal descriptors.

- Supportive structure law: pi_i=.04+.02(u_i-mean(u)). Training and target graph motifs have comparable composition but different lawful layouts/ID order. Counts are binomial at fixed depth. The target is an ordinary graph-mediated native field; no FGW plan generates truth. The test asks whether donor structure helps beyond graph-aware count regression, not just beyond blind local retrieval.
- Local null law: pi_i=sigmoid(-3+.7 z_i+.3 g_p), with native local z and global g visible to every arm. Geometry contains no additional expression mechanism. TH2's restriction should provide no exclusive benefit.
- Capacity/shift adverse law: tissue A/B prevalence changes as in the counterexample, with a noisy local H&E discriminator and an image-only global composition cue. Add a prospectively fixed visible-context amplitude change outside fitting donor shape amplitudes. This distinguishes wrong supply quotas and reference interpolation limits. A separate hidden RNA shift can be a diagnostic, but no method can recover an unobserved shift; it must not be the sole adverse test.

Fixed comparison set: TH2 original; feature-only balanced transport; donor row-softmax with the same donor-mass prior; V2 predicted-capacity transport; row-softmax using the same predicted nu/global context; graph-aware contextual count field; morphology/graph-kernel field; direct report head. Include a direct FGW identity implementation with shared cached couplings, separately from efficacy arms. No unequal reference exposure or withheld geometry is allowed.

Maximum planning budget: 8 nonidentity arms x4 prospective configurations x3 regimes=96 configuration attempts; one invocation, no tune refit, zero adaptive retries. The original 84-fit card is not reopened. At16 sites, the q=2 FGW structural gradient costs O(n^2m+nm^2); with 8 donor patients and 20 CG iterations, the candidate has at most2496 donor-recipient couplings and49920 linear-OT steps across4 configurations/3 regimes under this layout. Real timing is unmeasured. Root must pilot the exact API and set wall/CPU/memory ceilings before releasing a card; these arithmetic planning counts are not measured resource evidence.

## Decision and diagnostic rules

- A structural claim closes if feature-only transport, graph-kernel/context regression or the matching direct treatment accounts for the gain.
- A capacity claim closes if same-nu row retrieval/global regression accounts for the gain.
- TH2 donor mass errors must be reported; no post-outcome substitution of nu, relaxed constraints, a new mean head or a favorable donor subset.
- Wrong nu, reference omissions, soft-coupling smoothing and solver/local-minimum sensitivity require explicit failure maps.
- Stored donor count noise transfers jointly across target sites. Under fixed count-independent T and independent binomial measurement, its propagated covariance is diag(m)^(-1) T diag(v_p) T^T diag(m)^(-1); learned T/ref weights do not automatically satisfy that independence. Thousands of transported sites do not create extra donors.
- No2A alone cannot establish a donor-reference mechanism. Any real screen needs multiple audited patients, support compatibility and a report with count-measurement headroom. No broad acquisition is implied.

The proposed screen is a falsification design, not a selected implementation, released scientific run, efficacy claim or final mainline.

