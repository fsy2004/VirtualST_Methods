# Generic conditional-moment full-H reference

Status CONSTRUCTED_UNSELECTED. This is a deliberately strong same-RNA comparison
for conditional teaching versus compositional pooling; no innovation, efficacy,
programme identification, ranking or20% claim is made. Only the six assigned
conditional-moment files were written. Full-H/solver/parked sources are unchanged.

Canonical import: work.research_hub_20261016.d405_conditional_moment_v039.
Actual APIs are fixed_direction_bank, conditional_targets, make_warm_start,
restore_warm, fit_conditional_moment and full/diagonal/identity convenience fits.
Use the SAME fitting-selected ordered A8 IDs and full native panel as the
candidate. This module does not select favourable genes or inspect outcomes
while selecting directions. It receives no programme/cube geometry or oracle
emission/latent labels. A projected programme warm start is not implemented.

## Changed teaching channel and exact assumption

For a fixed binary subset direction eta, let S_eta=sum_{a in subset}Y_a and
N_A=sum_{a in fixed A}Y_a. At order r=1,2,3 the target is

 t_(r,eta)=(S_eta)_r/(N_A)_r, available only if the ENTIRE fixed A block is
 observed and N_A>=r.

The implementation multiplies r finite factors (S-k)/(N-k), and directly
returns zero for S<r. It does not subtract y^3-3y^2+2y at large counts. Observed
count zeros remain observed. N0 and partial A rows supply no conditional target,
while their actually observed native panel entries still supply native MSE.
Numerical count totals must be finite integers <=2^53-1; no high-count clipping
or fabricated partial-block total is introduced.

Under conditional multinomial allocation, r ordered distinct molecules fall
inside the subset with probability q_eta(z)^r, q_eta(z)=sum_subset pi_a(z).
Thus E[t|Z=z,H,N_A]=q_eta(z)^r. If the full scalar nuisance vector and programme
vector are independent conditional admitted H/source, and full-block availability
does not add state-dependent selection there, N_A>=r does not change the H
mixture weights and

 E[t_(r,eta)|H,N_A>=r]=sum_z p_z(H) q_eta(z)^r.

This is an interpretation of observable training moments. The reference never
fits z or a hypercube. Gene-private capture/noise and informative missingness
can invalidate the displayed identity; this reference does not claim to repair
them. Source-private C heads can fit differing source statistics but supply no
new-source capture law or transport guarantee.

##192 actual targets and lawful full-input predictor

Default directions use only ordered A IDs and a saved seed: retain every
informative singleton and pair, then hash-rank proper nonempty subsets to the
64-DIRECTION cap. Empty/full subsets are omitted because they are constant.
A8 has8 singletons and28 pairs, followed by28 hash-selected higher subsets.
Each direction is used at all three orders: **64 directions x3 orders =192
actual teacher targets**, not64 probes. This is deliberately more teacher
features than legacy64 raw-global PGF and is not claimed feature-count matched.
It consumes the same fitting RNA and A8 selection, without known geometry.
The finite proper-subset enumeration and direction caps reject unsupported
sizes/budgets rather than silently dropping singleton/pair information.

The source-private teacher is C_s f(H) with C in [0,1]. A separate ALL-panel
native mean is A f(H), A>=0. f is the same actual full197 frontend: original
local/context197 through the same verified ORIGINAL14 tail before fitted
normalization, explicit2312-derived representation, trainable common context
and generic simplex output. A prospective full protocol supplies R32; the
constructed interface uses R2. The API inherits the supplied common frontend R
and refuses a mismatched native K. It uses no static pooled768 substitution.
No fitted source ID, observed N, RNA, C, covariance or target is a query input.

## Complete objective, normalization and penalty

For each source/order block, form target covariance on common observed fitting
rows. precision_from_targets supplies the same PSD covariance shrinkage,
positive jitter, trace-normalized full/diagonal/identity precision and declared
insufficient-row diagonal/identity fallback as the covariance-PGF reference.
Weights remain fixed through continuation. They are unconditional in H/residuals
on the selected fitting rows, not efficient conditional residual-GMM weights.
Different orders can have different eligible row sets. No pairwise-deletion
covariance or covariance across independent patients is asserted.

Let S be number of fitting sources, H_s ALL raw H supports, E_s number of
observed native entries, and D number of fixed directions. For order r define
e_i=M_i[(C_s f_i)-t_i], constructing observed residuals BEFORE inserting
algebraic zero residual slots. The objective is

 R=(1/S)sum_s sum_observed(i,g)(A_g f_i-y_ig)^2/E_s,
 Q=(1/(3S))sum_s sum_r sum_{i in H_s} e_ir' Omega_sr e_ir/(|H_s| D),
 J=R+fit_spec.pgf_weight*Q+lambda_A||A||^2
   +lambda_encoder sum_other_predictor ||parameter||^2
   +fit_spec.private_penalty*mean(C^2).

Eligibility affects teacher terms only; native risk retains every original
observed gene and the original source-entry weights. Full H denominators and
fixed order/direction normalization are common to all three controls. Missing
residual0 is not an invented RNA count0. The original FitSpec.maximum_probes
does not select this bank; DirectionSpec controls the192-target construction.

The actual full-H predictor_penalty and native-head solver share
effective_A_penalty/effective_encoder_penalty. Optional native_A_penalty and
encoder_penalty may be decoupled; native_A_normalization='per_output' divides
ONLY the stated head penalty by G. It does not normalize output counts/targets.
None/'none' retains the inherited legacy metric. All effective coefficients,
full FitSpec and solver choice are saved. Default recipe selects batched native
solver; callers can explicitly request the legacy dispatch for a separate
work allocation, recorded as such.

## Actual complete fitting and persistence

1. make_warm_start validates strict actual fitting raw/count/source ancestry,
   clones the sealed initial full frontend and initializes A from the exact
   original source-entry-risk constant mean, in bounded G blocks. It constructs
   a saved C seed independently of outcomes and fits the actual declared
   initializer_steps with IDENTITY conditional moments, native risk and penalties.
   All full197 H/encoder/C gradients participate. It then uses the actual native
   head solver inside a fixed-H cache and returns a signature-bound warm bundle.
2. Full/diagonal/identity continuation restores exactly the SAME learned
   front/A/C/bank. Target precisions are estimated from fitting data only and
   fixed. Each finite joint step uses the source's common gradient cap, bounded
   projected backtracking and COMPLETE J. Batched masked native quadratic blocks
   use the same lambda_A and original source-entry weights with a full-objective
   acceptance guard. Outer rejection restores predictor AND C. Finite solver
   budget/KKT diagnostics are retained rather than called convergence.
3. Output retains the original strict full197 native-PGF predictor schema with
   learned front, A, original14 ancestor and raw recipe/normalization provenance.
   C/Omega/targets are returned only in training diagnostics. Query gets its own
   full raw H provider and original native panel, never N_A or fitting RNA.
   weights_only fresh-process reload was exercised on actual saved state.

A zero final teacher weight after this RNA-consuming warm is
WARMSTART_ONLY_TEACHING, not overall native-only. C regularization still exists
in this generic objective; exact clean native removal is the separately named
full-H native API, not a renamed conditional-moment fit. No post-outcome beta or
penalty tuning occurs here; default numerical choices are source arguments and
any later tuning must use fitting sources under an explicit prospective budget.

## Finite work and constructed evidence

At D64/R32/S4, C has24576 coefficients and source/order precision has49152
float64 entries; native A has G*32 coefficients. Targets require n*192 values
plus masks, covariances need O(n*3D^2+S*3D^3), and each teacher evaluation costs
O(n*R*192+n*3D^2), in addition to the same full197 encoder and all-G native
work. Native initialization is G-blocked, and the batched head keeps every gene
while bounding Hessian/row blocks. All warm, backtracking, covariance and solve
work is additional and charged; no equal-feature/equal-cost claim is hidden.

First execution preserved FAIL after12 passing target properties: the checker
called reset_peak_memory_stats before CUDA lazy initialization. No original14
or model fitting had yet occurred. Correcting checker runtime initialization
left all implementation/dependency sources unchanged. The second attempt passed
30 properties using actual original14 plus ONLY invented A8 counts/full197
roles. Ordered molecule oracles compared384+512 scalar targets with max error0;
independent complete objective and all frontend/A/C gradient reconstruction had
error0. Masks/N0, stable large counts, fixed PSD weights, gamma1=diagonal,
effective per-output penalties, actual three-mode native-batched fits and
fresh-process full/identity query passed.

Actual warm J .658820888419848 -> .649044466305492. Full weighted continuation
.6496165729845995 -> .6447977285142594; identity .649044466305492 ->
.6442280922919017; diagonal .6505374143534837 -> .6457178664266157. These are
different invented training objectives, not a ranking. The G11/R2 fixture used
19.55s and peak CUDA allocated225612288/reserved253755392 bytes. It does not
admit G13538, four real source arrays or scientific fitting. Both goals remain
UNPROVEN. Exact executable/dependency/result pins are in the JSON source record.
