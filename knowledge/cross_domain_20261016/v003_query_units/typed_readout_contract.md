# Typed generator readouts for one fixed spatial query

2026-10-17. Clarifies the overloaded `T_K(g(draw))` notation in frozen v002.
V001/v002 are unchanged. Only previously acquired originals/code were used;
no model import, new download, scientific data, fit or new model construction.

## Target and dispatch rule

On the SAME base of native support ID x gene ID, define

    Q_ab(x)=(a^T x)(b^T x), D_ab(x)=sum_l a_l b_l x_l,
    T_ab(y)=Q_ab(y)-D_ab(y).

K denotes a fixed weighted/normalized sum of these terms; all formulas extend
linearly to K. The measurement premise E[Y|Lambda,H]=Lambda and
Cov(Y|Lambda,H)=diag(Lambda) implies

    E[T_K(Y)|H] = E[Q_K(Lambda)|H] = F_K(H).

Conditional independent Poisson capture is sufficient. This identity connects
two different sample types; it does not make their per-draw readouts identical.
**Use T on observed-count draws, Q on latent-intensity draws.** An integer-valued
atom can still be a latent intensity: semantic type, not numeric dtype, decides.

| Declared output type | Correct readout for the named target | Required qualification |
|---|---|---|
| Actual native measurement Y | T_K(Y) supplies the observed evaluation label | Strict nonnegative integer units, complete active mask and actual-measurement ancestry |
| Model draw in native observed-count units Y^(s) | Mean_s T_K(Y^(s)) predicts the observed corrected query | Model readout, never truth; interpretation as F requires the measurement premise and fitted query-moment accuracy |
| Latent captured-intensity draw Lambda^(s) | Mean_s Q_K(Lambda^(s)) predicts the latent query | No shot-noise subtraction; give the latent/observation model and captured-assay unit |
| Conditional raw mean mu(H) | Q_K(mu) is the mean-product baseline | Neither a sample nor a full moment; no D(mu) subtraction and no implied residual covariance |
| Transformed observed-signal draw R^(s) | Evaluate the declared query in R units, or invert EACH draw if the complete inverse is available | A transformed observation is not automatically a latent intensity |
| Continuous inverse-log count surrogate X^(s) | A separately named polynomial surrogate readout can use Q or T with its target explicitly declared | Never pass it to the strict native-integer label interface or label it an exact native count/intensity draw |
| Deterministic decoded map c(H) | Explicit point-map plugin, e.g. Q_K(c), scored as a predictor | Greedy decoding is not an MC draw or a conditional mean; T_K(c) would be a different declared plugin, without an unbiasedness guarantee |

Actual measurement labels and generated samples need separate provenance/role
tags even when both are integers. Generated count samples never become measured
truth labels. Predicted scalar expectations/intensities may be floating point.
A continuous surrogate may be a declared point forecast under fair squared risk;
it need not be discretized merely to compare prediction error. Its separate
readout must not impersonate strict native-integer truth or an unbiased latent
law. Do not silently round/clamp it to satisfy a label validator. Projection/
quantization changes the generated law and needs a transform ID. Invalid/missing/
empty queries stay unavailable; observed zero stays valid. Never zero-fill a gene.

## Same-model observation versus latent expectation

Suppose a fitted model supplies a joint law p_theta(Lambda,Y|H) with the stated
measurement moments. Two MC estimators have the SAME model expectation:

    q_lat = mean_s Q_K(Lambda_s),
    q_obs = mean_s T_K(Y_s), Y_s sampled from p_theta(Y|Lambda_s,H).

Moreover E_theta[T_K(Y)|Lambda,H]=Q_K(Lambda), so the latent readout is the
Rao--Blackwell version of the corrected observation readout. It avoids added
measurement noise. Their equality concerns the fitted model, not agreement with
the true tissue law. To predict the *uncorrected observed product* instead, use
Q_K(Y_s), or its conditional expectation Q_K(Lambda_s)+D_K(Lambda_s).
Applying T_K to intensity draws subtracts the mean overlap term incorrectly.

For residual measurement covariance Sigma instead of diag(Lambda),

    E[T_ab(Y)|Lambda,H]
      = Q_ab(Lambda)+a^T[ Sigma-diag(Lambda) ]b.

Thus the model observation/latent expectations differ by the expected displayed
term. Shared capture remains part of captured intensity (and can enter squared);
this correction does not recover capture-free biological interaction.

If the conditional measurement mean is m instead of Lambda, the general identity
is E[T_ab(Y)|H]=E[Q_ab(m)+a^T Sigma b-D_ab(m)|H]. Both mean and covariance
mismatch then matter; subtracting diag(Lambda) would miss a diagonal difference.

A generator fitted ONLY to observed counts has no automatically identified latent
intensity samples. Its well-defined readout is E_theta[T_K(Y)|H]. It can estimate
the true F without an explicit latent decoder if its raw observed query moments
match the true observed law AND the true measurement premise holds. These are
separate conditions. For a continuous surrogate, define the approximation bias
as E_theta[T_K(X)|H]-E_true[T_K(Y)|H]; none of the inspected objectives guarantees
that this bias vanishes. Small transformed-space MSE or distributional resemblance
does not establish raw exponential moments. Finite MC expectation/variance must
be checked or assumed before reporting MC standard errors; those errors concern
numerical sampling, not patient generalization or biological calibration.

Q_K(X) is instead the uncorrected fitted product. It may be a separately declared
point forecast for F, but is not the same model's corrected observed-query
expectation when D is nonzero. Fair forecast scoring does not certify law semantics.

Query averaging also has a finite-S trap. For iid PAIRED draws (U_s,V_s),

    E[mean_s(U_s)*mean_s(V_s)|H]
      = E[U|H]E[V|H] + Cov(U,V|H)/S.

The correct joint-product expectation retains the full covariance. Averaging
first shrinks it by1/S; independent draw sets erase it entirely. Form Q/T within
each same-field draw, then average. PSSD distinct-support factorization is the
special zero-cross-covariance case, not a rule for STFlow or same-support genes.

## What each inspected generator fits

**STFlow, official880c2ee...:** its default target is log1p of loaded h5ad.X,
with MSE denoising/flow training. No latent-intensity decoder or Poisson capture
likelihood is fitted; ZINB is the **source prior**. If X was raw captured counts,
the intended distributional target is transformed observed counts. The finite-step
neural output is continuous; expm1(draw) is an observed-count *surrogate*, unless
a discrete count-generating map is separately specified. The official sampler
returns one joint field draw and no analytic moment. Preserve that joint field
when forming each query. For an observed corrected-query comparison use a typed
surrogate T readout with the bias above; do not route it through the native-integer
target API. For an actual model of latent intensity use Q, but simply renaming
STFlow's output does not create that model. Default log1p alone is invertible;
unverified preprocessing of stored X still prevents an automatic raw-unit claim.

**PSSD, default progressivec25e7ce...:** the target is
R_ig=log(1+1000 Y_ig/T_i), with T_i over the loaded normalization catalogue.
The learned flow outputs normalized observed-signal surrogates, not intensity or
raw count draws. Faithful readouts may target Q_K(R), or another explicitly fixed
normalized/proportion functional. Poisson diagonal subtraction is not valid in
R/proportion units merely because the original assay contains counts.

For raw recovery one needs joint draws of (T_i,R_i), since

    E[Y_ig|H]=E[T_i*(exp(R_ig)-1)|H]/1000.

An H-only mean total times an inverse-transformed mean log signal does not supply
this joint expectation. The source contains no total generator. Held RNA totals
can define normalized scoring truth; they cannot rescale deployment predictions.
The explicitly refitted `PSSD-count-log` alternative targets log1p(raw counts),
then uses the same per-draw surrogate qualification as STFlow.

The audited default PSSD has independent row noises and row-wise inference.
For distinct supports, a fixed query in its R units factorizes into products of
model means. Deterministic inverse maps applied separately to those rows retain
factorization. This does NOT identify a raw-count law from normalized R alone:
adding a shared/random total process may create raw cross-support dependence.
Same-support genes can already be dependent and need a within-row joint readout.

**Alpha Spatial42c8686...:** training uses token cross entropy for serialized
observed-count answers, with selected/omitted-gene semantics. Released temperature0
cell-wise JSON is a deterministic point decode; it is neither an intensity draw
nor an unbiased count mean. Its adjacent-bin program products are point-map
statistics. Repeating the same greedy answer is not a distributional MC estimate.
Any Q/T plugin must retain its actual unit and status; failed/truncated output
cannot become a measured zero. Its nonlinear standardization/permutation-centered
published statistic is a different target from the fixed raw query above.

## Necessary exact counterexamples (constructed mathematics only)

* Y~Poisson(2): E[Y^2]=6, E[Y(Y-1)]=4. The deterministic intensity Lambda=2 has
  Q(Lambda)=4; subtracting its diagonal gives T(Lambda)=2, a downward error.
  Leaving an observed count square uncorrected instead gives the upward error6.
* Y is0 or3 with probability1/2: E[Y]=1.5, but exp(E[log(1+Y)])-1=1. The mean
  of per-draw inverses is1.5. This example concerns a valid count-valued law,
  without claiming that this particular law is Poisson measurement.
* Two supports have equal gene fractions(1/2,1/2) and totals taking2 or6.
  Normalized R is identical in every case. Shared totals give the raw neighbor
  gene product expectation5; independent totals with the same marginal means
  give4. Therefore even normalized-law factorization plus mean total4 does not
  determine the raw query. No new data or empirical mechanism follows.
* A continuous surrogate x=1/2 gives T(x)=x(x-1)=-1/4 for a repeated-base query.
  It is not a native count draw, even though the polynomial can be evaluated.

For the proposed disjoint-program/different-support clinical query D=0, Q and T
coincide algebraically. That removes this particular correction difference;
inverse-transform, normalization-total, point-versus-draw and assay-unit problems
remain. The hub's B-D fitting/E-H adaptive-evaluation draft and retained A1
unavailable ledger are prospective bookkeeping, not an experiment released here.

## Source locators and implementation handoff

Use `literature/cross_domain_20261016/v003_query_units/source_registry.jsonl`.
Essential locators: STFlow formalPDFpp3-5/Algorithms1-2 and pinned
`data/normalize_utils.py:33-36`, `flow/interpolant.py:15-38`, `app/flow/test.py:59-81`;
PSSD training365-370, default model684-729, sampler129-151/194-220 and eval source
cells2-3/5; Alpha Spatial PDFpp35-38/Eqs1-2/9, p41/Eqs15-16 and infer.py75-126.
Existing `critical_math.md` Section1 and direct_query/METHOD.md give the measurement
identity and intensity readout; those frozen files are not modified.

A readout record must bind output_kind, role(actual_measurement/model_draw/point),
target_estimand, unit/assay, transform and normalization
catalogue, any total model, ordered native IDs/genes, query/mask identity, draw
and MC schedule, projection/quantization, and source/checkpoint ancestry. Dispatch
observed_count->T, latent_intensity->Q, conditional_mean->mean-product, normalized
signal->declared normalized query, continuous surrogate->explicit surrogate rule,
point decode->declared point plugin. Reject unknown type, unavailable inverse or
incompatible unit before scoring. No silently inferred latent semantics or new
scientific fitting is authorized by this contract.
