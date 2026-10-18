# PMRI root refinement: exact moment adjoints and a bounded training transaction

2026-10-18 / ROOT V015 / D258. Routine mathematical/implementation integration of
the complete critical PMRI construction, not a new scientific direction. Source
cmqr_internal_refinement_v003.md equations5-10 remains intact. This record derives
an executable streamed gradient and finite-precision/finalization rules. No source
implementation, numerical test, fit, real data, base weights or server is used.
Standard chain-rule/VJP identities and patient-balanced squared-risk algebra are
foundations, not claimed novel mathematics. No mainline or real study is selected.

## 1. The concrete implementation problem

All relation codes depend on the CURRENT adaptable image encoder and probe reader.
Detaching a saved post-tail feature/cache changes the objective gradient. Keeping
every reference image graph until every query/reference-patient branch finishes
can instead require large graph storage. The critical construction proposed
streamed sufficient moments with deterministic recomputation; the following makes
its adjoint and transaction exact in real arithmetic.

For one observed patient/gene set O, n=|O|>=2, let x_i=zeta_i be its vector-valued
image probe and y_i the fixed observed native count. Define

 a=mean_i x_i,  v=mean_i (x_i-a)^2,
 b=mean_i y_i,  C=mean_i (x_i-a)(y_i-b).

All products in v,C are coordinatewise; counts/masks are fixed supervision. Let
A,V,D be the TOTAL downstream loss adjoints dL/da,dL/dv,dL/dC from every query
patient that uses this reference. They include the complete relation encoder,
its asinh(C/c0), null-code subtraction and the native-mean branch aggregation.
Then the exact reference-image adjoint is

 dL/dx_i = A/n + 2*V*(x_i-a)/n + D*(y_i-b)/n.                 (R1)

This follows from sum_i(x_i-a)=0 and sum_i(y_i-b)=0. There is no derivative of y
or missingness to estimate. For zeta=[u,u^2], split its adjoint into g0,g2:

 dL/du = g0 + 2*u*g2.                                      (R2)

Different genes can observe different supports. Compute (R1) for each actual
O_pg, sum its contributions for a support, and send that TOTAL VJP through the
probe/image graph once. Never insert a missing count as zero. A gene with n<2
uses the declared unavailable zero code and receives no reference-moment VJP.
Flags for exact constant coordinates must be assessed on the common observed
set BEFORE a rounded mean is treated as evidence of nonzero variation.

## 2. A complete update at one fixed parameter state

1. At Theta_t, compute reference probe/moment VALUES without retaining reference
   image graphs. Retain only the small a_pg,v_pg,C_pg,b_pg,n_pg inventories and
   immutable observed-set identities. Frozen preblock11 prefixes are reusable;
   selected late features/probe outputs are recomputed at Theta_t.
2. Make a/v/C detached differentiable leaves. Run Phi(a,v,asinh(C))-Phi(a,v,0)
   with the actual current shared relation-network parameters. Both evaluations
   are deterministic during training as well as export: an independent dropout
   mask would break the exact null-relation identity. Store no target-patient
   demonstration in a query's forward context. Recompute this small Phi graph
   for each query case/backward while reusing the same moment leaves; do not
   reuse an already freed autograd graph or replace a live code with a detached
   cached code. Moment-leaf gradients accumulate across these fresh small graphs.
3. For each query patient q, compute the direct path and all p!=q conditional
   reads at Theta_t. Form the complete reference-mean prediction BEFORE its
   squared loss. Apply exactly 1/(P*n_obs,q), global numerical scale and the
   declared direct curriculum. Backpropagate query graphs and Phi parameters;
   accumulate moment-leaf adjoints A,V,D over ALL uses. Summing losses of single
   sampled reference branches is a different objective.
4. Recompute each reference support/probe graph at the SAME Theta_t and fixed
   transform/dtype. Use (R1)-(R2) to backward the accumulated reference VJP.
   Discard each case graph after use. If a module is shared by the query and
   reference paths, its gradient is the sum of both paths, not two updates.
5. Add the single declared regularizer, clip the complete gradient, and propose
   ONE optimizer step after all query AND reference passes. Snapshot/commit
   selected parameters and optimizer state together. A deadline reached during
   either partial accumulation discards that gradient and leaves the accepted
   training state unchanged. No query-only update is a completed PMRI update.

The moment leaves and their adjoints are computational temporary state, never
prediction artifacts. This removes the requirement to retain every reference
image autograd graph simultaneously. It adds a recomputation pass, not free
compute; count moment forwards, query/conditional reads, reference VJP forwards/
backwards, null reads, rejected work and final compilation separately. Reference
branches and genes can stream, but the upstream derivative of the COMPLETE
mean loss must be fixed before their VJP is applied. Parameter changes between
passes, stochastic recomputation or chunk-local moments invalidate (R1)'s use.

## 3. Numerical arithmetic and export are part of the algorithm

A stable finite-precision implementation should center each observed set using
an anchor: x_i-x_first and y_i-y_first, then subtract their means. This gives
exact zero centered vectors for exactly constant inputs and avoids the difference
of large second moments. Preserve full float64 moment accumulation and the
explicit differentiable image32/head64 bridge when adopting the existing
precision convention. Reject nonfinite moments/codes. These instructions refine
implementation of the same real-arithmetic equations; a future code slice must
verify its derivative with an independent tiny dense reference. No such new
check is run now, and no bit-identical floating-point gradient is claimed here.

An accepted TRAINING checkpoint contains weights/optimizer/schedule; a completed
DEPLOYMENT artifact requires final codes freshly compiled from those exact
weights. Reserve compilation/export in total cost. Atomically bind final code,
selected image/head state, panel/recipe and source hashes under one accepted
state ID. A time limit cannot pair old codes with new weights. If finalization
fails, report NO_COMPLETE_PREDICTOR while preserving the training checkpoint.
Do not relabel a direct-only fallback as completed PMRI. This is a genuine
additional state/cost contract relative to the current CMQR package.

## 4. What is and is not inherited from the sources

ROOT independently read original CNP Methods2.2-2.3, PDFpp2-3. The source embeds
paired context observations and conditions predictions from the SAME sampled
function. Patient-excluded demonstrations here can have different capture laws;
only a useful shared relation under the intended population is hypothesized.
No Bayesian consistency, count-scale identification or conditional-mean theorem
is inherited. ROOT also read pinned GenAR code580-657/782-905 and TRIPLEX113-232;
remaining original depth is the critical helper's qualified read record.
Primary CNP: https://proceedings.mlr.press/v80/garnelo18a/garnelo18a.pdf

For fixed fitted state and identical observed entries, the count-space mean
identity is exact:

 mean_p(f_p-y)^2 - (mean_p f_p-y)^2 = mean_p(f_p-mean f)^2.

It bounds the mean predictor by the AVERAGE component loss, not the best
component or the adapted direct model. A nonlinear decoder of the mean code
has no corresponding equality. Correlated biases and finite-patient overfit
remain. Training episode exclusion removes that patient's demonstrations, while
its labels still train shared weights; it is not an OOF evaluation.

The hidden-scale law in the critical packet is correct: Y=S(a+b*x), S=1 or3
independent/equiprobable, integer a>|b| and x=+-1. E[Y|H]=2(a+b*x), conditional
irreducible squared error=(a+b*x)^2. Other patients cannot identify the new S.
The direct predictor can represent this population mean. This losing case is
retained, not repaired by more references or a larger encoder.

## 5. Current disposition and next internal task

PMRI is accepted as a complete INTERNAL alternative for further algorithm work,
with current CMQR and CCCT preserved separately. Its stronger fitted state must
be matched by the same-code output-only control and a credible adapted direct
model. Extra read compute also needs a fair comparison. No demonstrated useful
effect, source implementation or real-run queue follows.

Next ordinary construction is a NEW source contract for the relation compiler,
current-state streamed VJP and joint code/predictor export, grounded in (R1)-(R2).
Preserve the completed native_query_v001 package and its38distinct constructed
contracts. Further source/check work answers concrete implementation questions;
real validation remains grouped after algorithm maturation under D253.
