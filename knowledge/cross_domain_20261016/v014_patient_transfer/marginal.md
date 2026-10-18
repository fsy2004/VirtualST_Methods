# V014: marginal transfer and the H-only patient-context boundary

2026-10-18 / LITERATURE V004 / PLAN8.09-D247. Targeted original-source reading,
completed after hub actual-ID registration and explicit ACKCONTINUE. This note
supports the hub's existing native-transfer construction; it creates no competing
estimator, source slice, scientific run or selected mainline.

## Identity, reuse and actual depth

Gilles Blanchard, Aniket Anand Deshmukh, Urun Dogan, Gyemin Lee and Clayton Scott,
*Domain Generalization by Marginal Transfer Learning*, JMLR22(2):1-55,2021.
[Official landing](https://www.jmlr.org/papers/v22/17-679.html) was refreshed on
2026-10-18 and confirms title/authors/year/article/pages and the linked code.
The [official PDF](https://www.jmlr.org/papers/volume22/17-679/17-679.pdf) was already
acquired by V003:1130420B, SHA256
`5852b71fbc6b90e865696e9089d99a67bd3cdf1b5fed3b18e4002988acd727a3`,55pages.
No paper was reacquired. First-page text gives submitted11/17, published1/21 and
CC-BY4.0. Cached PDF/text/renders remain in the assigned ignored work prefix.
The older conference study is one lineage. arXiv1711.07910 is a handoff lineage
pointer; no arXiv revision was accessed or equated to these journal bytes.

Earlier reading records and V003 selected text were reused, with their gaps
retained. V004 directly read text on PDF/printed pp5,6,8-10,17,18,22,24 and
actually viewed original-page pixels5,6,10,14-16,22,24. Footers confirm that these
PDF page numbers equal printed page numbers. Eight125dpi Poppler renders are
pinned in `marginal_sources.jsonl`; formulas, quantifiers, loss assumptions and
prediction inputs were legible. The complete cached text is169525B, SHA256
`28b655df683cb0baa6aa2e0c274346bc1c784531dd70e3fad31f867e32433018`.
Selected new extraction used existing Python3.12/PyMuPDF1.27.2.3 after the bundled
Python lacked fitz; UTF-8 output corrected a console encoding error. No install
or scientific import occurred. Neither failed attempt produced source evidence.

The on-page Lemma9 proof and Lemma10 argument were read; the statements and
on-page arguments around Theorems11/13 and Corollary14 were inspected. Appendix
proofs, referenced external theorems, full experiments and approximation theory
were not independently audited. The linked author implementation was not read,
cloned, imported or executed. This is targeted reading, not all55pages deeply read
or an independent proof/replication of universal consistency.

## Original object and computation

**Source account, pp5-6.** AGM assumes entire task samples S_i are iid; it allows
arbitrary dependence and random size inside each task. The more restrictive2SGM
draws (P_XY,i,n_i) iid from mu times nu, independently separating distribution
and sample size, then draws within-task observations iid conditional on that pair.
Spatially dependent spots need not satisfy2SGM. AGM's independent task draws also
remain a substantive assumption about patients/sources; more spots do not supply
more independent tasks.

The predictor is f(P_hatX,p,x): an empirical **unlabelled covariate distribution**
and a local covariate. Eq2 defines task-equal empirical risk:

    R_hat(f) = (1/P) sum_p (1/n_p) sum_s loss(f(P_hatX,p,x_ps),y_ps).

Eq7 adds lambda times the squared RKHS norm. Eq8 uses the product kernel
k_bar((P,x),(Q,z))=k_P(P,Q) k_X(x,z). Eq9 embeds a distribution by
Psi(P)=integral k'_X(x,.) dP(x); Eq10 applies a further kernel K to these embeddings.
The paper distinguishes an injective embedding from a universal prediction
kernel: even the linear inner product of rich embeddings is not universal on
distribution space. Suitable nonlinear kernels are central to its later result.
[pp14,17-18.]

Constant k_P gives a pooled predictor. Under Eq7, unequal task sizes retain
1/n_p weights; ordinary example pooling equals it only for equal task sizes.
A distribution-delta task kernel isolates seen tasks and supplies no transfer
to a distinct unseen marginal. The authors report their intermediate multitask
kernel losing to pooling in their setting; those unreported numerical results
were not independently verified. [p15.] The representer prediction in7.1 compares
the new unlabelled marginal/local input with fitting inputs and their saved
coefficients; it uses no new-task labels. [p22.] This is different from fitting
a new head or a new-patient residual effect using target RNA.

## What the theory permits

The empirical-sample AGM risk and the idealized2SGM risk with access to the TRUE
P_X are different objects. Corollary14 concerns AGM risk as the number of tasks
N diverges and does not require increasing within-task sizes. Results relating
finite bags to the idealized2SGM risk require additional sampling/regularity
conditions. A fixed16-support H context is a finite observed bag; its empirical
mean cannot be substituted for an infinite-sample marginal in a claim. [pp8-10,18.]

**Lemma9, p10:** optimal idealized DG risk is at least the expected per-domain
Bayes risk. P(Y|X)=F(P_X) almost surely is a **sufficient** condition for equality.
The source does not impose it throughout2SGM and does not prove it necessary
for every fixed loss. This refines the predecessor handoff's shorthand that
equality "needs" that condition. For a particular loss, distinct conditionals can
share the same optimal decision. Nevertheless, identical observable H marginals
with different optimal count means create a real H-only ambiguity. An independent,
unobserved capture multiplier cannot be identified by a task descriptor.

Assumption LB requires globally Lipschitz loss in prediction and
sup_y loss(0,y)<infinity. Theorem11 also requires bounded kernels and independent
AGM tasks; universality/consistency add K-Univ (including compact X and universal
kernels) and a specified vanishing-regularization regime. [pp16-18.] Unbounded
raw-count squared loss is neither globally Lipschitz in predictions nor uniformly
bounded at prediction0 across unbounded counts. Finite observed maxima are not
population bounds. A finite learned ridge geometry, rectification and patient
meta optimization do not inherit these kernel guarantees. LB's failure blocks
this direct theorem application; it does not prove inconsistency of our model.

The original experiments use hinge classification and epsilon-insensitive
regression, not positive captured-count squared-loss prediction. Page24 describes
repeated five-fold model selection and boundary grid extension; its exact grouping
is not established by that paragraph. It is not our search budget or proof of
patient-grouped nesting. No experimental gain from that paper is transplanted
into a VirtualST accuracy claim.

## Transfer to the accepted native estimator

**Our interpretation, not a source theorem.** Treat a patient's lawful H-only
context bag as a task descriptor, genes as fixed outputs, and the requested native
support features/geometry as local input. Hub construction uses a fixed16-support
pack, normalized H feature mean m_p, within-case contrasts v_ps-m_p, fitting-only
spans/scales and patient-equal masked raw risk. Context must be fixed independently
of query batching and RNA outcomes; the available support inventories retain
their declared prior selection restrictions. No whole-slide distribution or
RNA-independent tissue sampling has thereby been established.

The current m_p is a first moment of a finite feature bag. It is a restricted
distribution descriptor, not a characteristic kernel embedding. For example,
equal-weight bags {+e1,-e1} and {+e2,-e2} have the same zero mean but different
second moments. This algebraic counterexample establishes a possible information
loss, not a measured failure on our cases or a requirement to add a new module.

The task-specific algorithm remains the hub's existing construction plus its
initialization amendment: rebuild every learned ancestor from OTHER fitting
patients; solve masked, signed, output-coupled ridge with shrunk fitting-patient
offsets; learn allowed outer parameters against excluded-patient projected raw
risk; compose and freeze the final shared B; predict max(0,a*q+X*B) from H/context
and fitting state only. Query offsets and target-RNA calibration are absent.
This adapts source-risk/context ideas to our native units and deployment budget;
the three-source packet does not prove its novelty, transport or effectiveness.

Possible benefit is learning H-predictable patient-scale variation while keeping
local molecular prediction. Losing regimes include identical context with
different count means, unseen morphology outside fitting spans, biased small bags,
few correlated patients, and source shifts not encoded in H. Existing direct
ridge and same-forward ERM comparisons distinguish some added-estimator and
outer-learning effects; every comparison remains under the hub's prospective
card. No new fit/control release is made here.

## Completion boundary

Source-only COMPLETE_STOPPED after these new note/JSONL writes and packet
integration. Eight critical original pages were viewed; original PDF/text and
the two completed helper packets were preserved. No new paper/helper campaign,
scientific source/test/data/model/fit, outcomes, server/GPU, credentials, Git,
canonical/index change, external contact or global-memory update occurred.
