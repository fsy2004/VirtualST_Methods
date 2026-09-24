# B08: derive from task constraints, then check overlap with the literature

**Provenance.** The lead agent saved this record at 2026-09-19T08:39Z (minute resolution; a subsequent clock check read 08:39:57Z), before receiving new concepts from this round's subagents or starting its targeted web search. Knowledge of the B01–B07 literature and mathematics could not be removed. “Independent” describes rebuilding the reasoning from intended use and constraints, not absence of prior knowledge or proof of priority. Neither a novel contribution nor a biological result is established here.

## Start with the research decision

N1 is intended to help select local tissue from a new patient. The key questions are whether expression partitions that look plausible from images preserve the spatial relative changes of prespecified molecular programs and whether individual program/gene levels are predictable. Shared variation must not all be discarded as technical error. N3 is intended to help select regions under a limited measurement budget: how much of a report fails a molecular-effect threshold, whether errors concentrate within a patient, and how much useful tissue remains. Early uses are research sampling, description of spatial heterogeneity, and allocation of orthogonal measurements. Patient-care benefit would require separate clinical endpoint evidence.

## N1 draft: learn relationships while declaring what is identifiable

The observation matrix includes row exposure, patient-by-gene background, and image-by-gene interaction. Only quantities invariant under multiplicative row and column transformations avoid dependence on unknown row/column terms. A four-cell cross-ratio is one basis element; it does not restrict the scientific target to four counts. The full field can express spatial differences for any prespecified gene balance. A separate level branch preserves image-explainable biological magnitude removed by the quotient space.

The difficult question is which relationships can still be supervised without bias when counts are overdispersed or correlated and their common total changes. Two candidates are the already implemented Fisher working conditional likelihood and a conditional moment, `A − exp(delta)B`, based on cross-products under independent count means. The latter can hold for independent NB counts, but correlated covariance shifts it away from the target. General GMM, a two-head network, or double centering alone would be direct transfer, not a new contribution. The task-specific question is whether we can define and check which relationships are worth transferring across patients, beyond supervision with the same conditional moment. Unobserved covariance must not be described as identifiable to manufacture novelty.

The working problem claim is to learn transferable molecular contrasts across patients while preserving observable levels. A writable formula is insufficient to establish a mature method claim. The N1-specific review must revise and test a concrete mechanism. If a simple count model is fully equivalent, stop the originality claim for that implementation while retaining the important problem and considering other justified solutions.

## N3 draft: calibrate the most dangerous reports among allowed research operations

The B06 calibration pays for the cost `I(E)` of the full actual error set `E`. Researchers may submit only reports in `F(X)`, such as sampling regions constrained by number, area, and shape. The full error set may correspond to no feasible operation, so paying for it can be conservative. Feasibility is determined by H&E, physical support, and the prespecified budget; test RNA cannot be used to choose it.

Let `W(S,Y)` be the erroneous area fraction of report `S` under fixed semantics, and let `J_eta(S)` be the minimum perturbation cost required to make that fraction exceed `eta`. Release accepts a report only when `J_eta(S) > q`. A calibration patient has the complete reference outcome, permitting

`T_F(X,Y) = sup { J_eta(S) : S in F(X), W(S,Y) > eta }`, with the supremum of the empty set defined as `0`.

Apply split-conformal ordering to `T_F` across independent patients. On the event `T_F(test) <= q`, every allowed report that passes `J > q` stays below the error-fraction threshold. This argument follows the definition and an existing ordering principle; **it is not a new coverage theorem**. Freeze `F`, geometry, `eta`, and the effect/area target before calibration. Reports within that fixed family may be chosen adaptively by image-based utility, but labels cannot be used to expand `F` or reselect the target.

If B06's `I` is monotone over error sets, every truly bad report has a subset of `E_actual` with `J_eta(S) <= I(E_actual)`. Consequently, `T_F <= I(E_actual)`, and, under the same quantile rule on the same calibration patients, `q_F <= q_I`. This is a containment result about feasible report families. It does not establish monotonic utility for a greedy selector, a nonempty release, or empirical superiority.

The main algorithmic obstacle is a max–min calibration score `T_F` with a true-error constraint and a deployment minimum `J` over weighted error sets. For trees, finite window libraries, and budgeted multi-ROI selection, can shared-reference low-rank factors and spatial structure provide scalable bounds in the safe direction? Calibration may use only a proven upper bound on `T`; deployment may use only a proven lower bound on `J`. Reversing these approximations could invalidate the guarantee. Generic conformal risk control, selection, excursion methods, and robust predict-then-optimize may already cover this structure; overlap and strong head-to-head comparisons are necessary. A task-specific solver or a clear efficiency/utility gain would be needed for a method contribution.

The two mechanism slots are N3-A, B06's full-error-set score, and N3-B, this operation-family score. Multiple programs, references, and areas are extension conditions for the same task, not additional novelty modules. Joint selection of multiple programs must enter one patient episode and one joint calibration; separate marginal guarantees cannot simply be combined.

## Status pending literature review

This record establishes the derivation and possible counterarguments. The B08 synthesis records overlap, retained or rejected ideas, and scope. Independent derivation does not rename generic selection calibration as an original contribution. There was no implementation, patient data, clinical-benefit evidence, or conclusion about complexity at scale at this point.
