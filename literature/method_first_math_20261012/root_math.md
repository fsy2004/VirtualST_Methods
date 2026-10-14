# Divergent mathematical audit: response, observation and source transfer

2026-10-12, D155/D156. Source reading and analytical derivation only. This note does not select the mainline. Six newly acquired primary mathematical papers were read at selected original sections/equations, not complete scientific cores. Eight source rows include one cached-lineage indexed reread and one failed-access lead. Twenty-four actual queries; 4,716,311 new PDF bytes. root_sources.jsonl and root_search_log.json contain identity, depth, access and scope. PDF/fulltext/render payloads stay ignored and are not redistributed.

## 1. A useful response target, with a narrower information claim

For positive expected captured counts on a declared single-assay panel, write

    log mu_ig = a_i + b_g + S(x_i,q_g) + o_ig.

Row/column terms may combine measurement and biology. For two supports i,j and genes g,h, the rectangle functional is

    delta = log mu_ig - log mu_jg - log mu_ih + log mu_jh
          = L(S) + L(o).

This exactly cancels separable row/column scaling. It does not isolate biological state from unknown gene-by-location capture, and it intentionally discards common-mode biological abundance changes. A learned quotient concerns observed relative association; latent biology is not identified by naming the quotient. Baseline abundance remains necessary for absolute prediction.

Under independent Poisson counts with means a_i b_g exp(S_ig+o_ig), conditioning both table margins yields the familiar Fisher noncentral hypergeometric law:

    P(T=t | margins, delta) proportional to
        choose(C_g,t) choose(C_h,R_i-t) exp(t delta),
    max(0,R_i-C_h) <= t <= min(R_i,C_g).

The exact score of its negative log likelihood is E_delta[T]-T and the second derivative is Var_delta[T]. Singleton supports contain no response information. Global or row-shared gamma exposures can still cancel; independent cell-by-gene NB and program-specific mixture amplitudes generally do not. This is a modeling boundary, not an automatic overdispersion veto. Overlapping rectangles form a composite objective, not independent data or a full calibrated joint likelihood. Conditionalization may discard information and efficiency, as Reid's selected source explains.

Geenens' original discrete-dependence constructions confirm that positive table association is a known equivalence class under row/column scaling. Fixed/uniform-margin I-projections and IPF are known representatives under support conditions. A sampled zero is not a structural zero; adding a pseudocount and balancing raw data changes the observed problem. Positive predicted rates permit a quotient convention, but do not make data invariant to exposure: changing capture changes the actual counts and available information. No claim of a new probability primitive is available here.

## 2. A nontrivial construction remains possible, but not mandatory

The response_operator package goes beyond merely replacing MSE with this law: it proposes a nonlinear jointly learned image-gene geometry, a kernel induced on deployed response functionals, patient/gene-block training episodes, and a frozen-response additive calibration stage. Its construction is explicit and uses known kernel and implicit-differentiation mathematics. Same-capacity nonlinear gene-query models and ordinary conditional-response training are strong controls. Nonseparability relative to a fixed-output linear model of coregionalization is an algebraic difference, not proof of a new model class relative to all deep kernels or superior accuracy.

DeepSpot-M already has context-conditioned cross-attention, modality routing and gene-dependent output heads. Existing models are not universally static or unable to represent context. Chen/Hicks v2 already includes a gene-PCC term in decoder training and reports selective spatial gains alongside strong abundance gains. The remaining learning question is why useful response does not transfer broadly and whether a task-specific geometry/objective improves it. Its causal explanation remains a hypothesis. The candidate is a serious option, not the winner inherited from D154.

## 3. Cross-platform/source learning: consequential, but a less identified repair

STP-Bench's separately pinned selected source reports negative transfer under pooled BRCA/LUAD/PRAD training on its declared external breast test. DeepSpot-M and Morpho-FM report positive cross-cohort/platform outcomes, so failure is not universal. Different biology, assays, panels, preprocessing, balance and representation are competing explanations. A marginal feature-alignment penalty cannot identify which explanation applies.

A native observation contract can be written as

    Y_sjg | H_s ~ Obs_sg( integral_Rsj q_sg(u) lambda_g(u;H_s) du ).

Known panel masks, supports and independently anchored exposure can enter Obs. Unknown gene-by-location q and lambda have a product ambiguity. Multihead assay decoders, missing-gene masks, shared latent functions and nuisance calibration are ordinary direct treatments. Calling a decoder an observation operator does not resolve unknown q or become a major method by itself.

Two analytical cases bound any proposed source correction:

* If mu_sg(x)=c_sg exp(S(x,q_g)), a source-specific gene offset can remove the scale difference when it is estimable from legal training data. A complex adversarial invariant representation is not required for this case.
* If image distribution is identical in two sources but gene rate is exp(x) in one and exp(-x) in the other, an unknown target source cannot be inferred from H alone. Unlabeled target images provide no response sign. Extra source metadata or a justified transport relation is required; a larger model cannot identify it.

Zhao et al.'s original Sec4.1 constructs the corresponding classification warning: perfect feature alignment plus small source error can still give large target error after a noninvertible representation aligns incompatible labels. The selected theorem is classification and is not transplanted as a VirtualST count-regression guarantee. Ben-David et al.'s selected assumptions/setup likewise bound unrestricted adaptation; proofs were not fully read. These sources motivate preserving response information and stating source assumptions rather than defaulting to adversarial alignment.

A feasible direct learning alternative is source/panel-conditioned regression with held-source training episodes and explicit native observation heads; a stronger method would need a identifiable task-specific correction beyond generic mixture-of-experts, group-DRO or domain conditioning. Current reading supports an important problem, but not yet a better constructed mainline than response transfer or a genuinely different inverse method. Retain it in the broad comparison with this uncertainty visible.

## 4. Integration criteria

Compare the count-process, response-geometry, inverse/resolution, reference-space and efficiency constructions by the same questions: what author-observed deficit exists; what exact equation/algorithm can change it; what strongest direct treatment already does; what useful capability could change; and what failure regime survives. No arbitrary numerical score or requirement for an unprecedented theorem. Established mathematics can support a substantial new task method. Conversely, a new label or denser output is insufficient.

Public existing fine measurements can train/assess a resolution method without new wetlab work. Native counts are captured RNA, not absolute intracellular abundance. A full-output NG matrix has an unavoidable output cost even if latent inference is cheap. Image information limits and source/panel masks must appear in the candidate itself. Detailed cohort calibration/confirmation/benchmarking stays deferred at this method-discovery stage; only minimum mathematical error checks are needed now.
