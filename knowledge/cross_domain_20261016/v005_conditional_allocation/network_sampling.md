# V005 network sampling: final-sample conditioning prior-art boundary

Date: 2026-10-17. Finite literature task; one original paper lineage deep-read. No data, weights, fit, model execution, Git operation, canonical write or external message. The supplied task mathematics in `work/research_hub_20261016/next_original_math_v001.md`, Sections 3-4/11-12, is the comparison target. This is a historical-source boundary, not a gain, theorem, exhaustive novelty audit or scientific selection.

## Result and source

**Established operation:** averaging a design-unbiased parent estimator over acquisition histories compatible with the same final labelled observations, preserving unbiasedness and reducing design variance. The present edge/endpoint construction should explicitly credit this operation. **Task-specific work still to assess:** finite cardinal-edge query; unique six-gene native-endpoint observations; geometry-only packet/padding law; probability-weighted compatibility classes; frozen H helper fitted against each final design's exact risk; equal four-endpoint comparison. This source alone establishes neither novelty nor usefulness of that combination.

Steven K. Thompson, *Adaptive Cluster Sampling*. The [University of Copenhagen original-author preprint, May 1989, No. 5](https://www.math.ku.dk/bibliotek/arkivet/preprints-fra-ims/1989/preprint_1989_-_no_5_thompson__steven_k._-_adaptive_cluster_sampling.pdf) was acquired and read. [Published version: JASA 85(412), 1050-1059 (1990), DOI 10.1080/01621459.1990.10474975](https://doi.org/10.1080/01621459.1990.10474975). The publisher's bibliographic/abstract record was found; its full text returned 403. All following section/page locators are for the 1989 preprint, not verified final-version pagination. The two versions are one paper lineage; no claim of text identity.

## What the original actually supplies

- Section 2, printed pp. 6-8 (PDF pp. 9-11): fixed labelled finite population; a probability initial sample; expansion through prespecified neighbourhoods when an observed value meets a criterion. Classical partition clusters are a special neighbourhood case.
- Section 3.3, printed pp. 10-11 (PDF pp. 13-14): D is the final unordered distinct labelled observations. Among the paper's equiprobable initial combinations/sequences, retain those producing D. With compatibility indicators I_g and xi=sum_g I_g, the displayed estimator is `y_tilde=(1/xi) sum_g ybar_1g I_g`.
- Sections 3.5/5.3, printed pp. 13/15 (PDF pp. 16/18): apply the same conditioning to a modified Horvitz-Thompson parent; `Var(parent)-Var(RB)=E Var(parent|D)`. Different unbiased parents can yield different RB estimators because D is incomplete.
- Sections 6-7, printed pp. 18-20 (PDF pp. 21-23): compare expected distinct sample size/cost; unbiasedness is design-based, while superiority over another acquisition design depends on the realised population.

The four key PDF pages 13, 14, 16 and 18 were rendered and visually inspected, including the displayed compatibility and variance formulas. Paper `edge units` are threshold-failing neighbouring **population units**, not the cardinal edges of the current query.

## Exact transfer to this task (our deduction, not a source claim)

Fix the ROI graph, all realised t_e=(A_i B_j+A_j B_i)/2, H, and a helper b frozen outside target acquisition. Let h denote the COMPLETE recorded history, including packet/edge selection and random padding. Let its known probability be w_h, its final observed endpoint set be S(h), and its unbiased parent be

`D_h = mean(b) + a_h^T(t-b)`, with `sum_e a_he=1` and `sum_h w_h a_h=1/N`.

The direct conditional-probability transfer is

`p_S = sum_{h:S(h)=S} w_h`,

`a_final(S) = sum_{h:S(h)=S} w_h a_h / p_S`,

`D_RB(S) = mean(b) + a_final(S)^T(t-b)`.

For every nonzero coefficient, both native endpoints must be observed. This makes the estimate computable from S and its six-gene values. The paper's simple arithmetic average is recovered only for equiprobable compatible histories. Uniformly averaging histories after padding is generally wrong: SRS histories carry `1/[choose(N,m) choose(n-|V(F)|,B-|V(F)|)]`; packet histories carry `p_j/choose(n-|S_j|,B-|S_j|)`. These are the supplied construction's weights, not formulas attributed to Thompson.

With the finite population fixed, `E_design D_RB=T` and the ordinary conditional-variance identity holds for each SAME acquisition law. No iid spots, independent overlapping edges, Poisson model, or correct H prediction is needed. The final covariance is `C_final=sum_S p_S(a_final-u)(a_final-u)^T`, u=1/N, and the exact conditional squared-error risk is `(t-b)^T C_final(t-b)`.

## Comparator and inferential limits

The strongest matched molecular acquisition comparator in this scope is **padded SRS/RB at the same B=min(4,n_active) unique native endpoints**, receiving all six genes at all padded endpoints and recomputing its OWN weighted final-S law. Compare packet/RB versus this control both with b=0 and with the shared legal H family trained for each design's own C_final. The same-history ordinary-parent/RB contrast isolates conditioning; packet b=0 versus SRS b=0 isolates acquisition. The direct 362-column conditional-query control remains an additional task-specific comparator supplied by Section 12.

RB gives a variance ordering only against its own parent. It does not order packet and padded-SRS risks for every t-b, guarantee improvement from the H helper, establish minimum variance among all estimators using Y_S, or make trace(C) a realised-data risk without a residual model. Uniformly averaging all induced observed edges is not automatically the conditional estimator. Native endpoints, not selected edges or orientations, determine the molecular budget.

The computability premise is stronger than writing a conditional expectation: the declared history weights and compatibility relation must be recoverable without unobserved target counts. Geometry-only selection/padding and a pre-frozen H helper satisfy that premise here. If acquisition later adapts to newly observed RNA, condition on the recorded observable state including those values and derive that actual design's probabilities again; do not reuse geometry-only S weights. Arbitrary adaptation need not make S alone sufficient. The paper's outcome-adaptive expansion therefore supplies a foundational inference operation, not a drop-in estimator for this fixed packet design.

## Bounded search and evidence custody

Three targeted web queries were executed on 2026-10-17; see the scoped search log. Alternatives appeared (Murthy symmetrisation, later adaptive-cluster refinements and link-tracing population-size work) but were not deep-read or used as corroborating evidence. Thompson was chosen for direct final-observation compatibility conditioning and an original-author university PDF. The bounded search cannot establish priority or absence of closer literature. No local matching historical source was found in the scoped literature/knowledge/work text search before acquisition. PPI and Active Testing were deliberately not re-read.

PDF: `work/cross_domain_literature_20261016/v005_conditional_allocation/network/Thompson1989_Adaptive_Cluster_Sampling.pdf`; 2,937,702 bytes; SHA256 `6011db0b2c444d46c58ac58f176f69132a3a4aae6ea7a1a71029b089e0cab639`. PDF/full extraction/page text/PNGs remain in the assigned ignored work directory. Search, acquisition/read-depth and completion records are small text files under `literature/cross_domain_20261016/v005_conditional_allocation/network/`. No restricted full text was copied into tracked literature.
