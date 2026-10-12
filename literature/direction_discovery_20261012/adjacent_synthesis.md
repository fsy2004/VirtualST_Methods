# Adjacent virtual technologies: transferable mechanisms and falsifiable direction constraints

Date: 2026-10-12. D151 / PLAN5.10. Requested gpt-6.1-sol/ultra; independent runtime identity unattested. This is a targeted primary-source package, not systematic coverage, a selected algorithm, or scientific validation. The source registry contains nine lineages: six complete core-main-text reads, two substantive partial reads, and one publication/abstract plus implementation-documentation read. Sixteen actual search queries were used within the 40-query / 24-lineage ceiling. Search, access failures, recovered truncations, versions and reading locations are in adjacent_search_log.json and adjacent_sources.jsonl.

The most consequential transfer is to make the molecular observation contract part of the learning problem: the model should predict a declared biological quantity at a physically supported spatial scale, while capture, support and registration belong to the observation model. A generative architecture or consistency detector is not itself the new contribution. Under strict H&E deployment, this could improve supervision fidelity and source transfer, but an independent same-information baseline may absorb the entire effect. When morphology leaves useful molecular state unresolved, an inexpensive measured molecular input offers a different and potentially more consequential cost-versus-accuracy contract. Its assay feasibility and total cost must be established before it can become the mainline.

## What was actually read

| Lineage | Core depth | Essential transferable principle | Boundary that changes the VirtualST interpretation |
|---|---|---|---|
| [AQuA](https://www.nature.com/articles/s41551-025-01421-9) | Complete core including Methods; all supplement extracted text, no supplement visual audit | Train failure detection against task-specific error families and challenge unseen families | Kidney test has three patients; virtual lung test one. Model/checkpoint failure classification is not molecular correctness. |
| [HEX](https://www.nature.com/articles/s41591-025-04060-4) | Complete core including Methods; README workflow only | Match supervision to measured support, inspect alignment, and validate downstream use separately | Ten training patients versus many nested tiles; fine prediction uses a separately trained fine-window target. |
| [HistoPlexer](https://www.nature.com/articles/s42256-025-01074-y) | Complete core including Methods; README/config and actual LICENSE | Account for serial-section mismatch; assess joint marker structure and failures | B/T confusion and co-localization overstatement survive realistic generation. Serial pseudo-cells are not exact cell pairs. |
| [CellOT](https://www.nature.com/articles/s41592-023-01969-x) | Complete updated core including Methods; correction text unread; README only | Distributional estimands need distributional objectives and held-out contexts | Molecular basal-state input and minimum-effort geometry are necessary assumptions; a good distribution match does not identify real cell trajectories. |
| [2025 simple-baseline benchmark](https://www.nature.com/articles/s41592-025-02772-6) | Complete core including Methods | Strong simple models and identical information budgets are indispensable | Evidence concerns specified cancer-cell-line intervention tasks, not all virtual-cell models or future methods. |
| [2026 calibrated-metrics benchmark](https://www.nature.com/articles/s41587-026-03307-w) | Complete core including Methods | Check whether positive measured controls can outperform negative controls on the intended endpoint | Evaluation-only duplicates cannot be deployment inputs; metric sensitivity is distinct from model efficacy or calibrated uncertainty. |
| [State](https://pubmed.ncbi.nlm.nih.gov/42673963/) | Published metadata/abstract and selected README; full publisher/bioRxiv/OpenReview access failed | Cell-set conditioning provides a relevant contemporary comparator | Published in Cell in 2026; RNA-input capabilities must not be promoted to H&E-only capabilities. |
| [Stack](https://pmc.ncbi.nlm.nih.gov/articles/PMC12803207/) | All narrative Introduction/Results/Discussion; Methods paragraphs46–100 of175; full-core=false | Prevent cross-cell imputation shortcuts; condition on informative population context | RNA prompt and query profiles supply condition information. Rare/weak states and reversed epithelial cytokine responses remain limitations. |
| [DGR](https://www.nature.com/articles/s41467-026-71038-2) | Results/discussion/selected Methods, full-core=false | Keep nuisance registration from absorbing errors in the desired predictor | Shape preservation can constrain virtual stains; no analogous deterministic H&E-to-RNA correspondence is established. |

Code inspection was documentary, not reproduction. HistoPlexer’s repository LICENSE is CC BY-NC-ND4.0; State’s README distinguishes CC BY-NC-SA4.0 code from a separate noncommercial weights/output license and acceptable-use policy. CellOT’s repository identifies BSD-3-Clause. AQuA release metadata was read but its repository fetch failed; HEX has no license surfaced in the inspected root listing/README. These observations do not establish that unrestricted implementation reuse is permitted. No models, arrays or scientific programs were loaded.

## Information is the first transferable constraint

Let X denote the deployment H&E image, R an explicitly permitted reference or measured context, and Y a molecular target. For a fixed learned pipeline F, its output F(X,R) cannot add information beyond (X,R). Extra virtual modalities can supply useful representations and supervision, but their benefit must survive direct H&E controls that receive the same pretrained encoder, molecular training labels, capacity, training budget and spatial context.

This has three operational consequences.

1. **Virtual appearance and molecular location are different estimands.** If a method produces the correct distribution of expression but permutes molecular profiles among image locations, a distributional score can remain good while local molecular resolution is destroyed. Evaluation must test the spatial or cell-paired quantity that the intended use requires.
2. **Consistency and correctness are different propositions.** An invertible wrong mapping can have a perfect forward–backward cycle. A trained failure classifier may still be useful, but its error labels must be independently measured for the intended molecular deployment. AQuA-style stability is not a witness of hidden RNA truth.
3. **Reference support is an empirical condition.** A donor atlas or a cell-set prompt cannot supply a state absent from its available information merely because it is large. Predictive generalization requires useful state information in the permitted inputs, not just a plausible output distribution.

The protein/staining papers make the following measured distinction useful for VirtualST: geometry, staining artifacts and marker imbalance can be modifiable causes of error, while morphologically ambiguous molecular identity remains an information limitation. A loss that accommodates registration can improve the former without solving the latter. In particular, the stain-transfer premise that the ideal target has the input’s geometry cannot be imported as a premise that tissue appearance determines every transcript.

## Task-specific transfers that deserve further consideration

### T1. Molecular support and measurement-aware training

**Defect to verify.** Strong H&E predictors may suffer because their labels combine capture variation, RNA count noise, mismatched image support and uncertain registration with biological variation. The current adjacent papers support these as plausible mechanisms, not a field-wide observed VirtualST deficit. Verify their contribution on a defined task before claiming they explain poor prediction.

**Object.** For location u and gene g, let λ_g(u) be the declared latent molecular intensity and K_{s,i,φ} the assay support kernel under registration φ. A possible count observation model is

Z_{s,i,g} | λ,φ,c ∼ NB(c_{s,i,g} ∫ K_{s,i,φ}(u) λ_g(u) du, θ_{s,g}).

Here c includes capture/efficiency only to the extent independently justified. This equation is a hypothesis, not a measured law or an identifiable factorization. Capture and biological intensity can be confounded; registration can absorb biological mismatch; a free λ can overfit. The predictor’s estimand must remain explicit: under H&E-only deployment it may estimate a conditional molecular mean, not each patient’s inaccessible latent state.

**Required task-specific change.** Separate the physical support/noise of supervision from the support requested at inference. Restrict nuisance kernels using image-only alignment, registration checks or repeats rather than allowing them to deform RNA until the proposed method wins. Match gene/assay normalization, fit nuisance parameters inside the training boundary, and carry uncertainty about support into evaluation.

**What could actually improve.** Higher paired expression accuracy at the same support, better transfer between sources/assays, or useful molecular localization that survives independent fine-support measurement. Faster drawing or denser pixels are not these gains.

**Strongest absorbing alternatives.** Same encoder plus direct count/robust regression, multiscale loss, image jitter/registration augmentation, fixed measured support operators, linear/kernel or spatial regression, and the strongest recent VirtualST predictor under the identical label/inference budget. A common field with a quadratic observation loss can be exactly ordinary regression with an induced objective. A likelihood and an operator are not sufficient novelty.

**Minimal falsifier.** On fresh known-patient material with fine measured RNA and matched H&E, derive coarser observations while retaining untouched fine-support targets. Compare the proposed observation model with direct matched-support controls. Reject its central mechanism if fixed operators or robust regression explain the gain, if gains disappear under correct support/alignment, or if fine localization improves only visually. A deliberately wrong registration kernel must damage the relevant measured endpoint; otherwise the claimed correction may be inactive.

**Disposition.** Worth investigation as a mechanism family. NONE as a distinct new method if the matched conventional objective fully absorbs it or relevant error is not consequential.

### T2. Measured context for molecular ambiguity at lower total cost

**Defect to verify.** There may be clinically or scientifically relevant transcripts/states whose variation remains unresolved by morphology and authorized reference information. This must be demonstrated on the proposed biological target and independent patients. Protein-marker confusion is motivating adjacent evidence, not proof for a particular RNA panel.

**Object and deployment.** Predict a specified molecular quantity using H&E plus a small explicitly measured target-patient molecular context. This changes the information contract. A sparse inexpensive RNA panel, selected region, or other actual molecular action could anchor otherwise ambiguous state; its precise assay, support, failure rate, fixed costs and selectable actions remain unknown.

**Required task-specific change.** Learn what each measured action resolves about the requested molecular quantity, and allocate actions or panel coverage against total cost and a measured accuracy requirement. A value-of-information policy must use deployable uncertainty and cannot inspect the target field when choosing actions. Query-relevant state acquisition differs from merely fitting a better-looking transcriptome atlas.

**Useful claim if successful.** The full episode uses less realized cost than the best matched acquisition/reconstruction procedure while achieving the same independently measured quality and support. If only prediction compute falls, claim computation savings. If a cheaper assay changes the output’s biological coverage, state that reduced scope.

**Strong competitors.** Direct measurement of the requested quantity; fixed/random/stratified panels or regions; nearest measured-context transfer; linear/GP regression using the same H&E and molecular labels; strongest measured-input VirtualST reconstruction; active sensing or gene-panel methods with the same action space. Cheap-policy controls must receive the same measured information and fit opportunities.

**Minimal falsifier.** First verify a real action menu and cost schedule. Then, under a prospectively bounded episode and independent measured targets, compare measured-context benefit and action selection separately. Stop if cheap inputs add no useful signal beyond H&E, fixed selection reaches the same cost/quality frontier, direct query measurement is cheaper, or the action menu cannot be physically executed.

**Disposition.** Potentially consequential because new measurements can resolve missing information. It requires the user’s material deployment choice and new claim-dependent data/resource authorization. No acquisition, fit or selected mainline is released by this document.

### T3. Contextual distribution learning for strict H&E deployment

**Defect to verify.** A local image patch may miss image-visible neighborhood or whole-tissue information that predicts molecular heterogeneity. Modern virtual-cell models motivate testing context, but they demonstrate it using RNA. They do not establish that image neighborhoods contain the needed state information.

**Required change.** If context is retained, define which H&E context is available at deployment and the useful paired molecular target. Train against the molecular observation object with missing-context and source controls. Whole-slide sets are not exchangeable cell populations; spatial position, tissue support and patient dependence must enter the contract.

**Strong absorption.** Same-information neighboring/global image pooling, standard set/graph models, larger image crop, or direct multioutput regression may explain all benefits. The project already has historical pooled nonlocal relation, donor-transport, signed-field and report-law families; a cell-set name does not revive or distinguish them.

**Falsifier.** Patient/source-held-out molecular benefit must exceed the best direct context control. Shuffled, irrelevant or duplicated context must test the proposed source of information. If only more labels, capacity or a standard pooling operator explains the result, classify it accurately and return NONE as a distinct paradigm.

**Disposition.** A hypothesis about useful inputs, not a recommendation to build a foundation model. This route remains compatible with strict H&E accuracy work but currently lacks a demonstrated task-specific mechanism.

## Measurement-sensitive validation is infrastructure, not the algorithm

The two perturbation benchmarks together motivate a prospective endpoint audit with both strong negative controls and independent measured positive controls. For VirtualST, positive controls could include repeat measurements or an independently split capture process where the assay assumptions justify that split. A second set of counts from the same biological material assesses technical repeatability; it does not create more independent patients or untouched confirmation.

The audit should establish that the endpoint rewards a useful measured molecular signal above simple composition/mean controls without rewarding implausible amplitudes, wrong localization or rare-region hallucination. The endpoint must match the user’s intended quantity. If an endpoint cannot distinguish an appropriate measured positive control, interpretation needs repair before a large method campaign. A new endpoint defines a new prospective question; it cannot retrospectively relabel D145 or RelativeV2 as scientific successes. Outcome prediction can support utility while leaving molecule-by-molecule fidelity and effective resolution unresolved.

For a fine-support claim, separately report the physical label support, registration error, capture/count uncertainty, marker/gene-specific accuracy and spatial localization. No correlation averaged across a panel certifies every gene. For a cost claim, count training-label creation, tissue, instruments, repeat/failed assays, preprocessing, inference and fallback measurements at the declared amortization horizon. Latency on expensive parallel hardware is not a complete economic measurement.

## Reuse of the project without repeating its failures

The useful inherited assets are contracts and counterexamples: patient/source identity mapping, train-only preprocessing, deployment-input audits, support/observation operators, strong-control lineage mapping, and immutable failed/adaptive run records. The adjacent evidence gives no reason to overwrite those objects or resume consumed cards.

The known reference-hull limits, nullspaces, indistinguishable visible-image/changed-RNA worlds and exact induced-objective aliases constrain the new method before implementation. Every candidate must name its additional information or changed inference behavior and the simple formulation that could absorb it. D145’s measured failure, earlier computation stops, artificial examples, and uncomputed controls remain distinct. HER2ST and NCCHE material retain their established adaptive-development roles; no new patient independence, calibration, physical-cost result or confirmation is inferred.

A coherent next mainline could therefore be investigated around **learning against physically supported molecular observations**, with strict H&E and measured-context contracts kept explicit until their feasibility decides the useful capability. The first investment should establish the consequential defect and the best matched simple treatment on suitable fresh material. If the defect is absent, no selectable cheap measurement exists, molecular state is not identifiable at the proposed support, or conventional methods absorb the entire effect, the adjacent package supports **NONE** rather than a renamed model.

No new scientific results were produced in this work. It made no scientific invocation, implementation campaign, scientific dataset/model acquisition, install, server run, Git mutation, public release, contact, submission, monitor or automation. The only local acquisition was a small open-access paper XML used for reading.

