# C8 evidence chains and the decision to return to mechanism design

2026-09-25. Method branch 01a0d6d3-336f-73f0-a5ac-e74e7b11c480; accepted Astra ultra. This is a bounded primary-source review under the latest user amendment, not a reproduction or an exhaustive review. C7B and every earlier method artifact remain frozen. The JSON records operations, recovery, limits and closure.

**Decision: return to N3 mechanism design before specifying an unknown-nuisance/full-learner expansion.** C7B supports a working implementation and a restricted covariance effect against weaker controls. It has not demonstrated the target advantage over the strongest actual controls. This is an escalation decision, not statistical equivalence, a universal impossibility result, or withdrawal from N3.

## Where the papers first present an advantage

The following are author-reported results. “First” means the earliest substantive comparison identified in the inspected presentation; it does not reconstruct the authors' chronological discovery process. Figure captions and relevant text were read; figures were not independently digitized. Each source summary is deliberately concise.

| Study and source/version | Evidence chain and boundaries |
|---|---|
| [STFlow v1](https://arxiv.org/html/2506.05361v1); [live version history](https://arxiv.org/abs/2506.05361) | Whole-slide expression generation from H&E/features and coordinates. The live arXiv history lists only v1 (25 May 2025), with ICML2025 acceptance. Table 1 is the first main benchmark: average PCC 0.415 versus TRIPLEX 0.395 on HEST; 0.293 versus GigaPath 0.269 on STImage. These strongest-baseline differences are smaller than the abstract's foundation-model-relative claim; some individual datasets favor controls. Section 4.1 uses top-50 HVGs, patient-stratified HEST folds, random 8:1:1 STImage splitting, and three seeds; the latter is not verified patient-independent here. Table 4 removes flow matching/frame averaging: UNI-based PCC 0.405/0.406 versus 0.415. Table 3 tests alternative invariant architectures and encoders. Table 2/Fig. 4 add biomarker prediction; these are expression comparisons, not independent protein validation. Fig. 5 adds time/memory with visual feature extraction excluded. Joint patient-risk/physical-measurement-cost reporting was not found in these inspected sections. |
| [GHIST, formal 2025](https://www.nature.com/articles/s41592-025-02795-z), Nature Methods 22:1900–1910 | Single-cell expression from H&E, optionally a fixed external cell-type expression reference; training uses measured expression and derived cell-type/neighborhood labels. Fig. 2 establishes fidelity; Fig. 3a–e gives the first main spot-method comparison on HER2ST. Across 785 genes, average PCC is 0.16 versus ST-Net 0.14/DeepPT 0.11; SSIM is 0.10 versus 0.08/0.07. The caption specifies fourfold CV and gene-wise summaries; its patient-grouping rule was not reached in this bounded Methods read. The text links cell-type/reference ablations to Supplementary Figs. 1–2/22; their quantitative plots were not inspected. Reduced-resolution iStar comparisons require task reconciliation. Later TCGA/in-house applications and survival analyses (Figs. 3f–5) address external applicability and downstream associations; they do not independently validate every predicted cell-level transcript. No joint patient-risk/physical-cost endpoint was identified in the inspected passages. |
| [iSCALE, formal 2025](https://www.nature.com/articles/s41592-025-02770-8), Nature Methods 22:1911–1922 | Large-tissue reconstruction first uses same-block daughter ST captures plus a mother H&E image; separate out-of-sample use is H&E-only. Fig. 2 compares segmentation with pathology, iStar and RedeHist; Fig. 3 quantifies expression against Xenium. Five daughter captures train iSCALE, while controls train separately on individual captures: this demonstrates the integrated acquisition/prediction workflow, not an equal-information architecture ablation. The first benchmark is one gastric-cancer section, not millions of patients. Fig. 3 uses 500 gene–capture comparisons and 1,971,625 superpixels; about half the genes exceed PCC 0.45 at 32 micrometres. A numerical paired method-effect size was not extracted here. Fig. 4 separately tests another subject, using rank/binary endpoints. Later MS application was reached; detailed IHC panels and a module ablation were not audited. Methods distinguish spot-sum versus superpixel loss and in-sample versus out-of-sample metrics. Training RMSE-based gene filtering is not calibrated predictive uncertainty. No joint patient-risk/physical-cost endpoint was identified in these passages. |

## What transfers to our evidence chain

The early advantage must answer the paper's actual task, using the task's lawful inputs and comparator. Method ablation then tests an explanation; external application and biological evidence add scope and usefulness. None can substitute for an absent comparative effect on the central target. Conversely, a complex method need not first prove new mathematics: a demonstrable, appropriately controlled improvement is the relevant entry condition.

For N3, PCC or a favorable spatial image alone is insufficient because the declared target is useful molecular reports under a patient-level risk bound and a physical cost regime. **Comparison at the same prespecified valid risk bound is legitimate even when realized error rates differ.** Report risk uncertainty and actual cost; do not introduce exact observed-risk equality as an extra gate or retune alpha using evaluation outcomes. Pareto dominance is a stronger claim than constrained utility improvement.

This review does not establish a field-wide absence of joint risk-cost evaluation. Its negative reporting statements apply only to the inspected sections. It also does not validate pretraining nonoverlap, baseline tuning parity or patient independence wherever those were not checked.

## C7B attribution and the changed continuation

The frozen local review and D063 provide the evidence, without a new run:

- **Implementation:** the native/direct law agrees numerically and the completed comparison has no unresolved implementation defect identified by the existing review. Execution repairs and failures remain preserved.
- **Target advantage:** the stronger native control's comparison changes sign across supportive seeds; moment-Gaussian matches recorded utility/risk/cost in eight of nine blocks. The remaining difference does not establish a robust constrained effect. A weak-control gain is insufficient for escalation.
- **Mechanism:** covariance can matter in this fixture. Exclusive benefit from hard tying or the extra mixture structure remains unsupported. Equality of operational summaries does not prove equality of laws or estimators.
- **Informativeness:** the known-nuisance, scale-fitting experiment addresses its restricted covariance/tying question. It does not test the full learner, unknown nuisance, real patients, or held-out query-composition learning. Those omissions do not by themselves justify expanding the learner.

Accordingly, the automatic next-full-learner language in PLAN v4.4 and the old C7B review is superseded by this round's user instruction. Preserve those historical bytes; the hub updates the active plan. Original real-patient S5 remains incomplete.

## One concrete design implication and early no-go rule

**Change the next design question from fitting more distribution parameters to identifying a decision-relevant difference beyond the matched covariance law.** The exact unanswered question is: for a biologically justified native report family, does higher-order geometry-dependent error change the best feasible report decision at the declared patient risk and union-cost budget, when the moment-Gaussian and shrinkage-native controls receive the same information and inference rights?

For a selected set S, the relevant law quantities are

`R_P(S | X) = P_P(at least one report in S is inadequate | X)`

and

`U_P(S | X) = sum_{Q in S} w_Q P_P(Q is adequate | X)`, with `c(union S) <= B`.

These are diagnostic definitions, not a new validity theorem or algorithm. They expose the modifiable assumption: the current full-field likelihood plus common score/calibration policy is presumed to retain precisely the distributional information that changes useful report choices. C7B has not established that link. A changed score, selection objective or learner must identify which joint inadequacy events are misranked or misestimated, why the strong controls fail there, and which different lawful action follows. Generic covariance fitting, proper losses and a common exact query oracle already occur in the inherited baseline record; renaming them is no revision.

The next finite design card should first produce either an explicit decision-level separation with the same risk bound/cost/information or a precise reason that this mechanism cannot supply one in the proposed regime. A known-law witness would establish only potential headroom, not a learnable or real advantage. A shared fixed-policy witness and a stronger control allowed the same policy changes must be distinguished. A molecularly motivated query family must be specified before fresh outcomes, rather than chosen to rescue the nine observed blocks.

**Early no-go:** if the proposed higher-order mechanism leaves the feasible report decision and utility unchanged, or a strong same-information control realizes the identical improvement with comparable resources, stop expanding that mechanism and revise the responsible assumption/objective within N3. If a comparison is underpowered or insensitive, label it uncertain and explain the missing contrast; do not convert that label into permission for an unspecified full learner. No retroactive numerical C7B threshold is introduced.

## Reading and execution limits

Actual use: six focused search queries and twelve primary open operations. The last three searches returned irrelevant/broad results and supplied no substantive evidence. All source bodies used above were read through primary HTML. No source text/PDF was cached, no scientific code/outcomes were generated, no new agent was started, and no Git mutation or download occurred.

STFlow Results/Tables 1–4/efficiency and split text were inspected in v1; the live arXiv listing showed no later revision. The existing registry links the ICML proceedings version, but its formal full text was not compared byte-for-byte with v1. GHIST Results/Figs. 2–5 and selected input/loss Methods were read; fourfold grouping and quantitative supplement ablations remain incomplete. iSCALE Results/Figs. 1–4 and selected loss/metrics Methods were read; full IHC/module-ablation and whether training-covered pixels enter every displayed metric remain unverified. These gaps limit the literature audit, not the separate local conclusion that C7B has not established the required advantage.
