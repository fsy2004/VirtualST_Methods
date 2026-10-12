# Public-data direction: native-support expression-field learning

2026-10-12. D153 review draft. Provisional recommended method family; no implementation, numerical result, final user selection or established novelty. Public data+rented compute only; H&E-only deployment. D152 acquisition-dependent priority is superseded, with its evidence preserved.

## Recommended capability and rationale

Prioritize **accurate fine-scale spatial expression prediction across held-out patients**, beginning at a genuinely measured8µm support. Develop an H&E-conditioned expression field trained through the actual measurement regions, with block-shared registration uncertainty accounted for where public image landmarks make it defensible. The practical aim is one model that can be read at several declared spatial supports while preserving useful local expression differences. Prediction quality at those supports, not output pixel density, determines effective resolution.

Public high-resolution molecular measurements are training/evaluation references. They do not require new wet-lab work. Existing models are foundations and strong comparators. Field aggregation, NB losses, molecular priors, fine/coarse supervision, gene queries and contextual/differential losses already exist. The candidate contribution is the **training procedure coupling shared observation support to plausible block-level correspondence**, and a useful measured advantage over its fixed-registration and jitter counterparts. Framework novelty and clinical molecular replacement are not claimed.

The strongest current evidence supports an unresolved capability problem, not the proposed causal explanation. Published gene-query and generalization benchmarks have weak spatial transfer; several high-performing reports smooth labels or test serial sections. Pixel2Gene removes the lowest30% UMI bins within morphology clusters; MINT excludes empty Xenium patches. These are verified policies. Harm caused by those policies, and the amount of real registration error in the proposed data, remain unmeasured. The method should be abandoned or narrowed if that defect is negligible or direct controls solve it.

## Competing directions

| Direction | Concrete useful capability | Strong existing treatments | Decision |
|---|---|---|---|
| Native-support field with correspondence-aware training | Fine measured spatial accuracy and stable regional readout on new patients | Pixel2Gene, sCellST, XFuse/Morpho-FM, CELLO, MINT; fixed-map NB field and jitter | Preferred finite discovery hypothesis; effect/novelty unproved |
| Gene-query spatial-response learning | Predict patterns of held-out genes and transfer across patients/sources | GeneQuery, DeepSpot-M, COAST, HiST, MoLF; centered/simple query transfer | Backup; all-pair difference MSE can be exactly centered MSE, so it needs more than a renamed loss |
| Generic new diffusion/MoE/large foundation model | Broad accuracy or coherence | HINGE, STFlow/MoLF, DriftST, MINT | Not preferred without a task-specific measured deficit and affordable matched controls |
| Acquisition/assay panel selection | Physical cost reductions | Conventional Bayesian design and panel methods | Inactive under user's no-new-measurement resources |

SpotZoomer/STARS/iStar/XFuse target-ST reconstruction belongs to a separate measured-input contract when target RNA is used at deployment. It remains an eligible computational alternative, but cannot be credited as H&E-only inference. XFuse-style aggregation and Morpho-FM-style rate/count fields are compulsory direct-transfer controls, not reasons to discard meaningful further improvements.

## Concrete model proposal and information flow

For a training slide d, H_d is the image and a is the declared assay. A modest dense/local-context image encoder and trainable spatial head produce a nonnegative assay-conditional field f_theta,g(u|H_d,a). Initial work stays within one assay, VisiumHD, to avoid claiming that platform-specific capture biases have been removed. A small frozen encoder is shared by all controls; patch tokens and physical scale are retained rather than relying only on a tile CLS summary.

For a native observation r and plausible transform T_bk shared by block b,

```
Lambda_drgk = integral_(T_bk(S_dr)) f_theta,g(u | H_d,a) du
mu_drgk = e_d * Lambda_drgk
ell_dbk = sum_(r in b, g in actually_measured_panel) -log NB(y_drg; mu_drgk, phi_ag)
L_db = -log sum_k w_dbk * exp(-ell_dbk)
```

The implementation would use sparse support-overlap weights and log-sum-exp. e_d is a training-only slide-scale nuisance; fix a scale gauge and estimate it only on fitting slides. It is not a deployable target-RNA feature. The output claim is a reference-assay **relative captured-expression pattern**, obtained by normalizing predicted integrals on a declared image-defined ROI/panel; unknown capture efficiencies and absolute biological RNA mass remain unidentified. Future cross-assay training would require an explicit assay-conditional target, shared-gene controls and identifiability limits, not an automatic platform-invariant molecular field.

Registration hypotheses/weights are obtained from source transforms and image landmarks, independently of held-out molecular outcomes. The same transform applies jointly to a block's measured regions and genes. The training RNA may update the transform responsibilities inside this fitting objective. No target-patient RNA, expression-derived segmentation, observed library size or RNA-informed test warp enters inference. The frozen evaluator uses the original public measurement geometry and independently audited registration; it does not select an alignment to make predictions score better.

This is distinct from expected jitter loss: -log E[exp(-ell)] is generally unequal to E[ell]. Transform responsibilities are proportional to w_k exp(-ell_k), yielding a shared data-consistent correspondence during training. This identity is ordinary latent-variable modeling, not a new theorem. It also creates a risk: the model can select convenient correspondences and overfit. Image-only priors, constrained transforms, held-out landmarks and a fixed-evaluator test are therefore essential. NB terms across dependent spatial units form a working/composite learning model; no calibrated conditional distribution or coverage guarantee follows.

Native counts are integrated before logarithms or normalization. All measured zero/low-count tissue units contribute; a missing panel gene is masked as unmeasured rather than zero. A region's predicted mass is additive over disjoint subregions. This property is an implementation contract, not evidence that fine detail is identified. Aggregating the same fine measurements creates redundant views, not new independent labels; use disjoint partitions or matched sampling so those counts are not counted twice as independent evidence. Public coarse-only data cannot identify arbitrary fine fields. Public fine supervision and held-out measured fine truth are required for the fine-scale capability claim.

At deployment the model receives H&E, physical image scale, chosen assay/panel and image-defined query regions. It predicts the field once and integrates over requested regions. No new molecular experiment is required. The output cannot reveal every image-invisible cell state, establish causality, resolve unmeasured subcellular molecules or guarantee true RNA counts.

## Actual public entry data and scope limits

- GSE280315: GSM8594567/P1,4568/P2,4569/P5 colorectal VisiumHD have public **8µm** raw UMI H5, position parquet, full-resolution H&E, scalefactors and alignment JSON. Count-file HEADs200:122,378,546/297,310,187/239,822,835B, total659,511,568B. P1 H&E advertised7,281,199,673B compressed. These are actual access metadata, not downloaded or analyzed arrays. The GEO files are not automatically2µm labels.
- The associated Xenium GSE280314 provides post-Xenium H&E and alignment CSVs with8/8/26 image landmark pairs for P1/P2/P5. A count+native-polygon or molecule-coordinate branch is conditional: those coordinates are absent from the inspected GEO supplementary lists. CELLO public cell H5AD has counts/centroids, which do not define native cell polygons; distributing cell counts onto pixel bins would be pseudo-truth.
- HEST directories expose registered transcripts and segmentation files, but normal file GETs401 in this session. A named public directory is not present access authorization. Verify terms and actual access before relying on it. Its CRC patient metadata collapse several entries toPatient1, inconsistent with the original three-donor source; split by original accession/block records.
- NCCHE processed Xenium/H&E is a public second-source lead; No2A was consumed by this project and is development only. Original paper has30cases/44Visium datasets, whereas rehost cards contain incompatible patient counts. Resolve the identity map and actual native labels before selecting fresh validation patients.
- All three CRC patients are **development** for the first falsification, not sealed final confirmation. Three patients and more bins/seeds do not establish broad population transfer. Public adjacent HD/Xenium sections are orthogonal regional evidence at registration/support limits, not same-cell molecular replicates.

## Small prospective falsification; no release to run

PhaseA is a public-data viability/defect check followed by a bounded comparison, after a new exact scientific/resource protocol. First validate CRC patient/block IDs, panel metadata, physical support, tissue mask, transforms and count units; open only authorized public arrays. A one-assay8µm native-count experiment can test prediction/support/low-count behavior. With no independent registration-error evidence, its jitter experiment supports only robustness to imposed perturbations, not correction of real misregistration.

Use3 patient-grouped outer development folds, training-only preprocessing and inner patient validation where feasible. No random-bin split substitutes for a new-patient test. One fixed seed per method initially; all outcomes and costs retained. A candidate maximum is7 treatments/21fits, not an approved execution allowance:

1. Same-encoder ridge/compact direct predictor.
2. Pixel2Gene-style MSE with its low-count exclusion.
3. Identical predictor retaining all measured tissue bins.
4. Same field/head/native-support NB with fixed source registration.
5. Same field/head/NB with expected jitter and identical transform proposals.
6. Matched-capacity fine/coarse independent-head supervision; redundant aggregated views explicitly matched.
7. Proposed block-shared log-mixture field.

Official and matched sCellST/CELLO/MINT/Morpho-FM treatments are required before any broad superiority claim, with same allowed labels/panels, encoder, geometry, tuning and resource disclosures. A matched MINT-style head is a transparent control, not reproduction of MINT's eight-GPU pretraining. No baseline is weakened by withholding the public fine labels that the candidate receives.

Primary capability would be patient-aggregated error of relative expression at the native fine support. Freeze its normalization/loss and practical effect threshold after label/noise feasibility, before model outcomes. Prespecify spatial contrast/boundary preservation, low-count and dense-region effects, coarser re-aggregation error and runtime/memory as appropriate guardrails. PCC alone, smooth maps, ROI additivity or a simulator cannot establish useful fine molecular resolution. If reference noise makes8µm effects unreliable, choose a support supported by the actual reference and mark the change before outcomes.

PhaseB tests real correspondence only if public image landmarks cover the actual measured count regions and native geometry is available. Estimate constrained transform uncertainty from image evidence and hold out landmarks. Compare against the same predictor after a strong deterministic registration preprocessing and the exact jitter control; do not tune test warps using RNA. Failure to obtain adequate public geometry/anchors closes this branch, not a reason to invent ground truth or demand wet-lab measurement.

Prospective hardware target: one24GB rentalGPU with frozen-encoder inference,32-64GB RAM and approximately100GB working disk for a cropped/streamed three-patient pilot. These are design estimates, not demonstrated sufficiency or a quote. Time is unknown: a1k/10k-region IO/feature/head microbenchmark must determine throughput before any proposed48GPU-hour hard ceiling; do not commit to fullWSI preprocessing or fullMINT/CELLO pretraining by default. No server/payment/install/bulkdata/weights/model job is started here.

Continue only if the real development defect is consequential and the proposed correction beats the strongest matched direct field and jitter/registration controls with useful fine-scale effects and acceptable resource use. Stop or reconstruct if retaining low counts/simple smoothing/registration preprocessing explains the gain, performance only improves after smoothing truth, patient-level effects are inconsistent, or correspondence uncertainty only blurs boundaries. Loss of broad novelty alone does not negate a valuable bounded improvement; report its proper scope.

## Existing assets and next work

Reuse the audited data/ID/patient/source/partition checks, allowed-inference contracts, physical-support operators, count/result/resource logs, leakage tests and frozen image features only where their actual contracts match. The195 audited source/test paths and previous negative results remain evidence, not permission to launch old runners. Historical HER2ST remains adaptive development; original A1-A3, old penalties/gates/unusedslots are not automatically resumed. Cleanup already removed1,248 audited generated/duplicate files17,871,830B; no new deletion of raw data, weights or adverse evidence is needed for this recommendation.

The public-data research deliverable is this concrete, falsifiable recommendation and alternatives. The final mainline belongs to the user; later implementation/server/data scope requires an exact prospective protocol. The research goal, efficacy, meaningful novelty, independent confirmation and journal-level result remain unachieved.
