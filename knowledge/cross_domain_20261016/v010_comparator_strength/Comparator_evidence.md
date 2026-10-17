# What original methods papers support about comparator strength and increments

2026-10-17 / PLAN7.4 / D217. Five focal lineages: iSTAR, HESpotEx, GenAR,
STFlow and GHIST. This is a bounded primary-source comparison, not a systematic
review, journal acceptance standard, new scientific result or benchmark reproduction.
Exact source versions/read-depth/access gaps are in the paired paper notes/JSON.

## Answer to the comparator hypothesis

The evidence supports choosing a **credible, task-relevant primary comparator
prospectively**, while reporting stronger/matched controls for attribution. It
does not support a blanket assertion that published methods use weak controls.
Comparator rosters range from one closest reconstruction method (iSTAR/XFuse) to
eight spatial predictors and shared-encoder architecture controls (STFlow).
Headline improvements can use a different denominator from the strongest directly
eligible method in the same paper. A whole-pipeline gain and a unique solver gain
are distinct claims; neither is inferred from the other.

No common prospective20–30% success threshold was located in the inspected primary
passages. Papers report **achieved** gains, sometimes with significance, training
or inclusion thresholds serving other purposes. iSTAR supplement, HESpotEx main
Methods and GenAR formal2026 access gaps bound the absence claim. The desired mean
around30% and strict>20% minimum are D217's human criterion, not a threshold derived
from these journals.

## Metric-specific achieved increments and comparison tiers

Percentages below are transparent arithmetic on rounded source operands; they
are not measured by this project. Relative increase uses the comparator value;
error reduction uses `(reference-new)/reference`. They cannot be transferred
between metric/target scales or silently treated as patient-mean relative gains.

| Source / actual task | Eligible comparison and achieved effect | What the stronger or matched contrast changes |
|---|---|---|
| [iSTAR2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11260191/): H&E-supported super-resolution/reconstruction and adjacent-section prediction | XFuse is the one direct numerical expression comparator in inspected material. Per-gene normalized gene-image RMSE/SSIM plots support broad wins; no exact aggregate accuracy percentage was recovered. Printed9 vs1969minutes gives about219x speed, not accuracy. | Same-patient adjacent sections; per-gene average over two sections is not a patient-average gain. Frozen HIPT/pretraining/decoder versus XFuse is a package comparison, without identical-forward solver isolation. A single relevant comparator is not automatically weak. |
| [HESpotEx2026](https://doi.org/10.1038/s43588-026-00992-0): normalized spot expression with training RNA-latent teaching | Supplement Note1 HER2 PCC .322 vs THItoGene .251: +.071/+28.29%; cSCC .239 vs IGI-DL .188: +.051/+27.13%. Note6 normalized MSE vs named runner-up mclSTExp: AD .078/.195=60.0% lower; LP .085/.172=50.58%; psoriasis .080/.181=55.80%. | These are metric/cohort-specific effects. HER2 MSE .190 is3.26% worse than TCGN .184. Some supplement KL prose uses inconsistent percentage denominators. Capacity, fit-only preprocessing/teacher and selection boundaries require explicit treatment; tutorial facts do not authenticate all formal runs. |
| [GenARv1](https://arxiv.org/html/2510.04315v1): count-token prediction, evaluated with transformed-expression metrics | Four main single-slide strongest-listed MSE reductions: HER2 about6.00%, PRAD7.67%, kidney5.54%, mouse brain0.87%; appendix ccRCC about3.02% worse. PRAD PCC200 .512 vs M2OST .442:15.84%. | Same-UNI simple discrete decoder Table4 PCC200 .383→.512 is33.68%; MSE1.741→1.191 is31.59% lower. This larger within-paper increment has a different comparator. Raw-count prediction does not make its log2-evaluated MSE our raw-count MSE. Formal2026 full text and current KL/v1 NLL versions remain distinct. |
| [STFlow2025](https://proceedings.mlr.press/v267/huang25t.html): whole-slide50-HVG log1p expression generation | HEST Table1 mean PCC .415 vs TRIPLEX .395:5.06%; versus UNI+RF .344:20.64%. STImage .293 vs GigaPath .269:8.92%. | Expanded same-UNI EGNN .400 gives3.75%; no-flow ablation .405 gives2.47%. Same-PFM controls and tuning are described, so weak-only is unsupported. It loses some dataset rows. Headline>18% over PFMs is not a prespecified cutoff or raw-MSE reduction. |
| [GHIST2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12446070/): reference-guided single-cell output; separate HER2ST spot adaptation | All-gene spot PCC .16 vs ST-Net .14:14.29%; SSIM .10 vs .08:25%. Using DeepPT .11/.07 instead yields45.45% PCC/42.86% SSIM gain. | The reported roster includes iStar and several established systems, but scales, tasks, auxiliary cell supervision/reference inputs and implementation changes differ. These are not interchangeable native-count comparisons. Four patient-grouped folds/eight individuals do not turn785 genes into785 independent patients. |

The same paper can therefore support a roughly30% increment against a declared
within-paper comparator and a materially smaller increment against its strongest
eligible listed method. The complete roster and adverse rows decide how broad
the claim can be. A threshold cannot be selected retrospectively from the most
favorable denominator.

## Proposed next primary tier and attribution

The detailed prospective proposal is `comparator_recommendation.md`. Its primary
tier is a frozen pretrained **unrestricted local/context-token MIL native-count
mean predictor** on the same native supports/panel/masks/training information.
It is an explicit iSTAR-inspired direct transfer, not an unmodified reproduction
or a claim of published iSTAR-equivalent performance. It preserves a meaningful
nonlinear expression decoder and spatial image information; a constant or small
pooled head alone does not stand in for it.

Late adaptation plus solver/profile changes can be evaluated as whole-pipeline
utility against that tier. Adapted unrestricted MIL and same-forward BP remain
visible explanatory controls; they do not become an automatic strongest-primary
success veto. If BP is as good, a unique solver efficacy claim is unsupported even
when the primary package comparison passes. If adapted MIL is better, disclose
that comparison and narrow any superiority claim. Final concrete comparator,
budgets and weights remain the hub's prospective-card decision.

For the user's **mean improvement**, distinguish mean unit-relative error
reduction `mean_u[100*(1-MSE_new,u/MSE_ref,u)]` from a ratio of mean MSEs.
Choose one before outcomes, name the source/patient units and handle zero
denominators prospectively. Retain every case and dispersion without a hard3-of4
win rule. Existing adaptive cases cannot supply final confirmation; no new panel,
split, card or experiment is selected or released by this packet.

## Scope and unresolved evidence

Original paper tables/Methods and necessary source-page pixels were checked;
small lawful sources were reused/acquired only in ignored work. Current code
versions are evidence about public implementations, not authenticated versions
of every published experiment. Pretraining overlap, independent patient transfer,
full end-to-end cost and all baseline tuning parity remain paper-specific limits.
No biological payload, project outcome, author model execution, fitting, server,
installation, canonical/index/Git change or external contact occurred. Strong
published results remain author evidence rather than our reproduction.
