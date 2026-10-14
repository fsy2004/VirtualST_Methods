# M2ORT Methods increment and a complementary-image residual

2026-10-14. One original VST Methods gap advanced alongside construction. Read `COVERAGE_FRONTIER.md`, recovered M2ORT's metadata-only observation through `knowledge/reading_index.jsonl`, then found no named local cache. Used **1/3 search expressions**, original arXiv HTML and selected pinned official code. No PDF, weights, dataset, install, model execution or real-array analysis. Only this note and `literature/residual_transfer_20261014/vst_increment.jsonl` were written.

## Actual reading and version boundary

[M2ORT](https://arxiv.org/abs/2401.10608) has arXiv v1 dated 2024-01-19 and v2 dated 2024-01-24. Read latest [v2 Methods 3.1–3.6](https://arxiv.org/html/2401.10608v2), implementation target/split details in 4.2, and relevant Appendix B/C/D.1; v1 was initially accessed. This is selected original Methods/equation reading, not a full scientific-core read, complete version diff or reproduction.

The paper aligns three resolutions from a common spot. Level-dependent embedding gives equal token lengths; per-level masked attention mixes tokens, and a channel bottleneck exchanges scale information. Fused class tokens predict a finite expression panel. Its MSE target uses total-count normalization, scale 1e6 and log1p; gene selection and slide splitting therefore differ from the project's native-count contract. These existing mechanisms remain useful foundations for an improved estimator. [Methods and Appendix C/D.1](https://arxiv.org/html/2401.10608v2)

The [author preview repository](https://github.com/Dootmaan/M2ORT/tree/7579709d36639c127954af03997312494bac7bac) is pinned to `7579709d36639c127954af03997312494bac7bac`, dated 2025-10-25. The author explicitly distinguishes M2ORT from the later M2OST structure/weights. This increment does not merge that later paper into a verified final M2ORT version.

Selected static reads matter to an actual implementation:

- [`model/M2ORT.py:53–70`](https://github.com/Dootmaan/M2ORT/blob/7579709d36639c127954af03997312494bac7bac/model/M2ORT.py#L53) forms Q/K/V from different scale chunks, whereas the paper's Algorithm 1 applies ITMM separately per level. The current preview is not an exact executable specification of the read paper.
- [`dataset/HER2Dataset.py:76–107`](https://github.com/Dootmaan/M2ORT/blob/7579709d36639c127954af03997312494bac7bac/dataset/HER2Dataset.py#L76) uses one 224-pixel crop and its 112/56-pixel resizes. This supplies resolution views, not wider tissue context. It normalizes selected genes by their panel sum and omits panel-total-zero spots. Both matter when changing the requested target to native captured means.
- [`tools/feature_selection_HER2.py`](https://github.com/Dootmaan/M2ORT/blob/7579709d36639c127954af03997312494bac7bac/tools/feature_selection_HER2.py) intersects per-slide top1500 genes, while the paper describes a different top1000/union rule. A new-patient implementation must declare the fitting-slide boundary. This static difference does not establish a particular published leakage effect.

The preview has no inspected root LICENSE and requests permission before redistribution. No code was copied. A new native-count adaptation should be independently implemented and named as an adaptation; resolving source differences is part of a reproduction. It is not a reason to discard useful many-to-one modeling.

## One concrete algorithmic inspiration for the current residual route

**Give the residual learner an image-information complement to the frozen base, before collapsing everything into its K-dimensional prediction.** M2ORT motivates keeping multiple image representations available until the prediction mechanism can combine them. The current residual drive receives only `[a, mean(a), neighbor(a)]`, where `a=f_MLP(H)` has K=8 coordinates. It can reshape that compressed image estimate but cannot recover directions already discarded by the frozen base's input maps.

This is a prospective project construction, not a claim from M2ORT. It uses existing cached H&E features and requires no new measurement or multiresolution image extraction:

1. Define `x_i=concat(h_i, section_mean(h), neighbor_mean(h)_i)` using the same lawful standardized H&E information as the base. Keep the entire fitted base frozen.
2. Stack the frozen MLP first-layer rows and the frozen section-context projection embedded in the appropriate input block into a small row matrix `A_base`. These are the linear maps through which this base first sees x. Obtain an orthonormal column basis `B` for their row space, with a fixed numerical-rank rule.
3. Form `x_perp=x-(x B)B^T`. Fit a patient/section-balanced, image-only PCA of centered `x_perp` on fitting roles, retaining a fixed K directions `U`. Define `v_i=(x_perp_i-mean_fit(x_perp))U`. Apply the frozen transformation to new images. Never use held-out image statistics or RNA to fit this branch.
4. Replace the existing drive input by `concat(a_i,v_i,neighbor_mean(v)_i)` and retain the same zero-initialized affine `3K -> K` drive. For K=8 this still has **200 learned parameters**. Share B/U/centering and the new features across explicit, tangent and state families.

No dense `3F x 3F` projection is necessary: subtract the low-rank product `(x B)B^T`. The learned frozen image transform and its storage/fitting cost must still be recorded; equal trainable head counts do not make preprocessing free.

The exact linear algebra explains the proposed correction: `A_base*x_perp=0` up to numerical rank tolerance. Those input directions are absent from the frozen base's initial maps, even though they may carry information present in the cached encoder. The new branch can learn a supervised count correction from that image complement while retaining the base exactly at zero drive. It does not manufacture pixel information absent from the cached encoder, certify that PCA directions are molecular, or create genuine multimagification inputs by relabeling neighborhood averages.

Keep the native output `exp(eta0+Q delta)` and proper observed-count mean score. The projection/PCA is an H-only residual representation, not a transformed molecular outcome. The count-residual solver is optional after this input change: if the identical explicit residual exploits the complement more cheaply, that is a useful improved existing route. A frozen image-only prior can also capture nuisance variation, so usefulness remains to be measured under the same patient/source separation.

This proposal changes the residual information bottleneck, whereas the separate tangent-matched count-gain proposal changes the response geometry. Do not combine them into the currently frozen comparison or attribute a combined gain to one mechanism. This reading increment selects only the complementary-image branch as its concrete algorithmic inspiration; it authorizes no new fit or tuning campaign.

## What is and is not closed

M2ORT advances from metadata/abstract to selected original Methods/equations and code. Full result/ablation audit, complete v1/v2 reconciliation, paper-to-preview reconstruction, patient/block mapping and later M2OST reading remain open. Other VST gaps retain their existing status. Coverage need not be complete before implementing the present finite residual comparison.

No efficacy, supported fine-resolution gain, causal state interpretation or new theorem follows from this reading. Public paired H&E/ST data and existing caches suffice for the proposed construction; no new wet-lab input is assumed.
