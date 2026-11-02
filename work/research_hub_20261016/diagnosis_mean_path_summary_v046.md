# Quantified path from frozen features to failed query means

No refit, new candidate, scientific scoring opportunity or target calibration occurred. The diagnostic read six frozen C/C0 operators, the existing encoded H bank and already-scored saved copies. It reconstructed their existing outputs and stored scalar summaries only. Runtime18.438s; external private-memory peak100,368,384B and internal minimum OS available6,058,291,200B.

All six reconstructed clipped arrays match the stored outputs exactly, maximum absolute difference0. The source-derived alpha identity and observed-mask mean identity agree to about1e-14. D1's masked row is excluded from count/diagnostic means while original H transforms retain all36 rows. The saved M equality condition is explicitly verified for the current masks.

For each gene, e=source-gene mean minus observed query-gene mean, d=(query-feature mean minus supported-source-feature mean)B, and c=mean(max(0,-raw)). The saved clipped mean residual is exactly e+d+c. Weighted bias is the sum of three square terms and three doubled cross terms; negative cross terms are retained. No target-derived correction was applied.

## Existing C mean-bias path

| Query patient | Source-mean anchor | After existing raw response | After existing clipping |
|---|---:|---:|---:|
| A1 |0.814545|1.368892|1.359662|
| B1 |0.803753|0.686755|0.677091|
| D1 |2.054223|1.627383|1.600474|
| Equal-patient mean |1.224174|1.227677|1.212409|

The learned raw response harms A1's mean error by0.554347, while improving B1 by0.116998 and D1 by0.426840. Averaging masks this heterogeneity: its raw-response mean-bias change is only+0.003503. This is direct evidence that transferring within-source response slopes into a between-source mean adjustment does not work consistently for these three held patients. It does not prove that all slopes or all H-conditioned response learning are invalid.

Clipping reduces the gene-mean error in every C/C0 case. C's macro reduction is0.015268; C0's is0.040454. For fixed raw predictions and nonnegative truth, clipping also cannot increase total squared error. Removing it is not supported as a repair.

## Paired C versus additive C0

C0 follows the same baseline1.224174 -> raw1.168533 -> clipped1.128079. C's final mean-bias excess0.084330 is the exact sum of the preclip-response gap0.059144 and difference in clipping benefit0.025186. These are descriptive stages of fixed outputs, not independent causal effects. C0 refits its main coefficients, so the gap cannot be assigned solely to C's explicit interaction block.

The earlier whole-family C-versus-S centered-residual failure remains separate. Improving a mean path alone would not establish that positional response transfers.

## Normalization and remaining explanation

The frozen embedding scales exceed0.013, far above their1e-6 floor. Query local/context RMS values range1.18–1.96 relative to standardized source RMS1. B1 has the largest such norms but an improved raw mean-bias path. Thus a floor-triggered numerical amplification is not observed, and the norm alone does not explain the direction of failure. These moments cannot rule out distribution shift, loss of useful information or an unsuitable finite feature representation.

The strongest supported operation-level diagnosis is now precise: exact within-source FE fitting is being used to extrapolate absolute query means under an unverified stable slope/anchor assumption; its correction helps some source domains and harms another. The stored implementation is internally consistent. The biological, assay, physical-registration and statistical contributions to this lack of transfer remain unidentified.

Next diagnosis should examine source-group learning constraints and mean versus positional transfer separately. Do not add a new architecture, weaken the endpoint, remove clipping, tune against these observations or supply an unknown query offset. Exact scalar records, input pins and verification are in the original receipt and `diagnosis_mean_path_summary_v046.json`; the diagnostic is not evidence of an improved model.
