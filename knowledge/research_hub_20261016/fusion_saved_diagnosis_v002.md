# Saved fusion diagnosis v002

COMPLETE_STOPPED. Scalar saved-evidence analysis only. The closed card 36ce1d6f / source 47d17c6c and every outcome remain unchanged. No new fitting, tests, model imports, original input reads, server/network activity or Git mutation. Exact input/source hashes and arithmetic are in the companion JSON.

The finite frozen-feature pipeline failed its fixed native-expression screen: **-7.8469795431%** mean case-relative gain (E1 +8.725999%, F1 -13.224176%, G2 -13.253263%, H1 -13.636478%). Reference/direct is -2.981608%; full/reference is -4.526634%. The traces support unresolved finite optimization, computation allocation and coupled selection. They establish no source bug or absent H/reference signal.

## Actual native-mean progress

| Final arm | Commits | Core seconds | Initial / latest recorded raw MSE | Recorded drop | First / last committed pre-update gradient |
|---|---:|---:|---:|---:|---:|
| direct_mean | 31 | 43.483106 | 260.372763 / 233.716641 | 10.237677% | 0.213398 / 17.982544 |
| reference_mean | 19 | 44.248818 | 260.372763 / 249.070376 | 4.340849% | 1.364010 / 11.735551 |
| fused_joint | 8 | 43.220841 | 260.372763 / 259.908645 | 0.178251% | 1.366680 / 2.519904 |

All 27 fits reach the 43 second core deadline inside the 45 second wrapper allowance. Initial native raw MSE is identical across final arms. Direct always disables reference. The latest reference mask has A/C/D on and B off; full has A/C on and B/D off. **Exact all-reference final fitting MSE for reference/full is unknown** because no post-cap pass ran. Their recorded drops are mode-qualified movements, so cross-arm differences are not pure mechanism effects.

At eight common committed updates, direct/reference/full raw MSE is 258.268996 / 258.330585 / 259.908645 (11.248312 / 18.135039 / 39.671018 s). Reference/full have exactly matching first-eight dropout masks. Full also changes gamma from 0 to .1, every penalty from .001 to .01, nonzero loadings and free posteriors. Throughput alone does not explain every early separation; coupled changes prevent a joint-specific attribution. Equal steps do not certify equal optimization quality.

The last four same-mask updates reduce raw MSE by sums 5.530656 / 4.313784 / .542323; final committed pre-update gradient norms are 17.982544 / 11.735551 / 2.519904. There is no saved stationarity certificate or clear late plateau. Component gradients, scaling and curvature are unknown. A larger old cap is unmeasured.

Among 672 commits, three same-mask total-objective increases occur at the first full c1 update on A1/B1/D1 (+.001050 / .001196 / .001861); only D1 also increases raw MSE. The source commits finite states without requiring descent. This matches its semantics and supplies no source-bug finding. Cross-step plots also change dropout objectives: final full raw MSE rises from 259.828485 to 259.908645, while the last same-mask step reduces raw MSE by .138100 and objective by .139555.

Latest full auxiliary scalar is .1 * 6.876219529 = .687621953, plus penalty .000031941, against raw MSE 259.908645. Small scalar size cannot certify small gradient influence.

## Actual work and deadline cost

| Arm (nine fits each) | Core seconds | Executed / committed | Seconds per commit |
|---|---:|---:|---:|
| direct_mean | 390.587884 | 302 / 298 | 1.310698 |
| reference_mean | 392.711519 | 220 / 218 | 1.801429 |
| fused_joint | 392.226231 | 157 / 156 | 2.514271 |

Total core fitting 1175.525635 s; wrapper fitting 1175.695294 s; saved event wall 1230.061671 s. Wrappers occupy 95.580% of event wall. Before the first fit: 34.968071 s; other between-fit work: 12.916982 s; after the last fit: 6.481324 s. Frozen feature extraction records sum to 13.019165 s over eight cases; this is not whole preparation cost.

679 attempted/executed proposals, 672 commits (614 inner / 58 final). Five gamma-positive fits construct 16 posteriors and commit 56 updates in 217.683623 s (3.887208 s/commit); 22 gamma-zero fits commit 616 in 957.842012 s (1.554938 s/commit). Ratios mix three-/four-case fits and do not isolate kernel costs. Training uses 128 genes, 1536 frozen features and 3600 / 3600 / 3580 / 3596 atoms per fitting case (14376 final atoms). Sixteen native supports per case yield 2048 observed entries per patient.

Seven deadline rollbacks: 7/679 = 1.031%. Complete recorded iteration intervals total 10.242375 s (0.871% of core time). All terminal intervals after the last commit total 37.472474 s, including incomplete forward/backward work that may never reach an optimizer event. Exact restore/kernel costs are unknown; rollback is not the main recorded cost.

Four fused gamma-zero inner fits repeat reference gamma-zero boundaries, panels, controls and seeds. All 98 common committed metrics, masks and gradients match. The four actual calls cost 174.542609 s (14.848% of core time), with 100 commits; reference counterparts have 98. A1 differs by 24 versus 26 terminal updates under the cap; the other three terminal metrics coincide. Future sharing is a prospective opportunity. Every old cost and risk remains charged and unchanged.

Source forms full atomic mean/loading fields per objective call, recomputes current learned retrieval projections, and loops supports/gene chunks for the auxiliary. Saved logs assign no operation-level cost. Caching/streaming must preserve changing parameters and fit-only boundaries.

## Inner selection and outer dispersion

| Arm | c0 / c1 stored risk | Selected | Advantage over other risk | Fold wins |
|---|---:|---:|---:|---:|
| direct_mean | 402.040252 / 404.561308 | 0 | 0.623158% | 2/4 |
| reference_mean | 394.776009 / 395.623239 | 0 | 0.214151% | 3/4 |
| fused_joint | 395.434735 / 389.609317 | 1 | 1.473168% | 4/4 |

Reaggregating risks after omitting any one stored fold preserves the selection in all three arms. This is conditional saved-prediction sensitivity, without refitting or independent stability evidence. Full c1 beats c0 on A1/B1/C1/D1 by 11.438002 / 3.728978 / 1.395622 / 6.739066 raw-MSE units. Selected full/direct inner relative gains are 6.609124 / 4.168118 / .315991 / 10.803255% (mean 5.474122%); outer improves only E1. Reference/direct inner gains also improve all four folds (mean 3.264304%), with an adverse outer mean.

C1 supplies 56.791–58.418% of selected absolute risk sums; this alone is not ranking leverage. Inner folds have distinct fit-only 128-gene panels and raw-error scales. Three patients train each inner fit; four train final. The fixed raw patient-risk selector stays unchanged; these diagnostics choose no replacement metric. Outer primary median is -13.238719%, range -13.636478% to +8.725999%, descriptive population SD 9.569797 percentage points. All eight cases are repeatedly adaptive.

## Changed-construction implications

1. Build a new finite native-mean controller: a profiled/analytic/curvature mean solve or support-level sufficient computation, with a same-mean direct/reference control. Optional joint fitting should preserve or anchor the mean with an explicit constraint. This changes computation and estimation; adding old steps/caps does not.
2. Prospectively share identical semantic candidate fits and fixed boundary-safe work. A mean-only path can omit unnecessary loading/bound work where mathematically equivalent. Learned projected keys must remain current; learned panels/banks cannot cross held-patient boundaries. Actual savings need new measurement.
3. Decouple gamma and penalties in a finite matched construction with a common native-mean anchor. Retain patient deltas and adaptive-selection disclosure. The inner/outer disagreement does not establish that joint/reference learning is useless.
4. Use already budgeted checkpoints for common deployment-reference-mode metrics, same-mask deltas and separate component gradients when cheap. Stop with unknown diagnostics at deadline. No extra pass is part of this analysis.

Unknown: optimized fit/generalization gap, causal joint/reference effect, scaled stationarity, gradient alignment, kernel costs, representation sufficiency, backbone-adaptation benefit and external transfer. These scalar traces establish no source/interface/persistence defect. Preserve the finite frozen-feature failure; no absent-H, family-wide failure, fine-resolution, calibration, confirmation or journal claim follows.

The companion JSON includes every per-fit summary, all 58 final committed scalar rows, exact selection arithmetic, runtime decomposition, 37 input/source hashes, frozen-source pin checks and a zero-new-scientific-activity receipt.

COMPLETE_STOPPED.
