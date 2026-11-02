# Failure diagnosis: correspondence, deployment objective and qualification

2026-11-02. No new model, fitting, prediction, target access, parameter change or frozen-card replay. This narrows the previous diagnosis; it does not establish a unique biological cause.

## Tested correspondence hypothesis

Existing source selections and small coordinate archive members agree for all952 source rows. All108 ROI bank positions exactly equal original pixel coordinates, maximum difference0. The216 local/context role bindings uniquely address the correct source case and row. ROI selection/order reproduces exactly, image header dimensions agree, EXIF orientation is1 and all local/context boxes are interior.

This weakens simple row permutation, axis swap, stored scaling, EXIF rotation or edge clipping explanations. It does not validate the original physical tissue-to-capture registration. Independent landmarks/transforms, spot diameter, scanner MPP and capture-footprint calibration remain missing in the inspected records. Metadata membership and hashes do not replace these observations. Full coordinate mappings remain in the local ignored JSON, not Git.

## A concrete objective-to-deployment discontinuity

The distribution FE solver fits a separate source-donor intercept a_pg=ybar_pg-zbar_pg B for every gene. The saved predictor uses alpha_g=average_supported_p(a_pg). The exact coefficient solve therefore minimizes a source-specific-intercept centered objective, not the absolute-risk objective of the single-anchor deployed predictor.

For the un-clipped training prediction, absolute risk equals profiled within-donor risk plus sum_pg[n_pg/(P*Np)]*(alpha_g-a_pg)^2. A small normal-equation residual controls the profiled penalized problem; it does not bound this anchor discrepancy or a new donor's absolute count level. The implementation saves and reloads its intended formula consistently. This is a design/guarantee gap, not a detected serialization bug.

On an observed query subset, mean(raw prediction)=average_source(ybar_pg)+(mean_query(z)-average_source(zbar_pg))*B_g. Added interactions can change query gene means through this feature-mean term even after source-donor centering. Actual extrapolation magnitude is unmeasured in the inspected compact receipts.

The saved removal contrast locates its loss precisely: C minus additive C0 is +0.061516 MSE, comprising mean-bias +0.084330 and centered residual -0.022814. The interaction modestly improves the latter but worsens the former more. The previous C-versus-S centered excess describes the entire RFF-family comparison; it must not be attributed exclusively to the added interaction.

Pointwise clipping to nonnegative predictions cannot increase squared error against a nonnegative target for the same raw prediction. It can change the bias/variance partition, but removing clipping is not a supported fix. Likewise centering a source RNA field does not force its transported query field to have zero mean: S's weights/null mass do not preserve that mean. This explains how S can improve gene-level mean prediction through centered source-memory transport.

## Qualification did not establish stationarity

Programme B1/D1 records explicitly end at ACCEPTED_CAP100, with projected gradients0.032425/0.047334. Their QUALIFIED status means complete finite phases plus the12 prescribed directional probes. It does not assert a stationary point. The minimum probe step for256 genes is0.125.

A precise counterexample to the stronger interpretation is J(x)=100(x-0.5)^2 on[0,1], at x=0.6. Its gradient is20. Every tested step>=0.125 projects to0, increasing J from1 to25; all probes report no decrease despite projected-gradient norm0.6 and optimum J=0. This is an analytic qualification limitation, not a replay of actual model parameters or proof of a useful untried step. Actual programme probe coordinates omitted from compact receipts remain unknown. Exact convex ridge losses and small-gradient R5 results are separate evidence.

## Current conclusion and next discriminating evidence

No confirmed implementation mismatch was found in these bounded checks. Several easy explanations have been weakened or ruled out. The central testable seam is now the relation between training-only centering/normalization, source-derived absolute anchoring and new-patient feature response. The latest removal loss is located in the deployed gene-mean component, while whole-family positional response also fails relative to S.

The next numerical diagnostic, if undertaken, should use a fresh bounded diagnostic contract to read the existing frozen transform/operator and already available H summaries, separating preclip feature-mean/anchor drift from clipping-induced mean changes. It must not refit, create a candidate, score new labels, calibrate a target-derived scalar or replay an old scientific opportunity. That diagnostic has not been performed here. Physical registration and biological-versus-assay variation remain distinct unresolved branches.

Evidence and read limits: `diagnosis_alignment_v046.md` with its local full JSON; `diagnosis_deployment_v046.md/.json`; `diagnosis_qualification_v046.json`; compact `diagnosis_followup_v046.json`. All scientific sources and seven parked files remain unchanged.
