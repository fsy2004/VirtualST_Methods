# Saved native PSD residual decomposition

2026-10-18 / HUB V013. Exact source and 20 input NPZ pins are in the companion
JSON. This is a new descriptive analysis of the already sealed adaptive output.
It adds zero fits, model constructions, original-RNA reads or server calls.

For the observed entries, let e_ig=prediction_ig-Y_ig and let ebar_g be its
within-case observed-support mean. Then

    MSE = sum_g n_g ebar_g^2 / N
        + sum_ig M_ig (e_ig-ebar_g)^2 / N.

The identity was checked at relative tolerance 1e-10 for all 16 saved predictions.
It makes no fitted calibration and does not change predictions, primary endpoints
or the interpretation of the closed card.

| Arm | Case-equal MSE | Gene-mean residual component | Centered component |
|---|---:|---:|---:|
| softplus direct | 127.354941 | 63.279399 | 64.075542 |
| direct PSD profile | 118.473331 | 61.852686 | 56.620645 |
| reference PSD profile | 148.699433 | 88.630605 | 60.068827 |
| reference PSD BP | 134.730215 | 69.410427 | 65.319788 |

Reference-profile minus direct-profile excess MSE is 30.226102. Its gene-mean
residual component is 26.777919, about 88.6% of that excess. The bias component
increases in all four cases; the centered component decreases only in H1.
Mean of the four predicted/observed selected-panel count-total ratios is
2.086892 for reference-profile and 1.428690 for direct-profile. This mean ratio
is descriptive and distinct from a ratio of pooled totals or the fixed primary.

This localizes most additional saved error to gene-mean residual shift. It cannot
identify technical capture depth, cell composition, tissue state, source shift,
head regularization or finite training as the cause. Centered error is also not
independent fine-resolution truth. No held-out scaling or candidate fitting was
performed. Final all-fit training modes, selected penalties and inner gene panels
must be reconciled with the METHOD role's saved-JSON diagnosis before attribution.

The next construction should explicitly address transferable native-count means
and the optimization objective across fitting patients. Adding fitting capacity
or tightening the same conditional head certificate alone does not establish
that capability. Whether a changed learner improves it remains an empirical
question requiring a new prospective finite card after construction/source checks.
