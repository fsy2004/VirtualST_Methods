# C5 hub note: a complete report target is not ordered by non-Gaussian intensity

2026-09-25. Parent PLAN4.1 WP2/C5. Scope: local symbolic consequence for the report estimand, separate from the branch estimator design and Sol's D/K identity check. No code, numerical simulation, patient outcomes or new source retrieval. This is a counterexample under explicit artificial laws, not an empirical experiment or a novelty claim.

## A covariance-preserving change can reverse which margin benefits

Let G be standard Gaussian. Let J=4(N_plus-N_minus), with independent N_plus,N_minus each Poisson(1/32). The combined jump count N has Poisson rate 1/16; both G and J have mean zero and variance one. J is the symmetric known-size compound-Poisson member of the current small boundary family. Comparing J to G corresponds to replacing its jump variance by Gaussian variance while preserving total covariance.

At absolute error margin 1:

    P(|J|>1) <= P(N>=1) <= 1/16.
    P(|G|>1) >= 2*integral_1^2 phi(z) dz
               >= 2*phi(2) = 2*exp(-2)/sqrt(2*pi) > 1/16.

The last strict inequality follows, for example, from e<3 and sqrt(2*pi)<3, so e^2*sqrt(2*pi)<27<32. Thus replacing this jump component by the same-variance Gaussian increases this particular error probability.

At margin 3:

    P(|J|>3) >= P(N=1) = exp(-1/16)/16 > 15/256.
    P(|G|>3) <= 2*exp(-9/2) < 15/256.

The Gaussian bound is the usual two-sided Chernoff bound, obtained from its moment generating function; the last comparison is elementary (e>8/3 implies 2*exp(-9/2)<162/4096<240/4096=15/256). Here replacing jumps by Gaussian variance decreases the error probability. Symmetry gives the corresponding ordering for positive one-sided tail margins. No numerical solver or sampled panel was used.

Consequently, same covariance plus less fourth cumulant does not provide a uniform improvement of report error probabilities. Tail benefits depend on the margin and support coefficient relative to the jump size, as well as all retained nuisance components. This supports a concrete report-sensitive estimator/selection question, but does not itself establish that one can estimate or tune it accurately with few patients. A same-family likelihood or risk learner receives both regimes and the same margin information.

## Coherence of any proposed shrinkage rule

If each report independently chooses a different edge shrinkage while the method claims one common conditional field law, check compatibility explicitly. Parameters of one shared edge distribution cannot silently take inconsistent values in overlapping reports. Valid alternatives include (a) one image/patient-conditioned field law whose parameters are selected against a complete declared report family, (b) a family-conditioned recompilation rule fixed before calibration and disclosed to all controls, or (c) an honestly defined report-score learner without a claimed common generating law. The third may be scientifically useful, but probability coherence and the proposed structural advantage then require their own argument.

The algebraic cancellation estimator identifies only selected boundary parameters under assumptions. A calibrated score need not equal a probability, but if r=1-P(bad) is claimed, the retained Gaussian/interior/shared law must actually be specified or estimated. The max-bad calibration wrapper does not retroactively turn an incomplete latent model into an identified probability model.

Use this as a null/adverse and target-definition input to C5. It adds no run, new network or approval gate, and does not demand an advantage theorem before a well-defined empirical method can be tested.
