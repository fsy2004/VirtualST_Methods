# Independent mean and molecular dependence: exact anchored count component

2026-10-16 / source-only alternative to the current covariance-learning pilot.
This implements a task-specific correction derived from information projection
and disjoint learning, not copied code or a claim of a new general theorem.

For H-only state priors r_ik and unrestricted positive modulation v_igk=exp(d),
set lambda_igk=mu_theta,ig*v_igk/sum_l r_il*v_igl. Then the exact count-circuit
mean is mu_theta for every H, independently of the dependence parameters. For
strictly positive priors, these rates uniquely minimize

  sum_k r_k [lambda_k log(lambda_k/v_k)-lambda_k+v_k]
  subject to sum_k r_k lambda_k=mu.

The elementary multiplier equation log(lambda_k/v_k)+nu=0 yields the displayed
normalization. For zero-prior states the unique-minimizer statement is restricted
to the positive-mass coordinates. This is an established information-geometric
operation adapted here to native-count state emissions, not first-ever theory.

The important learning change is separate trainable branches. Raw native mean
score updates only theta. The joint count loss updates only gates/modulation,
with log_mu detached; shared trainable encoders are rejected by the parameter-
ownership contract. Fixed image features/scaler buffers can be shared. Therefore
dependence learning cannot drag the fitted H-only mean through this emission
path. A richer joint law can be learned around a mean, instead of selecting a
mean as a side effect of an incorrect count mixture. It can later supply a
mean-anchored working covariance to tree_precision.py; it is not another arm in
the current already completed0.9run or the first upcoming precision comparison.

New source mean_preserving_circuit.py provides anchor_count_mean and separated
native losses. Three tiny checks test exact prescribed means/state ratios,
distinct joint emissions, disjoint gradients/mean-parameter preservation, K1
and invalid/shared branches. This is a mathematical component, not a complete
fitted estimator, calibration result or measured accuracy gain. The active
complete learner remains precision_learning.py pending its finite discriminator.
