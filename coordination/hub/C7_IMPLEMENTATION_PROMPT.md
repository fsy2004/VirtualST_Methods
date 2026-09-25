# C7 stage A: native lift-mixture implementation and mathematical contracts

Parent: PLAN v4.3 / D061 / S4 / WP4. Owner: existing validation task 01a0d6d3-3784-79b2-9f45-e92fd5e0ec1f, gpt-6-sol / ultra. Sole repository C:/Users/fsy/Desktop/VirtualST_Methods. This is a new bounded implementation card under existing local authorization. It does not extend the C6 method branch's no-run card. C6 final finite fitting/evaluation configuration is still pending; do not select or run a learned scientific comparison yet.

## Frozen implementable mathematical interface

The method branch supplied an explicit finite native observation law. Accept real arrays H (d by m), L0 (m by d), N (m by q), W_k (m by m), native mean mu (d), mixture probabilities pi_k, gamma>=0 and positive definite Omega (d by d). Require `H L0=I`, `H N=0`, `N.T N=I` for the Euclidean prototype, declared tolerances, finite entries, nonnegative normalized pi and a fixed computational refinement. More general physical/area metrics require a separate declared input convention; do not silently renormalize N or change refinement. There is no fine-resolution truth input.

Define `b_k=H W_k L0 mu`, `bbar=sum_k pi_k b_k`, `m_k=mu+b_k-bbar`, `K_k=(H W_k N)(H W_k N).T`, `V_k=Omega+gamma^2 K_k`. The native law is `sum_k pi_k N(m_k,V_k)`. A physical linear native query row a has component mean `a m_k`, variance `a V_k a.T`; all queries are pushforwards of this common joint law. For a nonnegative margin tau around fixed point prediction a mu, return the exact univariate-normal-mixture probability `P(|a(Y-mu)|>tau)` using stable normal CDF/survival functions, including deterministic zero-variance cases if supported by the interface. This scalar event is an implementation contract, not a complete N3 release policy.

Implement stable native mixture log likelihood for a supplied row-batch of native observations using Cholesky and log-sum-exp. No latent observation, target-patient warp or outcome-derived query enters inference. Explicitly handle degenerate/no-null-space q=0 and gamma=0. Positive-definite Omega gives positive-definite V_k; reject invalid covariance rather than adding an undocumented variance floor. Native mean exactly equals mu after mixture centering. A direct native parameterization receiving the resulting m_k,V_k is mathematically identical and is a required equality check, not a reason to reject the representation.

## Work and ownership

Read AGENTS, full mandate/current PLAN, STATE/D034/D061, this card and actual C6 spec available at execution. Inspect live status and existing Python/dependency route narrowly; no install, environment reconstruction, server or download. Own only:

- src/c7_lift_mixture.py
- tests/test_c7_lift_mixture.py
- workstreams/validation_design/C7_IMPLEMENTATION_v001.md
- workstreams/validation_design/C7_IMPLEMENTATION_v001.json

Do not edit root/core/method files or prior C2/C5/C6 artifacts. Use the installed repository runtime if available; if not, report the precise missing dependency without installing. Prefer NumPy/SciPy if already available. Keep APIs small, explicit and reusable by the eventual frozen finite comparison.

## Necessary behavior checks and ceiling

Use deterministic, explicitly artificial fixtures only: H/L0/null identities and shape rejection; invalid pi/covariance rejection; exact gamma=0/direct fixed-lift equivalence; W=I null invisibility; native mean centering; direct native mixture versus derived mixture likelihood and scalar event equality; report pushforward under a nontrivial row; invariance to an orthogonal change of N basis; no-null-space case. A small predeclared constant fixture is enough. Do not add stochastic Monte Carlo, fit a candidate, choose a favorable seed, read real outcomes or invent performance results. A numerical identity test is implementation evidence only.

First checkpoint 12 active minutes after mandatory recovery, <=60 seconds total process CPU for these fixture tests, <=10 MiB new files, no scientific fitted comparison. Stop after relevant checks pass or a specific unresolved failure is saved. Record exact interpreter/dependency versions used, commands, exit codes, inputs fixed before execution, timing, source/output hashes and accepted model/effort. Preserve failures and repairs. No Git mutation or automatic extension. If C6 final spec conflicts with this interface, report the exact difference to hub before changing the mathematical model.

## Next stage, not yet authorized by this card

Stage B will be a separately frozen finite fit/evaluation configuration from C6: target N3 effect, exact supportive/null/hostile generators, actual strong baselines, training/query/evaluation roles, attempts/seeds/parameters, metrics, tolerances, total compute and stop/revision rules. Do not treat stage A tests as real performance, complete S5, or an accepted novel method. Freeze your four owned files and report stage A results promptly; await that exact next card.
