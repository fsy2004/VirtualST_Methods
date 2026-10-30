# D405 same-parameter marginal control construction check

Latest: PASS; 28 targeted invented checks passed. Attempts preserved: 2.

Per-gene marginal likelihood removes joint latent coupling with unchanged parameter shapes, shared warm initializer, native head, regularization and finite budgets. Gene posterior is proportional to f_k rho_kl NB_g. The tight MM bound includes frozen entropy and skips unobserved genes entirely.

The original joint frozen Q includes gate/rho self-KL anchoring for all-missing vectors. This control skips them, as its observed-gene objective requires. Finite MM geometry and trajectories therefore differ; same parameters do not imply identical optimization.

Native-only, identity-PGF and constant controls retain their original names and APIs. Marginal alpha=0 delegates exactly to native-only. No scientific gain, real fit, panel selection or >=20% endpoint has been measured. See JSON for exact pins, finite fit trace and all failure receipts.
