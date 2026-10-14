# T2-state-estimator

Status: Prototype implemented;18operator/model constructed checks pass
Category: method
Blocked by: Real-run T0/T1 for efficacy

Implemented: baseline-centered same-decoder count moments, local SPD curvature preconditioner, sparse diagonal graph/exact skew, matrix-free Newton-GMRES/-F descent fallback and first-order implicit transpose adjoint. infer/query reuses the canonical state. Solver options/fit ancestry persist; numerical limits fail explicitly.

Evidence: experiments/COUNT_OPERATOR_20261014/behavior_checks_final.txt; manifests/count_operator_implementation_20261014.json; focused static review knowledge/count_operator_review_20261014.md. Covers nonlinear coefficient finite differences, independent tiny Jacobian/linear reductions, transpose, missing/zero, query and state persistence behavior. No real-data fitted gain or production GPU benchmark. Generic MON/MIGNN control remains to implement at T3.
