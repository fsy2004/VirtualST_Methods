# T2-state-estimator

Status: Count/untied controls implemented;0.4negative result;0.5residual prototype checked
Category: method
Blocked by: None for explicit/tangent source construction

Output: Same-decoder centered count moments, independent centered softplus control, sparse diagonal graph/exact skew, localSPD Newton/right-GMRES, -F fallback and implicit transpose gradients.0.4real result has no useful increment over nonlinearMLP; preserve it.0.5anchors the count residual around a nonlinear image base; spatial terms act only on the residual. Zero-map base output/gradient preservation and nonzero-drive finite differences/shared queries pass constructed checks.

Next: implement an explicit residual and a local Fisher-block tangent with the same compact3Kdrive and nonlinear base. The tangent is a block approximation, not the full graph/skew tangent. Count total work. Source/math/review pointers: knowledge/count_residual_repair_20261014.md and manifests/count_development_20261014.json. Ordinary softplus transfer is now implemented, not a published MON/MIGNN reproduction.
