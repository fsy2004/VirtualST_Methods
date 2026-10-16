# First molecular teaching development result

2026-10-16 / D172. Exact config/result/source identities in the summary and
execution manifest manifests/molecular_development_20261016.json. This is adaptive development on the same8cases,
not independent confirmation or a tuned final comparison.

| Model | Mean native deviance | Count MSE | Graph-difference MSE | New fit seconds |
|---|---:|---:|---:|---:|
| molecular_raw | 0.717388675 | 0.883179442 | 0.516135293 | 21.275271 |
| molecular_teaching | 0.783371503 | 0.811216294 | 0.487873278 | 39.007431 |
| spectral_mean | 0.748842128 | 0.721358609 | 0.492526817 | 41.813809 |
| direct_mlp | 0.737185317 | 0.907217653 | 0.530153847 | 0.000001 |
| constant | 0.787603827 | 0.661096521 | 0.480261521 | 0.026350 |

Raw improves primary over the unchanged oldMLP by2.685%, with three
sources improved but E1worse. Capacity differs (60830vs25872parameters), so this
does not identify a tree-specific mechanism. Both squared-error averages improve
slightly versusMLP but remain worse than the trainingconstant. Soft teaching
worsens primary versusraw by9.198% and worsens every one of the
four sources, while improving the two squared-error means. It has no useful
primary increment and adds4teachers/160updates. Spectralmean is also not better
than the oldMLP primary in this finite configuration. Do not expand these arms
or tune alpha/epochs after outcomes.

The result resource snapshot reports127.5272541s/695816192bytes peakRSS,20persistedfields before
held-count intake, nofailedarm/retry and exactmodel reload/oldMLPfield agreement.
All native/missing/zero/source limits remain. The oldMLP fit6.8712213s is charged
historically; encoder/fullassay cost is excluded. Currentconstant floor1e-8 and
float64 denominator are source-defined; preserve its values rather than silently
substitute an earlier constant result.

The result supports changing the way the teacher is used. It does not establish
why the teacher hurt primary error. The next concrete algorithm supplies fixed
H-only molecular covariance/precision while retaining raw integer labels, with
same-network native and marginaldiag(C) controls. Its free-mean proper-risk
identity and source-heterogeneity limits remain explicit. No newrealrun is created
by writing this result note. Cumulative path:3realinvocations/14fittingobjects,
880AdamWupdates plus16FWexpansions; same8uniqueadaptivecases.
