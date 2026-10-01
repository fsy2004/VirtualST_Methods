# Root soft-reference executor provenance repair v001

2026-10-01. One bounded pre-card root repair, pending targeted independent acceptance. No real comparison/RNA release has occurred.

The reviewer found two related executor defects: a failed returned prediction could be omitted from numerical totals, and an interrupted/failed fit could lose its STARTED record and final optimization diagnostics. Root now persists attempts before computation, returned status/diagnostics/counters before post-call guards, and partial fit/prediction ledgers/resources on failure. NaN/Inf failure diagnostics become explicit unavailable tags in JSON; no numerical failure is accepted. The zero-model support-stop also records its card/resource identity. An arbitrary interruption before a prediction packet returns has unavailable internal counters, explicitly disclosed.

Eight root contract tests passed after ledger changes (1.537s internal;8.171s tool wall). The final nine passed after nonfinite failure serialization (1.506s;8.455s tool wall). Four added tests use only a literal mocked driver, never actual PCA, fitting, RNA or a resource fixture. The same learner, primitive, adapter, patient roles, menu, gate and caps remain unchanged. Exhausted primitive2/2 and learner-author2/2 repair histories remain separate. No scientific retry or third package is created.

Companion JSON binds the original pending-adoption hashes and final source/test hashes, exact repairs and limitations. Sources stop writes pending reviewer acceptance. A prospective frozen card and one real execution remain the next scientific dependency.
