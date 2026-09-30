# Prospective M1-A numerical implementation contract

2026-09-30. This specification precedes creation of the implementation/tests and any real-data fitting. Parent hub `01a0f269-08fe-7ed2-a7c4-d46e471627f7` owns core/Git and the future resource card. Child scope is numerical library, owned tests and implementation receipts only. All current model settings are requested/accepted gpt-6.1-sol / ultra. No efficacy, new mathematics, reproduction of published scores, calibration or scientific run is claimed.

## Objects, role boundary and information

`RoleMetadata(fit_groups, tune_groups, evaluation_groups)` rejects duplicate IDs and intersections. Every nuisance/supervised fitter requires this object and accepts fitting groups only. `ImageSites(group_id, image_features, neighborhood_features, coordinates)` accepts finite H&E-derived matrices and coordinate/support metadata; it has no RNA/target/count argument. RNA is separate `NativeSupervision(group_id, expression)`, admitted only by supervised fitting functions. Role IDs are conservative source groups until the parent validates patient identity. Arrays are copied/read-only in fixed input objects.

`GraphSupport(n_nodes, edges, edge_weights, normalize_degree=True)` is constructed once, independently of queries; oriented incidence has +1 at the first endpoint and -1 at the second. Positive geometry weights are optionally scaled to mean weighted degree one, preserving graph-size comparability. Zero edges and isolated nodes are retained. Query registration does not construct/change the graph.

`ReportBank(gamma, report_weights)` has nonnegative coupling rows summing to one; `A=gamma B`. A zero-row bank explicitly records unavailable boundary support while retaining all native sites/edges. Positive/negative pair-induced marginals each sum to one and their difference is A. Relative report weights are normalized across all available reports/slides of each effective reporting group, then those groups receive equal total weight. Empty-support groups do not acquire fabricated queries. No site/gene truth imputation is provided.

Prospective source-interface amendment before any real fitting: `NativeSupervision(group_id, expression, observed_mask=None)` permits complete absent native rows as NaN and preserves their graph/image nodes. Native losses and their centered term use observed rows only; partial missing-gene rows are rejected pending a parent panel policy. `observed_report_targets(A, supervision, baseline=None)` reads only observed columns and marks any report with a nonzero coefficient on an absent site unavailable. Its unavailable target remains NaN. COAST-style edge supervision uses only edges with both endpoints observed; full graph prediction remains intact. `training_availability` exposes effective sites/reports/edges for the run record. This addresses the six source-selected sites without count rows and H1's zero cardinal boundary support; it changes no biological endpoint or image information.

## Fixed image representation and candidate

`FittedImageMap.fit(slides, graphs, roles, n_components<=32, n_contexts<=8)` learns image standardization and PCA exclusively from fitting images. Neighborhood embeddings share this projection. Symmetric context is `[mean(phi_i,phi_j), abs(phi_i-phi_j), mean(neighbor_i,neighbor_j), distance]`; its scaling, deterministic farthest-first RBF centers and one bandwidth use fitting graph edges only. The context basis contains one constant plus up to eight RBFs. Deployment can transform all lawful image sites of its slide; this H&E transduction is shared by every family. No target RNA enters this map.

`V_ij=(phi_i-phi_j) tensor h(c_ij)`. With geometry weights Omega and rho>0, `H=(B' Omega B+rho I)^(-1)B' Omega V` is computed with one sparse factorization. `F=F0+H W` exactly preserves F0 at W=0; isolated correction rows are zero. H is graph/image-only and query-independent. The parent refits F0 and all preprocessing for each inner fitting pool and caches only within the identical pool.

For program w on G panel genes, `C=w w'+I/G`, design D and targets T, fit

    sum_r alpha_r (D_r W-T_r) C (D_r W-T_r)' + lambda ||W||_F^2.

For A, D=A H and T=A(Y-F0). Alpha is patient/group-equal. Normal equations are `D' diag(alpha) D W C + lambda W = D' diag(alpha) T C`. Exact solve diagonalizes C and solves one positive ridge system per output eigenvalue; an independently exposed Kronecker solve checks small cases. Lambda is positive; no iterative/approximate optimizer is needed. Native fitting uses C=I unless expressly panel/program-weighted. Program-direction weighting changes effective regularization, which matched scalar controls can absorb.

Pre-science computational amendment after the parent synthetic-target resource pilot: the generic weighted-ridge solver caches only the exact weighted-design thin SVD, keyed by SHA256 of float64 design shape/content and row weights. A two-entry LRU permits alternating anchor/edge weights across three lambdas, with a **256 MiB retained-array payload ceiling** shared by all families. Targets, program/output metric and fitted coefficients are never cached. `clear_ridge_cache` must be called by the parent at every fitting-role transition; `configure_ridge_cache` and `ridge_cache_info` expose bounds/counters. `use_cache=False` supplies the same independent uncached solve. Oversize entries are solved exactly and not retained; old entries are evicted by LRU. The byte ceiling covers retained decomposition arrays, not transient factorization or the process peak, which the parent remeasures with annotation-augmented actual shapes. This change preserves the estimator, labels, grid, role boundaries and every earlier pilot/fixture receipt.

## Genuine matched controls and finite grid proposal

All controls receive identical lawful images, neighbors, fixed graphs, native/report labels, coupling/operator augmentation and fitting-only dictionary. APIs expose both generic designs and convenience supervised fit/predict functions.

| Family | Fitting/prediction |
|---|---|
| RIDGE | Native node `[1,phi,neighbor]` to full panel; patient-equal native MSE. |
| CGL | Native MSE plus centered within-slide native error; alpha controls centered term. Complete-graph identity is tested. |
| REPORT_WEIGHTED_NODE / REPORT_WEIGHTED_CONTEXTUAL_NODE | F0 plus ordinary or identical contextual node-design residual fitted through panel/program report loss, with an optional native/centered anchor. The contextual version prevents privileged context. |
| A_REPORT_RELATIONAL | F0+HW, report panel/program objective. |
| SAME_H_NATIVE / SAME_H_CENTERED | Identical H residual correction fitted on native or native+centered residual targets. |
| B_RAW_REPORT | F0 report plus gamma V W, identical panel/program objective; no common field. |
| COAST_RAW_EDGE_NATIVE | Shared node and independent raw-edge heads, jointly fitted on native Y and B Y with equal-group native/geometry-edge weighting; reports use the raw-edge head. This is a matched adaptation, not a COAST reproduction. |
| CONTEXTUAL_PROGRAM_NODE | Scalar Yw node head with phi/neighbor, average incident shared RBF context and tensor interactions, followed by A aggregation. |
| CONTEXTUAL_DIRECT_REPORT | Panel/program direct residual head with gamma V, A times contextual node features, induced-marginal node differences and symmetric region-context interactions. A fixed fitting-image random Fourier map supplies additional nonlinear capacity; reversal is antisymmetric. |

Node/direct-report `small` and `full` capacities share the exact fitted context. The full map uses fixed seed random Fourier functions of projected phi/neighbor, and tensor products with the shared context. These are reasonable transparent nonlinear-feature rivals rather than output-linear no-context heads. Region descriptors use induced marginals and mean paired distance; they require no molecular outcomes. Pair-coupling terms remain visible separately from marginal-only terms, since B/gamma V can differ under equal marginals.

Proposed at most six configurations per family, to be prospectively frozen/changed by parent before science: RIDGE lambda{0.1,1,10}; A/SAME_H rho{0.1,1} x lambda{0.01,0.1,1}; REPORT_WEIGHTED_NODE/REPORT_WEIGHTED_CONTEXTUAL_NODE lambda{0.01,0.1,1} x native-anchor weight{0.1,1} with centered-anchor weight1; COAST lambda{0.01,0.1,1} x raw-edge weight{0.1,1}; CGL lambda{0.1,1,10} x centered weight{0.1,1}; contextual lambda{0.01,0.1,1} x capacity{small,full}; B three distinct lambda{0.01,0.1,1}. Parent controls ridge intercept, report bank, scaling, actual group IDs, resource ceiling and final family grid in the finite card. No evaluated outcomes can alter these choices.

## Required deterministic behavior evidence

Small literals check baseline at W=0, isolated nodes, edge/report orientation, query-independent graph H, gamma marginals, equal group weighting with unequal report counts, fitting-only preprocessing/role refusal, RNA-free feature signatures, CGL complete graph identity, ordinary multioutput/scalar ridge equivalence, triangle projection harms query13, B equal-marginal coupling inconsistency, and the panel/program objective's closed-form normal equations/eigen-versus-Kronecker solution. Additional convenience-control consistency checks are allowed when needed to verify behavior. Record CPU/wall for these fixtures only. This evidence is computational; real scientific fitting, empirical effectiveness, full N3 gradients/heterogeneity and calibrated risk/cost remain unestablished. The root must integrate a measured resource pilot and prospective card before actual RNA fitting.
