# Bounded partition native field design v001

2026-10-01. **ONE_COMPLETE_KNOWN_TREATMENT_NOT_SELECTED.** Record BND_PARTITION_001 specifies one finite normalized-Gaussian field; it releases no implementation, fit or scientific card. Root01a0f525 alone owns core/card/Git. Requested/inherited gpt-6.1-sol/ultra; separate runtime identity unavailable. Root disclosed the positive-partition seed and Bernstein objection. No sibling BND_LINK proposal was read before this original froze.

## Evidence and falsifiable difference

The audited old SOFT card remains STOP_ABSORBED_ADAPTIVE:310 fits, six valid patients, candidate MSE.309542336829 versus ROW.230062252933, with the all-seven-rival conjunction failed. C1's required L=1 and H1's absent anchor remain unavailable. Saved fields are residual-dominated; A1 preclip/deployed slopes are−1.474435/−.037615, while clipping reduces E1's distortion from1.278978 to.790637. These observations motivate examining fitting/deployment consistency; they identify no E1 cause.

The proposed improvement is finite patient-gradient prediction under a field fitted and deployed identically. Its representation and constrained regression are conventional. The independently authored exact box-regression copy must match; outperforming that copy is neither possible nor an advance criterion. A real gain could justify useful task-specific transfer, with methodological novelty still unestablished.

## One representation and information contract

Keep y=C/L unscaled, the complete published catalog denominator, CD3D+TRAC numerator, fixed native geometry/S/a, and beta=5000 a'f. H&E embeddings, pathology, relative depth and existing image metadata are the only deployment inputs. All native sites receive the same query-independent field. No monotonicity, patient-ID feature, target RNA, new annotation, endpoint or cohort is introduced.

For fitting set F, reproduce the existing patient-equal six-PC map and phi10/g6/psi77 construction and fitting-only standardization (source lines126–170,259–300). Take z=clip(standardized psi77 without its constant column,−6,6), dimension76. All preprocessing uses F images only; no new encoder or learned feature selection. Undefined depth is zero plus its existing anchored flag. Reject insufficient PCA rank or invalid inputs.

Choose K=16 centers on ALL F native image sites, with weight1/(|F|N_p). Initialize lexicographic-first z/patient/native-index, then fifteen farthest-first selections with the same tie ordering; run exactly20 weighted Lloyd updates, nearest-center ties by center index, then lexicographically order centers. Empty/duplicate centers fail without restart/K fallback. Let D be the median of the120 distinct-center squared distances divided by76 and H=max(D,1e−12). For alpha in{.75,1.5},

`l_ik=−||z_i−c_k||²/(2 alpha² H·76); Phi_ik=exp(l_ik−max l_i)/sum_j exp(l_ij−max l_i).`

Thus Phi>=0 and Phi1=1. Underflow-safe normalization always retains at least one unit exponential; nonfinite arithmetic fails. Mathematical Gaussians are strictly positive, while machine underflow may produce zero weights. At remote contexts the clipped descriptor still assigns prototype weights: legality is preserved, support, information and uncertainty are not supplied.

## Convex native/report learner

Let V_p be unchanged eligible native rows, M_F the available fitting reports, m=patient-equal native mean, s=max(patient-equal native SD,1e−6). Fit ALL16 coefficients, including the constant direction, toward m with

`theta*=argmin_{0<=theta<=1} J(theta)`

`J=mean_{p in F} mean_{i in V_p}[(Phi_pi theta−y_pi)/s]²
 +mean_{p in M_F}[(a_p'(Phi_p theta−y_p))/(s||a_p||_2)]²
 +(lambda/16)||theta−m1||²/s².`

Require at least two fitting reports and each fitting patient to have eligible supervision. Unavailable report terms are omitted by the frozen measurement rule; native fitting rows from C1/H1 remain eligible. No outcome/depth weighting, label smoothing or intercept exemption is added. All query support stays fixed; unknown y outside S never fills a required measurement.

This is augmented bounded-variable least squares with Hessian
`2/s²[sum_p Phi_V'Phi_V/(|F||V_p|)+sum_p Phi'a a'Phi/(|M_F|||a||²)+(lambda/16)I] >0.`
Compact feasibility and lambda>0 give a unique minimizer. These are ordinary facts conditional on fixed preprocessing, not joint-training or statistical theorems. Deploy f=Phi theta directly, without clipping or refitting: f in[0,1] for every valid X and signed reports obey5000 sum(a_negative)<=beta<=5000 sum(a_positive).

The entire NEW menu, ordered, is (alpha,lambda)=(.75,.001),(.75,.1),(1.5,.001),(1.5,.1). Its penalty units are scaled fraction-square per coefficient; it does not inherit old tau/ridge values. All eight outer LOPO roles persist: outerA1 tunesB1, otherwise tunesA1; inner F excludes held+tuner, outer F excludes held. Refit all preprocessing on each F; tune using deployed primary report error, lowest index on ties. F-image preprocessing includes supervised recipients; this is not strict nuisance cross-fitting. No donor bank is needed by this treatment; reference competitors retain their lawful fitting-only banks.

## Necessary identity and attribution controls

Use an independent ordinary constrained-regression implementation on the EXACT augmented design/bounds/penalty as the identity check. Keep the same centers, alpha/menu, information and16 coefficients for unrestricted fitting, reporting both raw and clipped fields. Cross box versus unrestricted/clipped treatment with native+report versus native-only loss (omit only the report term). Add a same-basis box report-only diagnostic, omitting only native loss. Each receives four opportunities and its own whole-patient preprocessing. These controls separate representation, domain constraint and report rights; raw fields are diagnostic when outside the lawful fraction range.

Retain ROW, BIAS, REFCTX, HARD, PLAIN, DIRECT and ZERO under their strongest frozen legal interfaces and four-opportunity rights; disclose77/81/90-column versus16-coefficient capacity and donor differences. Same-basis controls prevent crediting nonlinear representation to box constraints. A direct same-information report rival receives a'Phi and g,16+6 columns, the same fitting reports, centered ridge and four configurations; it predicts within the existing signed report range. Preserve full native fields, every sign/failure/unavailable slot and complete computation. Future implementation/resource/fit budgets require a separate prospective card.

## Counterexamples and limits

For this strictly positive basis, f(z_0)=0 with theta>=0 forces theta=0; therefore exact zeros beside positive fractions are excluded. With distinct Phi rows, unrestricted coefficients can interpolate targets(0,epsilon) at two sites and clipping leaves those two predictions exact. This is a representational adverse witness, not a risk theorem for the declared positive-ridge objective.

Root's independent Bernstein witness strengthens the general warning:4u(1−u) is globally in[0,1] but degree2 Bernstein coefficients(0,2,0) violate the box. Endpoint-zero box coefficients give a midpoint at most.5. Box constraints are sufficient, not necessary for lawful fields; this witness adds no second learner.

If a'Phi=0, every predicted report is0. Identical descriptor rows on S give such a support-null; image-indistinguishable molecular differences remain unrecoverable. For y=(.2,.8), raw q=(−.1,.5), a=(−1,1), report error is0 through cancellation, whereas clipping gives error−.1 in fraction-slope units. Native contraction therefore need not contract signed report risk. Generally risk includes5000²[(a'(f−mu))²+a'Cov(Y|X)a]; boundedness estimates neither term.

Rare low fractions face positive-weight leakage, coefficients at zero, shrinkage toward m and poor resolution of small peaks. No universal approximation, report dominance, biological-state, capture, calibration or causal claim follows. All six valid patients, including four below working2SD, remain; all sources are adaptive and ncal0.

## Reading and disposition

Selected primary reading: [Bugmann1998 ICAPR tutorial](https://cim.mcgill.ca/~jer/courses/ai/readings/icapr98.pdf), sections2–3, equations1–2/learning procedures; [Boyd–Vandenberghe2004](https://stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf), section4.4/4.4.1 constrained least squares and6.3.1–6.3.2 Tikhonov. [SciPy official bounded least-squares documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.lsq_linear.html) verifies the conventional direct interface. These readings support known constructions, not VirtualST efficacy; exact depths/access failures and evidence pins are in JSON.

Freeze this original for independent comparison criticism. Select no learner here. Current implementation, PCA/prototype construction, solver/transport/optimizer, count/NPZ parsing, scientific invocations and new endpoints are all0. Old packages/310 fits/repair allowances remain closed; all frozen sources/results are preserved.

