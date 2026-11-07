# Shared morphology and source activity: sustained construction
2026-11-07. OPEN_CONSTRUCTION. This record develops one statistical mechanism and its inference. H-to-mixture learning remains an explicit next joint; no new real study was admitted.

## Source reconstruction and corrected ancestry
Gopalan, Hofman and Blei2015, https://www.cs.columbia.edu/~blei/fogm/2019F/readings/GopalanHofmanBlei2015.pdf : read generative process, posterior prediction, observed-zero exposure term, latent count augmentation, variational updates and appendix complete conditionals. Transfer positive rate factorization and latent allocation; reader activity and tissue measurement are different scientific objects.
Gopalan, Charlin and Blei2014, https://proceedings.neurips.cc/paper_files/paper/2014/file/725a9842a78cde3a681babf8e704f191-Paper.pdf : read content/rating generative model, corrective topic offsets and coordinate updates. Transfer the distinction between content-supported structure and private information. Its item offset prior is positive, so simply setting every private variable to zero at a new input would change that model.
Yu/Meng2011 interweaving is a search lead only: two author-hosted PDF retrievals timed out. Its convergence theorem is not invoked. The scale update below is derived directly by change of variables and tested against the full prior density.

Exact project ancestry matters. LEARNING_SYNTHESIS.md Family M already specifies H-predicted panel total times within-support composition, with native-risk gradients. Real05/06 are implementations and optimizer comparisons of that inherited family, not a new scientific mechanism. NativeAmplitudeOperation adds gene-wise whole-case amplitudes to normalized shapes; FormationCapture teaches an H prior from private molecular posteriors. D405 has fixed mean-one local scale mixtures and positive count emissions. Real03 integrates source/gene variation around a constant gene mean, then separately learns normalized H allocation. Current difference: H-mixture weights enter the SAME count likelihood as shared molecular profiles and source activity; query composition changes the absolute native mean without normalizing it to a constant query total.

## Object and full conditional model
Let Q_di,k>=0 be morphology-associated H weights on the original native support; the core permits nonunit row mass. They are NOT assumed to be measured cell counts. Their fitted H-only construction, units and source boundary must be supplied by the image-side operation. Y_di,g is the original observed count and M_di,g its mask.

Shared profile theta_kg~Gamma(a0_kg,b0_kg), shape-rate convention. In the shared-activity version e_d~Gamma(kappa,kappa), with prior mean1; in the gene-activity comparator e_dg has that law independently across genes. Observed Y_di,g|theta,e~Poisson(e_d sum_k Q_di,k theta_kg), with the corresponding gene factor in the comparator. The none control fixes e=1. The core currently takes positive proper profile-prior means explicitly. The mechanism witnesses use the same fitting-derived empirical prior for all comparators; posterior formulas condition on those plug-in values, and do not establish prior calibration. The scalar oracle uses its separately fixed supplied prior. Production handling of source-unobserved rates is still needed; production handling of all-zero/source-unobserved genes is a remaining contract, not silently filled information.

For a new source with no RNA, E[Y_qi,g|Hq,Yfit]=sum_k Q_qi,k E[theta_kg|Yfit] because NEW e has prior mean1 and is independent of the fitted profile posterior. A training source's posterior e is never copied to the new patient. Source activity may contain technical or biological variation; interpreting it as exclusively technical requires additional evidence. Its independence from the H-represented signal is a substantive modeling choice.

With v_di,g=sum_k Q_di,k theta_kg and T_d=sum_observed Y, V_d=sum_observed v, integrating shared e gives
log p(Y_d|theta,Q_d)=lgamma(kappa+T_d)-lgamma(kappa)+kappa log(kappa)-(kappa+T_d)log(kappa+V_d)+sum_observed[Y log(v)-lgamma(Y+1)].
The same expression applies per(source,gene) for gene activity. Conditional on T_d, the spatial/molecular allocation probabilities are v/V_d. This separates information about relative morphology-associated rates from source-wide activity, while the integrated total term retains absolute-rate learning. Observed zeros contribute to V_d; missing entries contribute to neither term.

## Complete variational inference and its demonstrated limitation
Introduce Z_di,kg with sum_k Z=Y and rate e Q theta. Conditional allocation r_di,kg is proportional to Q_di,k exp(E log theta_kg); e cancels across k. Gamma profile update:
a_kg=a0_kg+sum_di Y_di,g r_di,kg,
b_kg=b0_kg+sum_di M_di,g Q_di,k E[e_d].
Source update is Gamma(kappa+T_d,kappa+sum_observed Q Etheta), or gene-specific totals for gene activity. The none control uses E[e]=1. Repeating these coordinates maximizes a mean-field ELBO. The implemented bound includes the complete exposure term and Gamma KLs; it is monotone in the constructed cases.

Mean-field factorization can distort the actual prediction mean through its exclusion of profile/activity posterior dependence. The fixed one-component oracle gives exact posterior mean60.659006 and variance1318.978225, whereas the converged variational approximation gives mean50.026191 and variance10.384314. This is a17.53% mean underestimate in THAT constructed oracle. It is an inference error, not a measured VirtualST accuracy result.

## Exact latent-count Gibbs and scale interweaving
Latent allocations conditional on current theta are multinomial with probabilities Q theta/(Q theta summed over k). Sample theta from its Gamma complete conditional using those allocated counts and current source activity. Sample source activity from Gamma(kappa+T,kappa+V). These conditionals target the actual posterior, but the ordinary chain can move slowly along the coupled global scale.

Let L be the number of profile elements and m the number of activity variables. Set r=sum(theta), psi=theta/r, lambda=e*r. The Poisson rates are invariant: e Q theta=lambda Q psi. The transformation Jacobian is r^(L-1-m). Under the Gamma priors, the conditional density of r is
p(r|psi,lambda,...) proportional to r^(p-1) exp(-A r-C/r),
p=sum(a0)-m*kappa, A=sum(b0*psi), C=kappa*sum(lambda).
Thus draw r from GIG(p,2A,2C), then theta=psi*r and e=lambda/r. This is an exact additional posterior update, with unchanged likelihood and target distribution. In the scipy convention the shape argument is2sqrt(A*C) and scale sqrt(C/A).

Shared activity permits one common scale move across genes. Gene activity permits INDEPENDENT per-gene scale moves; applying only a common move leaves other weakly determined scales. Both versions are implemented. Direct density/Jacobian checks cover unit and nonunit Gamma shapes. The scalar ordinary chain gave mean50.194846 and lag1 correlation.9821; exact-scale interweaving gave mean60.722398 and lag1 correlation-.0088 for the same fixed seed and retained length. Separate gene-scale oracle means60.659006/30.307092 were approximated by60.632257/30.316605. These are specific numerical checks, not general mixing or calibration guarantees.

## Mechanism witnesses and usable repair
All fixtures use explicitly invented, known morphology mixtures and integer source counts. Scores below compare predicted conditional means with the known constructed mean; they are not the project's real-count development endpoint.

| Constructed source regime | No-activity posterior mean | Shared-activity posterior mean | Gene-activity posterior mean |
|---|---:|---:|---:|
| Common source multipliers1.5/.5 | 763.0840 | 6.1018 | 99.5493 |
| No source variation | .1911 | 13.6808 | 50.7484 |
| Opposite gene-specific multipliers | 1121.3163 | 1070.7679 | 6.7525 |

This gives a concrete gain mechanism: shared shape can be learned despite source amplitude confounding. It also shows a concrete failure and repair: a common source multiplier does not represent gene-specific changes; the gene-activity version does in this fixture. Unnecessary activity uncertainty has a cost in the no-variation fixture, so scope and strength must be learned or shrunk rather than assumed always useful. The refined sampler targets the specified posterior more accurately; it need not reduce fixed-parameter error in every witness when that model allows unnecessary variation.

## What morphology information must supply
For fixed theta, stack the Jacobians of normalized source probabilities v_d/sum(v_d) with respect to vec(theta). Global scaling is always a null direction. In the overlapping two-profile/two-gene fixture rank is3 of4, leaving only that scale; in the disconnected fixture rank is2. Two differently scaled profile matrices then have identical conditional probabilities but different new-mixture predictions. A proper marginal prior can prefer one; this is not a claim that their full marginal data distributions coincide.

A full-column-rank source design with fully observed genes makes equality of conditional probabilities imply theta'=c*theta. With masks or rank-deficient designs, the stacked conditional Jacobian supplies a local information calculation, not a general global-identifiability theorem. This directly guides H-to-Q construction: preserve within-source morphology variation and cross-source anchors, instead of encoding only source identity. More tokens are not more patients.

## Next work on THIS mechanism
1. Resolve source-activity scope and strength using fitting information and explicit priors. A candidate hyperparameter update has score m(log kappa+1-digamma(kappa))+sum(E log e-E e); its uncertainty and scale dependence need analysis. Do not choose scope from held-patient outcomes.
2. Construct the actual H-to-Q representation from original methods, including how shared morphology is distinguished from source appearance and how weakly informed profile directions affect the query. The core's known-Q advantage does not establish this missing bridge.
3. Carry source/private uncertainty into the native posterior mean. Mean-field, exact scalar quadrature and interwoven sampling are explicit comparators; computational approximation must be judged at the prediction functional.
4. Only after the complete image/learning/query operation and its gain joint are coherent, prepare a concentrated real comparison. Existing72/256/36 constraints and the full20percent/mechanism goal remain unchanged.

Evidence: tools/research_hub_20261016/shared_morphology_construction_v047.py and check_shared_morphology_v047.py; exact executed record manifests/shared_morphology_construction_v047.json. This turn used12 variational construction calls and12 posterior-sampling construction calls, all invented inputs, zero real dataset reads and zero real fits.
