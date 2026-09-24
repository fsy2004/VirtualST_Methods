# B06/N1: from local expression differences to a conditional interaction field

**2026-09-19, D020.** Seven keyword queries and 16 direct original/official reads exhausted this budget. The full prompt, PLAN/STATE, and D019–D020 were restored. After mechanism review, the lead agent authorized a small CPU tensor prototype (§9). There was no raw-data/weight download, installation, or server run. This is a falsifiable paradigm, **not proof of a real defect, superiority over direct conditional models, or confirmed novelty**.

## 1. Two drafts and decision

| Draft | Estimand/mechanism | Main counterargument | Disposition |
|---|---|---|---|
| A: spatial allocation per patient/gene | Condition independent-Poisson counts on a gene's patient/slide total, giving a spot-multinomial allocation and removing its common multiplicative patient/gene level. | Spot capture/exposure still affects allocation probabilities. Ordinary conditional Poisson/multinomial already implements the core idea; allocation cannot recover absolute level. | Keep as direct baseline, without independent architecture or novelty claim. |
| B: within-slide spot×gene conditional interaction field | Condition a two-spot/two-gene table on both row and column margins; learn local log odds free of row/column multiplicative terms. Use one compatible neural field for all quartets, an auditable spatial×gene comparison design for coverage, and isolate point-level training from relation training. | Exact cancellation fails without Poisson/separability. Removing row/column terms also removes biological variation not distinguishable from them. Standard conditional log-linear/CLR or ordinary split-head training might explain all benefit. | Only draft recommended for mathematical/tensor prototype in this batch. Its differentiation and value await experiment; conditional likelihood itself is not new. |

Unlike B05's fixed-matrix quadratic penalty, draft B changes the observation model and identifiable target. It does not stack context/MoE/DRO/Hodge modules. Standard conditional models are the nearest mandatory comparators regardless of age.

## 2. Consequential defect hypothesis and information boundary

The hypothesis is that some incorrect local relation predictions arise because a model fits spot-wide depth/total and patient-by-gene common levels without learning morphology-by-gene interaction well. This **requires real-patient testing**. Failure to report conditioning in a paper is not proof the method fails.

For spot `i` and gene `g` within patient `p` and one slide, consider the conditional model

`Y_ig independent Poisson(mu_ig), log mu_ig = u_i + v_pg + H_theta(I_i,g,C_p)`.

`u_i` is shared across genes in the spot, and `v_pg` across selected spots for a patient/slide gene. These can include capture, total RNA, overall gene activation, and other biological quantities; **they cannot be declared pure technical nuisance or “purified away” without evidence**. Multiplicative separability and Poisson sampling are assumptions for a conditional proposition, not known ST facts.

The intended target is

`delta_(ij,gk) = log(mu_ig mu_jk / (mu_ik mu_jg)) = H_ig-H_ik-H_jg+H_jk`,

the spatial log-fold-change of gene `g` relative to `k`. It differs from single-gene `mu_ig-mu_jg`, cross-patient gene levels, and true cell state; no `k` must be a constant housekeeping gene. A possible use is to locate prespecified relative changes among genes/programs, whose adequacy for a scientific question must be evaluated separately from point-expression uses. Conditioning cannot create H&E-missing information: if identical images arise in two worlds with opposite interactions, it cannot recover both correct `delta`s. Scope must narrow or unpredictability be acknowledged.

## 3. Exact four-cell conditional law, derivatives, and failure

For `[[a,b],[c,d]]`, let row sums be `R1=a+b,R2=c+d`, column sums `C1=a+c,C2=b+d`, and `N=R1+R2`. Fixing margins leaves `T=a` with

`L=max(0,R1+C1-N), U=min(R1,C1), T∈{L,...,U}`.

The independent-Poisson factor `exp(-sum mu)` is constant across feasible tables and row/column exponential terms depend only on fixed margins. Remaining log weight is `t*delta-log[t!(R1-t)!(C1-t)!(N-R1-C1+t)!]`, equivalent to Fisher's noncentral hypergeometric distribution:

`b(t)=log binom(C1,t)+log binom(N-C1,R1-t)`;

`logZ(delta)=logsumexp_(t=L..U)[b(t)+t*delta]`;

`P(T=t | margins,H)=exp[b(t)+t*delta-logZ(delta)]`;

`ell(delta)=logZ(delta)-a*delta-b(a)`.

Thus `ell'(delta)=E_delta[T]-a` and `ell''(delta)=Var_delta(T)≥0`. For finite `delta` and `L<U`, variance is positive; at `L=U`, loss is identically zero and the table has no information. A zero row/column margin often creates that degeneration; adding pseudocounts cannot be called exact conditional likelihood. These are standard conditional-distribution/exponential-family facts, not project theorems ([SciPy formula](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nchypergeom_fisher.html); [Fog §§3–4](https://cran.r-project.org/web/packages/BiasedUrn/vignettes/UrnTheory.pdf)).

Compute with log-gamma combinations and chunked log-sum-exp if needed. Adjacent unnormalized weights have ratio `exp(delta)*(C1-t)*(R1-t)/[(t+1)*(N-C1-R1+t+1)]`. Fisher and Wallenius distributions must not be interchanged. Exact cost per quartet is `O(U-L+1)`; truncation or a normal approximation changes the exact objective. Extreme values, long support, and zero-information cases need separate records.

**NB counterexample.** Let the four counts be independent size-1 NB (geometric) with mean `[[1,2],[3,6]]`. Mean cross-ratio is 1, so Poisson conditioning predicts equal feasible tables when all row/column margins equal 1. Geometric `q=mu/(1+mu)` gives `[[1/2,2/3],[3/4,6/7]]`; diagonal/antidiagonal probability ratio is `(1/2*6/7)/(2/3*3/4)=6/7`, not 1. Ordinary NB variance does not preserve exact cancellation. A common random multiplicative factor integrated before conditioning would need its own derivation; adding a dispersion head alone is no fix.

**Composite dependence and selection.** Quartets reuse counts, so their summed loss is a composite conditional likelihood, not a joint likelihood of independent tables. Under correct four-cell modeling each conditional score has mean zero, but shared cells/patients correlate variances. Quartet count cannot replace patient count or justify confidence intervals from a naive inverse accumulated Hessian. Selection must be prespecified or use only conditioned margins/image/geometry. Selecting by observed `a` sign or model residual biases scores: with margins `(1,1)` and true `delta=0`, two tables have probability 1/2; keeping only diagonals drives estimate toward `+∞`. The prototype accepts only a registered design or image-geometry plus fixed-gene graph, not adaptive RNA-value selection. Technical depth still changes margin distribution, information, and fit efficiency. Cancellation is not a claim that changing depth leaves parameters/performance unchanged.

## 4. Task-specific modification: relationship coverage and protected interaction

### One compatible field

Freeze or separately budget a pathology encoder; local feature `z_i` and allowed slide image context `C` enter `U_i=f_theta(z_i,C)`, gene feature enters `V_g=v_eta(e_g)`, and the minimal field is `H_ig=U_i^T V_g`. This is an existing low-rank/bilinear parameterization, not a novelty module. A nonlinear decoder needs equal-capacity comparison. Gene embeddings and context have precedent ([HistoGPA audit](theory_n1_b04.md)). Derive every `delta` as a double difference of the same `H` for spot/gene consistency. Select local neighbors by image/physical location, never target RNA; do not connect across tissue gaps just to force graph connectivity. Missing inter-component relations must be labeled. Projecting free edge outputs into `H` would also be known graph-potential/low-rank algebra, not the source of a contribution.

### Auditable spatial×gene design

Let oriented spatial incidence be `B_s`, gene-comparison incidence `B_g`, and complete Cartesian training set `Q=E_s×E_g`. Then `D(H)=B_s H B_g^T`. Freeze orientations by ID/physical rule; flipping either edge flips `delta` and the corresponding table, leaving loss equivalent.

**Standard linear-algebra conditional result:** if both graphs are connected and full Cartesian pairs are covered, `ker D={r 1^T+1 c^T}` and `rank D=(n-1)(G-1)`. Each incidence has rank nodes minus one; Kronecker rank multiplies, and the row-plus-column additive subspace has matching dimension `n+G−1`. With `c_s,c_g` components, rank becomes `(n-c_s)(G-c_g)` and extra unidentified directions remain. This is graph/tensor algebra, not a new ST identifiability theorem. Two spanning trees use `(n-1)(G-1)` quartets instead of all `O(n²G²)`, but may have poor conditioning and long-path error. Sparse or zero-count tables may have `Var(T)=0`, degenerating the effective information matrix `D^T diag(Var(T)) D`: **geometric connectivity does not establish count information, neural identifiability, or transfer**. Use sparse matvecs in large cases and explicit ranks only for small diagnostics.

Independent review exposed extra component-by-gene gauge. In disconnected components A and B, with two genes and means `[1,1]` in A and `[2,1]` in B, all within-component `delta`s are zero yet between-component gene ratios differ; an `r_i+c_g` head cannot recover them. **Release conditional relations only for disconnected designs.** Gate point readout on connected spatial and gene graphs, then audit actual count-information rank. Do not bridge empty tissue or add an ad hoc component-aware head to rescue the claim in this batch.

The research modification would define “which relations are supervised” using a prespecified local spatial graph, a covering gene-comparison graph, and actual count-information gaps. Compare coverage designs against arbitrary random sampling at equal quartet budget; retain maps of missing rare regions/genes instead of reporting only favorable remaining locations. If graph design is a direct use of existing optimal design, classify it as such. Value must show more transferable relations or better failure localization, not simply more edges.

### Point expression cannot secretly recover canceled information

Only relation loss gives gradients to `theta/eta`, with patient-equal composite weighting. A separate absolute head `phi` may learn `log mu_hat = stopgrad(H_tilde)+r_phi(z_i,C)+c_phi(C,g)` from training RNA and deployment images. `r/c` are separately predicted levels, not identified technical factors; no new-patient RNA margins may be read.

If numerical gauge for `H_tilde` is needed, double-center on a fixed complete-slide image support and fixed gene weights, or use a frozen training reference. This selects an equivalence-class representative, not absolute truth. **Do not center by inference minibatch**, which changes output by partition; cache complete-support statistics or use the fixed reference. Double differences need no gauge choice. Frozen encoders permit branch isolation; fine-tuned encoders need blocked absolute-head gradients into the relation path. Separate training, shared joint loss, and PCGrad are direct comparators. PCGrad projects conflicting gradients but does not block nonconflicting absolute supervision from a shared representation ([§§2.3–2.4](https://arxiv.org/html/2001.06782v3)).

The architecture enforces `D(log mu_hat)=D(H_tilde)=D(H)` because added row/column terms cancel. This is a testable difference from an unconstrained fusion head, not proof that learned double contrasts are correct or that invisible levels are restored. Changing full-slide/gene support requires a renewed gauge convention; a minibatch is not complete support. Stop an independent architecture claim if a standard conditional network plus ordinary independent head has identical behavior/outcomes. A relation branch can succeed while the absolute head fails under new capture levels or invisible biological changes; report both.

## 5. Objective, interface, and cost

Proposed relation loss: `L_rel=(1/P) sum_p [sum_(q in Q_p) w_q ell_q(delta_theta)/sum_q w_q]`, fixing weights/graphs inside the training boundary. Retain a patient's zero-information status rather than calling zero loss successful learning. Whether it remains in the mean denominator must be preregistered; report informative/noninformative patient strata without silent exclusion. Margin/information-based resampling changes the target and must be logged; parameter-dependent weights cannot secretly alter score gradients.

The point head has a separately chosen Poisson/NB/regression target with its own fit check, without gradient backflow to `theta`. Protection discards potentially useful supervision relative to joint training, a cost rather than a presumed improvement. The intended interface (actual primitives in §9) is:

```text
interaction_field(image_features, image_context, gene_features, support_spec) -> H
quad_log_odds(H, spot_edges, gene_edges) -> delta
conditional_quad_nll(delta, four_counts) -> nll, support_width, score, curvature
fit_relation(train_contract, fixed_graphs, counts, config) -> relation_parameters
fit_level(train_contract, frozen_relation, config) -> level_parameters
predict(image_features, image_context, fixed_gene_panel, support_spec)
    -> interaction_scores, requested_log_odds, optional_point_prediction
```

Counts enter fit/evaluation, never `predict`. Reject unknown patient, cross-slide quartet, negative/noninteger counts, duplicate quartet, or source/panel mismatch. A requested point output includes recovery/identifiability status. Test graph and count-support diagnostics are evaluation data and cannot adapt a frozen model.

Outside the encoder, approximate low-rank field cost is `O(n d r+G d_g r+n G r)`, field memory `O(nG)`, and `Q` exact quartet losses cost `O(sum_q support_width_q)`. Chunk or use fixed unbiased graph sampling. `n/G/r/Q` and width are measurable budgets; no H800/RTX PRO 6000 speed was asserted. Truncating true support to save compute cannot retain an exact-likelihood label.

## 6. Seven-column nearest-method transfer

| Original object | Conditions | Fit here? | Direct transfer | Necessary change | Proposed modification | Verification |
|---|---|---|---|---|---|---|
| Fisher conditional-table odds | Independent sampling, fixed margins; independent-Poisson derivation here. | Poisson/common multiplicative factors unconfirmed; explicit NB counterexample. | Four-cell conditional log-linear regression. | Share morphology relations across correlated spots/genes, audit support, deploy from H&E. | Compatible neural field + local Cartesian coverage + count-information gaps. | No row/column entry into conditional parameter; zero-margin uninformative; stop if exact conditional baseline suffices. |
| Poisson fixed effects/row-conditional multinomial | Correct mean model; conditional total removes one common scale. | Both spot and gene factors may coexist. | Fit row/column FE or condition one side. | Unseen-patient/spot FE cannot be recovered from RNA at deployment; separate two margins. | Double-conditioned object and distinct level head. | One-sided conditioning remains sensitive to the other scale; contrast invariant only under assumptions. |
| Incidence/Kronecker rank | Fixed graphs and full Cartesian support. | Tissue components and zero margins can break effective support. | Double-difference linear operator/coverage. | Graph rank is not neural identifiability or generalization. | Report effective information coverage; compare designs at equal quartet budget. | Expose missing directions in artificial cases; lack of real error–coverage association weakens mechanism. |
| PCGrad multitask routing | Convex/Lipschitz conditions in some theory; algorithm works more generally. | Deep-network theory conditions unproved; empirical comparator only. | Project conflicting gradients, leaving nonconflicting absolute supervision in shared layers. | Protect one specified relation object, not average multitask loss. | Strict branch isolation and log its cost. | One absolute-head update cannot change `H/delta`; poor efficacy ends protection claim. |
| GenAR 2025v1 / 2026 publication metadata | Count tokens, gene hierarchy, image/location fusion; empirical. | Same broad H&E→spot-count task with budgets to match. | Coarse-to-fine gene autoregression and teacher forcing. | Count modeling does not alone remove two scale axes; final 2026 loss/version must be checked. | Same-representation direct count decoder comparator; do not claim first count/gene-dependence method. | If count modeling already repairs target error, conditional design has no residual benefit. |

GenAR v1 §§3–4 locally described gene hierarchy from training-expression clusters and inference using its own previous predictions; it chooses one test slide per dataset, which alone does not establish patient independence. PCC-10/50 rank by predicted correlation. The 2026 official repository labels MIT and requires separate UNI acquisition; no pinned commit or execution. Formal journal body returned 403. Index snippets suggest a final-layer loss different from v1, **but this was not verified in final text** ([v1](https://arxiv.org/html/2510.04315v1), [repository](https://github.com/oyjr/genar)). Morpho-FM, STAG, and GHIST+ were only located; Morpho-FM body returned 403. Snippets cannot establish their complete mechanism or lack of conditioning. The `gnm` author-package overview returned metadata only within budget, so its row/column association models were not audited; this is a direct-comparator gap.

## 7. Falsification sequence

1. **Arithmetic:** enumerate small tables for `logZ`, score, Hessian, zero margins; reverse quartet/gene/spot orientation; verify row/column additions leave `delta`; graph rank and missing-edge case; geometric-NB counterexample. These check algebra/implementation, not biological assumptions.
2. **Strong cheap alternatives:** same H&E encoder/decoder with raw Poisson/NB; row+column FE; one-sided multinomial; double-conditioned log-linear/same-network composite likelihood; log1p double-centered/CLR with declared pseudocount/low-count bias. Training-only nuisance FE cannot read RNA at deployment. Score identical log-odds endpoints rather than changing the target.
3. **Architecture necessity:** random versus Cartesian quartets at equal budget; free quartet decoder versus compatible `H`; fully split, joint shared, PCGrad versus strict relation protection. No independent gain means implementation choices, not multiple novelty claims.
4. **Real defect:** ask whether strong patient-transfer baselines retain local relative-relation error and whether factor mixing explains it. Diagnose original counts versus non-Poisson fit, neighboring count/region mismatch, low counts/rare groups, and panels; report failures.
5. **Reverse use:** if global gene activation or total RNA is the scientific target, removing row/column effects loses it. Narrow to relative-relation use or stop this mechanism while retaining N1 problem.
6. **Utility:** does a better double contrast change prespecified regional comparison/program location while point-head absolute/gene errors are disclosed? Do not expand a result confined to Poisson-like semi-simulation, selected high-expression genes, or weak conditional baseline into a Nature Methods claim.

Any substantive advance would have to be reproducible ability jointly arising from the relation estimand, training coverage, and deployment branch under concrete observation restrictions. The direct conditional-table/deep-count equivalence and real-count non-Poisson fit remained the most important independent checks.

## 8. Search boundary

Two batches held seven exact keyword queries without native date/domain filters; cutoff was applied manually at 2026-09-19, not an exhaustive search. Sixteen direct reads included five failures/verification pages and metadata-only responses, not 16 full texts. Seven tool-batch responses in `work/b06_n1` are logged in `search_b06_n1.jsonl`; new/upgraded extractions in `extractions/mechanism_n1_b06.json`. No new local paper PDF, extra network read, or copied third-party source.

## 9. Implemented computational prototype and its limit

`src/n1_conditional_field.py` implements `ConditionalInteractionField(feature_dim,context_dim,gene_ids,rank,hidden_dim)` with learned embeddings for a fixed gene panel, a relation MLP, and separate spot/whole-slide gene-level heads. It neither downloads nor includes a pathology encoder. `forward` takes frozen features, image context, and a complete-support declaration, returning explicit objects including `conditional_interaction` and `empirical_log_mean`. `relation_parameters/level_parameters` have separate optimizers; input features/context are detached to block hidden shared-encoder gradients in this prototype.

Primitives are `quad_log_odds`, `conditional_quad_nll`, `conditional_composite_loss`, `point_poisson_loss`, `cartesian_quads`, and small-graph `contrast_design_rank`. The code rejects exact-support widths or total budget beyond preset limits, including padding memory; it does not truncate. Fisher adjacent-weight recurrence anchors relative log weights at the observed table, avoiding subtractive cancellation in huge `a*delta`. A negative NLL is not merely clipped to zero. Zero-information tables contribute zero and their loss of information is recorded under fixed patient normalization.

Behavior tests initially failed because the module was absent, then 14 passed. A numerical review found that at finite extreme `delta=1000`, direct `logZ` subtraction yielded tiny negative NLLs, about `−8.3e−13` to `−2.0e−8`; a new test failed first, then relative-weight recurrence fixed it and **15 tests passed in 3.153 s**. Coverage included gradcheck, two-table closed-form probabilities, orientation, nuisance-model distribution identity, graph rank, double-difference preservation, point-gradient isolation and one-step update, source/design declarations, equal-patient weighting, zero-information status, budget, and NB counterexample. Details remain in `work/b06_n1/implementation_notes.md`. These are artificial arithmetic fixtures, not real performance or novelty evidence.
