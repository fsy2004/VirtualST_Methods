# Molecular count circuit and cross-fitted conditional teaching

2026-10-16 / D170. Current method-construction slice, not a real-data run freeze.
Primary goal: a useful VirtualST accuracy/paired-data-efficiency improvement by
changing the learned object and learning algorithm. Clinical coordinated
programs motivate the object, not a new treatment-effect claim.

## User steering and learning

Use6.1-sol/ultra for routine work and6-astra/ultra only for key innovation, with
no other model/fallback. After each observed automatic compaction, verify the
handoff and open one new continuation conversation; exact workflow is
docs/agents/continuation.md. Distill actual recurring corrections/lessons into
project rules and relevant skills, with backups and source/license identity.

Read original CellOracle,CSOmap,scTenifoldKnk,Geneformer mechanisms and relevant
mathematics/AI/clinical papers. Reuse cached sources, acquire lawful public papers
after metadata/size/duplicate review, record exact bytes/hash/read depth. Paper
downloads are explicitly authorized; data/weights/runtime/server are separate.
Bound this slice's acquisition to80MiBfoundationpapers plus40MiBrootmath/clinical;
no copyrighted payload enters Git. Skills are constructive aids, not substitutes
for equations/code. Partial reading/access failures retain their true meanings.

## Changed mathematical object

A normalized H-only conditional hidden tree over native count fields replaces
separate gene mean regression as the learned object. Internal region states and
spot states share directed Markov transitions; observed gene counts are leaf
emissions. A fixed H/graph-only region tree is not a biological causal graph.

```
p(Y|H) = sum_z pi_root(z_root|H)
             product_{v>0} T_v(z_v|z_parent(v),H)
             product_{i,g} Pois(Y_ig; exp(eta_ig,z_leaf(i)(H))).
```

Missing observations marginalize exactly to1; zeros retain their count mass.
All tree/gate/emission parameters are fitted from declared training sources.
Deployment uses only image priors, with exact H-only means from prior state
marginals; no target RNA is required. Training posterior messages do use fitting
RNA. The same object supports query/evidence conditionals, with an explicit
hypothetical/extra-information contract distinct from primary H-only prediction.

Tree state convention: parent[0]=-1; parents precede children. Edge tensor rowv-1
belongs to childv, axes(parentstate,childstate). log_root[K], normalized
log_transition[V-1,K,K],log_rate[N,K,G],leaf_nodes[N] exactly covering leaves in
native support order. Log-space sum/product passes compute likelihood, prior/
posterior marginals and edge posteriors without enumerating K^V hidden states.

## Learning change: out-of-source complementary-gene teaching

Joint likelihood changes the fitting gradients via cross-gene/region posterior
responsibilities. To turn that dependence into an explicit label-learning
mechanism, fit each teacher on training sources excluding the target source.
For each fixed gene blockQ, form evidenceA from its complementary genes, with
query cells completely excluded. Compute

```
m_Q = E_teacher[Y_Q | H,Y_A]
y_tilde_Q = alpha*Y_Q + (1-alpha)*m_Q, 0<alpha<=1.
```

The student learns H-only predictions from these blended soft counts, while a
declared raw-count joint term can fit its distribution. Fractional soft counts
are a separate training target, not CountObservation/native integer data.
For the true joint distribution, tower expectation preserves E[Y_Q|H] and

```
Var(y_tilde_Q|H) = alpha^2 Var(Y_Q|H)
                  +(1-alpha^2) Var(E[Y_Q|H,Y_A]|H).
```

This is an elementary conditional-expectation identity, not a newly proved
generalization theorem. A fitted misspecified teacher introduces bias; the raw
anchor alpha limits its multiplier to1-alpha and same-capacity raw-target
training remains a direct control. Cross-fitting prevents the teacher fitting
the same source whose targets it generates; patient/source identity is explicit.
Unknown donor identity cannot be repaired by renaming sections as patients.

The implemented first student explicitly uses
`mean_score(mu(H), y_tilde) + joint_weight*(-log p(Y|H))/n_observed` per section,
with source/section equal outer weights and finite AdamW updates/decoupled weight
decay. `joint_weight` is strictly positive and persisted. This trains the final
latent distribution as well as its mean, but does not establish calibration.
The ideal tower/variance identities above describe the soft targets, not an
unchanged optimum of this composite neural objective under misspecification.
The same-parameter no-teaching control keeps this joint term and all other
choices. Teachers and student have separate fitting identities; saved deployment
artifacts contain the student and fold ancestry, not target-RNA posteriors.

## Complete construction and boundaries

Implement the differentiable exact tree core, image-conditioned parameterizer,
source-balanced raw fitting, source cross-fit/complementary-gene soft-target
builder, H-only student, query and no-pickle fitted persistence. Use a separate
no-teaching control with the same parameterization/objectives. Necessary tiny
checks compare exact messages/gradients to independent enumeration and verify
query/evidence separation, cross-fit ancestry and deployment/persistence.

The0.8full-image spectral learner remains preserved as a strong direct mean
comparison, not discarded because another object is richer. No new real arrays,
scientific fits or benchmark are authorized by this source contract. After a
complete useful slice, freeze a finite real discriminator prospectively. The
current cached adaptive cohort is not independent confirmation. Source grouping,
native catalogue/support/masks/zero and encoder-overlap limits remain unchanged.

Final candidate details reconcile the independent6-astra proposal in
knowledge/paradigm_design_20261016.md and original-method transfer in
knowledge/foundational_paradigms_20261016.md. The current construction may change
with those sources. A richer law, extra query or old algorithm renaming alone
does not establish practical gain or a CellOracle-level scientific contribution.
