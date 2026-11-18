# Molecular eligibility for contact-limited gene budgets

The two reoptimized arms can agree on every total count and disagree on which
molecules are available. The new predictor carries visible resident RNA,
surviving mobile RNA retained at its origin, and deposited mobile RNA into the
spatial mixture. The same registered capture windows and gene panel apply to
all three components.

### Retrieving the molecular partitions

The core accumulates accepted requests under the fixed mean drive and the
stochastic law using the same upstream kinetic pools. Both have the same
expected resident supply under the mean-preserving promoter construction.
For each law, origin-mobile mass is its expected mobile budget less accepted
outflow and in-transit loss. Deposited mass is the corresponding inflow. These
two quantities are formed directly from the accepted edges. This also handles
small mobile signals in a large resident background. All quantities are
averaged under the same orientation law and summed over birth cohorts before
spot projection. Gene selection follows the full competition.

If a profiled predictor has nonnegative weights (u,v), its three native
components are (u+v)*resident, u*mean_origin_mobile+v*burst_origin_mobile,
and u*mean_deposited+v*burst_deposited. Each arm supplies its own fitted
physical shape and image features. In history/local modes mobile mass stays at
origin. `ProfiledNativePredictor.predict_pools` returns [3,spots,genes].

Single-particle imaging of dendritic mRNAs motivates distinguishing confined
and moving material. The original paper tracked three endogenous RNAs and
classified trajectory intervals; particles could alternate among states. We
read the tracking/classification Results and Fig. 2 caption. These neuronal
measurements inform the form of a latent availability model. They supply no
calibrated rate or mobile fraction for a histological section.
[PNAS original article](https://www.pnas.org/content/pnas/118/13/e2017578118.full.pdf)

### Molecular constraint on the spatial readout

Let z in [0,1] be the declared proportion of surviving deposits available
for the regional adjustment. Eligible amounts equal origin-mobile + z*deposited,
and protected amounts equal visible resident + (1-z)*deposited. Transit losses
are already excluded. This eligibility partitions predictions at the observation
stage. It does not identify an intercellular RNA transport process.

The protected components of both arms undergo strictly within-region balancing.
The eligible components undergo either strict or contact-limited balancing using
their own gene supplies, target totals and local H interfaces. The two parts
are then added. For either contact hybrid, regional protected budgets are
unchanged and an island's gene total is conserved. Zero eligible supply collapses
the two contact fields to their strict counterparts. When everything is eligible,
the construction reduces to contact balancing on total counts. The supervised
six-corner simplex includes the two complete arms and the two strict and two
contact hybrids in this pool-resolved family. The total-budget contact family
is fitted separately on identical patient-held-out rows. An additional four-
corner pool-strict comparator isolates the effect of splitting budgets even
without allowing exchange. The numerical value of z is fixed during this fit
and stored in the predictor. Its biological interpretation requires independent
information about mobility.

```python
model, report = fit_crossfit_gate(sections, core_factory, gene_ids=panel,
    kind="mobile_contact_spatial", contact_length_um=2., arrival_availability=.5,
    profile_options=options)
protected, eligible = model.predict_availability(image, capture, spacing,
    tissue=tissue, territories=h_domains, budget_regions=h_budget_labels)
counts = protected + eligible
```

### Scope of the discrimination

In the four-pixel witness both arms predict [10,10,10,10] for total RNA.
Their free-mobile and resident allocations are opposite. At complete
transmission and reach two, protected contributions are [5,5,5,5] while
eligible contributions are [8,8,2,2]. The pooled contact control predicts
[10,10,10,10] even if its contact reach is changed: total regional supply and
demand are zero. The pool-resolved predictor can represent [13,13,7,7].
The paired held-row construction also includes reversed partitions and a
resident-only case. All total-only controls and the pool-strict control have
MSE 6 on those three constructed targets. The eligible contact family can fit
them exactly. Swapping the true pool/response relation in the two informative
groups increases its MSE to 36; the total-only control has MSE 9 there.

In a separate finite release calculation, synthesis and both decay rates are
identical. Total mass is 0.90552851 for both release rates. Relative release
0.1 versus 4 gives mobile shares 0.047153 and 0.741361. In a constructed
readout assigning the mobile output to the deposited category, the first
pixel changes from 5.18861 to 7.96544 with z=1. Both are 5 at z=0.
This sensitivity illustrates the joint dependence on release and continued
availability. Aggregate RNA alone does not resolve these two factors.

The full suite passed 56 constructed checks. A separate deterministic-drive
core checked the pool readout under global/territory directions, all four modes,
gene classes, transit loss, fractional efficiency, sparse capture and selected
genes. The selected predictor's pool readout also survived save/reload.
[Recorded target and counterexample](../../manifests/mobile_budget_construction_20261118.json)

The full reading ledger added two pinned Euler trajectory proofs. They establish
forward persistence of zero curl and a reverse-time condition along agreeing
velocity fields under their Euler hypotheses. Their role is formal source
coverage. They are independent of the discrete RNA budget identities above.
The ledger records 137 full files and 258 unread direct in-repository imports.
No Lean proof replay or real count fitting occurred in this stage.

[Destination residence](destination_residence_20261118.md) learns a kinetic availability law and retained controls.
