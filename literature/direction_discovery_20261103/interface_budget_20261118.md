# Contact-limited adjustment of regional gene totals

Two H regions may share a molecular boundary while an equally close but
disconnected region cannot exchange budget with either. The new readout makes
one simultaneous exchange on the actual face-contact graph. Each gene uses its
own available amount and demand. The result is a conditional prediction
operation; these flows have units of predicted counts and do not establish
physical RNA movement between cells.

Let T be the strict regional gene budget and R the unconstrained local hybrid
total. A donor has supply d=(T-R)+ and a recipient has need n=(R-T)+.
For a shared face, multiply pixel spacing by the smaller H-derived transmission
on its two sides. Sum across common faces to get open length G_ij in micrometres.
Regional area A_i is the sum of tissue fractions times squared pixel spacing.
For a declared contact reach L in micrometres, propose

    p_ij = L G_ij min(d_i/A_i, n_j/A_j).

Proposals therefore have count units. Both outward and inward proposals are
summed before limiting any edge:

    f_ij = p_ij min(1, d_i / sum_k p_ik, n_j / sum_k p_kj)
    U_i = T_i - sum_j f_ij + sum_j f_ji.

Only nonzero proposals need a ratio. Outgoing amounts never exceed d, incoming
amounts never exceed n, and each updated budget lies between T and R.
The bilateral update preserves each gene total on every connected contact
component. Diagonal contact and intervening voids contribute no edge. The
limiter uses physical lengths and areas, so subdividing a constant region into
finer pixels while preserving its boundary leaves the transfer unchanged.
One pass can leave unused capacity on a complex graph. A region with zero net
discrepancy does not act as an intermediate relay.

The original numerical transfer comes from Zalesak's fully multidimensional
flux limiter (JCP, 1979, Sections IV and VI). Incoming and outgoing corrections
must respect the simultaneous allowances of both incident cells. Here the
proposals are region/gene budget differences scaled by measured image geometry
and a latent transmission field. Our budget operator uses no high-order
advection solver. [Original paper and equations 6–14](https://data.coaps.fsu.edu/pub/eric/OCP5930/Papers/FCT-JCPv31.pdf)

Each contact hybrid retains assigned mass up to U_i. Any positive shortfall
follows the corresponding reference gene's within-region shape, normalized by
its reference total T_i. This distinction matters after exchange because U_i and
T_i can differ. Even when T_i=0, U_i<=R_i, so no missing reference mass is needed.
Inference computes region totals from the entire image, then projects its
adjusted fields into arbitrary capture windows. The gate considers six complete
fields: both base arms, two strict hybrids and two contact hybrids. Nonnegative
simplex weights are fitted on the same whole-patient-held-out rows as the
earlier gates. The metadata retains both contact reach and the H-region rule.
Reach is a fixed prospective parameter; the learner adjusts the mixture over
these fields. A later comparison on patient data requires a prospectively
specified reach and matched fitting opportunity.

```python
model, report = fit_crossfit_gate(sections, core_factory, gene_ids=panel,
    kind="contact_balanced_spatial", contact_length_um=2., profile_options=options)
counts = model.predict(image, capture, spacing, tissue=tissue,
                       territories=h_domains, budget_regions=h_budget_labels)
```

### Constructed discrimination

Use two adjacent two-pixel compartments, mean amounts [9,1,1,9], burst amounts
[1,9,9,1], context [0,1,0,1], and spacing 1. At reach 2, transmission 0 gives
[5,5,5,5], 0.5 gives [7,7,3,3] and 1 gives [9,9,1,1] for the high-burst hybrid.
All totals equal 20. The contact gate reaches zero fitting MSE on the paired open
and blocked constructive targets. Whole-grid balancing and strict compartment
balancing reach 4 and 8, respectively. With the relationship between inferred
transmission and required exchange reversed, contact MSE rises to 16. This
losing case illustrates the consequence of a permeability proxy that fails to
transfer. In the three-region/two-gene witness two donors compete for one
recipient on one gene, while the second gene reverses their roles. Simultaneous
limiting gives region totals [[2,5.8],[8,1],[2,4.2]].

Fifty-two molecular construction tests passed. New checks covered joint
donor/receiver limits, physical grid refinement, zero transmission/reach,
disconnected components, saved inference, gene subsets and fractional windows.
[Exact inputs, controls and resulting flows](../../manifests/contact_exchange_construction_20261118.json)

The next construction will separate molecular eligibility from mere abundance.
The current budget operator acts on all visible counts of a gene. Resolve the
resident and surviving mobile fields in each profiled arm, constrain contact
exchange to the eligible mobile part, and test equal total expression with
different mobile pools against the present total-budget control.

[Mobile-eligible budgets](mobile_budget_20261118.md) implements this molecular extension.
