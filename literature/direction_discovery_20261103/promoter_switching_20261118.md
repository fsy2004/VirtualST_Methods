# Promoter switching, molecule competition and observable native means

The H-only predictor now integrates a finite two-state transcription process inside
the nonlinear destination allocation. All comparisons below use the same mean
birth, per-program kinetics, H-derived source/receiver fields, RNA path lengths,
orientation law, physical capture and observed-entry patient loss. The matched
capacity diagnostic also lets each destination adjust its capacity to reproduce
the burst model's total incoming deposition. Real fitting remains deferred.

## Original operations and transfer

Raj et al. fit an activation/inactivation model to mammalian reporter counts.
Their two-reporter experiment distinguished simultaneous bursts at the same
locus from weak correlation at separate loci. Their measurements motivate a
comparison of independent and shared switches. Our H-defined domains describe
effective production units. Relative switching parameters learned from image/count
pairs have no assignment to specific promoters or chromatin loci. Read the
activation-model Results and the joint reporter experiment with its figure
description. Protocol S1 and full-source reading remain open.
[Raj et al., PLOS Biology 2006](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.0040309)

The project previously integrated a joint image/molecular response and showed
that independent centered perturbations disappear from a linear expected count.
The retained V048 code integrates a fitted response matrix at query. Here the
random trajectory sits upstream of a nonlinear capacity decision. Each
destination uses forward and backward messages to sum the possible paths.
Their local weights are exponential transforms of demand. The marked message
returns the expected contribution of a particular phase/program to that
destination. This transfers the sum-product chain operation to a physical
allocation. Reading scope includes the original paper's forward/backward
formulation and the prior project Section II reading.
[V048 derivation](morphology_count_v048.md) and [Kschischang et al.](https://www.isiweb.ee.ethz.ch/papers/arch/aloe-2001-1.pdf)

## Production and saved query

For territory d and phase t, H features set a baseline on-probability and
switching rate. The log of the receptor-dependent transcription gain, averaged
over programs and tissue in d, modulates the equilibrium on-probability. A phase
with equilibrium p and rate h has transition kernel
`P(dt) = exp(-h dt) I + (1-exp(-h dt)) 1 [1-p,p]`.
Use half-phase transitions on either side of each phase boundary to obtain a
Markov law at the phase midpoints. A sampled midpoint state represents its
phase. For program k and on-state probability pi, the two production levels
are proportional to (1,1+b_k) and divided by (1+b_k*pi). Mean birth is preserved
at every phase, even when the receptor field changes pi.

The origin's fixed H territory indexes its entire pseudo-history. Independent
territories can have different directions and switching paths. Programs either
share one path, have independent paths with identical marginals, or choose
between those laws with a learned territory-level probability. Within a domain,
M independent, equally weighted effective production units are conditioned on
the same coupling law and orientation. M is an explicit configuration choice.
It is neither an inferred cell count nor the number of independent patients.
Phase tags integrate the expected resident/mobile supply once. Linear kinetics
allow each sign-specific mobile contribution to be multiplied by its own
origin/phase/program switch when forming the destination demand.

For an edge with conditional request q, the required expectation is
`E[q C/(C+D)] = C integral E[q exp(-uD)] exp(-uC) du`.
At each quadrature node, accumulate phase and program demand for both switch
states. Forward and backward messages give each chain partition and each
phase's state-weighted partition. Exclusive products integrate the other
programs and neighboring territories. A domain's M independent copies cost
one partition power. Marking one copy leaves M-1 ordinary factors and its 1/M
weight cancels the M possible choices. Large M uses a backward recurrence
for the small change from one in the per-copy transform. This repaired a
float32 error of about 0.0011 in a million-unit convergence check.

A three-point Gauss rule gives the lower accepted amount, because the sixth
derivative of each marked positive exponential mixture is nonnegative. Simpson
panels give the upper amount, followed by an exponential tail bound. The mesh
covers the fastest and slowest possible demand scales. Capacity limits
deposition, geometrically rejected mass stays at origin and expected in-transit
loss uses the unit-mean drive. Work at one destination is linear in the panel
count times the number of local edges plus the number of phase/domain/program
states. The operator uses two flux evaluations for a mixture and two
orientation-conditional evaluations for a global direction. Training retains
the required intermediate tensors. CPU and memory at native image scale remain
to be established before real fitting.

## Which differences survive competing explanations?

At a fixed orientation, the total deposited amount is f(D)=CD/(C+D). Concavity
gives E[f(D)] <= f(E[D]). Writing m=E[D], the exact gap is
`C^2 E[(D-m)^2/(C+D)]/(C+m)^2`. Individual programs can gain even when the
total decreases. Two equally likely on/off programs requesting one unit when
active yield deposition 1/3 with shared switching, 5/12 with independent
switches, and 1/2 with the deterministic mean at capacity one.

With one constant unit request and one varying equally between zero and two,
expected edge receipts are 0.375 and 0.25. A scalar-capacity control can match
the total 0.625. Its fixed-direction edge receipts must then be proportional
to the two equal mean requests, giving 0.3125 each. The surviving composition
contrast is +0.0625 and -0.0625. With 64 independent effective units those
contrasts shrink to about +/-0.000873. Conversely, a common scalar multiplier
on a fixed request vector gives no composition contrast after capacity matching.
This counterexample limits the scope of any eventual mechanism claim.

With uncertain territory directions, the total deterministic-drive acceptance
is monotone in capacity. Two one-sided bisections enclose a capacity that matches
the exact burst model's total, propagating uncertainty in both integrals.
With a global sign, capacity can be matched separately conditional on that sign.
This comparator is a diagnostic derived from candidate fluxes. A prospective
study still requires independently trained same-information comparators.

The change in a spot count depends on the difference between destination and
origin coverage for each edge. Sparse capture memberships are joined by pixel
and spot, including repeated subpixel pieces. Coalescing these signed weights
before propagating integration bounds yields exact cancellation on a fully
covered domain. Scalar capacity and footprint cancellation are two distinct
ways a difference in latent demand can disappear in measured RNA. The count
enclosure covers quadrature and capacity matching for the discrete model in
exact arithmetic. Biological uncertainty and floating-point rounding require
separate evidence.

```python
cfg = VirtualTranscriptomeConfig(
    genes=len(gene_ids), kinetics_model="lifecycle", kinetic_classes=2,
    signaling="shared_receptor", receptor_history="feedback",
    orientation_scope="territory", marginalization="laplace",
    burst_mode="mixture", burst_units_per_territory=4)
out = VirtualHETranscriptome(cfg).predict(
    image, capture, pixel_size_um, territories=h_domains,
    trace_birth_phases=True, burst_reference="matched_capacity")
```

Saved state includes the H maps, contrast amplitudes, coupling parameters and
phase settings. Gene and footprint subsets reuse the full molecular competition.
`burst_contrast_counts`, `burst_contrast_lower` and `burst_contrast_upper` are
spot-by-gene outputs. The capacity-matched reference and contrasts are detached
diagnostics. Ordinary prediction and patient-grouped fitting are differentiable.
The two-domain/two-phase explicit oracle had L1 difference 2.66e-11 inside an
integral interval of width 1.34e-7. The test suite also exercised 16 phases,
eight territories and three programs without enumerating their histories,
plus saved-state inference, gradients, conservation and overlapping queries.
[Constructed evidence and parameters](../../manifests/promoter_burst_construction_20261118.json)

[Patient-weighted fitting and deployment](profiled_native_learning_20261118.md) extends the fixed-parameter comparison.
