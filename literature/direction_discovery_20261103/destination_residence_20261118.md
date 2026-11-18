# Destination binding and the age of surviving deposits

The observable quantity is the free/bound partition of a surviving deposit on
its registered destination grid. Each arm uses its own learned program and gene
kinetic class coefficients at that destination. The state split precedes gene
decoding and integration over a capture footprint. The two states add to the
same native deposited counts as in the preceding predictor. This operation
uses binding history to classify an already predicted survivor budget.

### The residence law

Start in the free state. Let b,u be binding and unbinding and let dF,dB be free
and bound loss. For a column probability vector the transient generator is

    Q = [[-b-dF, u], [b, -u-dB]].

The prior age T of arrivals before conditioning on survival is Erlang with m
stages and mean t. Averaging exp(TQ) gives (I-t Q/m)^(-m). This follows by
integrating the matrix exponential at each independent exponential stage.
At each stage the common determinant cancels from the conditional state
fractions. Starting at (F,B)=(1,0), compute

    a = (1+dt*(dB+u))*F + dt*u*B
    c = dt*b*F + (1+dt*(dF+b))*B
    (F,B) = (a,c)/(a+c),   dt=t/m.

Both survivors are carried explicitly. Normalization at an intermediate stage
preserves their final ratio because the following update is linear before the
next normalization. Zero age leaves an arrival free. Scaling all four rates by
a factor and dividing t by that factor gives the same partition. All lengths
of time refer to the normalized model history. For one stage the free fraction
is (1+t*(u+dB))/(1+t*(u+dB+b)); the free loss cancels. A two-stage age can be
sensitive to free loss even with the other rates and total deposits fixed.

Carr's random-maturity construction in finance represents a time horizon by
successive exponential subperiods, with variance decreasing at fixed mean as
the number of stages grows. We transfer that time-distribution operation to a
killed binding chain and condition on survival. The linked CTMC derivation
provides the resolvent at an exponential observation time. The original
binding-competence study supplies the molecular distinction between encounters
and persistence at the destination. None supplies numerical rates for these H
sections. We read the randomization construction, exponential resolvent
passage and binding-competence formulation at this scope.
[Carr](https://engineering.nyu.edu/sites/default/files/2019-03/Carr-randomization-and-the-american-put.pdf),
[continuous-time Markov chain notes](https://www.maths.bath.ac.uk/~ak257/36/ctmarkov.pdf),
[Arceo et al.](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010413)

### Fitting and deployment

The two fitted arms evaluate their expensive molecular competition once per
held image. For each age and declared shape, local probability fields split
each gene-program class's deposited mass before capture. Protected RNA is
resident plus deposited-bound. Eligible RNA is origin-mobile plus deposited-free.
Only the latter can contribute to interface exchange.

Whole-patient-held-out native rows fit the six simplex weights afresh at every
candidate age. A constant fraction and, for m>1, an exponential age control
are profiled on the same rows with the same gate family. Their actual grid
sizes, scores and selected coefficients are recorded. All profiles use a common
scale for the optional hybrid penalty. The first supplied age within numerical
score resolution is selected and every tie is reported. These ties describe
the discrete objective at roundoff, not a biological confidence set. A joint
QR of all candidate contrasts preserves the RMS change in the count function
when omitting a group changes both the selected age and the weights.

```python
model, report = fit_crossfit_gate(
    fitting_sections, core_factory, gene_ids=panel, kind="arrival_kinetic_spatial",
    arrival_age_grid=(0., .5, 2.), arrival_stages=2, constant_grid=(0., .5, 1.),
    contact_length_um=2., profile_options=options)
protected, eligible = model.predict_availability(image, capture, spacing,
    tissue=tissue, territories=h_domains, budget_regions=h_budget_labels)
constant = model.fitted_arrival_control("constant")
exponential = model.fitted_arrival_control("exponential")
```

The simplex states, chosen age, stage count and fitted comparator states survive
checkpoint reload. Deployment evaluates only its selected age. The fit cost
after routing grows with the number of age/shape choices and the small stage
count. Constant comparators reuse the same local projections. Independent
dense matrix integration and a per-pixel, per-class dense solve verified
survivor probabilities and their captured gene readouts.

### Which comparisons can identify a difference

Three different binding contexts recovered t=1 on the supplied grid in a
constructed exponential-age case. In one binding context, ages 0, 0.25 and 1
were tied after nuisance gate refitting. A more direct alias is the product of
mobile production fraction and arrival availability. With zero unbinding and
bound loss, (f,t)=(0.5,1) and (0.375,0.5) both give f/(1+bt)=0.25 at b=1.
At b=3 they give 0.125 and 0.15.

The diagnostic projects the selected count function onto the nonnegative cone
of each competing set of native response fields. This grants the comparator a
free source amplitude as well as its gate weights. The fit can be repeated
inside each patient with its own chosen comparator value. The diagnostic
therefore distinguishes a pooled contrast from a difference that survives
group-specific refitting. It compares modeled count functions on the supplied
H contexts and masks. With one binding context per group the pooled constant
comparator has MSE 2/3 but the group-specific cones reproduce the prediction.
Placing all three contexts in every group leaves the group-specific MSE at 2/3.

In a second witness, b=2, u=0 and dB=0.5. Varying dF across 0,1.875,5.625
at the same deposited amounts yields the integer targets [29,29,21,21],
[28,28,22,22] and [27,27,23,23]. The two-stage model at t=2 fits these
constructed rows to rounding. Both the constant and exponential controls
retain MSE 2/3. Reversing those target-context associations gives the selected
kinetic construction MSE 8/3.

In the separate full H-to-count crossfit fixture, both tested ages were tied.
The selected pure-arm risk and both comparator risks were 2.97302624 on gate
fitting rows. A new process reproduced protected and eligible predictions
exactly from the saved artifact. No real fits were executed.
[Numerical receipt](../../manifests/arrival_kinetic_construction_20261118.json)

The temporal model currently assigns a distribution of age independently of the
specific RNA's release and journey. A stronger chronological construction should
give an RNA synthesized late less opportunity to travel and rebind before the
same acquisition time. This requires carrying the molecular state during
transport. Separately, three pinned formal sources on time translation,
evolution restart and temporal-test uniqueness were read in full. In particular,
restart inherits the state at the shift, and pointwise recovery requires all
compact temporal tests plus regularity. No Lean replay was performed. The source
ledger records 140 full files with 256 direct in-repo imports open.
