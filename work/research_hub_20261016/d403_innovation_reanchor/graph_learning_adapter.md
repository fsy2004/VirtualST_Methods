# Raw graph finite-learning adapter

Status: authored operation and saved-only consumer; AST syntax PASS only by this
worker. No import, model construction, material load, encoder, fit or scientific
execution performed. Root owns integrated invented-input and actual-original14
checks and canonical/Git state. PLAN20.2 and D403 remain authoritative.

## Operation

`native_graph_operation.py` consumes the entire canonical native-index E0 graph
through actual `GraphResponseModel.native_design`. The calibration design is raw
positive f[N,G], not f/sum(f). It uses basis=[1], ell=0 and P=1, so the reused
amplitude normalization is identically one and retains every gene-specific raw
amplitude in f. Predictions are f*c with one nonnegative coefficient per gene.
No physical atoms/areas/capture surrogates are introduced. Full encoder moments,
summaries and every supported graph edge remain paths in the raw producer.

The physical coefficient prior is lambda_c/P=lambda_c. The finite fitting mean
is a **numeric initializer in count/raw-response coefficient units**, with an
explicit positive initialization floor. Because f0 need not equal one, this is
not a statement that initial predictions are homogeneous counts. Initialization
uses fitting-only masked counts and group weights and performs no encoder pass.
Energy priors are rejected for this distinct operation; no new tuning selection
or scientific superiority is claimed.

`NativeGraphOperation` inherits the existing global finite calibration replay and
finite full-objective outer transaction. All parameter VJPs, ordered role checks,
full rollback, source/supervision/evidence version guards, deadlines and last
accepted theta/c transaction use that machinery. It adds only raw statistics,
physical c0, type guards, role partition and H-only full-universe query. Original
tail direction remains .01; encoder32/context64 is checked.

Fresh factories accept an encoder CONFIG, never an already fitted encoder.
They seed a new COMPLETE graph model, install strict original14 for production,
apply role precision, then bind the entire graph state/config fingerprint.
Fixture construction is separately labeled and cannot qualify a random proper
tail. The initialized base must be unchanged when constructing the operation.

`native_graph_persistence.py` has a distinct graph schema, exclusive atomic
publication, complete tensor dtype/shape and scalar checks, prediction-only load,
saved ancestry validation, and saved-only H query. Loader construction recreates
the module shape then installs terminal state; it never installs original14,
binds fresh ancestry or calls fitting. `_prediction_only` blocks fresh-fit
laundering. Source pins union the existing finite machinery with graph producer,
new operation and new saved-only loader.

## Exact shared protocol seam for root integration

No existing file was edited by this worker. Root must integrate the following
changes in `native_amplitude_operation.py` (already visible in root's live diff
at this worker's final source inspection):

1. In `parameter_identity`, replace
   `str(module.amplitude.rho_max).encode()` with
   `module._calibration_identity().encode()`.
2. Add default hooks:

```python
def _calibration_identity(self):
    return str(self.amplitude.rho_max)

def _calibration_template(self):
    return next(self.amplitude.parameters())

def _operation_source_pins(self):
    return operation_source_pins()
```

3. Extract the existing `fit_finite` metric/initialization branch unchanged into
   `_fixed_initial(self,scenes,weights,schedule,metric_mode,prediction_penalty)`.
   Return `(initial, initial_receipt, ridge)` in either branch. The coefficient
   branch retains `base.calibration_initialization`, repeat over P and lambda/P;
   the energy branch retains explicit zero c0 and dimensionless penalty.
   Invoke the hook at the original branch location.
4. Replace the calibration None-c0 allocation's amplitude parameter reference
   with `self._calibration_template()`. In the extracted default hook use this
   same template for coefficient device/dtype and zero c0.
5. Compare current source through `self._operation_source_pins()` in calibration
   and operation construction.
6. In `native_amplitude_persistence.validate_state` compare current source to
   `operation._operation_source_pins()`. Its save method can use the same hook.
   Preserve distinct amplitude loader/schema; graph supplies its own loader.

This seam changes no default A-CAL math or finite schedule. It avoids a dummy
trainable amplitude, a fake contextual model or a duplicated 300-line learner.

## Remaining root evidence

Exercise actual typed preprocessing/finite fit/query/save/fresh-process reload,
raw-design scale preservation and full gradient/rollback paths, exact ordered
panel/group/scaler/assay rejection, source drift and fitted-state/fresh-origin
rejection. Use already admitted original14 only with invented tiny native H/counts
for its initialization/role joint. These checks establish their implementation
scope only; scientific efficacy and both original project goals remain unproven.
