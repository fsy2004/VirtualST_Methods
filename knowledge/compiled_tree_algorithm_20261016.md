# Depth-batched exact hidden-tree Poisson inference

Date: 2026-10-16. Implementation evidence only; no dataset fit or scientific
performance claim is made here. Source: `src/virtualst/compiled_circuit.py`;
independent checks: `tests/test_virtualst_compiled_circuit.py`.

## Preserved probability model

For hidden states z, root prior pi, transition A and leaf Poisson rates lambda,

    p(y_observed) = sum_z pi[z_root] product_edges A[z_parent,z_child]
                   product_observed_cells Poisson(y | lambda[z_leaf]).

`CircuitState` keeps the existing normalized log-root, log-transition and
log-rate tensors. Compilation changes the evaluation graph, not this law.
Zero-count cells remain observations; unselected values, including NaNs, never
enter Poisson arithmetic. Node and edge posteriors retain the original node and
child-minus-one edge ordering. Prior/conditional rate means can therefore keep
using logsumexp(log node probability + log rate) before exponentiation.

## Compiled metadata and passes

`compile_tree(parent, leaf_nodes)` validates and snapshots CPU long topology.
Root must be zero with parent -1; each later parent precedes its child; ordered
leaves must uniquely cover the actual leaves. Metadata stores nodes at each
depth, their parent positions at the preceding depth, leaf emission rows and
restore permutations. At each parent depth it groups nonleaf parents by degree,
with a rectangular child-position tensor only for that degree. Across all these
rectangles there are exactly V-1 child entries. A star uses one [1,V-1] rectangle.

1. Gather all selected support/gene cells once. Evaluate their statewise Poisson
   scores together, then index_add them into [N,K] leaf scores.
2. In reverse depth order, index_add next-depth child messages into parent rows.
   A single batched logsumexp with transitions forms the depth's child messages.
3. Priors use one batched forward transition logsumexp per depth.
4. For evidence posteriors, move forward through depth/degree buckets. Cumsum
   from each end forms exclusive prefix and suffix sibling sums. Add the parent
   outside value, transition and child inside value to form each edge joint.
   Batched logsumexp gives next-depth outside values; softmax of each edge joint
   gives edge marginals. Restore child and global node/edge ordering by indexing.

Let D be the number of depths and B_d the number of distinct nonzero parent
degrees at depth d. Prior/likelihood Python loops scale as O(D), and posterior
outside loops as O(sum_d B_d). Tensor arithmetic remains
O(V K^2 + M K + N G), with M selected count cells; this is bounded by the existing
O(V K^2 + N K G) dense-panel cost. Stored topology uses O(V) indices. Runtime
intermediates and differentiable results use O(V K^2 + M K) tensor storage;
there is no V-times-maximum-degree padding or full-tree copy at each depth.

## Numerical and API boundaries

Runtime functions are `prior_logs(state, topology)`,
`log_prob(state, counts, mask, topology)` and
`posterior_logs(state, counts, mask, topology)`. The last returns log evidence,
node log marginals [V,K] and edge probability marginals [V-1,K,K]. The public
caller remains responsible for state/evidence validation. Every compiled call
also checks parent values, ordered leaves and parameter/topology shapes, so an
old plan cannot silently serve another tree. Reuse the detached plan per image.

All-missing evidence returns exactly zero log probability with zero autograd
paths through root, transitions and rates, and returns prior marginals. Normalized
log probabilities may contain structural -inf. For an all--inf logsumexp slice,
the implementation uses its exact -inf value with zero derivative; this prevents
NaN derivatives for unreachable states. Sibling sums use prefix/suffix scans,
never total-minus-child subtraction. All arithmetic remains CPU float64.

Compilation is useful for shallow broad trees. A chain has D=V and retains that
sequential dependency. This implementation does not establish speedup, accuracy
improvement or cost at real image/panel scale; those require their own measured
comparison under an authorized dataset/computation scope.

## Verification

The five unittest groups independently enumerate hidden assignments for tiny
singleton, chain, balanced, star and interleaved/unbalanced trees with K=1/2,
including mixed-degree buckets that reorder children. They compare likelihood,
node/edge posteriors, prior/conditional rate means and parameter gradients.
Further checks cover missing NaNs, observed zero counts, exact all-missing zero
gradients, structural-zero probabilities and finite gradients, log-domain tiny
mass, extreme finite likelihoods, disconnected/invalid topology, stale-plan
rejection, and a 2048-leaf star with exactly 2048 bucket child entries.

Local command:

    $env:PYTHONPATH='src'; python -m unittest discover -s tests -p test_virtualst_compiled_circuit.py -v

Result after implementation: 5 groups passed (2.150 s, local CPU; test duration
is not a performance benchmark). The initial run failed at the intentionally
missing new module before implementation. References never call the current
`molecular_circuit` inference functions, so replacing those wrappers does not
turn these into self-comparisons.
