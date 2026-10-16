# Independent review: global shared-parameter query design

Date: 2026-10-16. Review scope: new `src/virtualst/method_construction_20261016/global_design.py`, new `tests/method_construction_20261016/test_global_design.py`, and the mathematical requirements in `knowledge/query_design_repair_20261016.md`. The companion `mean_bridge.py` was read only for its parameter-order and positive-mean contracts. No source/test edits, scientific data, fitting, installation, Git operation, or canonical/index changes were performed.

Status: two findings reproduced; root repairs and post-repair verification pending. The numerical evidence and line numbers below describe the reviewed source before those repairs.

This is a routine independent source review, not evidence of scientific efficacy. The owner reported the original nine constructed tests passing; this reviewer did not repeat that suite. The reproductions below were executed with canonical `virtualst` imports under `PYTHONPATH=src` using local Python with `-B`; all arrays are tiny constructed examples.

## Findings

### [P1] A candidate-dependent rank cutoff can manufacture gain and select the wrong gene

Location: `global_design.py:78-86`, `97-102`, and `117-123` (reviewed source snapshot).

The information eigenvalue cutoff is recomputed relative to the largest eigenvalue separately before and after each addition. A PSD candidate can therefore cause an already retained positive direction to be discarded. The query-support check permits that loss when its *target trace mass* is below `support_rtol`, although that direction can carry a large fraction of `tr(T F^+)` because its information eigenvalue is small. The negative-gain guard does not detect this positive artificial gain.

Executed reproduction at the default tolerances:

```python
F = np.diag([2e-10, 1.])
T = np.diag([1e-9, 1.])
A = np.diag([0., 2.])
B = np.diag([2e-10, 0.])
```

`query_criterion(F,T)` returns `6.0`. After adding A, the cutoff rises from `1e-10` to `3e-10`, dropping the first direction. `assess_support(F+A,T)` nevertheless returns rank 1 and `query_supported=True`, with unsupported fraction `9.99999999e-10`. The resulting gain is `5.666666666666667`, whereas the exact SPD inverse difference is `0.666666666666667`. B's computed and exact gains are both `2.5`.

The issue reaches `select_next`, rather than only the standalone matrix helper. A legal `MeanGeometry` with positive unit means, two equally weighted supports, all-true availability, and the following derivatives selects A instead of the better B:

```python
J = np.zeros((2, 4, 2))  # genes: seed, a, b, q
J[0, 0, 0] = np.sqrt(4e-10)
J[1, 0, 1] = np.sqrt(2.)
J[1, 1, 1] = 2.
J[0, 2, 0] = np.sqrt(4e-10)
J[0, 3, 0] = np.sqrt(2e-9)
J[1, 3, 1] = np.sqrt(2.)
geometry = MeanGeometry(('seed', 'a', 'b', 'q'), np.ones((2, 4)),
                        J, np.array([.5, .5]), np.ones((2, 4), bool))
choice = select_next(geometry, ('seed',), ('seed', 'a', 'b'),
                     ('q',), budget=2)
# selected='a'; scores approximately [('a', 5.6666667), ('b', 2.5)]
```

Repair: use a consistent estimable space/rank policy for the compared states, or explicitly reject an augmented state that numerically discards a previously retained direction before reporting any gain. In a direct path, check containment of the old retained subspace in the augmented retained subspace; checking only rank counts is insufficient because added nuisance directions can replace lost old directions at equal rank. A fixed quotient spanning candidate/query Jacobians with seed SPD is the alternative already permitted by the mathematical note. Do not repair this by adding a ridge or by relaxing the query-mass tolerance. Add a regression that either recovers the exact gains/selection above or explicitly reports the design as numerically unusable.

### [P2] Overflow can be converted into a supported query with criterion zero

Location: `global_design.py:44-52`, `81-86`, and `99-100` (reviewed source snapshot).

The finite-input check precedes potentially overflowing symmetrization and trace arithmetic. `(matrix + matrix.T) / 2` can overflow even for a finite positive diagonal. There are no finite checks on the symmetric matrix or eigensystem. Separately, a finite PSD query with a trace exceeding floating-point range produces `inf/inf` in the support fraction; Python's `max(0.0, nan)` then returns `0.0`. The zero-information branch consequently reports an unsupported nonzero target as supported and returns criterion zero.

Executed reproductions:

```python
F = np.zeros((2, 2))
T = np.diag([1e308, 0.])
assess_support(F, T)    # query_supported=True; unsupported_query_fraction=0.0
query_criterion(F, T)   # 0.0

# This also reproduces through trace overflow without symmetrization overflow:
F = np.zeros((3, 3))
T = np.eye(3) * 7e307
assess_support(F, T)    # query_supported=True; unsupported_query_fraction=0.0
query_criterion(F, T)   # 0.0
```

Every input entry is finite, T is nonzero PSD, and no target direction is supported by F. A further check with `F=diag(1e308,1e308), T=I` returned NaN information eigenvalues in its support report, demonstrating that the eigensystem is not validated either.

Repair: perform overflow-resistant/scaled symmetry and eigensystem calculations, normalize T before computing its relative null-space mass, and validate all derived quantities before comparison or clipping. If an operation cannot be represented safely, raise a numerical-range error; do not return `query_supported=True`. Add regressions requiring the zero-information examples to raise `UnsupportedQuery` or an explicit numerical-range error, and prohibit NaN eigenvalues/fractions in returned reports.

## Other reviewed contracts and limits

- The block construction sums all support Jacobians into the same shared parameter matrix and uses fixed support weights without candidate-specific renormalization. The query target intentionally ignores query availability, using model means and derivatives on the complete design pool.
- The current direct augmented-pseudoinverse path retains full candidate coupling and correctly handles the specified `F=diag(1,0), T=diag(1,0), F_g=ones((2,2))` nuisance counterexample in its existing constructed test. No invalid current-range Woodbury shortcut was found.
- Query/acquisition disjointness, unique cumulative IDs, seed inclusion in the declared gene budget, and deterministic exact-score ties are checked. Reveal timing, four-gene batching, refitting, final fresh fitting, actual label-exposure accounting, and legal provenance remain caller/orchestrator responsibilities; this one-step source API does not establish their execution.
- Dictionary row-space support is explicitly separate from image-parameter support. Neither diagnostic establishes dictionary transport, biological identifiability, calibrated covariance, or scientific usefulness.

No additional material finding was identified in the scoped mask, weighting, or gene-budget logic. The review does not cover real-data behavior, optimizer fitting, acquisition orchestration, or the companion bridge's independent tests.

## Post-repair recheck: both findings resolved in the scoped acquisition path

2026-10-16. Root repaired the implementation and added regressions. This reviewer reread the relevant changes and independently reran the original constructed fixtures only, with canonical imports and `python -B`. The source hash was checked before and after execution and remained identical:

`src/virtualst/method_construction_20261016/global_design.py` SHA-256: `b8463c28163a2cb4c1953100605e933e0ef49d55ad07773d536df1dad63de713`.

- P1: the original A candidate now raises `ArithmeticError: Augmented numerical range lost an old estimable direction; use a fixed well-conditioned quotient`; the actual two-support `select_next` fixture raises the same explicit unusable-design error. It neither returns the wrong A selection nor silently skips A to choose B. The independent B gain remains `2.5`. The new guard checks old-range containment in the augmented numerical range, including rotation loss, rather than comparing rank counts alone.
- P2: the original 2D and 3D zero-information/large-target examples now return `query_supported=False` and unsupported fraction `1.0`; each criterion call raises `UnsupportedQuery`. For `F=diag(1e308,1e308), T=I`, the report has rank 2 with finite eigenvalues `(1e308,1e308)` and criterion `2e-308`.
- The original new-nuisance counterexample still returns numerical zero gain (`4.440892098500626e-16`). All assertions in this focused recheck passed. The owner's separate report is that all 11 global-design tests pass; the reviewer did not repeat or expand that suite.

No remaining material correctness issue was identified in this narrowly requested repair recheck. The original findings and pre-repair evidence above are retained as history. Only this review file was written; no source/test or canonical/index/Git writes were made by the reviewer.
