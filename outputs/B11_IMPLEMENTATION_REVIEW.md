# B11 independent implementation review

2026-09-24. Read-only review of src/n3_completion_search.py, tests/test_n3_completion_search.py, the registered config and run02 amendment, both stored comparisons, the calibration check, and the underlying generic-QP certificate functions. No experiment was rerun and no code or existing report was changed.

## Finding

No false-release or invalid-bound defect was found in the report() execution path under QuerySystem's validated positive rational weights and the finite registered inputs. The recorded conclusion is appropriately negative: the conditional bound reduced some QP calls, but the run02 candidate was slower than the faster matched comparator in all eight cases. This is a computational development check, not a proof of real-data utility or whole-slide scaling.

The unconditional bound is sound: for a selected row with positive margin, its normalized squared projection must cover c_i = (m_i)_+^2 / ||b_i||^2; summing selected rows and using the Gershgorin upper bound rho on the normalized Gram sum gives ||xi||^2 >= C/rho. The weighted fractional cover is a lower relaxation, and required_mass uses the exact rational weight lattice so that its target is necessary for the strict threshold. A positive-margin zero row is infeasible if selected and is removed from eligible attacks. The parent-conditioned form is also sound when parent.indices is a subset of the child's forced rows and parent.dual is verified: weak duality gives ||xi||^2 >= d + ||xi-v||^2, while newly forced and selected remaining rows impose the normalized residual costs. The code includes the newly forced rows in both C and rho, avoiding a common unsound omission. The parent attack comes from the exact-checking FairQP/GenericQP path inside report().

The branch search preserves a global lower bound when interrupted. Every live queue entry covers its branch with a valid lower bound; a branch pruned against a feasible upper bound cannot improve the optimum. Completed attacking leaves contribute their verified attack lower/upper bounds. Taking the minimum of the live, completed and incumbent values therefore maintains lower <= J <= upper even when max_nodes is zero or the queue is nonempty. Complete means branch enumeration finished, not necessarily that lower equals upper. Empty reports are handled separately as unreleased.

## Audit of stored evidence and comparison

At review time, the run02 source hashes matched the then-current source, configuration and amendment. Those executed source bytes are now preserved under run02/sources/ after the documented integration cleanup below. The run02 panel has eight systems, 37 distinct report entries and three repetitions per arm: 333 stored report results in total. Parsing the stored exact oracle J and intervals independently found zero containment errors and zero mismatches between released and lower > q at q = 1. The candidate was not faster than the faster of the strengthened search and cached direct enumeration by median total time in any case. The calibration receipt is bound to the run02 SHA-256 and records 96 passing T interval comparisons. Its observed-error-subset counterexample correctly uses full-report J = 9/4, while restricting attacks to the observed errors would yield 3. These checks inspect stored evidence; they do not repeat optimization or establish patient-level calibration.

The run01-to-run02 source diff matches the registered amendment: child bounds move before child QP proposals, and cheap-bound-first ordering is given to the generic search too. All three arms use FairQP's exact antipodal-pair Farkas refinement. The direct arm retains its own subset cache and OSQP warm start/factorization. The independent oracle is separate from the three proposal arms. Import time and peak native memory are outside the timing record, as stated in B11_RESULTS.md. The artificial panel and three short paired timings do not support a speed or general scaling claim.

## Narrow follow-up issues

1. node_bound() exposes a parent argument without checking that parent.indices is a subset of forced or that its dual belongs to the current system. report() constructs valid parents internally, so this did not affect the registered results. Any future external use as a certificate API should enforce or document these preconditions before relying on its lower bound.
2. Stored result files use Python's Infinity token for unbounded values. Python's JSON reader accepts it, but strict JSON readers may reject the files. A future export should encode infinity explicitly while preserving the original run artifacts and hashes.

No other correctness finding arose from this bounded static and stored-output review. The remaining research gate is a substantive family-level method comparison against equally reusable direct QP/CRC, with the B11 cases retained as negative controls.

## Integration resolution after this review

The lead addressed both interface/portability follow-ups without claiming a new performance result. The helper is now private (_node_bound), with its same-system ancestor/subset preconditions documented; external callers use report(), whose frozen-system and index guards remain in force. Five targeted behavior tests passed for the final source (tests_release_receipt.json). The benchmarked algorithm is unchanged; run02's executed source and test snapshots are preserved under run02/sources/ because source bytes changed during cleanup.

The two raw result.json files remain byte-identical evidence. Separate result_portable.json derivatives encode infinite bounds as explicit strings and pass strict JSON parsing; portable_export_receipt.json binds both versions. Future runner output uses the same strict export and a fresh --output directory, defaulting to work/b11_reproduction, with existing directories refused. No timing or scientific experiment was rerun for this cleanup.
