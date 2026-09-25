"""Deterministic checks for the frozen C14-C7 interval adapter.

This file is source only until the hub releases the first charged invocation.
"""

import math

import numpy as np

import c14_c7_learned_comparison as comparison
import c7b_native_query_comparison as c7


def test_canonical_six_intervals_and_twenty_nine_actions():
    geo = c7.geometry()
    atoms = comparison.interval_atoms(geo["g"])
    reports = comparison.report_library(atoms)
    assert tuple(atom.id for atom in atoms) == comparison.QUESTION_IDS
    assert len(reports) + 1 == 29
    assert max(len(report.atom_ids) for report in reports) == 4
    assert {"Q1,Q3", "Q1,Q2,Q4,Q7", "Q2,Q3,Q5,Q7"} <= {r.id for r in reports}
    assert all(len({s for atom in atoms if atom.id in report.atom_ids
                    for s in atom.supports}) <= 2 for report in reports)


def test_closed_interval_is_one_atomic_question():
    atom = comparison.IntervalAtom("literal", "literal", "C", ("1",),
        np.array((1., 0., 0., 0., 0., 0.)), .5, False)
    zero = np.zeros(6)
    equality = np.array((.5, 0., 0., 0., 0., 0.))
    outside = np.array((.5001, 0., 0., 0., 0., 0.))
    assert comparison.interval_margin(atom, equality, zero)[0] == 0.
    assert comparison.interval_events((atom,), equality, zero).tolist() == [[True]]
    assert comparison.interval_events((atom,), outside, zero).tolist() == [[False]]


def test_q7_is_joint_with_q2_in_original_noise():
    geo = c7.geometry()
    fixed = c7.fixed_fields(geo)
    atoms = {atom.id: atom for atom in comparison.interval_atoms(geo["g"])}
    omega = fixed["Omega"]
    covariance = float(atoms["Q2"].row @ omega @ atoms["Q7"].row)
    assert math.isclose(covariance, (.15 ** 2 - .20 ** 2) / 2,
                        abs_tol=1e-14, rel_tol=0)
    assert covariance != 0.


def test_proposals_include_empty_and_exact_union_cost():
    geo = c7.geometry()
    atoms = comparison.interval_atoms(geo["g"])
    reports = comparison.report_library(atoms)
    scores = comparison._scores_to_proposals(np.zeros(6), np.zeros(28), reports, atoms)
    assert scores["four_epsilon_ids"] == ["EMPTY"] * 4
    assert scores["proposals"][0]["cost"] == 0.
    assert scores["proposals"][0]["score"] == 1.
