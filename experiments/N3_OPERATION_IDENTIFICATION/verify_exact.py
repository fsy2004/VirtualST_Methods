"""Independent exact arithmetic for the two registered illustrative systems."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import hashlib
import json
import time

START = time.process_time()
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("root_exact.json")

def dot(a, b):
    return sum((x*y for x, y in zip(a, b)), F(0))

def transpose(a):
    return list(map(list, zip(*a)))

def mul(a, b):
    return [[dot(row, col) for col in transpose(b)] for row in a]

def inverse(a):
    n = len(a)
    work = [list(row) + [F(i == j) for j in range(n)] for i, row in enumerate(a)]
    for i in range(n):
        pivot = next(k for k in range(i, n) if work[k][i])
        work[i], work[pivot] = work[pivot], work[i]
        d = work[i][i]
        work[i] = [x/d for x in work[i]]
        for j in range(n):
            if i != j:
                c = work[j][i]
                work[j] = [x-c*y for x, y in zip(work[j], work[i])]
    return [row[n:] for row in work]

def determinant(a):
    if len(a) == 1:
        return a[0][0]
    return sum(((-1)**j*a[0][j]*determinant([row[:j]+row[j+1:] for row in a[1:]])
                for j in range(len(a))), F(0))

A = [[F(-1)] + [F(i == j) for j in range(3)] for i in range(3)]
SIGMA = {
    "independent_queries": [[F(1) if i == j else F(1, 2) if i == 0 or j == 0 else F(0)
                             for j in range(4)] for i in range(4)],
    "correlated_queries": [[F(1) if i == j else F(1, 2) for j in range(4)] for i in range(4)]}
result = {}
for name, sigma in SIGMA.items():
    minors = [determinant([row[:n] for row in sigma[:n]]) for n in range(1, 5)]
    assert all(v > 0 for v in minors)
    K = mul(mul(A, sigma), transpose(A))
    assert all(K[i][i] == 1 and sigma[i][i] == 1 for i in range(3)) and sigma[3][3] == 1
    invK, invSigma = inverse(K), inverse(sigma)
    attacks = []
    for size in (2, 3):
        for E in combinations(range(3), size):
            sub = [[K[i][j] for j in E] for i in E]
            lam = [sum(row, F(0)) for row in inverse(sub)]
            assert all(x >= 0 for x in lam)
            z = [dot([row[j] for j in E], lam) for row in K]
            assert all(z[i] >= 1 for i in E)
            primal = dot(z, [dot(row, z) for row in invK])
            dual = 2*sum(lam)-dot(lam, [dot(row, lam) for row in sub])
            field = mul(mul(mul(sigma, transpose(A)), invK), [[x] for x in z])
            field = [row[0] for row in field]
            assert [dot(row, field) for row in A] == z
            field_cost = dot(field, [dot(row, field) for row in invSigma])
            assert primal == dual == field_cost
            attacks.append({"failed_queries": E, "dual_lambda": lam, "query_attack": z,
                            "regional_attack": field, "primal": primal, "dual": dual})
    J = min(x["primal"] for x in attacks)
    singleton = F(1)/K[0][0]
    result[name] = {"regional_covariance": sigma, "positive_leading_minors": minors,
                    "query_gram": K, "multi_failure_attacks": attacks, "joint_J": J,
                    "singleton_null_J": singleton, "support_cost": 4,
                    "direct_and_candidate_scores_identical": True}
assert result["independent_queries"]["joint_J"] == 2
assert result["correlated_queries"]["joint_J"] == F(4, 3)
assert all(x["singleton_null_J"] == 1 for x in result.values())
elapsed = time.process_time()-START
assert elapsed <= 40
payload = {"status": "passed", "systems": result, "cpu_seconds": elapsed,
           "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "new_real_outcomes_read": False, "models_fitted": 0,
           "meaning": "Exact identification and direct-computation equality only; no empirical or calibrated-utility gain."}
with OUT.open("x", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, default=lambda x: str(x) if isinstance(x, F) else x)
print(json.dumps({"status": "passed", "joint_J": ["2", "4/3"], "null_J": ["1", "1"],
                  "cpu_seconds": elapsed}))
