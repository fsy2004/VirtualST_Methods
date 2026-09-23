"""B09 computational prototype: shared-field, verified report certificates.

For a failed query i, B[i] @ xi >= margin[i], energy ||xi||^2.
Float optimization only proposes witnesses. Every bound used for release is
checked with rational arithmetic, for the EXACT supplied finite input values.
This does not certify an upstream assay, fitted geometry, exchangeability,
novelty, biological utility, or a floating-point approximation to another model.
No target RNA is accepted by the deployment functions. Calibration-only error
masks are separate. See protocols/n3_joint_field_v0.4.md.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import hashlib
import json
import math
from numbers import Integral, Real
from typing import Sequence


def rational(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a number")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, Real) and math.isfinite(float(value)):
        return Fraction.from_float(float(value))
    raise ValueError("Expected a finite real or Fraction")


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    default=str).encode()).hexdigest()


def _indices(values, n):
    result = tuple(values)
    if any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < n
           for i in result) or len(set(result)) != len(result):
        raise ValueError("Indices must be unique in-range integers")
    return tuple(sorted(int(i) for i in result))


def _eta(value):
    value = rational(value)
    if not 0 <= value < 1:
        raise ValueError("eta must be in [0,1)")
    return value


def dot(a, b):
    return sum((x*y for x, y in zip(a, b)), Fraction(0))


@dataclass(frozen=True)
class QuerySystem:
    B: tuple
    margins: tuple
    weights: tuple
    query_ids: tuple
    design_id: str

    def __post_init__(self):
        B = tuple(tuple(rational(x) for x in row) for row in self.B)
        margins = tuple(rational(x) for x in self.margins)
        weights = tuple(rational(x) for x in self.weights)
        ids = tuple(self.query_ids)
        if not B or not B[0] or any(len(row) != len(B[0]) for row in B):
            raise ValueError("A nonempty rectangular query factor is required")
        if len(B) != len(margins) or len(B) != len(weights) or len(B) != len(ids):
            raise ValueError("One margin, weight and ID per query required")
        if any(w <= 0 for w in weights):
            raise ValueError("Query weights must be strictly positive")
        if any(not isinstance(s, str) or not s.strip() or s != s.strip() for s in ids):
            raise ValueError("Explicit query IDs required")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate query IDs")
        if not isinstance(self.design_id, str) or len(self.design_id) != 64 or any(
                c not in '0123456789abcdef' for c in self.design_id):
            raise ValueError("Frozen design SHA-256 required")
        for name, value in [('B', B), ('margins', margins), ('weights', weights), ('query_ids', ids)]:
            object.__setattr__(self, name, value)

    @property
    def fingerprint(self):
        return _hash([self.B, self.margins, self.weights, self.query_ids, self.design_id])


def from_field(mean, factor, operators, directions, thresholds, weights, query_ids, design_id):
    """Exact query compilation: B=-diag(direction) A L, m=direction*A*mean-tau.

    This dense reference compiler checks the field/query linkage. It is not a
    WSI encoder or an efficient sparse whole-slide adapter.
    """
    mean = tuple(rational(x) for x in mean)
    L = tuple(tuple(rational(x) for x in row) for row in factor)
    A = tuple(tuple(rational(x) for x in row) for row in operators)
    d = tuple(directions)
    tau = tuple(rational(x) for x in thresholds)
    if not mean or len(L) != len(mean) or not L[0] or any(len(r) != len(L[0]) for r in L):
        raise ValueError("Field mean/factor dimensions disagree")
    if not A or any(len(r) != len(mean) for r in A) or len(d) != len(A) or len(tau) != len(A):
        raise ValueError("Query operator dimensions disagree")
    if any(isinstance(x, bool) or not isinstance(x, Integral) or x not in (-1, 1) for x in d):
        raise ValueError("Directions must be integer +/-1")
    B = tuple(tuple(-d[i]*sum((A[i][j]*L[j][k] for j in range(len(mean))), Fraction(0))
                    for k in range(len(L[0]))) for i in range(len(A)))
    m = tuple(d[i]*dot(A[i], mean)-tau[i] for i in range(len(A)))
    return QuerySystem(B, m, tuple(weights), tuple(query_ids), design_id)


@dataclass(frozen=True)
class ReportFamily:
    reports: tuple
    supports: tuple
    atom_costs: tuple
    max_cost: Fraction
    design_id: str

    def __post_init__(self):
        supports = tuple(tuple(s) for s in self.supports)
        cost_items = tuple((k, rational(v)) for k, v in self.atom_costs)
        costs = dict(cost_items)
        cap = rational(self.max_cost)
        if cap < 0 or len(costs) != len(cost_items) or any(v <= 0 for v in costs.values()):
            raise ValueError("Unique positive atom costs and nonnegative budget required")
        if any(not isinstance(k, str) or not k.strip() for k in costs):
            raise ValueError("Atom IDs required")
        if any(not s or len(set(s)) != len(s) or any(k not in costs for k in s) for s in supports):
            raise ValueError("Each query needs known, unique measured supports, including references")
        reports = tuple(_indices(s, len(supports)) for s in self.reports)
        if not reports or len(set(reports)) != len(reports):
            raise ValueError("An explicit nonduplicate report bank is required")
        for report in reports:
            atoms = set().union(*(set(supports[i]) for i in report)) if report else set()
            if sum((costs[k] for k in atoms), Fraction(0)) > cap:
                raise ValueError("Report exceeds total measurement cost, including references")
        object.__setattr__(self, 'reports', reports)
        object.__setattr__(self, 'supports', supports)
        object.__setattr__(self, 'atom_costs', cost_items)
        object.__setattr__(self, 'max_cost', cap)

    @property
    def fingerprint(self):
        return _hash([self.reports, self.supports, self.atom_costs, self.max_cost, self.design_id])


def _bind(system, family):
    if system.design_id != family.design_id or len(system.B) != len(family.supports):
        raise ValueError("Frozen design or query/support mismatch")


def verified_dual(system, indices, multipliers):
    """Global lower bound on I(indices), never a radius-truncated objective."""
    idx = _indices(indices, len(system.B))
    lam = tuple(rational(x) for x in multipliers)
    if len(lam) != len(idx) or any(x < 0 for x in lam):
        raise ValueError("One nonnegative dual multiplier per sorted constraint required")
    v = tuple(sum((lam[j]*system.B[i][k] for j, i in enumerate(idx)), Fraction(0))
              for k in range(len(system.B[0])))
    return 2*dot(lam, tuple(system.margins[i] for i in idx))-dot(v, v)


def verified_primal(system, indices, witness):
    """Return a finite UB only for an exactly feasible common-field perturbation."""
    idx = _indices(indices, len(system.B))
    xi = tuple(rational(x) for x in witness)
    if len(xi) != len(system.B[0]):
        raise ValueError("Witness dimension mismatch")
    if any(dot(system.B[i], xi) < system.margins[i] for i in idx):
        return math.inf
    return dot(xi, xi)


def _repair_ray(system, indices, proposal):
    """Find a rational scaling on this ray; never project a residual and assume feasibility."""
    xi = tuple(rational(x) for x in proposal)
    lo, hi = Fraction(0), math.inf
    for i in indices:
        v, m = dot(system.B[i], xi), system.margins[i]
        if v > 0:
            lo = max(lo, m/v)
        elif v < 0:
            hi = min(hi, m/v)
        elif m > 0:
            return None
    if lo > hi:
        return None
    scale = max(lo, min(Fraction(1), hi))
    result = tuple(scale*x for x in xi)
    return result if verified_primal(system, indices, result) != math.inf else None


@dataclass(frozen=True)
class AttackBounds:
    indices: tuple
    lower: object
    upper: object
    dual: tuple
    witness: tuple | None
    proposal_status: str
    infeasibility_witness: tuple | None = None


def verified_infeasible(system, indices, multipliers):
    """Farkas proof: z>=0, B_E^T z=0, m_E^T z>0, all exactly checked."""
    idx = _indices(indices, len(system.B))
    z = tuple(rational(x) for x in multipliers)
    if len(z) != len(idx) or any(x < 0 for x in z):
        return False
    return (dot(z, tuple(system.margins[i] for i in idx)) > 0 and
            all(sum((z[j]*system.B[i][k] for j, i in enumerate(idx)), Fraction(0)) == 0
                for k in range(len(system.B[0]))))


def propose_attack_bounds(system, indices, max_iterations=100):
    """Generic bounded QP proposal, shared by the baseline and candidate.

    Solver success/infeasible/unknown statuses are never proof. A failed proposal
    is discarded; elementary exact candidates can still produce valid bounds.
    """
    idx = _indices(indices, len(system.B))
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral) or max_iterations < 0:
        raise ValueError("Nonnegative iteration budget required")
    dim = len(system.B[0])
    if not idx:
        return AttackBounds(idx, Fraction(0), Fraction(0), (), (Fraction(0),)*dim, 'empty')
    candidates = [(Fraction(0),)*len(idx), (Fraction(1),)*len(idx)]
    for j, i in enumerate(idx):
        norm = dot(system.B[i], system.B[i])
        if norm and system.margins[i] > 0:
            lam = [Fraction(0)]*len(idx)
            lam[j] = system.margins[i]/norm
            candidates.append(tuple(lam))
    status = 'elementary_only'
    if max_iterations:
        import numpy as np
        from scipy.optimize import minimize
        try:
            B = np.asarray([[float(x) for x in system.B[i]] for i in idx])
            m = np.asarray([float(system.margins[i]) for i in idx])
            K = B @ B.T
            result = minimize(lambda x: float(x@K@x-2*m@x), np.zeros(len(idx)),
                              jac=lambda x: 2*(K@x-m), bounds=[(0, None)]*len(idx),
                              method='L-BFGS-B', options={'maxiter': int(max_iterations), 'ftol': 1e-12})
            status = 'success' if result.success else 'untrusted_solver_status'
            if result.success and np.all(np.isfinite(result.x)):
                candidates.append(tuple(Fraction.from_float(max(0.0, float(x))).limit_denominator(10**6)
                                        for x in result.x))
        except (ValueError, OverflowError, FloatingPointError):
            status = 'proposal_failed'
    dual = max(candidates, key=lambda x: verified_dual(system, idx, x))
    lower = max(Fraction(0), verified_dual(system, idx, dual))
    witness = (Fraction(0),)*dim
    upper = verified_primal(system, idx, witness)
    if upper == math.inf:
        witness = None
    for lam in candidates:
        xi = tuple(sum((lam[j]*system.B[i][k] for j, i in enumerate(idx)), Fraction(0)) for k in range(dim))
        repaired = _repair_ray(system, idx, xi)
        if repaired is not None:
            cost = verified_primal(system, idx, repaired)
            if cost < upper:
                upper, witness = cost, repaired
    return AttackBounds(idx, lower, upper, dual, witness, status)


@dataclass(frozen=True)
class ConflictCut:
    indices: tuple
    dual: tuple


@dataclass(frozen=True)
class ConflictBank:
    system_fingerprint: str
    radius: Fraction
    cuts: tuple
    attempted_subsets: int
    proposal_budget_exhausted: bool


def conflict_bank(system, q, max_order=3, max_subsets=256, max_iterations=100):
    q = rational(q)
    if q < 0 or isinstance(max_order, bool) or not isinstance(max_order, Integral) or max_order < 1:
        raise ValueError("Finite nonnegative radius and positive cut order required")
    if isinstance(max_subsets, bool) or not isinstance(max_subsets, Integral) or max_subsets < 0:
        raise ValueError("Nonnegative subset budget required")
    cuts, tried = [], 0
    for size in range(1, min(max_order, len(system.B))+1):
        for idx in combinations(range(len(system.B)), size):
            if tried == max_subsets:
                return ConflictBank(system.fingerprint, q, tuple(cuts), tried, True)
            result = propose_attack_bounds(system, idx, max_iterations)
            tried += 1
            if result.lower > q:
                cuts.append(ConflictCut(idx, result.dual))
    return ConflictBank(system.fingerprint, q, tuple(cuts), tried, False)


def _lattice_upper(value, weights):
    """Round down only to the exact rational lattice of attainable weight sums."""
    denominator = math.lcm(*(w.denominator for w in weights))
    numerator = math.gcd(*(w.numerator*(denominator//w.denominator) for w in weights))
    step = Fraction(numerator, denominator)
    return step*(value//step)


def _psd(matrix):
    """Exact symmetric PSD check by rational Schur complements, including zero pivots."""
    a = [list(row) for row in matrix]
    n = len(a)
    for k in range(n):
        pivot = a[k][k]
        if pivot < 0:
            return False
        if pivot == 0:
            if any(a[k][j] != 0 for j in range(k+1, n)):
                return False
            continue
        for i in range(k+1, n):
            for j in range(i, n):
                a[i][j] -= a[i][k]*a[k][j]/pivot
                a[j][i] = a[i][j]
    return True


def spectral_capacity(system, report, q, eigen_proposal=True):
    """Weighted error capacity at radius q, using a verified spectral energy bound.

    For m_i>0, failed w_i <= w_i*(B_i xi)^2/m_i^2. Nonpositive
    margins contribute their full weights. No field-coverage claim is implied.
    """
    idx = _indices(report, len(system.B))
    q = rational(q)
    if q < 0:
        raise ValueError("Nonnegative radius required")
    if not idx:
        return Fraction(0), {'rho': Fraction(0), 'method': 'empty'}
    dim = len(system.B[0])
    matrix = [[Fraction(0) for _ in range(dim)] for _ in range(dim)]
    fixed = sum((system.weights[i] for i in idx if system.margins[i] <= 0), Fraction(0))
    for i in idx:
        if system.margins[i] <= 0:
            continue
        t = system.weights[i]/system.margins[i]**2
        for j in range(dim):
            for k in range(dim):
                matrix[j][k] += t*system.B[i][j]*system.B[i][k]
    # Gershgorin is exact and cheap. Eigenvalues are proposals only; PSD proof
    # limits dense exact work to 32 latent dimensions in this reference version.
    rho = min(sum((matrix[j][j] for j in range(dim)), Fraction(0)),
              max(sum((abs(x) for x in row), Fraction(0)) for row in matrix))
    method = 'exact_gershgorin'
    if eigen_proposal and dim <= 32 and rho:
        import numpy as np
        try:
            proposal = float(np.linalg.eigvalsh(np.asarray(matrix, dtype=float))[-1])
            if math.isfinite(proposal) and proposal >= 0:
                base = Fraction.from_float(proposal).limit_denominator(10**6)
                for bump in (Fraction(0), Fraction(1, 10**9), Fraction(1, 10**6), Fraction(1, 1000)):
                    candidate = base+bump
                    if candidate >= rho:
                        break
                    check = [[(candidate if j == k else Fraction(0))-matrix[j][k]
                              for k in range(dim)] for j in range(dim)]
                    if _psd(check):
                        rho, method = candidate, 'rational_psd_verified_eigen_proposal'
                        break
        except (ValueError, OverflowError, FloatingPointError, np.linalg.LinAlgError):
            pass
    total = sum((system.weights[i] for i in idx), Fraction(0))
    raw = min(total, fixed+q*rho)
    return _lattice_upper(raw, [system.weights[i] for i in idx]), {
        'rho': rho, 'method': method, 'raw_upper': raw, 'nonpositive_margin_weight': fixed}


def cover_capacity(system, report, bank, use_lp=True, lattice=True):
    """Verified fractional cover of hyperedge capacities. It can be very loose."""
    idx = _indices(report, len(system.B))
    if bank.system_fingerprint != system.fingerprint:
        raise ValueError("Conflict bank belongs to another query geometry")
    if not idx:
        return Fraction(0), {'constraints': 0, 'lp_status': 'empty'}
    sets = [(i,) for i in idx]
    capacities = [1]*len(idx)
    report_set = set(idx)
    for cut in bank.cuts:
        if not set(cut.indices) <= report_set:
            continue
        if verified_dual(system, cut.indices, cut.dual) <= bank.radius:
            raise ValueError("Invalid conflict certificate (including a threshold tie)")
        sets.append(cut.indices)
        capacities.append(len(cut.indices)-1)
    coeff = [Fraction(0)]*len(sets)
    status = 'singleton_fallback'
    if use_lp and len(sets) > len(idx):
        import numpy as np
        from scipy.optimize import linprog
        incidence = np.asarray([[int(i in s) for s in sets] for i in idx], dtype=float)
        try:
            result = linprog(np.asarray(capacities, dtype=float), A_ub=-incidence,
                             b_ub=-np.asarray([float(system.weights[i]) for i in idx]),
                             bounds=(0, None), method='highs')
            if result.success and np.all(np.isfinite(result.x)):
                coeff = [Fraction.from_float(max(0., float(x))).limit_denominator(10**6) for x in result.x]
                status = 'proposal_repaired_and_verified'
            else:
                status = 'untrusted_lp_discarded'
        except (ValueError, OverflowError, FloatingPointError):
            status = 'lp_failed_discarded'
    # Repair all uncovered weight with the corresponding singleton. Rounding a
    # multiplier may worsen tightness, but cannot invalidate this exact check.
    for j, i in enumerate(idx):
        coverage = sum((c for c, s in zip(coeff, sets) if i in s), Fraction(0))
        coeff[j] += max(Fraction(0), system.weights[i]-coverage)
    if any(sum((c for c, s in zip(coeff, sets) if i in s), Fraction(0)) < system.weights[i] for i in idx):
        raise ArithmeticError("Exact cover verification failed")
    upper = sum((c*cap for c, cap in zip(coeff, capacities)), Fraction(0))
    if lattice:
        upper = _lattice_upper(upper, [system.weights[i] for i in idx])
    return upper, {'constraints': len(sets), 'lp_status': status,
                   'coefficients': tuple(coeff), 'sets': tuple(sets), 'capacities': tuple(capacities)}


@dataclass(frozen=True)
class ReleaseResult:
    status: str
    released: bool
    error_weight_upper: object
    allowed_error_weight: Fraction
    method: str
    details: dict


def certify_report(system, family, report, eta, q, *, bank=None, use_spectral=True):
    _bind(system, family)
    idx = _indices(report, len(system.B))
    eta = _eta(eta)
    if idx not in family.reports:
        raise ValueError("Report is outside the frozen operation family")
    total = sum((system.weights[i] for i in idx), Fraction(0))
    threshold = eta*total
    if not idx:
        return ReleaseResult('empty', False, Fraction(0), threshold, 'empty', {})
    if isinstance(q, Real) and not math.isfinite(float(q)):
        return ReleaseResult('invalid_or_infinite_q', False, math.inf, threshold, 'none', {})
    q = rational(q)
    if q < 0:
        raise ValueError("Negative radius")
    best, method, details = total, 'trivial', {}
    if bank is not None:
        if bank.radius != q:
            raise ValueError("Conflict certificates must use this exact radius")
        value, payload = cover_capacity(system, idx, bank)
        if value < best:
            best, method, details = value, 'verified_conflict_cover', payload
    if use_spectral:
        value, payload = spectral_capacity(system, idx, q)
        if value < best:
            best, method, details = value, 'verified_energy_capacity', payload
    passed = best <= threshold
    return ReleaseResult('certified' if passed else 'undecided', passed, best, threshold, method, details)


@dataclass(frozen=True)
class CalibrationUpper:
    upper: object
    design_id: str
    system_fingerprint: str
    family_fingerprint: str
    eta: Fraction
    bad_reports: int
    nodes_evaluated: int
    leaf_upper_bounds: tuple
    query_ids: tuple


def calibration_upper(system, family, error_mask, eta, *, max_nodes=31, max_iterations=100):
    """Label-using calibration ONLY: safe max over union-witness report branches.

    An explicit bank is used here. This is not a proved implicit whole-slide
    search algorithm. All nodes remain covered even when the budget expires.
    """
    _bind(system, family)
    eta = _eta(eta)
    mask = tuple(error_mask)
    if len(mask) != len(system.B) or any(type(x) is not bool for x in mask):
        raise ValueError("Explicit Boolean observed-error mask required")
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, Integral) or max_nodes < 1:
        raise ValueError("Positive calibration-node budget required")
    bad = tuple(s for s in family.reports if sum((system.weights[i] for i in s if mask[i]), Fraction(0))
                > eta*sum((system.weights[i] for i in s), Fraction(0)))
    if not bad:
        return CalibrationUpper(Fraction(0), system.design_id, system.fingerprint, family.fingerprint,
                                eta, 0, 0, (), system.query_ids)
    def node_bound(reports):
        union = tuple(sorted({i for s in reports for i in s if mask[i]}))
        return propose_attack_bounds(system, union, max_iterations).upper
    leaves = [(bad, node_bound(bad))]
    evaluated = 1
    while evaluated+2 <= max_nodes:
        choices = [(v, len(s), j) for j, (s, v) in enumerate(leaves) if len(s) > 1]
        if not choices:
            break
        _, _, j = max(choices)
        reports, inherited = leaves.pop(j)
        cut = len(reports)//2
        for child in (reports[:cut], reports[cut:]):
            # A parent witness is valid for each child too; preserve the better UB.
            leaves.append((child, min(inherited, node_bound(child))))
        evaluated += 2
    upper = max(v for _, v in leaves)
    return CalibrationUpper(upper, system.design_id, system.fingerprint, family.fingerprint,
                            eta, len(bad), evaluated, tuple(v for _, v in leaves), system.query_ids)


@dataclass(frozen=True)
class PatientCalibration:
    q: object
    alpha: Fraction
    eta: Fraction
    design_id: str
    patient_ids: tuple
    k: int
    family_fingerprint: str
    fit_patient_ids: tuple
    query_ids: tuple


def calibrate_patients(bounds: Sequence[CalibrationUpper], patient_ids, fit_patient_ids, alpha):
    if isinstance(patient_ids, (str, bytes, set, dict)) or isinstance(fit_patient_ids, (str, bytes, set, dict)):
        raise ValueError("Explicit patient sequences required")
    ids, fit_ids, bounds = tuple(patient_ids), tuple(fit_patient_ids), tuple(bounds)
    if not bounds or len(ids) != len(bounds) or len(set(ids)) != len(ids) or len(set(fit_ids)) != len(fit_ids):
        raise ValueError("One distinct calibration patient per bound required")
    placeholders = {'unknown', 'na', 'n/a', 'unk', '?', 'none', 'null', 'missing'}
    if any(not isinstance(s, str) or not s.strip() or s != s.strip() or s.lower() in placeholders
           or s.lower().startswith('unknown') for s in ids+fit_ids):
        raise ValueError("Known canonical patient IDs required")
    if set(ids) & set(fit_ids):
        raise ValueError("Calibration patients overlap mean/geometry/selection training")
    alpha = rational(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    if any(x.design_id != bounds[0].design_id or x.eta != bounds[0].eta for x in bounds):
        raise ValueError("Calibration cannot mix frozen designs or eta")
    if any(x.family_fingerprint != bounds[0].family_fingerprint for x in bounds):
        raise ValueError("This prototype requires one frozen explicit report bank across patients")
    if any(x.query_ids != bounds[0].query_ids for x in bounds):
        raise ValueError("Query semantics/order must match across calibration patients")
    values = []
    for x in bounds:
        if x.upper == math.inf:
            values.append(math.inf)
        else:
            value = rational(x.upper)
            if value < 0:
                raise ValueError("A calibration upper bound cannot be negative")
            values.append(value)
    k = math.ceil((len(bounds)+1)*(1-alpha))
    q = math.inf if k > len(bounds) else sorted(values)[k-1]
    return PatientCalibration(q, alpha, bounds[0].eta, bounds[0].design_id, ids, k,
                              bounds[0].family_fingerprint, fit_ids, bounds[0].query_ids)


def deploy_calibrated(system, family, report, calibration, *, patient_id, bank=None, use_spectral=True):
    if calibration.design_id != system.design_id:
        raise ValueError("Calibration and deployment design mismatch")
    if family.fingerprint != calibration.family_fingerprint:
        raise ValueError("Deployment operation family differs from the calibrated explicit bank")
    if system.query_ids != calibration.query_ids:
        raise ValueError("Deployment query semantics/order differ from calibration")
    if not isinstance(patient_id, str) or not patient_id.strip() or patient_id != patient_id.strip():
        raise ValueError("Known evaluation patient ID required")
    if patient_id.lower() in {'unknown', 'na', 'n/a', 'unk', '?', 'none', 'null', 'missing'} or patient_id.lower().startswith('unknown'):
        raise ValueError("Known evaluation patient ID required")
    if patient_id in calibration.patient_ids or patient_id in calibration.fit_patient_ids:
        raise ValueError("Evaluation patient overlaps calibration or fitting")
    return certify_report(system, family, report, calibration.eta, calibration.q,
                          bank=bank, use_spectral=use_spectral)
