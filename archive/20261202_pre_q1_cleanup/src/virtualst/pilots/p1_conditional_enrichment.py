"""Count objectives, optimization and invariant reallocation for Paradigm I."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.special import gammaln, logsumexp, xlogy


def poisson_cells(y, mu):
    """Native deviance contributions, including zero observations and predictions."""
    return 2 * (xlogy(y, np.divide(y, mu, out=np.ones_like(mu), where=y > 0)) - y + mu)


def ipf(kernel, rows, columns, tolerance=2e-11):
    """Positive matrix scaling, with a measured marginal residual."""
    m = np.array(kernel, dtype=np.float64, copy=True)
    if (not np.isfinite(m).all() or np.any(m <= 0) or np.any(rows <= 0)
            or np.any(columns <= 0) or not np.isclose(rows.sum(), columns.sum(), rtol=1e-13)):
        raise ValueError("Invalid positive kernel or marginals")
    for iteration in range(8000):
        m *= (rows / m.sum(axis=1))[:, None]
        m *= columns / m.sum(axis=0)
        if iteration % 5 == 0:
            error = max(np.max(np.abs(m.sum(1) / rows - 1)), np.max(np.abs(m.sum(0) / columns - 1)))
            if error <= tolerance:
                return m, float(error)
    raise ArithmeticError("IPF did not reach its relative marginal tolerance")


def _round_transport(m, rows, cols):
    """Feasible rounding by removing excess mass and filling residual marginals."""
    m = m * np.minimum(1, rows / m.sum(1))[:, None]
    m *= np.minimum(1, cols / m.sum(0))
    dr, dc = np.maximum(rows - m.sum(1), 0), np.maximum(cols - m.sum(0), 0)
    if dr.sum() > 0:
        m += np.outer(dr / dr.sum(), dc)
    return m


def oracle(y, rows, cols, tolerance=5e-7):
    """Certify the true reverse-KL optimum by a transport primal-dual gap.

    For the smoothed dual, M_ig=(Y_ig+delta)/(a_i+b_g). Its positive
    denominator also defines a feasible dual for the original unsmoothed Y.
    """
    n = len(rows)
    alpha = np.full(n, (y.sum() + .03 * y.size) / rows.sum())
    beta = np.zeros(len(cols))
    upper, lower = np.inf, -np.inf
    for smoothing in (.03, .003, .0003, 3e-5, 3e-6, 3e-7, 3e-8, 3e-9):
        smoothed = y + smoothing
        for tick in range(95):
            d = alpha[:, None] + beta
            m = smoothed / d
            gr, gc = rows - m.sum(axis=1), cols - m.sum(axis=0)
            if tick % 4 == 0:
                lower = max(lower, float(2 * (xlogy(y, d).sum() + rows.sum()
                                               - rows @ alpha - cols @ beta) / y.size))
                upper = min(upper, float(poisson_cells(y, _round_transport(m, rows, cols)).mean()))
                if -1e-9 <= upper - lower <= tolerance:
                    return upper, lower
            if max(np.max(np.abs(gr) / rows), np.max(np.abs(gc) / cols)) < 1e-9:
                break
            h = m / d
            deriv = h[:, :-1]
            rdiag = h.sum(1)
            normal = np.diag(h.sum(0)[:-1]) - deriv.T @ (deriv / rdiag[:, None])
            db = solve(normal, -gc[:-1] + deriv.T @ (gr / rdiag), assume_a="pos")
            da = (-gr - deriv @ db) / rdiag
            db = np.r_[db, 0.]
            direction = da[:, None] + db
            negative = direction < 0
            step = min(1., .995 * np.min(-d[negative] / direction[negative])) if negative.any() else 1.
            slope = gr @ da + gc @ db
            lin = rows @ da + cols @ db
            while step > 1e-13:
                change = step * lin - np.sum(smoothed * np.log1p(step * direction / d))
                if change <= 1e-4 * step * slope + 1e-10:
                    break
                step *= .5
            alpha += step * da
            beta += step * db
    raise ArithmeticError(f"Oracle certificate failed: interval [{lower}, {upper}]")


def fisher_nll(u_obs, r1, r2, c1, eta):
    """Scalar exact-support Fisher NCHG negative log PMF and derivative."""
    u = np.arange(max(0, c1 - r2), min(r1, c1) + 1)
    if u_obs not in u:
        raise ValueError("Infeasible observed table")
    base = -(gammaln(u + 1) + gammaln(r1 - u + 1)
             + gammaln(c1 - u + 1) + gammaln(r2 - c1 + u + 1))
    scores = base - base[u_obs - u[0]] + (u - u_obs) * eta
    normalizer = logsumexp(scores)
    return float(normalizer), float(np.exp(scores - normalizer) @ (u - u_obs))


def covariance(tokens):
    """Uniform area weights for equal-area ViT patches in the square crop."""
    centered = tokens - tokens.mean(axis=-2, keepdims=True)
    return centered.swapaxes(-2, -1) @ centered / tokens.shape[-2]


def svec(cov):
    i, j = np.triu_indices(cov.shape[-1])
    return cov[..., i, j] * np.where(i == j, 1., np.sqrt(2.))


def paired_gain(candidate, reference):
    if set(candidate) != set(reference):
        raise ValueError("Unpaired patient scores")
    keys = sorted(candidate)
    a, b = (np.array([d[p] for p in keys]) for d in (candidate, reference))
    delta = b - a
    draws = np.random.default_rng(1729).integers(len(keys), size=(10000, len(keys)))
    return dict(delta=float(delta.mean()), ci95=np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
                relative_percent=float(100 * delta.mean() / b.mean()),
                wins=int((delta > 1e-12).sum()), losses=int((delta < -1e-12).sum()), n=len(keys),
                patient_delta=dict(zip(keys, delta.tolist())))


# One thread per 2x2 table. Compute scaled terms around the exact mode,
# summing the complete feasible support by adjacent PMF ratios in log space.
FISHER_CUDA = r"""
extern "C" __global__ void fisher(const int *y, const int *i, const int *j,
    const float *eta, const float *edge_weight, const double *lf, float *loss,
    float *gradient, int n, int g) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    int e = index / (g - 1), k = index % (g - 1);
    int first = i[e] * g + k, second = j[e] * g + k;
    int a = y[first], b = y[first+1], c = y[second], d = y[second+1];
    int r = a+b, z = c+d, col = a+c;
    int lo = max(0, col-z), hi = min(r,col);
    if (lo == hi) { loss[index] = 0; gradient[index] = 0; return; }
    float theta = eta[index];
    int left = lo, right = hi;
    while (left < right) {
        int u = (left + right) / 2;
        float ratio = __logf((float)(r-u)*(col-u) / ((float)(u+1)*(z-col+u+1))) + theta;
        if (ratio >= 0) left = u + 1;
        else right = u;
    }
    int mode = left;
    float sum = 1, diff = 0, logw = 0;
    for (int u = mode; u < hi; ++u) {
        logw += __logf((float)(r-u)*(col-u) / ((float)(u+1)*(z-col+u+1))) + theta;
        float w = __expf(logw);
        sum += w; diff += (u+1-mode)*w;
    }
    logw = 0;
    for (int u = mode; u > lo; --u) {
        logw -= __logf((float)(r-u+1)*(col-u+1) / ((float)u*(z-col+u))) + theta;
        float w = __expf(logw);
        sum += w; diff += (u-1-mode)*w;
    }
    double change = lf[a]+lf[b]+lf[c]+lf[d] - lf[mode]-lf[r-mode]-lf[col-mode]-lf[z-col+mode];
    loss[index] = edge_weight[e] * (change + (mode-a)*(double)theta + __logf(sum));
    gradient[index] = edge_weight[e] * (mode-a + diff/sum);
}
"""


class CudaFisher:
    """Compile the fixed Fisher reduction in memory with PyTorch's CUDA runtime."""

    def __init__(self, torch):
        torch.empty(1, device="cuda")
        libs = Path(torch.__file__).parent / "lib"
        nvrtc = ct.CDLL(str(next(libs.glob("nvrtc64_*.dll"))))
        self.driver = ct.WinDLL("nvcuda.dll")
        program = ct.c_void_p()
        self._check(nvrtc.nvrtcCreateProgram(ct.byref(program), FISHER_CUDA.encode(), b"p1.cu", 0, None, None))
        try:
            arch = "".join(map(str, torch.cuda.get_device_capability()))
            options = (ct.c_char_p * 1)(f"--gpu-architecture=compute_{arch}".encode())
            status = nvrtc.nvrtcCompileProgram(program, len(options), options)
            size = ct.c_size_t()
            if status:
                nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size))
                log = ct.create_string_buffer(size.value)
                nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(log.value.decode())
            self._check(nvrtc.nvrtcGetPTXSize(program, ct.byref(size)))
            ptx = ct.create_string_buffer(size.value)
            self._check(nvrtc.nvrtcGetPTX(program, ptx))
            self.module, self.function = ct.c_void_p(), ct.c_void_p()
            self._check(self.driver.cuModuleLoadData(ct.byref(self.module), ptx))
            self._check(self.driver.cuModuleGetFunction(ct.byref(self.function), self.module, b"fisher"))
        finally:
            nvrtc.nvrtcDestroyProgram(ct.byref(program))
        self.torch = torch

    @staticmethod
    def _check(code):
        if code:
            raise RuntimeError(f"CUDA Fisher API error {code}")

    def __call__(self, y, i, j, eta, weight, logfactorial):
        loss, gradient = self.torch.empty_like(eta), self.torch.empty_like(eta)
        n, g = eta.numel(), y.shape[1]
        params = [ct.c_void_p(x.data_ptr()) for x in (y, i, j, eta, weight, logfactorial, loss, gradient)]
        params += [ct.c_int(n), ct.c_int(g)]
        pointers = (ct.c_void_p * len(params))(*(ct.addressof(x) for x in params))
        stream = ct.c_void_p(self.torch.cuda.current_stream().cuda_stream)
        self._check(self.driver.cuLaunchKernel(self.function, (n + 255) // 256, 1, 1, 256, 1, 1,
                                               0, stream, pointers, None))
        return loss, gradient


class FisherObjective:
    """Exact composite likelihood on all 6-NN edges and a seeded spanning path."""

    def __init__(self, fisher, y, log_base, edges, groups, seed):
        torch = fisher.torch
        self.fisher = fisher
        self.counts = torch.as_tensor(y, dtype=torch.int32, device="cuda")
        self.left, self.right = (torch.as_tensor(e.copy(), dtype=torch.int32, device="cuda") for e in edges.T)
        self.offsets = torch.as_tensor(log_base, device="cuda")
        self.order = np.random.default_rng(seed).permutation(y.shape[1])
        self.inverse = np.argsort(self.order)
        self.counts = self.counts[:, self.order].contiguous()
        split = np.unique(groups, return_inverse=True, return_counts=True)
        self.weight = torch.as_tensor(1. / (len(split[0]) * (y.shape[1]-1) * split[2][split[1]]),
                                      dtype=torch.float32, device="cuda")
        self.logfactorial = torch.as_tensor(gammaln(np.arange(2 * int(y.max()) + 1) + 1.),
                                            device="cuda")
        pair = self.offsets[:, self.order[:-1]] - self.offsets[:, self.order[1:]]
        self.offsets = (pair[self.left] - pair[self.right]).contiguous()

    def bind(self, feature):
        self.gaps = feature[self.left] - feature[self.right]
        return self

    def __call__(self, beta):
        b = beta[:, self.order]
        eta = (self.offsets + self.gaps @ (b[:, :-1] - b[:, 1:])).contiguous()
        loss, grad = self.fisher(self.counts, self.left, self.right, eta, self.weight, self.logfactorial)
        db = self.gaps.T @ grad
        zero = db.new_zeros((len(db), 1))
        coeff = self.fisher.torch.cat((db, zero), 1) - self.fisher.torch.cat((zero, db), 1)
        return loss.sum(), coeff[:, self.inverse]


def fit_fisher(objective, initial, nuclear, l2, iterations=60):
    """Accelerated proximal gradient with a backtracking majorization check."""
    torch = objective.fisher.torch
    beta = momentum = initial
    step, t = 1., 1.
    for tick in range(iterations):
        value, grad = objective(momentum)
        value += l2 * momentum.square().sum()
        grad += 2 * l2 * momentum
        step *= 1.2
        for _ in range(30):
            u, singular, vh = torch.linalg.svd(momentum - step * grad, full_matrices=False, driver="gesvd")
            proposal = (u * (singular - step * nuclear).clamp_min(0)) @ vh
            change = proposal - momentum
            new_value, _ = objective(proposal)
            new_value += l2 * proposal.square().sum()
            bound = value + (grad * change).sum() + change.square().sum() / (2 * step)
            if float(new_value - bound) <= 2e-7:
                break
            step *= .5
        else:
            raise ArithmeticError("Fisher backtracking failed")
        residual = float(change.norm() / step)
        if residual < 1.5e-4:
            return proposal, dict(iterations=tick + 1, proximal_residual=residual)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        momentum = proposal + ((t - 1) / t_new) * (proposal - beta)
        beta, t = proposal, t_new
    return beta, dict(iterations=iterations, proximal_residual=residual)


class CountBatch:
    """Packed training maps with equal total loss weight per patient."""

    def __init__(self, torch, x, y, patients):
        self.torch = torch
        n = np.array([len(a) for a in y])
        self.sizes = n
        shape = (len(n), int(n.max()), y[0].shape[1])
        self.present = torch.as_tensor(np.arange(shape[1]) < n[:, None], device="cuda")
        self.rows = self.pack(y)
        owners, inv = np.unique(patients, return_inverse=True)
        mass = np.bincount(inv, weights=n)
        self.weight = torch.as_tensor(1 / (len(owners) * mass[inv] * shape[-1]),
                                      device="cuda", dtype=torch.float32)[:, None, None]
        self.r = self.rows.sum(2, keepdim=True)
        self.c = self.rows.sum(1, keepdim=True)
        self.feature = self.pack(x)

    def pack(self, matrices):
        return self.torch.as_tensor(
            np.stack([np.pad(a, ((0, int(self.sizes.max()) - len(a)), (0, 0))) for a in matrices]),
            dtype=self.torch.float32, device="cuda")

    def offset(self, mode, log_kernel):
        """Exact nuisance profiling up to the registered IPF tolerance."""
        torch = self.torch
        if mode == "column":
            log_kernel = log_kernel.masked_fill(~self.present[..., None], -float("inf"))
            return log_kernel.softmax(dim=1) * self.c
        mu = log_kernel.exp() * self.present[..., None]
        if mode == "plain":
            return mu
        mu *= self.r.gt(0) * self.c.gt(0)
        # Keep the current column effect as a warm start for the same training map.
        v = getattr(self, "v", torch.ones_like(self.c))
        for tick in range(1000):
            u = self.r / (mu * v).sum(2, keepdim=True).clamp_min(1e-28)
            v = self.c / (mu * u).sum(1, keepdim=True).clamp_min(1e-28)
            if tick % 5 == 4:
                m = mu * u * v
                err = ((m.sum(2, keepdim=True) - self.r).abs() / self.r.clamp_min(1.)).max()
                if float(err) < 4e-6:
                    # Zero-column effects remain zero throughout the fit.
                    self.v = v
                    self.profile_error = max(getattr(self, "profile_error", 0.), float(err))
                    return m
        raise ArithmeticError("Nuisance IPF did not converge")

    def loss(self, mode, log_kernel):
        with self.torch.no_grad():
            mu = self.offset(mode, log_kernel)
            contrast = mu - self.rows
            value = (self.weight * (mu - self.rows * mu.clamp_min(1e-30).log())).sum()
        # The envelope derivative of the fully profiled objective is mu - Y.
        return value + (self.weight * contrast * (log_kernel - log_kernel.detach())).sum()


def minimize_count(torch, parameters, closure, iterations):
    optimizer = torch.optim.LBFGS(parameters, max_iter=iterations, tolerance_grad=3e-6,
                                  tolerance_change=2e-8, history_size=10, line_search_fn="strong_wolfe")
    def evaluate():
        optimizer.zero_grad(set_to_none=True)
        value = closure()
        value.backward()
        return value
    optimizer.step(evaluate)
    value = float(evaluate().detach())
    state = optimizer.state[parameters[0]]
    return dict(iterations=state["n_iter"], loss=value, gradient_max=max(
        float(p.grad.abs().max()) for p in parameters))


def fit_count(torch, batch, mode, l2, log_base=None, iterations=40):
    beta = batch.feature.new_zeros((batch.feature.shape[-1], batch.rows.shape[-1]), requires_grad=True)
    offset = batch.pack(log_base) if log_base is not None else 0.
    metrics = minimize_count(torch, [beta], lambda: (
        batch.loss(mode, offset + batch.feature @ beta) + l2 * beta.square().sum()), iterations)
    if mode == "fixed":
        metrics["max_profile_relative_error"] = batch.profile_error
    return beta.detach().cpu().numpy(), metrics


def attention_model(torch, dimensions, genes, seed):
    torch.manual_seed(seed)
    nn = torch.nn

    class DynamicMIL(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Linear(dimensions, 48)
            self.q = nn.Linear(48, 12, bias=False)
            self.k = nn.Linear(48, 12, bias=False)
            self.context = nn.Linear(48, 48)
            self.out = nn.Linear(48, genes, bias=False)
            nn.init.normal_(self.out.weight, std=.01)

        def forward(self, features, adjacency):
            h = torch.nn.functional.gelu(self.emb(features))
            k = self.k(h)[adjacency]
            weights = ((self.q(h)[:, None] * k).sum(2) / np.sqrt(k.shape[-1])).softmax(1)
            message = (h[adjacency] * weights[..., None]).sum(1)
            return self.out(h + torch.nn.functional.gelu(self.context(message)))

    return DynamicMIL().cuda()
