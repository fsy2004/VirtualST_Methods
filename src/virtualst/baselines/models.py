"""Training-only preprocessing and matched-information H&E predictors."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0)
MLP_EPOCHS = 60
BATCH = 512


def grouped_folds(groups, n_splits, seed):
    unique = np.unique(groups)
    if not 2 <= n_splits <= len(unique):
        raise ValueError("Invalid number of patient folds")
    return [(tuple(sorted(set(unique) - set(test))), tuple(sorted(test)))
            for test in np.array_split(np.random.default_rng(seed).permutation(unique), n_splits)]


def select_genes(names, observed, score, train, size=250):
    """Rank per-gene moments pooled strictly over the supplied training slides."""
    eligible = np.flatnonzero(observed[train].all(axis=0))
    if len(eligible) < size:
        raise ValueError("Insufficient genes shared by training slides")
    order = np.lexsort((names[eligible], -score[eligible]))
    return names[eligible[order[:size]]]


def neighbors(xy, k=18):
    xy = np.asarray(xy, dtype=np.float64)
    diff = xy[:, None, :] - xy[None, :, :]
    distances = np.einsum("ijk,ijk->ij", diff, diff)
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1, kind="stable")[:, :min(k, len(xy) - 1)]


def design(embeddings, xy, kind, *, nn=None):
    if kind == "spot":
        return embeddings
    if nn is None:
        nn = neighbors(xy)
    near = embeddings[nn[:, :6]].mean(axis=1)
    mean = np.broadcast_to(embeddings.mean(axis=0), embeddings.shape)
    if kind == "ridge_context":
        far = embeddings[nn].mean(axis=1)
        return np.concatenate([embeddings, near, far, embeddings - mean, mean], axis=1)
    if kind == "mlp_context":
        return np.concatenate([embeddings, near, embeddings - near, mean], axis=1)
    raise ValueError(f"Unknown H&E design: {kind}")


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x, train):
        return cls.from_training(x[train])

    @classmethod
    def from_training(cls, x):
        mean = x.mean(axis=0, dtype=np.float64)
        std = x.std(axis=0, dtype=np.float64)
        return cls(mean.astype(np.float32), np.where(std > 1e-8, std, 1).astype(np.float32))

    def transform(self, x):
        return (x - self.mean) / self.std


@dataclass
class Predictor:
    kind: str
    scaler: Scaler | None
    output: object

    def predict(self, embeddings, xy):
        x = embeddings if self.scaler is None else self.scaler.transform(design(embeddings, xy, self.kind))
        return self.output(x)


def constant(y):
    mean = y.mean(axis=0, dtype=np.float64)
    return Predictor("spot", None, lambda x: np.broadcast_to(mean, (len(x), len(mean))))


class RidgeDesign:
    """Factor the standardized Gram matrix once for all penalties and responses."""
    def __init__(self, x, torch=None):
        self.torch = torch
        self.scaler = Scaler.from_training(x)
        self.x_dtype = x.dtype
        self.x = self._array(self.scaler.transform(x))
        self.dual = x.shape[1] > x.shape[0]
        gram = self.x @ self.x.T if self.dual else self.x.T @ self.x
        values, vectors = eigh(self._numpy(gram).T, overwrite_a=True, check_finite=False,
                               driver="evd")
        self.values, self.vectors = self._array(values), self._array(vectors)

    def _array(self, array):
        if self.torch is None:
            return np.asarray(array, dtype=np.float64)
        return self.torch.as_tensor(array, device="cuda", dtype=self.torch.float64)

    def _numpy(self, array):
        return array if self.torch is None else array.cpu().numpy()

    def path(self, y, alphas=ALPHAS):
        mean = y.mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = self._array(y - mean)
        rhs = centered if self.dual else self.x.T @ centered
        projected = self.vectors.T @ rhs
        dtype = np.result_type(self.x_dtype, y.dtype)
        for alpha in alphas:
            beta = self.vectors @ (projected / (self.values[:, None] + len(y) * alpha))
            if self.dual:
                beta = self.x.T @ beta
            yield alpha, self._numpy(beta).astype(dtype, copy=False), mean

    def predictors(self, y, chosen, widths, kind):
        answer = {}
        slices = np.split(np.arange(y.shape[1]), np.cumsum(widths)[:-1])
        for alpha, beta, mean in self.path(y, sorted(set(chosen))):
            for i, columns in enumerate(slices):
                if chosen[i] == alpha:
                    b, a = beta[:, columns].copy(), mean[columns].copy()
                    answer[i] = Predictor(kind, self.scaler, lambda x, b=b, a=a: x @ b + a)
        return answer


def import_cuda():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is required for SpotMLP and SpatialContextMLP")
    return torch


def mlp_train(torch, x, y, kind, seed, validation=None, epochs=MLP_EPOCHS):
    """Select epochs on validation patients, or fit a new network for fixed epochs."""
    nn = torch.nn
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Sequential(nn.Linear(x.shape[1], 512), nn.LayerNorm(512), nn.GELU())
            self.residual = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512), nn.GELU(), nn.Dropout(.15))
            self.head = nn.Linear(512, y.shape[1])

        def forward(self, z):
            h = self.project(z)
            return self.head(h + self.residual(h))

    scaler = Scaler.from_training(x)
    mean = y.mean(axis=0, dtype=np.float64).astype(np.float32)
    rms = max(float(np.sqrt(np.mean((y - mean) ** 2, dtype=np.float64))), 1e-8)
    x_train = torch.as_tensor(scaler.transform(x), device="cuda")
    y_train = torch.as_tensor((y - mean) / rms, device="cuda")
    net = Network().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    if validation is not None:
        v_x, v_y, v_groups = validation
        v_x = torch.as_tensor(scaler.transform(v_x), device="cuda")
        v_y = torch.as_tensor((v_y - mean) / rms, device="cuda")
        masks = [torch.as_tensor(v_groups == g, device="cuda") for g in np.unique(v_groups)]
    best_loss, best_epoch = np.inf, 0
    for epoch in range(1, epochs + 1):
        net.train()
        for batch in torch.randperm(len(y_train), device="cuda").split(BATCH):
            opt.zero_grad(set_to_none=True)
            (net(x_train[batch]) - y_train[batch]).square().mean().backward()
            opt.step()
        if validation is not None:
            net.eval()
            with torch.inference_mode():
                per_spot = (net(v_x) - v_y).square().nanmean(dim=1)
                loss = torch.stack([per_spot[mask].mean() for mask in masks]).mean().item()
            if loss < best_loss:
                best_loss, best_epoch = loss, epoch
            if epoch - best_epoch >= 8:
                break
    if validation is not None:
        if best_epoch == 0:
            raise FloatingPointError("No finite MLP validation epoch")
        return best_epoch
    net.eval()

    def output(features):
        with torch.inference_mode():
            z = torch.as_tensor(features, device="cuda")
            return torch.cat([net(batch) for batch in z.split(BATCH)]).cpu().numpy() * rms + mean

    return Predictor(kind, scaler, output)
