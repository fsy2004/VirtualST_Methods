"""Patient-tuned Ridge controls, one-row-per-slide baselines, and H&E depth."""
from dataclasses import dataclass

import numpy as np

from virtualst.baselines.models import RidgeDesign, neighbors

ALPHAS = (.1, 1., 10., 100., 1e3, 1e4, 1e5)
KINDS = ("spot", "spatial", "slide", "depth_spatial", "depth_slide")


def relative(x):
    return x - x.mean(axis=0)


def context(embeddings, xy):
    nn = neighbors(xy, 18)
    h = relative(embeddings)
    return np.concatenate((h, relative(h[nn[:, :6]].mean(axis=1)),
                           relative(h[nn].mean(axis=1))), axis=1) if nn.shape[1] else np.tile(h, 3)


def design(embeddings, xy, kind):
    if kind == "spot":
        return embeddings
    if kind == "spatial":
        return context(embeddings, xy)
    if kind == "depth_spatial":
        return relative(embeddings)
    mean = embeddings.mean(axis=0, keepdims=True)
    if kind == "depth_slide":
        return mean
    if kind == "slide":
        return np.concatenate((mean, embeddings.std(axis=0, keepdims=True)), axis=1)
    raise ValueError(f"Unknown Ridge design {kind}")


@dataclass
class LinearHead:
    kind: str
    coef: np.ndarray
    bias: np.ndarray

    def predict(self, embeddings, xy):
        return design(embeddings, xy, self.kind) @ self.coef + self.bias


@dataclass
class DecoupledRidge:
    slide: LinearHead
    spatial: LinearHead

    def predict(self, embeddings, xy):
        return self.slide.predict(embeddings, xy) + self.spatial.predict(embeddings, xy)


class SlideRidge:
    """Weighted standardized Ridge with one row per slide and an unpenalized intercept."""
    def __init__(self, x, patients, torch):
        _, inverse, counts = np.unique(patients, return_inverse=True, return_counts=True)
        weight = 1 / counts[inverse]
        weight /= weight.sum()
        self.weight = weight
        self.mean = weight @ x
        scale = np.sqrt(weight @ (x - self.mean) ** 2)
        self.scale = np.where(scale > 1e-8, scale, 1)
        z = (x - self.mean) / self.scale * np.sqrt(weight[:, None])
        # Thin SVD retains the exact weighted objective with a small number of rows.
        tensor = torch.as_tensor(z, device="cuda", dtype=torch.float64)
        self.u, self.s, self.vt = torch.linalg.svd(tensor, full_matrices=False)
        self.torch = torch

    def path(self, y, alphas):
        mean = self.weight @ y
        weighted = (y - mean) * np.sqrt(self.weight[:, None])
        projected = self.u.T @ self.torch.as_tensor(weighted, device="cuda")
        for alpha in alphas:
            coef = self.vt.T @ (projected * (self.s / (self.s.square() + alpha))[:, None])
            coef = (coef.cpu().numpy() / self.scale[:, None]).astype(np.float32)
            yield alpha, coef, (mean - self.mean @ coef).astype(np.float32)


class RidgeControls:
    def __init__(self, slides, torch):
        self.patients = np.array([s.patient for s in slides])
        self.spots = np.array([len(s.library) for s in slides])
        self.torch = torch
        self.features = {k: [] for k in KINDS}
        for s in slides:
            for kind in KINDS:
                if kind.endswith("slide"):
                    x = design(s.embeddings, s.xy, kind)
                elif kind == "depth_spatial":
                    x = self.features["spatial"][-1][:, :s.embeddings.shape[1]]
                else:
                    x = s.paired_rows(design(s.embeddings, s.xy, kind))
                self.features[kind].append(x)
        self.depth = [np.log1p(s.library.astype(np.float32))[:, None] for s in slides]

    def responses(self, kind, idx, expression):
        depth = kind.startswith("depth")
        blocks = [self.depth[i] if depth else expression[i] for i in idx]
        if kind.endswith("slide"):
            return np.stack([y.mean(axis=0) for y in blocks])
        if kind.endswith("spatial"):
            return np.concatenate([relative(y) for y in blocks])
        return np.concatenate(blocks)

    def path(self, kind, idx, y, alphas):
        x = np.concatenate([self.features[kind][i] for i in idx])
        if kind.endswith("slide"):
            yield from SlideRidge(x, self.patients[idx], self.torch).path(y, alphas)
            return
        fit = RidgeDesign(x, self.torch)
        for alpha, beta, mean in fit.path(y, alphas):
            coef = beta / fit.scaler.std[:, None]
            # Spatial heads implement contrast on H&E-relative features with no offset.
            bias = mean - fit.scaler.mean @ coef if kind == "spot" else np.zeros_like(mean)
            yield alpha, coef, bias

    def tune(self, splits, task_count):
        """Inner patient-macro component MSE, with one vote per patient."""
        torch = self.torch
        score = {k: np.zeros((len(ALPHAS), 1 if k.startswith("depth") else task_count))
                 for k in KINDS}
        for train, val, y, v in splits:
            for kind in KINDS:
                ytr = self.responses(kind, train, y)
                yval = self.responses(kind, val, v)
                x = torch.as_tensor(np.concatenate([self.features[kind][i] for i in val]),
                                    device="cuda")
                truth = torch.as_tensor(yval, device="cuda")
                groups = self.patients[val]
                if not kind.endswith("slide"):
                    groups = np.repeat(groups, self.spots[val])
                masks = [torch.as_tensor(groups == g, device="cuda") for g in np.unique(groups)]
                for a, (_, coef, bias) in enumerate(self.path(kind, train, ytr, ALPHAS)):
                    err = (x @ torch.as_tensor(coef, device="cuda") +
                           torch.as_tensor(bias, device="cuda") - truth).square()
                    tasks = score[kind].shape[1]
                    errors = torch.stack([torch.nanmean(err[m].reshape(-1, tasks, err.shape[1] // tasks),
                                                        dim=(0, 2)) for m in masks])
                    score[kind][a] += errors.nansum(dim=0).cpu().numpy()
        return {k: [ALPHAS[a] for a in np.argmin(values, axis=0)] for k, values in score.items()}

    def fit(self, kind, idx, expression, choices):
        y = self.responses(kind, idx, expression)
        coef = None
        for alpha, beta, offset in self.path(kind, idx, y, sorted(set(choices))):
            if coef is None:
                coef, bias = np.empty_like(beta), np.empty_like(offset)
            columns = np.repeat(np.asarray(choices) == alpha, len(offset) // len(choices))
            coef[:, columns], bias[columns] = beta[:, columns], offset[columns]
        return LinearHead(kind, coef, bias)
