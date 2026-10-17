"""Independent tiny dense-loop reference; execute only after METHOD writer STOP.

No fitting, optimizer or biological data. The root will attach the stopped
package API after its completion receipt. Values compare differences of the
parameter-dependent score, so additive count-only constants are immaterial.
"""
import numpy as np


def fixture():
    return dict(
        A=np.array([[1., .5, 0., 0.], [0., .2, 1., 0.],
                    [0., 0., 0., 2.], [.3, 0., .1, .5], [.4, .6, 0., 0.]]),
        V=np.array([[1.3, .4], [.2, 1.7], [.8, .5], [1.1, .9]]),
        B=np.array([[.6, .3, .1], [.15, .25, .6]]),
        Y=np.array([[0., 3., 0.], [2., 0., 1.], [0., 0., 0.],
                    [1., 4., 0.], [9., 9., 9.]]),
        M=np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1],
                    [0, 1, 1], [0, 0, 0]], dtype=bool),
        omega=np.array([1., .5, 2., .7, 3.]), kappa=2.)


def reference(A, V, B, Y, M, omega, kappa):
    n, j, k, g = len(A), len(V), V.shape[1], B.shape[1]
    mu = np.zeros((n, g))
    S = np.zeros((n, k))
    for i in range(n):
        for atom in range(j):
            for profile in range(k):
                S[i, profile] += A[i, atom] * V[atom, profile]
                for gene in range(g):
                    mu[i, gene] += A[i, atom] * V[atom, profile] * B[profile, gene]
    C, T, D = np.zeros((k, g)), np.zeros((j, k)), np.zeros((k, g))
    ehat, gmu, score = np.zeros(n), np.zeros_like(mu), 0.
    for i in range(n):
        count = sum(Y[i, gene] for gene in range(g) if M[i, gene])
        exposure = sum(mu[i, gene] for gene in range(g) if M[i, gene])
        ehat[i] = (kappa + count) / (kappa + exposure)
        if not M[i].any():
            continue
        score += omega[i] * (kappa + count) * np.log(kappa + exposure)
        for gene in range(g):
            if not M[i, gene]:
                continue
            score -= omega[i] * Y[i, gene] * np.log(mu[i, gene])
            gmu[i, gene] = omega[i] * (ehat[i] - Y[i, gene] / mu[i, gene])
            for profile in range(k):
                D[profile, gene] += omega[i] * ehat[i] * S[i, profile]
                for atom in range(j):
                    value = (omega[i] * Y[i, gene] * A[i, atom]
                             * V[atom, profile] * B[profile, gene] / mu[i, gene])
                    C[profile, gene] += value
                    T[atom, profile] += value
    gV, E = np.zeros_like(V), np.zeros_like(V)
    for atom in range(j):
        for profile in range(k):
            for i in range(n):
                for gene in range(g):
                    gV[atom, profile] += A[i, atom] * gmu[i, gene] * B[profile, gene]
                    if M[i, gene]:
                        E[atom, profile] += (A[i, atom] * omega[i] * ehat[i]
                                            * B[profile, gene])
    return dict(mu=mu, C=C, T=T, D=D, ehat=ehat, score=score,
                grad_V=gV, frozen_Q_grad_V=T / V - E)
