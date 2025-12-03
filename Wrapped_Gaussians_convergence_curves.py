# -*- coding: utf-8 -*-
"""
Convergence of Fréchet and log-extrinsic means on SPD matrices.

We draw tangent Gaussian samples around a diagonal SPD matrix Σ,
map them to the cone via the exponential, and compare:

- the affine-invariant Fréchet mean (geomstats),
- the log-extrinsic mean (det-factor + normalized extrinsic mean).

The implementation is vectorized and does not raise memory issues
for the dimensions and sample sizes used in the experiments.
"""

import numpy as np
from scipy.linalg import expm
from geomstats.geometry.spd_matrices import SPDMatrices
from geomstats.learning.frechet_mean import FrechetMean
import matplotlib.pyplot as plt
from joblib import Parallel, delayed


def one_repeat(worker_seed, Ncur, Sigma, Sigma_sqrt, dim, scale):
    """
    Run one Monte Carlo repetition for a fixed sample size Ncur.

    Parameters
    ----------
    worker_seed : int
        Seed for the RNG used in this repetition.
    Ncur : int
        Number of samples in this repetition.
    Sigma : (dim, dim) ndarray
        Base SPD matrix Σ around which we sample.
    Sigma_sqrt : (dim, dim) ndarray
        Matrix square root of Σ (Σ^{1/2}).
    dim : int
        Matrix dimension.
    scale : float
        Standard deviation of the Gaussian in the tangent space.

    Returns
    -------
    d_f : float
        Riemannian distance between Σ and the Fréchet mean.
    d_lext : float
        Riemannian distance between Σ and the log-extrinsic mean.
    """
    rng_cur = np.random.default_rng(worker_seed)

    # tangent Gaussian samples (symmetric matrices)
    iu = np.triu_indices(dim, k=1)
    X_tangent = np.zeros((Ncur, dim, dim))
    X_tangent[:, np.arange(dim), np.arange(dim)] = rng_cur.normal(
        0.0, scale, size=(Ncur, dim)
    )
    Z = rng_cur.normal(0.0, scale / np.sqrt(2), size=(Ncur, iu[0].size))
    X_tangent[:, iu[0], iu[1]] = Z
    X_tangent[:, iu[1], iu[0]] = Z

    # matrix exponentials in the tangent
    Y_exp = np.zeros((Ncur, dim, dim))
    for k in range(Ncur):
        Y_exp[k] = expm(X_tangent[k])

    # pushforward to the cone: Σ^{1/2} exp(X) Σ^{1/2}
    samples_spd = Sigma_sqrt[None, :, :] @ Y_exp @ Sigma_sqrt[None, :, :]

    space = SPDMatrices(dim)
    metric = space.metric

    # Fréchet mean (AIRM)
    fm = FrechetMean(space=space)
    fm.fit(samples_spd)
    M_f = fm.estimate_
    d_f = float(metric.dist(Sigma, M_f))

    # log-extrinsic mean (6-step construction)
    signs, logdets = np.linalg.slogdet(samples_spd)
    if not np.all(signs == 1):
        raise ValueError("Non-SPD sample encountered.")

    det_root = np.exp(logdets / dim)
    S_shapes = samples_spd / det_root[:, None, None]
    A = S_shapes.mean(axis=0)

    signA, logdetA = np.linalg.slogdet(A)
    if signA <= 0:
        raise ValueError("Mean shape not SPD.")

    A_hat = A / np.exp(logdetA / dim)
    mean_log_det = logdets.mean()
    M_logext = A_hat * np.exp(mean_log_det / dim)

    d_lext = float(metric.dist(Sigma, M_logext))

    return d_f, d_lext


if __name__ == "__main__":
    # base SPD matrix Σ (diagonal, spread spectrum)
    seed = 1
    rng = np.random.default_rng(seed)

    base_diag = np.logspace(np.log10(1), np.log10(10), 20)
    Sigma = np.diag(base_diag)
    Sigma_sqrt = np.diag(np.sqrt(base_diag))
    dim = Sigma.shape[0]

    scale = 1.0  # std-dev in the tangent (Frobenius)
    Ns = [2, 5, 10, 100, 1000, 10000]
    R = 10       # repetitions per N
    n_jobs = 10  # parallel workers

    dist_frechet = np.zeros((len(Ns), R))
    dist_logext = np.zeros((len(Ns), R))

    # Monte Carlo loop over N
    for iN, Ncur in enumerate(Ns):
        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(one_repeat)(
                seed + 1000 * iN + r,  # worker_seed
                Ncur,
                Sigma,
                Sigma_sqrt,
                dim,
                scale,
            )
            for r in range(R)
        )
        df, dext = map(np.asarray, zip(*results))
        dist_frechet[iN, :] = df
        dist_logext[iN, :] = dext

    # empirical means and stds
    mean_f, std_f = dist_frechet.mean(axis=1), dist_frechet.std(axis=1, ddof=1)
    mean_lext, std_lext = dist_logext.mean(axis=1), dist_logext.std(axis=1, ddof=1)

    # plot (log-log scale)
    plt.figure()
    plt.plot(Ns, mean_f, marker="o", label="Fréchet")
    plt.plot(Ns, mean_lext, marker="s", label="Log-extrinsic")

    plt.xlabel("Number of samples N")
    plt.xscale("log")
    plt.yscale("log")
    plt.ylabel("Average Riemannian distance to Σ")
    plt.title(f"{dim}×{dim} matrices")
    plt.legend()
    plt.grid(True)
    plt.show()
