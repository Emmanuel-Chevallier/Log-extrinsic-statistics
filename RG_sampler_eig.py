# -*- coding: utf-8 -*-
"""
Created on Wed Nov  5 10:58:50 2025

@author: emman
"""


import numpy as np
from scipy.linalg import sqrtm


def spd_RG_eig(base, N, sigma):
    """
    Sample SPD matrices following a Riemannian Gaussian using
    a Metropolis–Hastings scheme on the eigenvalues.

    Parameters
    ----------
    base : (dim, dim) ndarray
        SPD base matrix around which we sample.
    N : int
        Number of SPD samples to generate.
    sigma : float
        Global scale parameter controlling the spread of the eigenvalues.

    Returns
    -------
    samples : (N, dim, dim) ndarray
        Array of SPD matrices sampled around `base`.
    """

    # Matrix dimension
    dim = base.shape[0]

    # Spread of the Gaussian
    scale = sigma

    # Proposal step size in the eigenvalue space (smaller than `scale`)
    set_scale = scale / 10

    # Number of burn-in iterations before collecting samples
    burn_in = 10000

    # Thinning factor: keep 1 sample every `thin` iterations after burn-in
    thin = 100

    # Square root of the base SPD matrix: base = base_sqrt @ base_sqrt
    base_sqrt = sqrtm(base)

    # Indices for the strictly upper triangular part (i < j)
    # used in the pairwise eigenvalue interaction term
    iu = np.triu_indices(dim, 1)

    # Initial eigenvalue vector (normal around 0)
    r = np.random.normal(0.0, scale, size=dim)

    # Log-density on eigenvalues r (target distribution for MCMC)
    def _logp(v):
        # Pairwise differences of eigenvalues v_i - v_j
        D = v[:, None] - v[None, :]
        g = 0.5 * np.abs(D[iu])
        # Gaussian prior term on eigenvalues + interaction via sinh
        return -0.5 * np.dot(v, v) / (scale * scale) + np.sum(np.log(np.sinh(g)))

    # Current log-density value at initial r
    logp_r = _logp(r)

    # Counter for accepted proposals
    acc = 0

    # List to store eigenvalue samples after burn-in + thinning
    samples_eig = []

    # Total number of MCMC iterations (burn-in + kept samples with thinning)
    T = burn_in + N * thin

    # Metropolis–Hastings loop in eigenvalue space
    for t in range(T):
        # Random-walk Gaussian proposal in eigenvalue space
        r_prop = r + set_scale * np.random.normal(size=dim)

        # Log-density at the proposed eigenvalues
        logp_prop = _logp(r_prop)

        # Metropolis acceptance test
        if np.log(np.random.random()) < (logp_prop - logp_r):
            r, logp_r = r_prop, logp_prop
            acc += 1

        # After burn-in, keep 1 sample every `thin` iterations
        if t >= burn_in and ((t - burn_in) % thin == 0):
            samples_eig.append(r.copy())

    # Stack eigenvalue samples into an array of shape (N, dim)
    samples_eig = np.stack(samples_eig, axis=0)

    # For each eigenvalue vector r:
    #   1) sample a random orthogonal matrix U (Haar on O(dim))
    #   2) form SPD matrix U diag(exp(r)) U^T
    #   3) conjugate by base_sqrt to recenter around `base`
    samples = []
    for k in range(N):
        # Random matrix -> QR -> orthogonal factor Q
        A = np.random.normal(size=(dim, dim))
        Q, R = np.linalg.qr(A)

        # Random sign flips on columns to get full Haar measure on O(dim)
        S = np.diag(np.random.choice([-1, 1], dim))
        U = Q @ S

        # Diagonal matrix of eigenvalues exp(r)
        D = np.diag(np.exp(samples_eig[k]))

        # SPD matrix with eigenvalues exp(r) and eigenvectors U
        UDU = U @ D @ U.T

        # Recenter around `base`: base_sqrt * UDU * base_sqrt
        samples.append(base_sqrt @ UDU @ base_sqrt)

    # Stack SPD samples into an array of shape (N, dim, dim)
    samples = np.stack(samples, axis=0)

    # Report Metropolis acceptance rate
    print("acceptance rate:", acc / T)
    # print("samples shape:", samples.shape)

    return samples

