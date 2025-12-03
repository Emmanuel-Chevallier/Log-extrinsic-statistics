# -*- coding: utf-8 -*-
"""
Log-extrinsic mean of SPD matrices.

Given a collection (X_i) of SPD matrices, the log-extrinsic mean is defined by:
1) Separate each X_i into a scalar (determinant) part and a "shape" part
   with unit determinant.
2) Average the shapes extrinsically in the ambient Euclidean space.
3) Renormalize this average to have unit determinant.
4) Combine back with the geometric mean of the determinants.

This function assumes that all input matrices are symmetric positive definite
(SPD). If det(X_i) <= 0 for any i, a ValueError is raised.
"""

import numpy as np
from numpy.linalg import slogdet  # log-determinant


def log_extrinsic_mean_spd(X):
    """
    Compute the log-extrinsic mean of a set of SPD matrices.

    Parameters
    ----------
    X : ndarray, shape (N, d, d)
        Array of N SPD matrices of size d×d.

    Returns
    -------
    M_logext : ndarray, shape (d, d)
        Log-extrinsic mean of the input matrices.

    Raises
    ------
    ValueError
        If any matrix has non-positive determinant or if the
        intermediate "shape mean" is not SPD.
    """
    if X.ndim != 3 or X.shape[1] != X.shape[2]:
        raise ValueError("X must have shape (N, d, d).")

    N, d, _ = X.shape

    # Step 1: determinants of all matrices
    dets = np.zeros(N)
    for i in range(N):
        dets[i] = np.linalg.det(X[i])
        if dets[i] <= 0:
            raise ValueError(f"Matrix {i} is not SPD (det <= 0).")

    # Step 2: geometric mean of determinants (scalar part)
    # alpha = (1 / (N * d)) * sum log det(X_i)
    alpha = 0.0
    for i in range(N):
        alpha += np.log(dets[i])
    alpha /= (N * d)
    scalar_part = np.exp(alpha)

    # Step 3: extrinsic average of determinant-normalized "shapes"
    extr_sum = np.zeros((d, d))
    one_over_d = 1.0 / d
    for i in range(N):
        # shape with det 1: X_i / det(X_i)^(1/d)
        scale_i = dets[i] ** one_over_d
        extr_sum += X[i] / scale_i

    # Step 4: renormalize the shape mean to have det 1
    extr_det = np.linalg.det(extr_sum)
    if extr_det <= 0:
        raise ValueError("Extrinsic shape mean is not SPD (det <= 0).")

    extr_det_1_over_d = extr_det ** one_over_d
    A_hat = extr_sum / extr_det_1_over_d

    # Step 5: combine shape A_hat with scalar part from determinants
    M_logext = scalar_part * A_hat

    return M_logext


def log_extrinsic_mean_spd_vec(X):
    """
    Vectorized log-extrinsic mean of SPD matrices.

    Parameters
    ----------
    X : ndarray, shape (N, d, d)
        Array of N SPD matrices of size d×d.

    Returns
    -------
    M_logext : ndarray, shape (d, d)
        Log-extrinsic mean of the input matrices.

    Raises
    ------
    ValueError
        If any matrix has non-positive determinant or if the
        intermediate "shape mean" is not SPD.
    """
    if X.ndim != 3 or X.shape[1] != X.shape[2]:
        raise ValueError("X must have shape (N, d, d).")

    N, d, _ = X.shape

    # Step 1: log-determinants of all matrices (vectorized)
    signs, logdets = slogdet(X)  # signs, logdets shape: (N,)
    if not np.all(signs == 1):
        raise ValueError("At least one matrix is not SPD (sign(det) <= 0).")

    # Step 2: geometric mean of determinants (scalar part)
    # alpha = (1 / (N*d)) * sum_i log det(X_i)
    alpha = logdets.mean() / d
    scalar_part = np.exp(alpha)

    # Step 3: extrinsic average of determinant-normalized "shapes"
    # det(X_i)^(1/d) = exp(logdet_i / d)
    det_root = np.exp(logdets / d)           # shape (N,)
    X_det1 = X / det_root[:, None, None]     # broadcast division, shape (N, d, d)

    extr_sum = X_det1.mean(axis=0)           # shape (d, d)

    # Step 4: renormalize the shape mean to have det 1
    _, logdet_extr = slogdet(extr_sum)

    extr_det_1_over_d = np.exp(logdet_extr / d)
    A_hat = extr_sum / extr_det_1_over_d

    # Step 5: combine shape A_hat with scalar part from determinants
    M_logext = scalar_part * A_hat

    return M_logext
