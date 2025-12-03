import time

import numpy as np
import matplotlib.pyplot as plt
from geomstats.geometry.spd_matrices import SPDMatrices
from geomstats.learning.frechet_mean import FrechetMean
from joblib import Parallel, delayed
from scipy.linalg import sqrtm, expm
from scipy.spatial.distance import cdist
import pandas as pd
import RG_sampler_eig


"""
Synthetic SPD classification experiment.

We compare three simple nearest-centroid classifiers on synthetic
covariance matrices:

1. Log-Euclidean:
   - Map SPD matrices with the matrix logarithm.
   - Compute Euclidean (Frobenius) means in the log-domain.
   - Classify by nearest log-mean (Frobenius distance).

2. Affine-invariant Riemannian (AIRM):
   - Compute Riemannian Fréchet means with geomstats.
   - Use the affine-invariant Riemannian distance to the class means.

3. Log-extrinsic + JBLD:
   - Compute log-extrinsic means (det-factor + normalized extrinsic average).
   - Use the Jensen–Bregman log-det divergence (JBLD) to the class means.

Two implementations are provided (non-vectorized and vectorized).
To avoid memory issues in high dimensions, all results in
"Equivariant log-extrinsic statistics on symmetric cones"
(E. Chevallier, F. Nielsen, G. Trindade) are based on the
non-vectorized version.
"""


np.random.seed(0)


def spd_log(A):
    vals, vecs = np.linalg.eigh(A)
    vals = np.log(vals)
    return (vecs * vals) @ vecs.T


def create_diagonal(dim, val_min, val_max):
    """
    Generates a diagonal matrix of shape (dim, dim) where
    the first dim/2 diagonal entries are val_min and
    the last dim/2 diagonal entries are val_max.
    Assumes 'dim' is even.
    """
    half = dim / 2
    D = np.array(
        [val_min] * int(np.floor(half))
        + [val_max] * int(np.ceil(half))
    )
    return np.diag(D)


def greedy_furthest_point_sampling_unit_ball(
    n_dims: int,
    num_points: int,
    num_candidates_factor: int = 30,
    chunk_size: int = 2000,
):
    """
    Greedy furthest point sampling in the n-dimensional unit ball.
    """
    if num_points <= 0:
        return np.empty((0, n_dims))

    selected_points = np.zeros((num_points, n_dims))

    if num_points == 1:
        return selected_points

    num_candidates = max(1000, num_candidates_factor * n_dims)

    for i in range(1, num_points):
        best_candidate = None
        best_min_dist = -np.inf

        selected_subset = selected_points[:i]

        remaining = num_candidates
        while remaining > 0:
            this_chunk = min(chunk_size, remaining)
            remaining -= this_chunk

            gaussian_vecs = np.random.randn(this_chunk, n_dims)
            norms = np.linalg.norm(gaussian_vecs, axis=1, keepdims=True)
            safe_norms = np.where(norms == 0, 1e-9, norms)
            unit_vecs = gaussian_vecs / safe_norms
            radii = np.random.rand(this_chunk, 1) ** (1.0 / n_dims)
            candidates = unit_vecs * radii

            all_distances = cdist(candidates, selected_subset, metric="euclidean")
            min_dist_to_selected = np.min(all_distances, axis=1)

            idx = np.argmax(min_dist_to_selected)
            if min_dist_to_selected[idx] > best_min_dist:
                best_min_dist = min_dist_to_selected[idx]
                best_candidate = candidates[idx]

        selected_points[i] = best_candidate

    return selected_points


def generate_points_in_orthogonal_ball(Diagonal, n_points, eps=1e-10):
    """
    Generates points in a submanifold orthogonal to diagonal matrices.
    """
    dim = Diagonal.shape[0]
    dimension = int(np.floor(dim / 2)) * int(np.ceil(dim / 2))

    ball_points_far = greedy_furthest_point_sampling_unit_ball(dimension, n_points)

    X = np.zeros((n_points, dim, dim))
    for point_number in range(n_points):
        count = 0
        for i in range(int(np.floor(dim / 2))):
            for j in range(int(np.floor(dim / 2)), dim):
                Eij = np.zeros((dim, dim))
                Eij[i, j] = 1 / np.sqrt(2)
                Eij[j, i] = 1 / np.sqrt(2)
                X[point_number] += ball_points_far[point_number, count] * Eij
                count += 1

    M = np.matmul(
        np.matmul(sqrtm(Diagonal), expm(X)),
        sqrtm(Diagonal),
    )
    return M


# ============================================================
# Non-vectorized implementation
# ============================================================
def run_one_experiment(
    seed=0,
    M=None,
    k=10,
    dim=30,
    n_train=1000,
    n_test=1000,
):
    np.random.seed(seed)

    space = SPDMatrices(dim)

    # ------------------------------------------------------------
    # Classes generation
    # ------------------------------------------------------------
    if M is None:
        Diagonal = create_diagonal(dim, 1e-1, 1e2)
        M = generate_points_in_orthogonal_ball(Diagonal, k // 2, eps=1e-10)

    S_train = np.zeros((k, n_train, dim, dim))
    S_test = np.zeros((k, n_test, dim, dim))

    for class_number in range(0, k // 2):
        new_class = RG_sampler_eig.spd_RG_eig(M[class_number], n_train, 0.5)
        S_train[2 * class_number] = new_class
        S_train[2 * class_number + 1] = np.linalg.inv(new_class)

        new_class = RG_sampler_eig.spd_RG_eig(M[class_number], n_test, 0.5)
        S_test[2 * class_number] = new_class
        S_test[2 * class_number + 1] = np.linalg.inv(new_class)

    true_labels = np.zeros((k, n_test), dtype=int)
    for c in range(k):
        true_labels[c] = c

    results = {}

    # ------------------------------------------------------------
    # Log-Euclidean classifier (nearest centroid in log-domain)
    # ------------------------------------------------------------
    t0 = time.time()
    train_log_means = np.zeros((k, dim, dim))
    for c in range(k):
        logs = np.zeros((n_train, dim, dim))
        for i in range(n_train):
            logs[i] = spd_log(S_train[c, i])
        train_log_means[c] = logs.mean(axis=0)
    t_train_log = time.time() - t0

    t1 = time.time()
    predicted_log = -np.ones((k, n_test), dtype=int)
    for c in range(k):
        for i in range(n_test):
            X = spd_log(S_test[c, i])
            dists = np.zeros(k)
            for j in range(k):
                diff = X - train_log_means[j]
                dists[j] = np.linalg.norm(diff, ord="fro")
            predicted_log[c, i] = np.argmin(dists)
    t_test_log = time.time() - t1
    acc_log = np.mean(predicted_log == true_labels)

    results["acc_log"] = acc_log
    results["t_train_log"] = t_train_log
    results["t_test_log"] = t_test_log

    # ------------------------------------------------------------
    # Affine-invariant Riemannian classifier (AIRM)
    # ------------------------------------------------------------
    t0 = time.time()
    train_riem_means = np.zeros((k, dim, dim))
    for c in range(k):
        fm = FrechetMean(space=space)
        fm.fit(S_train[c])
        train_riem_means[c] = fm.estimate_
    t_train_riem = time.time() - t0

    # Precompute A^{-1/2} for all class means (whitening operators)
    t1 = time.time()
    evals_m, evecs_m = np.linalg.eigh(train_riem_means)
    inv_sqrt_vals = 1.0 / np.sqrt(evals_m)
    A_inv_sqrt = (evecs_m * inv_sqrt_vals[:, None, :]) @ np.swapaxes(
        evecs_m, -1, -2
    )

    predicted_riem = -np.ones((k, n_test), dtype=int)
    for c in range(k):
        for i in range(n_test):
            X = S_test[c, i]
            dists = np.zeros(k)
            for j in range(k):
                Ais = A_inv_sqrt[j]
                # AIRM distance: || log( A^{-1/2} X A^{-1/2} ) ||_F
                Z = Ais @ X @ Ais.T
                eigvals = np.linalg.eigvalsh(Z)
                logs = np.log(eigvals)
                dists[j] = np.sqrt(np.sum(logs**2))
            predicted_riem[c, i] = np.argmin(dists)
    t_test_riem = time.time() - t1
    acc_riem = np.mean(predicted_riem == true_labels)

    results["acc_riem"] = acc_riem
    results["t_train_riem"] = t_train_riem
    results["t_test_riem"] = t_test_riem

    # ------------------------------------------------------------
    # Log-extrinsic mean + Jensen–Bregman log-det divergence
    # ------------------------------------------------------------
    t0 = time.time()
    train_logext_means = np.zeros((k, dim, dim))
    train_logext_means_det = np.zeros(k)
    for c in range(k):
        dets = np.zeros(n_train)
        for i in range(n_train):
            dets[i] = np.linalg.det(S_train[c, i])

        # Scalar (determinant) part: geometric mean of determinants
        alpha = np.sum(np.log(dets)) / (n_train * dim)
        scalar_part = np.exp(alpha)

        # Extrinsic part with normalized determinant
        extr_sum = np.zeros((dim, dim))
        for i in range(n_train):
            extr_sum += S_train[c, i] / (dets[i] ** (1.0 / dim))

        extr_det = np.linalg.det(extr_sum) ** (1.0 / dim)
        logext_mean = scalar_part * (extr_sum / extr_det)

        train_logext_means[c] = logext_mean
        train_logext_means_det[c] = np.linalg.det(logext_mean)
    t_train_logext = time.time() - t0

    # Nearest-centroid classification using JBLD
    t1 = time.time()
    predicted_logext = -np.ones((k, n_test), dtype=int)
    for c in range(k):
        for i in range(n_test):
            X = S_test[c, i]
            detX = np.linalg.det(X)
            dists = np.zeros(k)
            for j in range(k):
                Y = train_logext_means[j]
                M_ = 0.5 * (X + Y)
                # JBLD(X, Y) = log det((X+Y)/2) - 0.5 (log det X + log det Y)
                dists[j] = np.log(np.linalg.det(M_)) - 0.5 * (
                    np.log(detX) + np.log(train_logext_means_det[j])
                )
            predicted_logext[c, i] = np.argmin(dists)
    t_test_logext = time.time() - t1
    acc_logext = np.mean(predicted_logext == true_labels)

    results["acc_logext"] = acc_logext
    results["t_train_logext"] = t_train_logext
    results["t_test_logext"] = t_test_logext

    return results

# ============================================================
# vectorized implementation of run_one_experiment
# ============================================================

def run_one_experiment_vec(
    seed=0,
    M=None,
    k=10,
    dim=30,
    n_train=1000,
    n_test=1000,
):
    np.random.seed(seed)

    space = SPDMatrices(dim)

    # classes generation
    if M is None:
        Diagonal = create_diagonal(dim, 1e-1, 1e2)
        M = generate_points_in_orthogonal_ball(Diagonal, k // 2, eps=1e-10)

    S_train = np.zeros((k, n_train, dim, dim))
    S_test = np.zeros((k, n_test, dim, dim))

    for class_number in range(0, k // 2):
        new_class = RG_sampler_eig.spd_RG_eig(M[class_number], n_train, 0.5)
        S_train[2 * class_number] = new_class
        S_train[2 * class_number + 1] = np.linalg.inv(new_class)

        new_class = RG_sampler_eig.spd_RG_eig(M[class_number], n_test, 0.5)
        S_test[2 * class_number] = new_class
        S_test[2 * class_number + 1] = np.linalg.inv(new_class)

    true_labels = np.zeros((k, n_test), dtype=int)
    for c in range(k):
        true_labels[c] = c

    results = {}

    # ------------------------------------------------------------
    # Log-Euclidean classifier (vectorized)
    # ------------------------------------------------------------
    t0 = time.time()

    eigvals_train, eigvecs_train = np.linalg.eigh(S_train)         # (k, n_train, d), (k, n_train, d, d)
    log_eigvals_train = np.log(eigvals_train)
    logs_train = eigvecs_train * log_eigvals_train[..., None, :]   # (k, n_train, d, d)
    logs_train = logs_train @ np.swapaxes(eigvecs_train, -1, -2)   # (k, n_train, d, d)
    train_log_means = logs_train.mean(axis=1)                      # (k, d, d)

    t_train_log = time.time() - t0

    t1 = time.time()

    eigvals_test, eigvecs_test = np.linalg.eigh(S_test)            # (k, n_test, d), (k, n_test, d, d)
    log_eigvals_test = np.log(eigvals_test)
    logs_test = eigvecs_test * log_eigvals_test[..., None, :]
    logs_test = logs_test @ np.swapaxes(eigvecs_test, -1, -2)      # (k, n_test, d, d)

    means_expanded = train_log_means[None, None, :, :, :]          # (1, 1, k, d, d)
    logs_test_expanded = logs_test[:, :, None, :, :]               # (k, n_test, 1, d, d)
    diff = logs_test_expanded - means_expanded                     # (k, n_test, k, d, d)
    dists = np.linalg.norm(diff, ord="fro", axis=(-2, -1))         # (k, n_test, k)

    predicted_log = np.argmin(dists, axis=2)                       # (k, n_test)
    t_test_log = time.time() - t1
    acc_log = np.mean(predicted_log == true_labels)

    results["acc_log"] = acc_log
    results["t_train_log"] = t_train_log
    results["t_test_log"] = t_test_log

    # ------------------------------------------------------------
    # Affine-invariant Riemannian classifier (vectorized distances)
    # ------------------------------------------------------------
    t0 = time.time()
    train_riem_means = np.zeros((k, dim, dim))
    for c in range(k):
        fm = FrechetMean(space=space)
        fm.fit(S_train[c])
        train_riem_means[c] = fm.estimate_
    t_train_riem = time.time() - t0

    t1 = time.time()

    evals_m, evecs_m = np.linalg.eigh(train_riem_means)            # (k, d), (k, d, d)
    inv_sqrt_vals = 1.0 / np.sqrt(evals_m)
    A_inv_sqrt = (evecs_m * inv_sqrt_vals[:, None, :]) @ np.swapaxes(
        evecs_m, -1, -2
    )                                                               # (k, d, d)

    X = S_test[:, :, None, :, :]                                   # (k, n_test, 1, d, d)
    Ais = A_inv_sqrt[None, None, :, :, :]                          # (1, 1, k, d, d)

    tmp = np.einsum("...ab,...bc->...ac", Ais, X)                  # (k, n_test, k, d, d)
    AisT = np.swapaxes(Ais, -1, -2)
    Y = np.einsum("...ab,...bc->...ac", tmp, AisT)                 # (k, n_test, k, d, d)

    eigvals = np.linalg.eigvalsh(Y)                                # (k, n_test, k, d)
    log_eigvals = np.log(eigvals)
    dists = np.sqrt(np.sum(log_eigvals**2, axis=-1))               # (k, n_test, k)

    predicted_riem = np.argmin(dists, axis=2)                      # (k, n_test)
    t_test_riem = time.time() - t1
    acc_riem = np.mean(predicted_riem == true_labels)

    results["acc_riem"] = acc_riem
    results["t_train_riem"] = t_train_riem
    results["t_test_riem"] = t_test_riem

    # ------------------------------------------------------------
    # Log-extrinsic mean + JBLD (vectorized)
    # ------------------------------------------------------------
    t0 = time.time()
    train_logext_means = np.zeros((k, dim, dim))
    train_logext_means_logdet = np.zeros(k)

    for c in range(k):
        Xc = S_train[c]                                            # (n_train, d, d)
        sign_c, logdet_c = np.linalg.slogdet(Xc)                   # (n_train,)
        alpha = np.sum(logdet_c) / (n_train * dim)
        scalar_part = np.exp(alpha)

        scale = np.exp(logdet_c / dim)                             # (n_train,)
        Xc_det1 = Xc / scale[:, None, None]                        # (n_train, d, d)
        extr_sum = Xc_det1.sum(axis=0)                             # (d, d)

        sign_extr, logdet_extr = np.linalg.slogdet(extr_sum)
        extr_det_1_over_d = np.exp(logdet_extr / dim)
        logext_mean = scalar_part * (extr_sum / extr_det_1_over_d)

        train_logext_means[c] = logext_mean
        sign_center, logdet_center = np.linalg.slogdet(logext_mean)
        train_logext_means_logdet[c] = logdet_center

    t_train_logext = time.time() - t0

    t1 = time.time()

    S_test_exp = S_test[:, :, None, :, :]                          # (k, n_test, 1, d, d)
    means_exp = train_logext_means[None, None, :, :, :]            # (1, 1, k, d, d)
    M_ = 0.5 * (S_test_exp + means_exp)                            # (k, n_test, k, d, d)

    sign_M, logdet_M = np.linalg.slogdet(M_)                       # (k, n_test, k)
    sign_X, logdet_X = np.linalg.slogdet(S_test)                   # (k, n_test)
    logdet_Y = train_logext_means_logdet                           # (k,)

    logdet_X_exp = logdet_X[:, :, None]                            # (k, n_test, 1)
    logdet_Y_exp = logdet_Y[None, None, :]                         # (1, 1, k)

    dists = logdet_M - 0.5 * (logdet_X_exp + logdet_Y_exp)         # (k, n_test, k)

    predicted_logext = np.argmin(dists, axis=2)                    # (k, n_test)
    t_test_logext = time.time() - t1
    acc_logext = np.mean(predicted_logext == true_labels)

    results["acc_logext"] = acc_logext
    results["t_train_logext"] = t_train_logext
    results["t_test_logext"] = t_test_logext

    return results


# ============================================================
# SWEEP OVER DIMENSIONS
# ============================================================

dim_list = [3, 10, 20]#, 30, 40, 50]

N_repeat = 10
n_jobs = 10

acc_means = {}
acc_stds = {}
ttrain_means = {}
ttrain_stds = {}
ttest_means = {}
ttest_stds = {}

for d in dim_list:
    print(f"\n=== running for dim = {d} ===")

    seeds = [100 + r for r in range(N_repeat)]

    df = pd.DataFrame(
        Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
            delayed(run_one_experiment)(
                seed=s,
                k=10,
                dim=d,
            )
            for s in seeds
        )
    )

    cols = [
        ("Log-Euclidean", "acc_log", "t_train_log", "t_test_log"),
        ("Riemannian", "acc_riem", "t_train_riem", "t_test_riem"),
        ("Log-ext + JBLD", "acc_logext", "t_train_logext", "t_test_logext"),
    ]

    means = df.mean(numeric_only=True)
    stds = df.std(numeric_only=True)

    for name, acc, ttr, tte in cols:
        acc_means.setdefault(name, []).append(means[acc])
        acc_stds.setdefault(name, []).append(stds[acc])

        ttrain_means.setdefault(name, []).append(means[ttr])
        ttrain_stds.setdefault(name, []).append(stds[ttr])

        ttest_means.setdefault(name, []).append(means[tte])
        ttest_stds.setdefault(name, []).append(stds[tte])

    print(r"\begin{tabular}{lrrr}")
    print(r"\toprule")
    print(r"Method & Accuracy & Train time (s) & Test time (s) \\")
    print(r"\midrule")
    for name, acc, ttr, tte in cols:
        acc_str = f"{means[acc]:.4f} $\\pm$ {stds[acc]:.4f}"
        ttr_str = f"{means[ttr]:.4f} $\\pm$ {stds[ttr]:.4f}"
        tte_str = f"{means[tte]:.4f} $\\pm$ {stds[tte]:.4f}"
        print(f"{name} & {acc_str} & {ttr_str} & {tte_str} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")

methods = list(acc_means.keys())

plt.figure()
for name in methods:
    y = np.array(acc_means[name])
    ys = np.array(acc_stds[name])
    plt.errorbar(
        dim_list,
        y,
        yerr=ys,
        marker="o",
        markersize=4,
        linewidth=1,
        elinewidth=1.2,
        capsize=4,
        label=name,
    )
plt.xlabel("dimension")
plt.ylabel("accuracy")
plt.ylim((0, 1))
plt.title("Accuracy vs dimension")
plt.legend()
plt.grid(True)

plt.figure()
for name in methods:
    y = np.array(ttrain_means[name])
    ys = np.array(ttrain_stds[name])
    plt.errorbar(
        dim_list,
        y,
        yerr=ys,
        marker="o",
        markersize=4,
        linewidth=1,
        elinewidth=1.2,
        capsize=4,
        label=name,
    )
plt.xlabel("dimension")
plt.ylabel("train time (s)")
plt.ylim((0, 36))
plt.title("Train time vs dimension")
plt.legend()
plt.grid(True)

plt.figure()
for name in methods:
    y = np.array(ttest_means[name])
    ys = np.array(ttest_stds[name])
    plt.errorbar(
        dim_list,
        y,
        yerr=ys,
        marker="o",
        markersize=4,
        linewidth=1,
        elinewidth=1.2,
        capsize=4,
        label=name,
    )
plt.xlabel("dimension")
plt.ylabel("test time (s)")
plt.ylim((0, 9))
plt.title("Test time vs dimension")
plt.legend()
plt.grid(True)

plt.figure()
for name in methods:
    y_train = np.array(ttrain_means[name])
    y_test = np.array(ttest_means[name])
    y = y_train + y_test

    ys_train = np.array(ttrain_stds[name])
    ys_test = np.array(ttest_stds[name])
    ys = np.sqrt(ys_train**2 + ys_test**2)

    plt.errorbar(
        dim_list,
        y,
        yerr=ys,
        marker="o",
        markersize=4,
        linewidth=1,
        elinewidth=1.2,
        capsize=4,
        label=name,
    )

plt.xlabel("dimension")
plt.ylabel("total time (s)")
plt.title("Total time (train + test) vs dimension")
plt.legend()
plt.grid(True)

plt.show()
