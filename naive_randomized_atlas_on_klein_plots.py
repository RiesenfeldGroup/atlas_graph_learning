"""Reproduce the graphics from naive_randomized_atlas_on_klein.ipynb.

Run from the directory containing this file so that the local module imports
and relative data paths resolve. Nothing is written to disk.
"""

import os
import sys

from kmedoids import fasterpam
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from tqdm import tqdm

# Make sure local modules are importable regardless of current working dir.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from yao_utils_otra import find_closest_theta_phi_brute  # noqa: E402

# Seed for the k-medoids partition that defines the charts. Fixed so the atlas,
# and therefore every figure derived from it, is reproducible.
RANDOM_STATE = 42


def main():
    data_dir = os.path.join(_HERE, "data", "klein")
    X = np.load(os.path.join(data_dir, "klein_uniform_10000.npy"))
    n_pts, d = X.shape

    # ---- Figure 1: histogram of log pairwise distances ----
    dist_mat_raw = euclidean_distances(X, X)
    triu_inds = np.triu_indices(n_pts, 1)
    dist_mat_flat = dist_mat_raw[triu_inds]

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot()
    ax.hist(np.log(dist_mat_flat), bins=100)
    plt.show()

    # ---- Geodesic distance matrix on a kNN graph ----
    dist_mat_cache = os.path.join(_HERE, "dist_mat_experimental.npy")
    try:
        dist_mat = np.load(dist_mat_cache)
    except FileNotFoundError:
        n_neigh = 10
        G = nx.Graph()
        for j in tqdm(range(n_pts), desc="kNN graph"):
            X_j = X[j, :].reshape(1, d)
            G.add_node(j)
            dist_vec = euclidean_distances(X_j, X)[0, :]
            inds_otra = list(range(n_pts))
            inds_otra.sort(key=lambda x: dist_vec[x])
            for k in inds_otra[1:(n_neigh + 1)]:
                G.add_edge(j, k, weight=dist_vec[k])

        dist_mat = np.zeros((n_pts, n_pts))
        for j in tqdm(range(n_pts), desc="Dijkstra"):
            dist_dict, _ = nx.single_source_dijkstra(G, j, weight="weight")
            for k in range(j + 1, n_pts):
                dist_mat[j, k] = dist_dict[k]
                dist_mat[k, j] = dist_dict[k]

    # ---- Ground-truth Klein bottle coordinates per point ----
    theta_cache = os.path.join(_HERE, "thetas_experimental.npy")
    phi_cache = os.path.join(_HERE, "phis_experimental.npy")
    try:
        theta_list = np.load(theta_cache)
        phi_list = np.load(phi_cache)
    except FileNotFoundError:
        theta_list = []
        phi_list = []
        for j in tqdm(range(n_pts), desc="theta/phi"):
            theta, phi = find_closest_theta_phi_brute(X[j, :])
            theta_list.append(theta)
            phi_list.append(phi)

    # ---- Figure 2: k-medoids mosaic on the (theta, phi) chart ----
    max_iter = int(1e8)
    k = 64
    # fasterpam picks its initial medoids at random, so without random_state the
    # learned atlas -- and every figure and number downstream of it -- differs
    # from run to run. Pass it everywhere fasterpam is called.
    pam_obj = fasterpam(dist_mat, k, max_iter=max_iter, random_state=RANDOM_STATE)

    cmap_pre = plt.cm.tab20
    n_colors = cmap_pre.N
    cmaplist = [cmap_pre(i) for i in range(cmap_pre.N)]
    shaplist = ["o", "^", "s", "*"]

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot()
    for label in tqdm(range(k), desc="plot clusters"):
        color = cmaplist[label % n_colors]
        shape = shaplist[label // n_colors]
        inds_oi = [ind for ind, val in enumerate(pam_obj.labels)
                   if val == label]
        thetas_oi = [theta_list[ind] for ind in inds_oi]
        phis_oi = [phi_list[ind] for ind in inds_oi]
        ax.scatter(thetas_oi, phis_oi, color=color, marker=shape)
#    plt.show()

    np.save(os.path.join(_HERE, "pam_labels.npy"), np.asarray(pam_obj.labels))
    np.save(os.path.join(_HERE, "theta_list.npy"), np.asarray(theta_list))
    np.save(os.path.join(_HERE, "phi_list.npy"), np.asarray(phi_list))


if __name__ == "__main__":
    main()
