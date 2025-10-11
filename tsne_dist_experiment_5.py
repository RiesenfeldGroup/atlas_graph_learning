# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
# %matplotlib inline

import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.collections import PathCollection
import networkx as nx
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from umap import UMAP
from tqdm import tqdm


# %%
def compute_graph(X_trans):
    nn_sklearn = NearestNeighbors()
    nn_sklearn.fit(X_trans)
    knn_graph = nn_sklearn.kneighbors_graph()
    G = nx.from_scipy_sparse_array(knn_graph)
    edge_weight_dict = {}
    for edge in tqdm(G.edges, total=len(G.edges)):
        node_1, node_2 = edge
        G[node_1][node_2]["weight"] = np.linalg.norm(X[node_1, :] - X[node_2, :])
    nx.set_edge_attributes(G, edge_weight_dict)
    return G


# %%
try:
    # Load in distances
    distances = np.load("data/tsne_dist_5/distances.npy")
    dists_real = distances[:, 0].tolist()
    dists_tsne = distances[:, 1].tolist()
except FileNotFoundError:
    # Load in points and graph
    X = np.load("data/klein_dist/carlsson_points.npy")
    G = pickle.load(open("data/klein_dist/carlsson_graph.pkl", "rb"))

    # Perform t-SNE
    tsne = TSNE(n_components=5, perplexity=5.0, verbose=2,
                    method="exact")
    # Subsample points until a little under 4G memory is used
    n_pts = 20000
    # n_pts = 10000   
    np.random.seed(493)
    inds_oi = np.random.choice(int(1e6), size=n_pts)
    X = X[inds_oi, :]

    X_tsne = tsne.fit_transform(X)

    # Compute graph on t-SNE
    G_tsne = compute_graph(X_tsne)

    # Randomly select points from graph
    np.random.seed(493)
    N, _ = X.shape

    n_pairs = 100

    inds = np.random.choice(N, size=(2*n_pairs), replace=False)
    inds_start = inds[:n_pairs]
    inds_end = inds[n_pairs:]

    dists_real = []
    dists_tsne = []
    for start, end in tqdm(zip(inds_start, inds_end), total=n_pairs):
    #for start, end in zip(inds_start, inds_end):
        # Compute real distance
        dist_real = nx.shortest_path_length(G, source=start, target=end,
                            weight="weight")
        # Compute t-SNE distance
        dist_tsne = nx.shortest_path_length(G_tsne, source=start, target=end,
                            weight="weight")
        # Store distances
        dists_real.append(dist_real)
        dists_tsne.append(dist_tsne)
    dists_real_vec = np.array(dists_real)
    dists_tsne_vec = np.array(dists_tsne)
    distances = np.stack([dists_real_vec, dists_tsne_vec]).T
    assert distances.shape[1] == 2
    np.save("data/tsne_dist_5/distances.npy", distances)

# %%
ratios = [(dist_tsne/dist_real) for dist_tsne, dist_real in zip(dists_tsne, dists_real)]
r_max = np.max(ratios)
r_min = np.min(ratios)
alpha = r_max / r_min

"""

# %%
fig = plt.figure(figsize=(3, 3))
gs_len = 8
gs = GridSpec(gs_len, gs_len)
ax = fig.add_subplot(gs[1:-1, 1:-1])
#ax.scatter(dists_real, dists_real, color="b")
ax.scatter(dists_real, dists_tsne, color="r")
ax.set_xlabel("Dist. in manifold", fontsize=12)
ax.set_ylabel("Dist. in representation", fontsize=12, labelpad=20)
ax.set_title("t-SNE")

ax.set_yticks([])
ax.text(0.95, 0.05, r"$\alpha="+str(alpha)[:4]+"$",
        fontsize=12, transform=ax.transAxes,
        ha="right")

path_collections = [item for item in ax.get_children() if isinstance(item, PathCollection)]
for pc in path_collections:
    pc.set_edgecolor("k")

fig.savefig("graphics/dist/tsne_dist.jpg")
    
plt.show()
"""
