import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.collections import PathCollection
import networkx as nx
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm


def compute_graph(X_trans):
    nn_sklearn = NearestNeighbors()
    nn_sklearn.fit(X_trans)
    knn_graph = nn_sklearn.kneighbors_graph(n_neighbors=15)
    G = nx.from_scipy_sparse_array(knn_graph)
    edge_weight_dict = {}
    for edge in tqdm(G.edges, total=len(G.edges)):
        node_1, node_2 = edge
        G[node_1][node_2]["weight"] = np.linalg.norm(X[node_1, :] - X[node_2, :])
    nx.set_edge_attributes(G, edge_weight_dict)
    return G

def run_isomap_dist_experiment_5():
    # Load in points and graph
    X = np.load("data/klein_dist/carlsson_points.npy")

    # Subsample points until a little under 4G memory is used
    n_pts = 20000
    np.random.seed(493)
    inds_oi = np.random.choice(int(1e6), size=n_pts)
    X = X[inds_oi, :]

    G = pickle.load(open("data/klein_dist/carlsson_graph.pkl", "rb"))

    # Perform PCA
    isomap = Isomap(n_components=5)
    X_isomap = isomap.fit_transform(X)

    # Compute graph on PCA
    G_isomap = compute_graph(X_isomap)

    # Randomly select points from graph
    np.random.seed(493)
    N, _ = X.shape

    n_pairs = 100

    inds = np.random.choice(N, size=(2*n_pairs), replace=False)
    inds_start = inds[:n_pairs]
    inds_end = inds[n_pairs:]

    dists_real = []
    dists_isomap = []
    for start, end in tqdm(zip(inds_start, inds_end), total=n_pairs):
        # Compute real distance
        dist_real = nx.shortest_path_length(G, source=start, target=end,
                            weight="weight")
        # Compute PCA distance
        dist_isomap = nx.shortest_path_length(G_isomap, source=start, target=end,
                            weight="weight")
        # Store distances
        dists_real.append(dist_real)
        dists_isomap.append(dist_isomap)
    dists_real_vec = np.array(dists_real)
    dists_isomap_vec = np.array(dists_isomap)
    distances = np.stack([dists_real_vec, dists_isomap_vec]).T
    np.save("data/isomap_dist_5/distances.npy", distances)
