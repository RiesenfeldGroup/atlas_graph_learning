import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.collections import PathCollection
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from umap import UMAP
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

def run_pca_dist_experiment():
    # Load in points and graph
    X = np.load("data/klein_dist/carlsson_points.npy")
    G = pickle.load(open("data/klein_dist/carlsson_graph.pkl", "rb"))

    # Perform PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    # Compute graph on PCA
    G_pca = compute_graph(X_pca)

    # Randomly select points from graph
    np.random.seed(493)
    N, _ = X.shape

    n_pairs = 100

    inds = np.random.choice(N, size=(2*n_pairs), replace=False)
    inds_start = inds[:n_pairs]
    inds_end = inds[n_pairs:]

    dists_real = []
    dists_pca = []
    for start, end in tqdm(zip(inds_start, inds_end), total=n_pairs):
    #for start, end in zip(inds_start, inds_end):
        # Compute real distance
        dist_real = nx.shortest_path_length(G, source=start, target=end,
                            weight="weight")
        # Compute PCA distance
        dist_pca = nx.shortest_path_length(G_pca, source=start, target=end,
                            weight="weight")
        # Store distances
        dists_real.append(dist_real)
        dists_pca.append(dist_pca)
    dists_real_vec = np.array(dists_real)
    dists_pca_vec = np.array(dists_pca)
    distances = np.stack([dists_real_vec, dists_pca_vec]).T
    np.save("data/pca_dist/distances.npy", distances)
