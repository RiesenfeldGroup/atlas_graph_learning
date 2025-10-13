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


def run_pca_dist_experiment_5_euc():
    # Load in points and graph
    X = np.load("data/klein_dist/carlsson_points.npy")
    G = pickle.load(open("data/klein_dist/carlsson_graph.pkl", "rb"))

    # Perform PCA
    pca = PCA(n_components=5)
    X_pca = pca.fit_transform(X)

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
        # Compute real distance
        dist_real = nx.shortest_path_length(G, source=start, target=end,
                            weight="weight")
        # Compute PCA distance
        dist_pca = np.linalg.norm(X_pca[start, :] - X_pca[end,  :])

        # Store distances
        dists_real.append(dist_real)
        dists_pca.append(dist_pca)
    dists_real_vec = np.array(dists_real)
    dists_pca_vec = np.array(dists_pca)
    distances = np.stack([dists_real_vec, dists_pca_vec]).T
    np.save("data/pca_dist_5_euc/distances.npy", distances)
