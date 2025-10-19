import pickle

import numpy as np
import networkx as nx
from tqdm import tqdm

from atlas_general import load_atlas


def run_atlas_naive_dist_experiment():
    try:
        # Load in distances
        distances = np.load("data/atlas_dist/distances.npy")
        dists_real = distances[:, 0].tolist()
        dists_atlas = distances[:, 1].tolist()
    except FileNotFoundError:
        # Load in points and graph
        X = np.load("data/klein_dist/carlsson_points.npy")
        G = pickle.load(open("data/klein_dist/carlsson_graph.pkl", "rb"))

        # Generate atlas graph
        ka = load_atlas("random_klein", 2, 9)

        # Generate dense subgraph
        ka.construct_dense_graph()

        # Randomly select points from graph
        np.random.seed(493)
        N, _ = X.shape

        n_pairs = 100

        inds = np.random.choice(N, size=(2 * n_pairs), replace=False)
        inds_start = inds[:n_pairs]
        inds_end = inds[n_pairs:]

        dists_real = []
        dists_atlas = []
        for start, end in tqdm(zip(inds_start, inds_end), total=n_pairs):
            # for start, end in zip(inds_start, inds_end):
            # Compute real distance
            dist_real = nx.shortest_path_length(
                G, source=start, target=end, weight="weight"
            )

            # Compute atlas distance
            x_start = X[start, :]
            x_end = X[end, :]
            xi_0, chart_0 = ka.ingest_ambient_point(x_start)
            xi_1, chart_1 = ka.ingest_ambient_point(x_end)

            _, _, _, dist_atlas = ka.approximate_shortest_path(
                xi_0, chart_0, xi_1, chart_1
            )

            # Store distances
            dists_real.append(dist_real)
            dists_atlas.append(dist_atlas)
        dists_real_vec = np.array(dists_real)
        dists_atlas_vec = np.array(dists_atlas)
        distances = np.stack([dists_real_vec, dists_atlas_vec]).T
        assert distances.shape[1] == 2
        np.save("data/atlas_dist_naive/distances.npy", distances)
