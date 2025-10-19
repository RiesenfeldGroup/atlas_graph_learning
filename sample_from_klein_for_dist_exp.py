import pickle
import os
from time import time

import numpy as np
from sklearn.neighbors import NearestNeighbors
import networkx as nx
from tqdm import tqdm

from klein_graphic_utils import k9_fun


save_dir = "data/klein_dist"
if not os.path.isdir(save_dir):
    os.system(f"mkdir {save_dir}")

# Construct dense graph of Carlsson manifold
n_thetas = 1000
n_phis = 1000
thetas = np.linspace(0, np.pi, n_thetas, endpoint=False)
phis = np.linspace(0, 2 * np.pi, n_phis, endpoint=False)

N = n_thetas * n_phis
points = []
for theta in tqdm(thetas):
    for phi in phis:
        x = k9_fun(theta, phi)
        points.append(x)
X = np.stack(points).reshape(N, 9)
np.save(f"{save_dir}/carlsson_points.npy", X)

nn_sklearn = NearestNeighbors()

start = time()
nn_sklearn.fit(X)
print("Checkpoint A: " + str(time() - start))

start = time()
knn_graph = nn_sklearn.kneighbors_graph()
print("Checkpoint B: " + str(time() - start))

start = time()
G = nx.from_scipy_sparse_array(knn_graph)
edge_weight_dict = {}
for edge in tqdm(G.edges, total=len(G.edges)):
    node_1, node_2 = edge
    G[node_1][node_2]["weight"] = np.linalg.norm(X[node_1, :] - X[node_2, :])

nx.set_edge_attributes(G, edge_weight_dict)
print("Checkpoint C: " + str(time() - start))

pickle.dump(G, open(f"{save_dir}/carlsson_graph.pkl", "wb"))
