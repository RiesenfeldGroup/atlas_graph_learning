from time import time

import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from persim import plot_diagrams
from ripser import ripser
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.io import loadmat
from sklearn.manifold import LocallyLinearEmbedding, TSNE
from sklearn.metrics.pairwise import euclidean_distances
from tqdm import tqdm
from umap import UMAP


def read_HMP_data(mat_path):
    Mmat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    data = np.asarray(Mmat['data'])

    return data

def draw_knn_embeddings(X, filename_pre,
#                        ks=[5, 8, 10]):
                        ks=[30, 50]):
    dist_mat = euclidean_distances(X, X)
    n_pts = X.shape[0]

    n_ks = len(ks)
    fig = plt.figure(figsize=(5*n_ks, 5))

    for j, k in enumerate(ks):
        print(f"Creating {k}-NN graph...")
        G = nx.Graph()
        for ind in range(n_pts):
            G.add_node(ind)
        for ind in tqdm(range(n_pts)):
            dist_vec = dist_mat[ind, :]
            inds = list(range(n_pts))
            inds.sort(key=lambda x: dist_vec[x])
            for ind_otra in inds[1:(k+1)]:
                dist = dist_mat[ind, ind_otra]
                G.add_edge(ind, ind_otra,
                            weight=dist)

        print(f"Populating {k}-NN distance matrix...")
        dist_mat_knn = np.zeros(dist_mat.shape)
        for j_row in tqdm(range(n_pts)):
            dist_dict, _ = nx.single_source_dijkstra(G, j_row, weight="weight")
            for j_col in range(j_row+1, n_pts):
                dist = dist_dict[j_col]
                dist_mat_knn[j_row, j_col] = dist
                dist_mat_knn[j_col, j_row] = dist

        print("Creating UMAP embedding...")
        umap = UMAP(n_components=3, metric="precomputed")
        Y = umap.fit_transform(dist_mat_knn)
        np.save(f"{filename_pre}_{k}-nn_umap.npy", Y)

        print("Creating t-SNE embedding...")
        tsne = TSNE(n_components=3, metric="precomputed",
                    init="random")
        Y = tsne.fit_transform(dist_mat_knn)
        np.save(f"{filename_pre}_{k}-nn_tsne.npy", Y)

        print("\n\n")

#mat_path = "HMP/Curvature.mat"
#mat_path = "HMP_50/Curvature.mat"
mat_path = "HMP_gentle/Curvature.mat"
X = read_HMP_data(mat_path)

#draw_knn_embeddings(X, "hmp_12")
#draw_knn_embeddings(X, "hmp_50")
draw_knn_embeddings(X, "hmp_gentle")
