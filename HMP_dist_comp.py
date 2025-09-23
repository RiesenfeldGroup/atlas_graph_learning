from time import time

import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from persim import plot_diagrams
from ripser import ripser
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.io import loadmat
from sklearn.metrics.pairwise import euclidean_distances
from tqdm import tqdm


def read_HMP_data(mat_path):
    Mmat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    data = np.asarray(Mmat['data'])

    return data

def get_distance_distros(dist_mat, n_max=10):
    n_pts = dist_mat.shape[0]
    dist_lists = []
    for _ in range(n_max):
        dist_lists.append([])
    for ind in tqdm(range(n_pts)):
        dist_vec = dist_mat[ind, :]
        dist_vec_sort = list(dist_vec)
        dist_vec_sort.sort()
        for j in range(n_max):
            dist_lists[j].append(dist_vec_sort[j+1])
    return dist_lists

def draw_dist_violins(X, filename_pre,
                        ks=[5, 8, 10]):
    dist_mat = euclidean_distances(X, X)
    n_pts = X.shape[0]
    expl_str = "Distributions of mth smallest dist."

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot()

    print("Creating violin plots for Euclidean distance...")
    dist_lists = get_distance_distros(dist_mat)
    ax.violinplot(dist_lists)

    ax.set_title(f"{expl_str}\n{filename_pre} Euc.")
    ax.set_ylabel("mth smallest dist.")
    ax.set_xlabel("m")

    fig.savefig(f"{expl_str}_euc.png", dpi=300)
    plt.close(fig)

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

        print("Populating violin plots...")
        fig = plt.figure(figsize=(10, 5))
        ax = fig.add_subplot()

        dist_lists = get_distance_distros(dist_mat_knn)
        ax.violinplot(dist_lists, showmeans=True)

        ax.set_title(f"{expl_str}\n{filename_pre} {k}-NN")
        ax.set_ylabel("mth smallest dist.")
        ax.set_xlabel("m")

        fig.savefig(f"dist_violins_{k}-nn.png", dpi=300)
        plt.close(fig)

#mat_path = "HMP/Curvature.mat"
#mat_path = "HMP_50/Curvature.mat"
mat_path = "HMP_30/Curvature.mat"
X = read_HMP_data(mat_path)

#filename_pre = "HMP_50"
filename_pre = "HMP_30"
draw_dist_violins(X, filename_pre)
