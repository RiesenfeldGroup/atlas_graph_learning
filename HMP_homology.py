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

def draw_vr_ph(X, figtitle, filename, maxdim=1, subsample_size=640,
                        figsize=(8, 8), seed=493):
    print("Computing persistent homology...")
    start = time()
    if maxdim == 1:
        rips_dict = ripser(X, maxdim=maxdim)
    else:
        n_pts = X.shape[0]
        np.random.seed(seed)
        inds_oi = np.random.choice(n_pts, subsample_size,
                        replace=False)
        X_sub = X[inds_oi, :]
        rips_dict = ripser(X_sub, maxdim=maxdim)
    print(f"Time elapsed: {time() - start} seconds\n")

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot()

    dgms = rips_dict["dgms"]
    plot_diagrams(dgms, ax=ax, legend=False)

    ax.set_title(figtitle)

    fig.savefig(filename, dpi=300)
    plt.close(fig)

def draw_dendrogram(X, filename):
    linkage_mat = linkage(X)

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot()

    dendrogram(linkage_mat, ax=ax, p=200,
                truncate_mode="level")

    fig.savefig(filename, dpi=300)
    plt.close(fig)

def draw_knn_graphs_fdl(X, filename,
#                        ks=[5, 8, 10]):
                        ks=[30, 50]):
    dist_mat = euclidean_distances(X, X)
    n_pts = X.shape[0]

    n_ks = len(ks)
    fig = plt.figure(figsize=(5*n_ks, 5))

    for j, k in enumerate(ks):
        print(f"Drawing {k}-NN graph...")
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

        ax = fig.add_subplot(1, n_ks, j+1)
        ax.set_title(f"k = {k}")
        nx.draw_networkx(G, ax=ax,
                            with_labels=False,
                            node_size=5)

    fig.savefig(filename, dpi=300)
    plt.close(fig)

def draw_vr_ph_knn(X, filename,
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

        print("Computing H1 persistent homology...")
        rips_dict = ripser(dist_mat_knn, distance_matrix=True, maxdim=1)
        dgms = rips_dict["dgms"]

        ax = fig.add_subplot(1, n_ks, j+1)
        ax.set_title(f"k = {k}")
        plot_diagrams(dgms, ax=ax, legend=False)

        print("\n\n")

    fig.savefig(filename, dpi=300)
    plt.close(fig)

def draw_vr_ph_knn_h2(X, filename,
#                        ks=[5, 8, 10],
                        ks=[30, 50],
                        subsample_size=640,
                        seed=493):
    dist_mat = euclidean_distances(X, X)
    n_pts = X.shape[0]

    n_ks = len(ks)
    fig = plt.figure(figsize=(5*n_ks, 5))

    # For subsetting points
    np.random.seed(seed)
    inds_oi = np.random.choice(n_pts, subsample_size, replace=False)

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

        print("Computing H2 persistent homology...")
        dist_mat_smol = dist_mat_knn[inds_oi, :][:, inds_oi]
        rips_dict = ripser(dist_mat_smol, distance_matrix=True, maxdim=2)
        dgms = rips_dict["dgms"]

        ax = fig.add_subplot(1, n_ks, j+1)
        ax.set_title(f"k = {k}")
        plot_diagrams(dgms, ax=ax, legend=False)

        print("\n\n")

    fig.savefig(filename, dpi=300)
    plt.close(fig)

#mat_path = "HMP/Curvature.mat"
#mat_path = "HMP_50/Curvature.mat"
#mat_path = "HMP_30/Curvature.mat"
mat_path = "HMP_gentle/Curvature.mat"
X = read_HMP_data(mat_path)

#figtitle_euc = "HMP, 12 PCs, Euclidean"
#filename_h1_euc = "hmp_12_euc_h1.png"
#figtitle_euc = "HMP, 50 PCs, Euclidean"
#filename_h1_euc = "hmp_50_euc_h1.png"
#figtitle_euc = "HMP, 30 PCs, Euclidean"
#filename_h1_euc = "hmp_30_euc_h1.png"
figtitle_euc = "HMP, lenient, Euclidean"
filename_h1_euc = "hmp_gentle_euc_h1.png"
draw_vr_ph(X, figtitle_euc, filename_h1_euc)

#filename_h2_euc = "hmp_12_euc_h2.png"
#filename_h2_euc = "hmp_50_euc_h2.png"
#filename_h2_euc = "hmp_30_euc_h2.png"
filename_h2_euc = "hmp_gentle_euc_h2.png"
draw_vr_ph(X, figtitle_euc, filename_h2_euc,
                maxdim=2)

#filename_dendro = "hmp_12_dendro.png"
#filename_dendro = "hmp_50_dendro.png"
#filename_dendro = "hmp_30_dendro.png"
filename_dendro = "hmp_gentle_dendro.png"
draw_dendrogram(X, filename_dendro)

#filename_knn = "hmp_12_knn.png"
#filename_knn = "hmp_50_knn.png"
#filename_knn = "hmp_30_knn.png"
#filename_knn = "hmp_30_knn_large.png"
filename_knn = "hmp_gentle_knn_large.png"
draw_knn_graphs_fdl(X, filename_knn)

#filename_h1_knn = "hmp_12_knn_h1.png"
#filename_h1_knn = "hmp_50_knn_h1.png"
#filename_h1_knn = "hmp_30_knn_h1.png"
#filename_h1_knn = "hmp_30_knn_large_h1.png"
filename_h1_knn = "hmp_gentle_knn_large_h1.png"
draw_vr_ph_knn(X, filename_h1_knn)

#filename_h2_knn = "hmp_12_knn_h2.png"
#filename_h2_knn = "hmp_50_knn_h2.png"
#filename_h2_knn = "hmp_30_knn_h2.png"
#filename_h2_knn = "hmp_30_knn_large_h2.png"
filename_h2_knn = "hmp_gentle_knn_large_h2.png"
draw_vr_ph_knn_h2(X, filename_h2_knn)
