import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.collections import PathCollection
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from gudhi import bottleneck_distance
from umap import UMAP
from tqdm import tqdm

def perform_pca(X, n_components):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    return X_pca

def perform_tsne(X, n_components, perplexity=5.0,
                 verbose=2):
    tsne = TSNE(n_components=n_components,
                perplexity=perplexity, verbose=verbose)
    X_tsne = tsne.fit_transform(X)
    return X_tsne

def perform_umap(X, n_components, n_neighbors=5):
    umap = UMAP(n_components=n_components, n_neighbors=n_neighbors)
    X_umap = umap.fit_transform(X)
    return X_umap

dims = [2, 3, 4, 5]
method_strs = ["pca", "tsne", "umap"]
methods = [perform_pca, perform_tsne, perform_umap]

def select_points_for_homology(X, Y, method_str, seed=494):
    np.random.seed(seed)
    n_pts = 640
    n_pts_old, _ = X.shape
    to_keep = np.random.choice(n_pts_old, size=n_pts, replace=False)
    X_sub = X[to_keep, :]
    Y_sub = Y[to_keep, :]
    return X_sub, Y_sub

X = np.vstack(X_pre)

def get_persistence_dgms(Y):
    rips_dict = ripser(Y, maxdim=2)
    dgms = rips_dict["dgms"]
    return dgms

def compute_joint_bottleneck_dist(dgms_a, dgms_b):
    dists = []
    for dgm_a, dgm_b in zip(dgms_a, dgms_b):
        dists.append(bottleneck_distance(dgm_a, dgm_b))
    dists = np.array(dists)
    return np.sqrt(np.sum(dists**2))
