import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from sklearn.svm import SVC
from tqdm import tqdm
from umap import UMAP

from yao_utils import *


def run_rpb_comparison_umap_svc():
    # Load data for fitting transform
    X = np.load("data/klein_dist/carlsson_points.npy")

    data_dir="data/klein_synthetic"
    save_dir="data/polar_boundaries"

    patches_pos = np.load(data_dir+"/patches_pos_razor_big.npy")
    patches_neg = np.load(data_dir+"/patches_neg_razor_big.npy")

    vecs_pos = []
    vecs_neg = []
    for j in range(patches_pos.shape[0]):
        vecs_pos.append(patches_pos[j, :, :].reshape(9))
        vecs_neg.append(patches_neg[j, :, :].reshape(9))
    Vecs_pos = np.vstack(vecs_pos)
    Vecs_neg = np.vstack(vecs_neg)

    # Perform UMAP
    filename = "umap_rpb_compare.npy"
    filename_pos = "umap_rpb_compare_pos.npy"
    filename_neg = "umap_rpb_compare_neg.npy"
    try:
        Y = np.load(filename)
        Y_pos = np.load(filename_pos)
        Y_neg = np.load(filename_neg)
    except FileNotFoundError:
        umap = UMAP(n_neighbors=5)
        Y = umap.fit_transform(X)

        Y_pos = umap.transform(Vecs_pos)
        Y_neg = umap.transform(Vecs_neg)
        np.save(filename, Y)
        np.save(filename_pos, Y_pos)
        np.save(filename_neg, Y_neg)

    Y_class = np.vstack([Y_pos, Y_neg])

    svc = SVC(kernel="linear")
    labels = Y_pos.shape[0]*[1] + Y_neg.shape[0]*[0]
    svc.fit(Y_class, labels)

    scores = np.abs(Y @ svc.coef_.reshape(-1) + svc.coef0)
    inds = list(range(len(scores)))
    inds.sort(key=lambda x: scores[x])

    n_pts = 1000
    X_oi = X[inds[:n_pts], :]

    np.save("umap_boundary_r9.npy", X_oi)

    thetas_oi = []
    phis_oi = []
    for j in range(n_pts):
        x = X_oi[j, :]
        theta, phi = find_closest_theta_phi_brute(x)
        thetas_oi.append(theta)
        phis_oi.append(phi)

    np.save(f"{save_dir}/umap_boundary_thetas.npy", thetas_oi)
    np.save(f"{save_dir}/umap_boundary_phis.npy", phis_oi)
