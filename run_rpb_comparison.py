import os

import numpy as np

from rpb_comparison.rpb_comparison_isomap_svc import run_rpb_comparison_isomap_svc
from rpb_comparison.rpb_comparison_lle_svc import run_rpb_comparison_lle_svc
from rpb_comparison.rpb_comparison_pca_svc import run_rpb_comparison_pca_svc
from rpb_comparison.rpb_comparison_umap_svc import run_rpb_comparison_umap_svc
from yao_utils import find_closest_theta_phi_brute


def main():
    save_dir = "data/polar_boundaries"
    if not os.path.isdir(save_dir):
        os.system(f"mkdir {save_dir}")

    X_isomap = run_rpb_comparison_isomap_svc()
    X_lle = run_rpb_comparison_lle_svc()
    X_pca = run_rpb_comparison_pca_svc()
    X_umap = run_rpb_comparison_umap_svc()

    Xs = [X_isomap, X_lle, X_pca, X_umap]
    methods = ["isomap", "lle", "pca", "umap"]
    for X, method in zip(Xs, methods):
        n_pts = X.shape[0]
        thetas = []
        phis = []
        for ind in range(n_pts):
            x = X[ind, :]
            theta, phi = find_closest_theta_phi_brute(x)

            thetas.append(theta)
            phis.append(phi)
        np.save(f"{save_dir}/{method}_boundary_thetas.npy", thetas)
        np.save(f"{save_dir}/{method}_boundary_phis.npy", phis)


if __name__ == "__main__":
    main()
