import os

from dist_experiment.pca_dist_experiment import run_pca_dist_experiment
from dist_experiment.pca_dist_experiment_euc import run_pca_dist_experiment_euc
from dist_experiment.pca_dist_experiment_5 import run_pca_dist_experiment_5
from dist_experiment.pca_dist_experiment_5_euc import run_pca_dist_experiment_5_euc
from dist_experiment.isomap_dist_experiment import run_isomap_dist_experiment
from dist_experiment.isomap_dist_experiment_euc import run_isomap_dist_experiment_euc
from dist_experiment.isomap_dist_experiment_5 import run_isomap_dist_experiment_5
from dist_experiment.isomap_dist_experiment_5_euc import (
    run_isomap_dist_experiment_5_euc,
)
from dist_experiment.tsne_dist_experiment import run_tsne_dist_experiment
from dist_experiment.tsne_dist_experiment_4 import run_tsne_dist_experiment_4
from carlsson_dist_experiment_naive import run_atlas_naive_dist_experiment


def main():
    save_dir = "data/klein_dist"
    if not os.path.isdir(save_dir):
        os.system(f"mkdir {save_dir}")

    subdirs = [
        "pca_dist",
        "pca_dist_euc",
        "pca_dist_5",
        "pca_dist_5_euc",
        "isomap_dist",
        "isomap_dist_euc",
        "isomap_dist_5",
        "isomap_dist_5_euc",
        "tsne_dist",
        "tsne_dist_4",
        "atlas_dist_naive",
    ]
    for subdir in subdirs:
        subdir_tot = f"{save_dir}/{subdir}"
        if not os.path.isdir(subdir_tot):
            os.system(f"mkdir {subdir_tot}")

    run_pca_dist_experiment()
    run_pca_dist_experiment_euc()
    run_pca_dist_experiment_5()
    run_pca_dist_experiment_5_euc()
    run_isomap_dist_experiment()
    run_isomap_dist_experiment_euc()
    run_isomap_dist_experiment_5()
    run_isomap_dist_experiment_5_euc()
    run_tsne_dist_experiment()
    run_tsne_dist_experiment_4()

    run_atlas_naive_dist_experiment()


if __name__ == "__main__":
    main()
