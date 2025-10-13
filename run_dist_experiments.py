from pca_dist_experiment import run_pca_dist_experiment
from pca_dist_experiment_euc import run_pca_dist_experiment_euc
from pca_dist_experiment_5 import run_pca_dist_experiment_5
from pca_dist_experiment_5_euc import run_pca_dist_experiment_5_euc
from isomap_dist_experiment import run_isomap_dist_experiment
from isomap_dist_experiment_euc import run_isomap_dist_experiment_euc
from isomap_dist_experiment_5 import run_isomap_dist_experiment_5
from isomap_dist_experiment_5_euc import run_isomap_dist_experiment_5_euc
from tsne_dist_experiment import run_tsne_dist_experiment
from tsne_dist_experiment_4 import run_tsne_dist_experiment_4


def main():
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


if __name__ == "__main__":
    main()
