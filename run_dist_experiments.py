from dist_experiment.pca_dist_experiment import run_pca_dist_experiment
from dist_experiment.pca_dist_experiment_euc import run_pca_dist_experiment_euc
from dist_experiment.pca_dist_experiment_5 import run_pca_dist_experiment_5
from dist_experiment.pca_dist_experiment_5_euc import run_pca_dist_experiment_5_euc
from dist_experiment.isomap_dist_experiment import run_isomap_dist_experiment
from dist_experiment.isomap_dist_experiment_euc import run_isomap_dist_experiment_euc
from dist_experiment.isomap_dist_experiment_5 import run_isomap_dist_experiment_5
from dist_experiment.isomap_dist_experiment_5_euc import run_isomap_dist_experiment_5_euc
from dist_experiment.tsne_dist_experiment import run_tsne_dist_experiment
from dist_experiment.tsne_dist_experiment_4 import run_tsne_dist_experiment_4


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
