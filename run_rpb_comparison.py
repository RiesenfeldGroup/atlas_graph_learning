from rpb_comparison.rpb_comparison_isomap_svc import run_rpb_comparison_isomap_svc
from rpb_comparison.rpb_comparison_lle_svc import run_rpb_comparison_lle_svc
from rpb_comparison.rpb_comparison_pca_svc import run_rpb_comparison_pca_svc
from rpb_comparison.rpb_comparison_umap_svc import run_rpb_comparison_umap_svc


def main():
    run_rpb_comparison_isomap_svc()
    run_rpb_comparison_lle_svc()
    run_rpb_comparison_pca_svc()
    run_rpb_comparison_umap_svc()


if __name__ == "__main__":
    main()
