import dynamo as dyn
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from atlas_general import *
from dynamo_compare_utils import *


ks = [2, 5, 10, 20, 30]
iterations = [100, 300, 500]

iterate_dir_pre = "dynamo_atlas_forward_euler_k"

# https://gist.github.com/thriveth/8560036
colors = ['#377eb8', '#ff7f00', '#4daf4a',
                  '#f781bf', '#a65628']
k_to_col = dict(zip(ks, colors))

delta = 0.18
n_ks_mid = 2

adata_hsc = dyn.sample_data.hematopoiesis()
X_pca = adata_hsc.obsm["X_pca"]

n_hsc = 309

fig = plt.figure(figsize=(12, 5))
gs = GridSpec(1, 6)
ax = fig.add_subplot(gs[:-1])
ax_leg = fig.add_subplot(gs[-1])

errbar_lines = ["cmeans", "cmaxes", "cmins", "cbars"]
for j_k, k in enumerate(ks):
    print(f"\nk = {k}")
    xi_lists = np.load(f"dynamo_atlas_forward_euler_k{k}/xi_lists_long.npy")
    chart_lists = np.load(f"dynamo_atlas_forward_euler_k{k}/chart_lists_long.npy")

    ka = load_atlas(f"random_dynamo_k{k}", 5, 30, linear_to_ambient=True,
                   identify_chart_from_brute=True)
    ka.construct_dense_graph(delta=1.0, add_edges=False)

    Xs_atl_pre = []
    for j_hsc in tqdm(range(n_hsc)):
        X_list = []
        xi_list = xi_lists[j_hsc, :, :]
        chart_list = chart_lists[j_hsc, :]
        n_iter = len(chart_list)
        for jj in range(n_iter):
            xi = xi_list[jj, :]
            chart = chart_list[jj]
            x = ka.xi_chart_to_ambient(xi, chart)
            X_list.append(x)
        X = np.vstack(X_list)
        Xs_atl_pre.append(X)
    Xs_atl = np.stack(Xs_atl_pre)

    min_dists = np.array(min_distances_from_pt_clouds(X_pca, Xs_atl)).T
    min_dists_mini = [min_dists[ind - 1] for ind in iterations]

    violin_poses = []
    for j_md, min_dist in enumerate(min_dists_mini):
        violin_poses.append(j_md + delta * (j_k - n_ks_mid))
    violin_parts = ax.violinplot(min_dists_mini,
                                    positions=violin_poses,
                                    showmeans=True,
                                    widths=delta/2)

    col = k_to_col[k]
    for pc in violin_parts["bodies"]:
        pc.set_facecolor(col)
        pc.set_alpha(0.5)
        pc.set_edgecolor(col)
    for errbar_line in errbar_lines:
        violin_parts[errbar_line].set_edgecolor(col)


    # Compute average distance of real data from manifold
    n_pts = X_pca.shape[0]

    dists_to_mfld = []
    for j in tqdm(range(n_pts)):
        x_orig = X_pca[j, :]
        xi, chart = ka.ingest_ambient_point(x_orig)
        x_mfld = ka.xi_chart_to_ambient(xi, chart)

        dist = np.linalg.norm(x_orig - x_mfld)
        dists_to_mfld.append(dist)

    mean_dist = np.mean(dists_to_mfld)

    ax.axhline(mean_dist, color=col, linestyle="dashed")

fs_ticks = 12
fs_label = 14
fs_title = 16
ax.set_xticks([0, 1, 2])
ax.set_xticklabels([str(val) for val in iterations],
                    fontsize=fs_ticks)
ax.set_xlabel("Iteration", fontsize=fs_label)
ax.set_ylabel("30 PC dist.", fontsize=fs_label)
ax.set_title("Distributions of min. distances from data",
                fontsize=fs_title)
yticks = ax.get_yticks()
ax.set_yticklabels([str(ytick) for ytick in yticks],
                    fontsize=fs_ticks)

ax_leg.set_axis_off()
legend_elements = []
for k in ks:
    col = k_to_col[k]
    patch = Patch(facecolor=col, edgecolor=col,
                    label=f"{k} charts")
    legend_elements.append(patch)
ax_leg.legend(handles=legend_elements, loc="center",
                prop={"size": fs_ticks})

plt.show()

fig.savefig("dynamo_ablation_violin.png", dpi=300)
