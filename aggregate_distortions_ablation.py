from collections import OrderedDict
import itertools as it
import os

from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({"text.usetex": True})

Ns = [500, 1000, 5000, 10000]
ks = [4, 8, 16, 32, 64]
seeds = [151, 251, 386, 493, 649, 721, 809, 905, 1025, 1100]

nk_to_inf_distortions = OrderedDict()
nk_to_2_distortions = OrderedDict()
for N, k in it.product(Ns, ks):
    distortions_inf = []
    distortions_2 = []
    for seed in seeds:
#        readdir = f"data/atlas_dist_naive_N{N}_k{k}_s{seed}"
        readdir = f"data_backup/atlas_dist_naive_N{N}_k{k}_s{seed}"
        filename = f"{readdir}/distances.npy"
        if not os.path.isfile(filename):
            distortions_inf.append(np.inf)
            distortions_2.append(np.inf)
        else:
            distances = np.load(f"{readdir}/distances.npy")
            distances_real = distances[:, 0]
            distances_mfld = distances[:, 1]
            real_max = np.max(distances_real)
            real_min = np.min(distances_real)

            ratios = [
                (dist_mfld / dist_real)
                for dist_mfld, dist_real in zip(distances_mfld, distances_real)
            ]
            r_max = np.max(ratios)
            r_mean = np.mean(ratios)
            r_min = np.min(ratios)

            alpha_inf = r_max / r_min
            alpha_2 = r_mean / r_min

            distortions_inf.append(alpha_inf)
            distortions_2.append(alpha_2)

    key = (N, k)
    nk_to_inf_distortions[key] = distortions_inf
    nk_to_2_distortions[key] = distortions_2

# https://gist.github.com/thriveth/8560036
colors = ['#377eb8', '#ff7f00', '#4daf4a',
                  '#f781bf', '#a65628']
k_to_col = dict(zip(ks, colors))

delta = 0.18
n_ks_mid = 2

figs = []
axs = []
axs_leg = []
for _ in range(2):
    fig = plt.figure(figsize=(12, 5))
    gs = GridSpec(1, 6)
    ax = fig.add_subplot(gs[:-1])
    ax_leg = fig.add_subplot(gs[-1])

    figs.append(fig)
    axs.append(ax)
    axs_leg.append(ax_leg)
nk_to_distortions_list = [nk_to_inf_distortions,
                            nk_to_2_distortions]

for j_k, k in enumerate(ks):
    col = k_to_col[k]
    for ax, nk_to_distortions in zip(axs,
                        nk_to_distortions_list):
        for j_N, N in enumerate(Ns):
            pos = j_N + delta*(j_k - n_ks_mid)
            pts = nk_to_distortions[(N, k)]
            ax.boxplot(pts, positions=[pos],
                        widths=[delta/2],
#                        boxprops={"facecolor": col,
#                                    "color": col},
                        boxprops={"color": col},
                        capprops={"color": col},
                        whiskerprops={"color": col},
                        flierprops={"color": col,
                                    "markeredgecolor": col},
                        medianprops={"color": col})

fs_ticks = 12
fs_label = 14
fs_title = 16
for ax in axs:
    ax.set_xticks(list(range(len(Ns))))
    ax.set_xticklabels(Ns, fontsize=fs_ticks)
    ax.set_xlabel("\# points", fontsize=fs_label)
    ax.set_ylabel("distortion", fontsize=fs_label)

axs[0].set_title(r"$l_\infty$ metric distortion",
                    fontsize=fs_title)
axs[1].set_title(r"$l_2$ metric distortion",
                    fontsize=fs_title)

for ax_leg in axs_leg:
    ax_leg.set_axis_off()
    legend_elements = []
    for k in ks:
        col = k_to_col[k]
        patch = Patch(facecolor=col, edgecolor=col,
                        label=f"{k} charts")
        legend_elements.append(patch)
    ax_leg.legend(handles=legend_elements, loc="center",
                prop={"size": fs_ticks})

filenames = ["metric_ablation_10s_inf_backup.png",
                "metric_ablation_10s_2_backup.png"]

for fig, filename in zip(figs, filenames):
    fig.savefig(filename, dpi=300)
