from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression


fw = 5
fh = 5
fig = plt.figure(figsize=(fw, fh))

#gs_scale = 20
#gs_h = fh * gs_scale
#gs_w = fw * gs_scale
#gs = GridSpec(gs_h, gs_w)
#
#gs_h_half = gs_h // 2
#gs_w_half = gs_w // 2
#
#gs_gap = 5
#
#axs = []
#axs.append(fig.add_subplot(gs[1 : (gs_h_half - gs_gap), 1 : (gs_w_half - gs_gap)]))
#axs.append(fig.add_subplot(gs[1 : (gs_h_half - gs_gap), (gs_w_half + gs_gap) : -1]))
#axs.append(fig.add_subplot(gs[(gs_h_half + gs_gap) : -1, 1 : (gs_w_half - gs_gap)]))
#axs.append(fig.add_subplot(gs[(gs_h_half + gs_gap) : -1, (gs_w_half + gs_gap) : -1]))

fs_title = 12
fs_alpha = 10
fs_label = 10
fs_tick = 9

Ns = [500, 1000, 5000, 10000]
#ks = [4, 8, 16, 32, 64]
ks = [8, 16, 32, 64]

#gs = GridSpec(len(Ns), len(ks))
gs = GridSpec(len(Ns) + 1, len(ks) + 1)
axs = {}

#for subdir, label, ax in zip(subdir_names, labels, axs):
for j_N, N in enumerate(Ns):
    for j_k, k in enumerate(ks):
        readdir = f"data/atlas_dist_naive_N{N}_k{k}"
        distances = np.load(f"{readdir}/distances.npy")
        distances_real = distances[:, 0]
        distances_mfld = distances[:, 1]

        real_max = np.max(distances_real)
        real_min = np.min(distances_real)
        lr = LinearRegression(fit_intercept=False)
        lr.fit(distances_real.reshape(-1, 1), distances_mfld)
        X_pred = np.array([real_min, real_max]).reshape(-1, 1)
        pred_min, pred_max = lr.predict(X_pred)

        ratios = [
            (dist_mfld / dist_real)
            for dist_mfld, dist_real in zip(distances_mfld, distances_real)
        ]
        r_max = np.max(ratios)
        r_mean = np.mean(ratios)
        r_min = np.min(ratios)
#        alpha = r_max / r_min
        alpha = r_mean / r_min

#        ax = fig.add_subplot(gs[j_N, j_k])
        ax = fig.add_subplot(gs[j_N + 1, j_k + 1])

        ax.scatter(distances_real, distances_mfld, color="r", edgecolor="k", s=20)
        ax.plot(
            [0, real_max], [0, pred_max], color="k", linestyle="dashed", lw=3, zorder=10
        )

        ax.text(0.05, 0.9, str(alpha)[:4], fontsize=fs_alpha, transform=ax.transAxes)

        ax.set_xticks([])
        ax.set_yticks([])

        axs[(j_N, j_k)] = ax

#        ax.set_title(label, fontsize=fs_title)

"""
for j, ax in enumerate(axs):
    if (j % 2) == 0:
        ax.set_ylabel("dist in\nrepresentation", fontsize=fs_label)
    if j > 1:
        ax.set_xticks([0])
        ax.set_xticklabels("0", fontsize=fs_tick)
        ax.set_xlabel("real dist.", fontsize=fs_label, labelpad=-10)
"""

for j_N, N in enumerate(Ns):
    for j_k, k in enumerate(ks):
        ax = axs[(j_N, j_k)]
        if j_N == (len(Ns) - 1):
            ax.set_xlabel(f"{k} charts")
        if j_k == 0:
            ax.set_ylabel(f"{N} charts", rotation=0,
                            ha="right", labelpad=5)

#fig.suptitle("Metric disortion ablation, l_inf distortion")
fig.suptitle("Metric disortion ablation, l_2 distortion")

#fig.savefig("dist_experiment_ablation_inf.png", dpi=300)
fig.savefig("dist_experiment_ablation_2.png", dpi=300)

plt.show()
