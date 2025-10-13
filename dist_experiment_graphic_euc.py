from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression


subdir_names = [
    "pca_dist_euc",
    "pca_dist_5_euc",
    "isomap_dist_euc",
    "isomap_dist_5_euc",
]
labels = ["PCA (2D/Euc.)", "PCA (5D/Euc.)", "Isomap (2D/Euc.)", "Isomap (5D/Euc.)"]

fw = 4
fh = 4
fig = plt.figure(figsize=(fw, fh))

gs_scale = 20
gs_h = fh * gs_scale
gs_w = fw * gs_scale
gs = GridSpec(gs_h, gs_w)

gs_h_half = gs_h // 2
gs_w_half = gs_w // 2

gs_gap = 5

axs = []
axs.append(fig.add_subplot(gs[1 : (gs_h_half - gs_gap), 1 : (gs_w_half - gs_gap)]))
axs.append(fig.add_subplot(gs[1 : (gs_h_half - gs_gap), (gs_w_half + gs_gap) : -1]))
axs.append(fig.add_subplot(gs[(gs_h_half + gs_gap) : -1, 1 : (gs_w_half - gs_gap)]))
axs.append(fig.add_subplot(gs[(gs_h_half + gs_gap) : -1, (gs_w_half + gs_gap) : -1]))

fs_title = 12
fs_alpha = 10
fs_label = 10
fs_tick = 9

for subdir, label, ax in zip(subdir_names, labels, axs):
    distances = np.load(f"data_emergency/{subdir}/distances.npy")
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
    r_min = np.min(ratios)
    alpha = r_max / r_min

    ax.scatter(distances_real, distances_mfld, color="r", edgecolor="k", s=20)
    ax.plot(
        [0, real_max], [0, pred_max], color="k", linestyle="dashed", lw=3, zorder=10
    )

    ax.text(
        0.95,
        0.04,
        str(alpha)[:4],
        fontsize=fs_alpha,
        transform=ax.transAxes,
        ha="right",
    )

    ax.set_xticks([])
    ax.set_yticks([])

    ax.set_title(label, fontsize=fs_title)

for j, ax in enumerate(axs):
    if (j % 2) == 0:
        ax.set_ylabel("dist in\nrepresentation", fontsize=fs_label)
    if j > 1:
        ax.set_xticks([0])
        ax.set_xticklabels("0", fontsize=fs_tick)
        ax.set_xlabel("real dist.", fontsize=fs_label, labelpad=-10)

fig.savefig("dist_experiment_origin_euc.png", dpi=300)

plt.show()
