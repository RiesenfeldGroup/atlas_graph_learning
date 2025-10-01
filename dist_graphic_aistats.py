from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from tqdm import tqdm


subdir_names = ["atlas_dist_naive", "isomap_dist", "pca_dist", "tsne_dist"]
labels = ["Atlas", "Isomap", "PCA", "t-SNE"]

fw = 10
fh = 10
fig = plt.figure(figsize=(fw, fh))

gs_scale = 20
gs_h = fh * gs_scale
gs_w = fw * gs_scale
gs = GridSpec(gs_h, gs_w)

gs_h_half = gs_h // 2
gs_w_half = gs_w // 2

axs = []
axs.append(fig.add_subplot(gs[1:gs_h_half, 1:gs_w_half]))
axs.append(fig.add_subplot(gs[1:gs_h_half, gs_w_half:-1]))
axs.append(fig.add_subplot(gs[gs_h_half:-1, 1:gs_w_half]))
axs.append(fig.add_subplot(gs[gs_h_half:-1, gs_w_half:-1]))

fs_title = 18
fs_alpha = 12

for subdir, label, ax in zip(subdir_names, labels, axs):
    distances = np.load(f"data/{subdir}/distances.npy")
    distances_real = distances[:, 0]
    distances_mfld = distances[:, 1]

    real_max = np.max(distances_real)
    real_min = np.min(distances_real)
    lr = LinearRegression()
    lr.fit(distances_real.reshape(-1, 1), distances_mfld)
    X_pred = np.array([real_min, real_max]).reshape(-1, 1)
    pred_min, pred_max = lr.predict(X_pred)

    ratios = [(dist_mfld/dist_real) for dist_mfld, dist_real \
                            in zip(distances_mfld, distances_real)]
    r_max = np.max(ratios)
    r_min = np.min(ratios)
    alpha = r_max / r_min

    ax.scatter(distances_real, distances_mfld, color="r",
                edgecolor="k", s=50)
    ax.plot([real_min, real_max], [pred_min, pred_max],
                color="k", linestyle="dashed", zorder=10)

    ax.text(0.05, 0.9, str(alpha)[:4], fontsize=fs_alpha,
                transform=ax.transAxes)

    ax.set_title(label, fontsize=fs_title)

plt.show()
