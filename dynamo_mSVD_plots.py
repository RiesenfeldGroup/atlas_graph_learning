from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm


read_dir = "data/dynamo_mSVD_plots"

fw = 12
fh = 4
fig = plt.figure(figsize=(fw, fh))

gs_scale = 10
gw = gs_scale * fw
gh = gs_scale * fh
gs = GridSpec(gh, gw)

pw = int(gw / 3)
ph = int(gh / 2)

gb = 3

axs = []
n_rows = 2
n_cols = 3
for row in range(n_rows):
    for col in range(n_cols):
        ax = fig.add_subplot(fig.add_subplot(gs[(gb + ph*row):(ph*(row + 1) - gb), (gb + pw*col):(pw*(col + 1) - gb)]))
        axs.append(ax)

        if col == 0:
            ax.set_ylabel("eigenvalue")

        if row == 1:
            ax.set_xlabel("radius")

n_eigvals_plot = 10
indices_oi = [3, 5, 7, 10, 11, 19]
for ax, ind in tqdm(zip(axs, indices_oi), total=6):
    radii = np.load(f"{read_dir}/radii_{ind}.npy")
    eigvals_mat = np.load(f"{read_dir}/eigvals_mat_{ind}.npy")

    for ind_eigval in range(n_eigvals_plot):
        ax.plot(radii, eigvals_mat[:, ind_eigval])

    ax.text(0.05, 0.95, f"Index: {ind}",
                transform=ax.transAxes,
                ha="left", va="top")

fs_title = 14
fig.suptitle("mSVD Eigenvalue Plots for Select Centerpoints\nin Dynamo's Hematopoietic Stem Cell Data",
                fontsize=fs_title)

fig.savefig("dynamo_mSVD_plots.png", dpi=300)
