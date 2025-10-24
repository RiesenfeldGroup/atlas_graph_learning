from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np


#plt.rcParams["text.usetex"] = True

class_dir = "data/klein_synthetic"
read_dir = "data/polar_boundaries"
methods = ["isomap", "lle", "pca", "umap"]
titles = ["Isomap", "LLE", "PCA", "UMAP"]

thetas_pos = np.load(f"{class_dir}/thetas_pos_razor_big.npy")
phis_pos = np.load(f"{class_dir}/phis_pos_razor_big.npy")
thetas_neg = np.load(f"{class_dir}/thetas_neg_razor_big.npy")
phis_neg = np.load(f"{class_dir}/phis_neg_razor_big.npy")

fw = 10
fh = 2.5

gs_scale = 10
gw = gs_scale * fw
gh = int(gs_scale * fh)

gb = 2

pw = int(gw / 4)
ph = gh

fig = plt.figure(figsize=(fw, fh))
gs = GridSpec(gh, gw)

axs = []

for j in range(4):
    axs.append(fig.add_subplot(gs[gb:(-gb), (gb + pw * j) : (pw * (j + 1) - gb)]))

for method, ax in zip(methods, axs):
    ax.scatter(thetas_pos, phis_pos, color="r")
    ax.scatter(thetas_neg, phis_neg, color="k")

    thetas_bou = np.load(f"{read_dir}/{method}_boundary_thetas.npy")
    phis_bou = np.load(f"{read_dir}/{method}_boundary_phis.npy")

    ax.scatter(thetas_bou, phis_bou, color="b")

fs_label = 14
fs_ticks = 12
labelpad = -2
for j, ax in enumerate(axs):
    if j == 0:
        ax.set_yticks([0, 2 * np.pi])
        ax.set_yticklabels([r"0", r"$2\pi$"], fontsize=fs_ticks)
        ax.set_ylabel(r"$\phi$", fontsize=fs_label, labelpad=labelpad)
    else:
        ax.set_yticks([])
    ax.set_xticks([0, np.pi])
    ax.set_xticklabels([r"0", r"$\pi$"], fontsize=fs_ticks)
    ax.set_xlabel(r"$\theta$", fontsize=fs_label, labelpad=labelpad)
    ax.set_title(titles[j])

# plt.show()

fig.savefig("boundaries_comparison.png", dpi=300)
plt.close(fig)

# Create legend
fig = plt.figure(figsize=(2.5, 2.5))
ax = fig.add_subplot()

legend_elements = [
    Patch(facecolor="k", edgecolor="k", label="convex"),
    Patch(facecolor="r", edgecolor="r", label="concave"),
    Patch(facecolor="b", edgecolor="b", label="learned boundary"),
]

ax.legend(handles=legend_elements, loc="center")
ax.set_axis_off()

plt.savefig("boundary_legend.png", dpi=300)
plt.close(fig)
