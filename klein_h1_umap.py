import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.gridspec import GridSpec
from ripser import ripser
from persim import plot_diagrams

# Load in grid of points on Carlsson manifold
X = np.load("data/klein_dist/carlsson_points.npy")

# Load in variable Y frm umap_dist_experiment.ipynb
Y_trim = np.load("data/umap_dist/Y_trim.npy", allow_pickle=True)

# Compute persistent homology
rips_dict = ripser(Y_trim, maxdim=2)
dgms = rips_dict["dgms"]

# Draw persistence diagram
fig = plt.figure(figsize=(3, 3))
gs_grid_len = 15
gs = GridSpec(gs_grid_len, gs_grid_len)
ax = fig.add_subplot(gs[2:-2, 2:-2])
plot_diagrams(dgms, legend=False, ax=ax)

# Set title
ax.set_title("UMAP")

# Change axis fontsizes
letters = ["x", "y"]
for let in letters:
    label = getattr(ax, "get_"+let+"label")()
    getattr(ax, "set_"+let+"label")(label, fontsize=12)
    ticks = getattr(ax, "get_"+let+"ticks")()
    getattr(ax, "set_"+let+"ticklabels")([str(np.rint(10*tick)/10) for tick in ticks], fontsize=12)

# Draw black outlines around points
path_collections = [item for item in ax.get_children() if isinstance(item, PathCollection)]
for pc in path_collections:
    pc.set_edgecolor("k")

fig.savefig("graphics/klein/homology/h2_umap.jpg")

plt.show()
