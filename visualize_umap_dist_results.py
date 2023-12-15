import pickle

import numpy as np
import matplotlib.pyplot as plt

dists_real = pickle.load(open("data/umap_dist/dists_real.pkl", "rb"))
dists_umap = pickle.load(open("data/umap_dist/dists_umap.pkl", "rb"))

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot()
ax.scatter(dists_real, dists_real, color="k")
ax.scatter(dists_real, dists_umap, color="r")
ax.set_title("UMAP")

plt.show()
