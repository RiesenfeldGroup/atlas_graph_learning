import json
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.manifold import LocallyLinearEmbedding, TSNE
from umap import UMAP


filenames = []
for filename in os.listdir("."):
    if ".npy" in filename:
        filenames.append(filename)

with open("hmp_colors.json", "r") as file:
    colors = json.load(file)

for filename in filenames:
#    if ("12" not in filename) and ("flat" not in filename):
    if ("gentle" in filename) and ("flat" not in filename):
#    if True:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(projection="3d")

        Y = np.load(filename)
        ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2],
                    s=5, color=colors)
        ax.set_title(filename)

        savename = filename.replace(".npy", ".png")
        fig.savefig(savename, dpi=300)
        plt.close(fig)
