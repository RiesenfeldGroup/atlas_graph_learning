import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.metrics.pairwise import euclidean_distances


def read_HMP_data(mat_path):
    Mmat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    data = np.asarray(Mmat['data'])

    return data

with open("hmp_colors.json", "r") as file:
    hmp_colors = json.load(file)

mat_path = "HMP_gentle/Curvature.mat"
X = read_HMP_data(mat_path)
n_pts, d = X.shape

feat_dir = "top_feats_30-nn"
n_feats = 100

Y_tsne = np.load("hmp_gentle_8-nn_tsne.npy")

for j in range(n_feats):
    Y_close = []

    X_feat = np.load(f"{feat_dir}/top_feat_{j}.npy")
    len_feat, _ = X_feat.shape

    dist_feat_to_total = euclidean_distances(X_feat, X)
    for jj in range(len_feat):
        dist_vec = dist_feat_to_total[jj, :]
        inds = list(range(n_pts))
        inds.sort(key=lambda x: dist_vec[x])

        ind = inds[0]
        y_close = Y_tsne[ind, :]
        Y_close.append(y_close)

    Y_close = np.vstack(Y_close)
    Y_glued = np.vstack([Y_close[0, :], Y_close[-1, :]])

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(projection="3d")
    ax.set_title(f"Feature Index: {j}")

    ax.scatter(Y_tsne[:, 0], Y_tsne[:, 1], Y_tsne[:, 2],
                s=5, color=hmp_colors)

    ax.plot3D(Y_close[:, 0], Y_close[:, 1], Y_close[:, 2],
                color="k", marker="s")
    ax.plot3D(Y_glued[:, 0], Y_glued[:, 1], Y_glued[:, 2],
                color="k", marker="s")

    plt.show()
