import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.manifold import LocallyLinearEmbedding, TSNE
from umap import UMAP


def read_HMP_data(mat_path):
    Mmat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    data = np.asarray(Mmat['data'])

    return data

def show_PCA(X, filename=""):
    pca = PCA(n_components=3)
    Y = pca.fit_transform(X)

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2],
                s=5)

    if not filename:
        plt.show()
    else:
        fig.savefig(filename, dpi=300)
        plt.close(fig)

def show_UMAP(X, filename=""):
    umap = UMAP(n_components=3)
    Y = umap.fit_transform(X)

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2],
                s=5)

    if not filename:
        plt.show()
    else:
        fig.savefig(filename, dpi=300)
        plt.close(fig)

def show_tSNE(X, filename=""):
    tsne = TSNE(n_components=3)
    Y = tsne.fit_transform(X)

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2],
                s=5)

    if not filename:
        plt.show()
    else:
        fig.savefig(filename, dpi=300)
        plt.close(fig)

def show_LLE(X, filename=""):
    lle = LocallyLinearEmbedding(n_components=3)
    Y = lle.fit_transform(X)

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2],
                s=5)

    if not filename:
        plt.show()
    else:
        fig.savefig(filename, dpi=300)
        plt.close(fig)

#X = read_HMP_data("HMP/Curvature.mat")
X = read_HMP_data("HMP_50/Curvature.mat")

show_PCA(X, "hmp_50_pca.png")
show_UMAP(X, "hmp_50_umap.png")
show_tSNE(X, "hmp_50_tsne.png")
show_LLE(X, "hmp_50_lle.png")
