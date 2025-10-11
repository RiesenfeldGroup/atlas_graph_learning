import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from sklearn.manifold import Isomap
from sklearn.svc import SVC
from tqdm import tqdm

from yao_utils import *

# %%
# Load data for fitting PCA transform
X = np.load("data/klein_dist/carlsson_points.npy")

# Subsample points until a little under 4G memory is used
n_pts = 20000
# n_pts = 10000
inds_oi = np.random.choice(int(1e6), size=n_pts)
X = X[inds_oi, :]

# %%
# Perform PCA
isomap = Isomap()
Y = isomap.fit_transform(X)

# %%
# Delete X to save memory
del(X)

# %%
data_dir="data/klein_synthetic"

patches_pos = np.load(data_dir+"/patches_pos_razor_big.npy")
patches_neg = np.load(data_dir+"/patches_neg_razor_big.npy")

thetas_pos = np.load(data_dir+"thetas_pos_razor_big.npy")
phis_pos = np.load(data_dir+"phis_pos_razor_big.npy")
thetas_neg = np.load(data_dir+"thetas_neg_razor_big.npy")
phis_neg = np.load(data_dir+"phis_neg_razor_big.npy")

vecs_pos = []
vecs_neg = []
for j in range(patches_pos.shape[0]):
    vecs_pos.append(patches_pos[j, :, :].reshape(9))
    vecs_neg.append(patches_neg[j, :, :].reshape(9))
Vecs_pos = np.vstack(vecs_pos)
Vecs_neg = np.vstack(vecs_neg)

# %%
Y_pos = isomap.transform(Vecs_pos)
Y_neg = isomap.transform(Vecs_neg)

#fig = plt.figure(figsize=(10, 10))
#ax = fig.add_subplot()
#
#ax.scatter(Y_pos[:, 0], Y_pos[:, 1], color="r")
#ax.scatter(Y_neg[:, 0], Y_neg[:, 1], color="k")
#
#ax.set_title("Isomap")
#
#fig.savefig("rpb_comparison_isomap.png", dpi=300)
#
#plt.close(fig)

Y_tot = np.vstack([Y_pos, Y_neg])
labels = Y_pos.shape[0] * [1] + Y_neg.shape[0] * [0]
svc = SVC(kernel="linear")
svc.fit(Y_tot, labels)

scores = np.abs(Y @ svc.coef_ + svc.coef0_)
inds = list(range(len(scores)))
inds.sort(key=lambda x: scores[x])

n_pts = 1000
X_oi = X[inds[:n_pts], :]

thetas_oi = []
phis_oi = []
for j in range(n_pts):
    x = X_oi[j, :]
    theta, phi = find_closest_theta_phi_brute(x)
    thetas_oi.append(theta)
    phis_oi.append(phi)

np.save("isomap_boundary_thetas.npy", thetas_oi)
np.save("isomap_boundary_phis.npy", thetas_oi)
