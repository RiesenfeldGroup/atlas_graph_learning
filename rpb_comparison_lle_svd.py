import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.svm import SVC
from tqdm import tqdm

from yao_utils import *

# %%
# Load data for fitting LLE transform
X = np.load("data/klein_dist/carlsson_points.npy")

# %%
# Perform LLE
lle = LocallyLinearEmbedding()
Y = lle.fit_transform(X)

# %%
data_dir="data/klein_synthetic"
save_dir="data/polar_boundaries"

patches_pos = np.load(data_dir+"/patches_pos_razor_big.npy")
patches_neg = np.load(data_dir+"/patches_neg_razor_big.npy")

thetas_pos = np.load(data_dir+"/thetas_pos_razor_big.npy")
phis_pos = np.load(data_dir+"/phis_pos_razor_big.npy")
thetas_neg = np.load(data_dir+"/thetas_neg_razor_big.npy")
phis_neg = np.load(data_dir+"/phis_neg_razor_big.npy")

vecs_pos = []
vecs_neg = []
for j in range(patches_pos.shape[0]):
    vecs_pos.append(patches_pos[j, :, :].reshape(9))
    vecs_neg.append(patches_neg[j, :, :].reshape(9))
Vecs_pos = np.vstack(vecs_pos)
Vecs_neg = np.vstack(vecs_neg)

# %%
Y_pos = lle.transform(Vecs_pos)
Y_neg = lle.transform(Vecs_neg)

#fig = plt.figure(figsize=(10, 10))
#ax = fig.add_subplot()
#
#ax.scatter(Y_pos[:, 0], Y_pos[:, 1], color="r")
#ax.scatter(Y_neg[:, 0], Y_neg[:, 1], color="k")
#
#ax.set_title("LLE")
#
#fig.savefig("rpb_comparison_lle.png", dpi=300)
#
#plt.show()

Y_tot = np.vstack([Y_pos, Y_neg])
labels = Y_pos.shape[0] * [1] + Y_neg.shape[0] * [0]
svc = SVC(kernel="linear")
svc.fit(Y_tot, labels)

scores = np.abs(Y @ svc.coef_.reshape(-1) + svc.coef0)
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

np.save(f"{save_dir}/lle_boundary_thetas.npy", thetas_oi)
np.save(f"{save_dir}/lle_boundary_phis.npy", thetas_oi)
