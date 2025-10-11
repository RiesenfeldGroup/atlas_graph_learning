from time import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from ripser import ripser
from gudhi import bottleneck_distance
from gudhi.wasserstein import wasserstein_distance
from tqdm import tqdm

from yao_utils import *

def informative_difference(dgm_fix, dgm_var, match):
	diffs = []
	for ind_fix, ind_var in match:
		if (ind_fix == -1) or (ind_var == -1):
			diffs.append(0)
		else:
			b_diff = dgm_fix[ind_fix, 0] - dgm_var[ind_var, 0]
			d_diff = dgm_fix[ind_fix, 1] - dgm_var[ind_var, 1]
			b_diff_abs = np.abs(b_diff)
			d_diff_abs = np.abs(d_diff)
			if b_diff_abs >= d_diff_abs:
				diffs.append(b_diff)
			else:
				diffs.append(d_diff)
	diffs = np.array(diffs)
	diffs_abs = np.abs(diffs)
	diff_inf = diff[np.argmax(diffs_abs)]
	return diff_inf

def standard_bottleneck_distance(Y_fix, Y_var, maxdim=2):
	rips_dict_fix = ripser(Y_fix, maxdim=maxdim)
	rips_dict_var = ripser(Y_var, maxdim=maxdim)
	dgms_fix = rips_dict_fix["dgms"]
	dgms_var = rips_dict_var["dgms"]
	return bottleneck_distance_zipping_dgms(dgms_fix, dgms_var)

def gradient_descent_on_bottleneck_distance(Y_fix, Y_var, maxdim=2, tol=1e-6,
						learning_rate=0.1):
	alpha = 0
	prev_dist = np.inf
	cond = False
	while not cond:
		Y_var_temp = np.exp(alpha) * Y_var
		rips_dict_fix = ripser(Y_fix, maxdim=maxdim)
		rips_dict_var = ripser(Y_var_temp, maxdim=maxdim)
		dgms_fix = rips_dict_fix["dgms"]
		dgms_var = rips_dict_var["dgms"]
		dists = []
		matches = []
		for dgm_fix, dgm_var in zip(dgms_fix, dgms_var):
			dist, match = wasserstein_distance(dgm_fix,
						dgm_var, matching=True)
			dists.append(dist)
			matches.append(match)
		dists = np.array(dists)
		dist_total = np.sqrt(np.sum(dists**2))
		if np.abs(prev_dist - dist_total) < tol:
			cond = True
		else:
			diff_infs = []
			for dgm_fix, dgm_var, match in zip(dgms_fix, dgms_var,
								matches):
				diff_inf = informative_difference(dgm_fix,
							dgm_var, match)
				diff_infs.append(diff_inf)
			diff_imp = diff_infs[np.argmax(np.abs(diff_infs))]
			alpha += learning_rate * diff_imp
	return dist_total, alpha

def get_diagrams(filenames, prefix="", maxdim=2, tol=1e-6,
			learning_rate=0.1):
	X = np.load("data/klein_dist/carlsson_points.npy")
	# Randomly select points from the Carlsson training points
	# for computing persistent homology
	np.random.seed(494)

	n_pts = 64*10
	#n_pts = 320

	n_pts_old, _ = X.shape
	to_keep = np.random.choice(n_pts_old, size=n_pts, replace=False)
	X_trim = X[to_keep, :]

	# Get appropriate alphas
	dists = []
	#alphas = []
	for filename in filenames:
		print(filename)
		Y = np.load(prefix+filename)
		try:
			Y_trim = Y[to_keep, :]
		except IndexError:
			np.random.seed(494)
			n_pts_old_temp, _ = Y.shape
			to_keep_temp = np.random.choice(n_pts_old_temp,
						size=n_pts,
						replace=False)
			Y_trim = Y[to_keep_temp, :]
		print(X.shape)
		print(X_trim.shape)
		print(Y.shape)
		print(Y_trim.shape)
		#dist, alpha = gradient_descent_on_bottleneck_distance(X_trim, Y_trim,
		#					maxdim=maxdim, tol=tol,
		#					learning_rate=learning_rate)
		dist = standard_bottleneck_distance(X_trim, Y_trim, maxdim=maxdim)
		dists.append(dist)
		#alphas.append(alpha)

		del Y, Y_trim, dist

	# Save appropriate diagrams
	#for filename, alpha in zip(filenames, alphas):
	for filename in filenames:
		print(filename)
		filename_pre = filename.split(".")[0]+"_dgm"
		Y = np.load(prefix+filename)
		try:
			Y_trim = Y[to_keep, :]
		except IndexError:
			np.random.seed(494)
			n_pts_old_temp, _ = Y.shape
			to_keep_temp = np.random.choice(n_pts_old_temp,
						size=n_pts,
						replace=False)
			Y_trim = Y[to_keep_temp, :]
		#Y_trim = np.exp(alpha) * Y[to_keep, :]
		del Y
		rips_dict = ripser(Y_trim, maxdim=maxdim)
		dgms = rips_dict["dgms"]
		del rips_dict
		for j, dgm in enumerate(dgms):
			np.save(prefix+filename_pre+"_"+str(j)+".npy", dgm)
		del dgms

def get_diagrams_for_klein(prefix=""):
	X = np.load("data/klein_dist/carlsson_points.npy")
	# Randomly select points from the Carlsson training points
	# for computing persistent homology
	np.random.seed(494)

	#n_pts = 64*10
	n_pts = 320

	n_pts_old, _ = X.shape
	to_keep = np.random.choice(n_pts_old, size=n_pts, replace=False)
	X_trim = X[to_keep, :]

	rips_dict = ripser(X_trim, maxdim=2)
	dgms = rips_dict["dgms"]
	for j, dgm in enumerate(dgms):
		np.save(prefix+"actual_dgm_"+str(j)+".npy", dgm)

def get_diagrams_for_atlas(prefix=""):
	data_dir = "data/klein_synthetic"

	# Create atlas-graph representation
	patches_pos = np.load(data_dir+"/patches_pos_razor_big.npy")
	patches_neg = np.load(data_dir+"/patches_neg_razor_big.npy")

	vecs_pos = []
	vecs_neg = []
	for j in range(patches_pos.shape[0]):
		vecs_pos.append(patches_pos[j, :, :].reshape(9))
		vecs_neg.append(patches_neg[j, :, :].reshape(9))
	Vecs_pos = np.vstack(vecs_pos)
	Vecs_neg = np.vstack(vecs_neg)

	ka = klein_atlas(Vecs_pos, Vecs_neg, dist=1.0,
			kernel_fun=lambda x: 1.0)

	# Sample points from charts
	# THE FOLLOWING IS GOOD FOR GETTING SALIENT H1 features
	#pts_per_chart = 10
	pts_per_chart = 5

	Y_pre = []
	start = time()
	for j_theta in range(ka.n_flags):
		for j_phi in range(ka.n_flags):
			chart = (j_theta, j_phi)
			rad = ka.rad_dict[chart]
			boundary_fun = ka.boundary_fun_dict[chart]
			for j_per in range(pts_per_chart):
				cond = True
				while cond:
					xi = rad * np.random.randn(2)
					f = boundary_fun(xi)
					#if np.linalg.norm(xi) <= rad:
					if f < 0:
						cond = False
				y = ka.xi_chart_to_ambient(xi, chart)
				Y_pre.append(y)
	print("Time elapsed: "+str(time() - start))

	Y = np.vstack(Y_pre)

	rips_dict = ripser(Y, maxdim=2)
	dgms = rips_dict["dgms"]

	# Save diagrams
	for j, dgm in enumerate(dgms):
		np.save(prefix+"atlas_dgms_"+str(j)+".npy", dgm)

def bottleneck_distance_zipping_dgms(dgms_1, dgms_2):
	dists = []
	for dgm_1, dgm_2 in zip(dgms_1, dgms_2):
		dist = bottleneck_distance(dgm_1, dgm_2)
		#dist = wasserstein_distance(dgm_1, dgm_2)
		dists.append(dist)
	dists = np.array(dists)
	return np.sqrt(np.sum(dists**2))

def standard_bottleneck_distance(Y_fix, Y_var, maxdim=2):
	rips_dict_fix = ripser(Y_fix, maxdim=maxdim)
	rips_dict_var = ripser(Y_var, maxdim=maxdim)
	dgms_fix = rips_dict_fix["dgms"]
	dgms_var = rips_dict_var["dgms"]
	return bottleneck_distance_zipping_dgms(dgms_fix, dgms_var)

def make_bottleneck_dist_mat(filenames, prefix=""):
	dgms_list = []
	# Get klein dgms
	print("Klein...")
	dgms_klein = []
	for j in range(3):
		dgms_klein.append(np.load(prefix+"actual_dgm_"+str(j)+".npy"))
	dgms_list.append(dgms_klein)
	# Get atlas dgms
	print("Atlas...")
	dgms_atlas = []
	for j in range(3):
		dgms_atlas.append(np.load(prefix+"atlas_dgms_"+str(j)+".npy"))
	dgms_list.append(dgms_atlas)
	# Get all other dgms
	print("Other representations...")
	for filename in tqdm(filenames):
		dgms = []
		filename_pre = filename.split(".")[0]+"_dgm"
		for j in range(3):
			dgm = np.load(prefix+filename_pre+"_"+str(j)+".npy")
			dgms.append(dgm)
		dgms_list.append(dgms)
	# Populate distance matrix
	print("Populating distance matrix...")
	n_models = len(dgms_list)
	dist_mat = np.zeros((n_models, n_models))
	for j in range(n_models):
		dgms_1 = dgms_list[j]
		for jj in range(j+1, n_models):
			dgms_2 = dgms_list[jj]
			#dist = wasserstein_distance(dgms_1, dgms_2)
			dist = bottleneck_distance_zipping_dgms(dgms_1,
							dgms_2)
			dist_mat[j, jj] = dist
			dist_mat[jj, j] = dist
	np.save(prefix+"bottleneck_dist_mat.npy", dist_mat)

def make_bottleneck_heatmap(labels, to_keep, prefix=""):
	dist_mat = np.load(prefix+"bottleneck_dist_mat.npy")
	to_keep_vec = np.array(to_keep).astype(bool)
	dist_mat_trim = dist_mat[to_keep_vec, :][:, to_keep_vec]

	fig = plt.figure(figsize=(5, 5))
	gs_len = 10
	gs = GridSpec(gs_len, gs_len)
	ax = fig.add_subplot(gs[1:-1, 1:-1])
	handle = ax.imshow(dist_mat_trim, cmap="hot", interpolation="nearest")
	cbar = fig.colorbar(handle, ax=ax)
	cbar.set_label("Aggregate Bottleneck Distance", fontsize=16, labelpad=7)

#	labels_kept = [labels[j] for j, kept in enumerate(to_keep) if kept]
	labels_kept = labels
	labels_dummy = [""] + labels_kept

	temp = ax.get_yticks()
	print(ax.get_yticks())
	#ax.set_yticks(list(range(-1, len(labels))))
	#ax.set_yticks(list(range(-1, len(labels)-1)))
	ax.set_yticks(list(range(len(labels_kept))))
	print(ax.get_yticks())
	#ax.set_yticklabels(labels_dummy, fontsize=12)
	ax.set_yticklabels(labels_kept, fontsize=12)

	ax.xaxis.set_ticks_position("top")
	print(ax.get_xticks())
	#ax.set_xticks(list(range(-1, len(labels)+1)))
	#ax.set_xticks(list(range(-1, len(labels)-1)))
	ax.set_xticks(list(range(len(labels_kept))))
	print(ax.get_xticks())
	#ax.set_xticklabels(labels_dummy, rotation=315, ha="right",
	#			rotation_mode="anchor", fontsize=12)
	ax.set_xticklabels(labels_kept, rotation=315, ha="right",
				rotation_mode="anchor", fontsize=12)
	fig.savefig(prefix+"bottleneck_heatmap.jpg", dpi=300)

#	plt.show()

get_diagrams_for_atlas(prefix="data/dim_red_outputs/")
get_diagrams_for_klein(prefix="data/dim_red_outputs/")

#filenames = ["pca_2.npy", "pca_5.npy", "tsne_2.npy", "umap_2.npy", "umap_5.npy"]
#filenames = ["pca_2.npy", "pca_5.npy", "umap_2.npy", "umap_5.npy"]
#filenames = ["isomap_2.npy", "isomap_5.npy", "lle_2.npy", "lle_5.npy",
#		"pca_2.npy", "pca_5.npy", "umap_2.npy", "umap_5.npy"]
filenames = ["isomap_2.npy", "lle_2.npy",
		"pca_2.npy", "umap_2.npy"]
get_diagrams(filenames, prefix="data/dim_red_outputs/")
make_bottleneck_dist_mat(filenames, prefix="data/dim_red_outputs/")

labels = ["Actual", "Atlas", "Isomap", "LLE",
		"PCA", "UMAP"]
to_keep = [1, 1, 1, 1, 1, 1]
make_bottleneck_heatmap(labels, to_keep, prefix="data/dim_red_outputs/")
