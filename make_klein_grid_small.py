import os

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import euclidean_distances
from tqdm import tqdm

from yao_utils import klein_atlas, find_closest_theta_phi_brute, k_from_theta_phi
from klein_graphic_utils import *

# Use LaTeX
plt.rcParams.update({"text.usetex": True})

def format_str_from_ratio(num, denom):
	gcd = np.gcd(num, denom)
	num_eff = np.int64(num / gcd)
	denom_eff = np.int64(denom / gcd)
	if num_eff == 0:
		return "0"
	elif denom_eff == 1:
		return "\pi"
	elif num_eff == 1:
		return "\pi/"+str(denom_eff)
	else:
		return str(num_eff)+"\pi/"+str(denom_eff)

# Constants to be used throughout the notebook
twopi = 2*np.pi
vals = [-1, 0, 1]
rad = 1.2
n_flags = 4
theta_flags = np.linspace(0, np.pi, n_flags, endpoint=False)
phi_flags = np.linspace(0, twopi, n_flags, endpoint=False)

flag_dict = {}
flag_dict_covariant = {}
for j_theta in range(n_flags):
	for j_phi in range(n_flags):
		theta = theta_flags[j_theta]
		phi = phi_flags[j_phi]
		k = k_from_theta_phi(theta, phi)
		flag_dict[(j_theta, j_phi)] = (theta, phi)
		patch = np.zeros((3, 3))
		for jx, x in enumerate(vals):
			for jy, y in enumerate(vals):
				patch[jx, jy] = k(x, y)
		flag_dict_covariant[(j_theta, j_phi)] = patch.reshape(9)

# Load in data
data_dir = "data/klein_synthetic"
thetas = np.load(data_dir+"/klein_uniform_thetas_10000.npy")
phis = np.load(data_dir+"/klein_uniform_phis_10000.npy")
Vecs = np.load(data_dir+"/klein_uniform_10000.npy")

patches = []
for vec in Vecs:
	patches.append(vec.reshape(3, 3))
patches = np.stack(patches)

# Massage patches into 9-vectors
n_pts = len(thetas)
vecs = []
for j in range(n_pts):
	patch = patches[j, :, :]
	vecs.append(patch.reshape(9))
Vecs = np.vstack(vecs)

fig_dir = "carlsson_panes"
if not os.path.isdir(fig_dir):
	os.system(f"mkdir {fig_dir}")

### Klein bottle panes
sides = ["top", "bottom", "left", "right"]
fig = plt.figure(figsize=(10, 10))
bool_dict = {}
for j_theta, theta in enumerate(theta_flags):
	for j_phi, phi in enumerate(phi_flags):
		center = flag_dict_covariant[(j_theta, j_phi)]
		Center = center.reshape(1, 9)
		dist_vec = euclidean_distances(Center, Vecs)[0, :]
		bool_vec = dist_vec <= rad
		bool_dict[(j_theta, j_phi)] = bool_vec
		theta_in = thetas[bool_vec]
		theta_out = thetas[~bool_vec]
		phi_in = phis[bool_vec]
		phi_out = phis[bool_vec]

		x_in = []
		y_in = []
		z_in = []
		for theta, phi in zip(theta_in, phi_in):
			u, v = theta_phi_to_uv(theta, phi)
			x, y, z = u_v_to_xyz(u, v)
			x_in.append(x)
			y_in.append(y)
			z_in.append(z)
		x_out = []
		y_out = []
		z_out = []
		for theta, phi in zip(theta_out, phi_out):
			u, v = theta_phi_to_uv(theta, phi)
			x, y, z = u_v_to_xyz(u, v)
			x_out.append(x)
			y_out.append(y)
			z_out.append(z)

		#ax_faux = fig.add_subplot(9, 9, 63-9*j_theta+j_phi+2)
		ax_faux = fig.add_subplot(5, 5, 15-5*j_theta+j_phi+2)
		for side in sides:
			ax_faux.spines[side].set_color("white")
		ax_faux.set_xticks([])
		ax_faux.set_yticks([])

		if j_theta == 0:
			label_str = format_str_from_ratio(j_phi, 4)
			ax_faux.set_xlabel(r"$\theta="+label_str+"$", rotation=90,
						fontsize=32)
		if j_phi == 0:
			label_str = format_str_from_ratio(j_theta, 2)
			ax_faux.set_ylabel(r"$\phi="+label_str+"$", rotation=0,
						fontsize=32, labelpad=10,
						ha="right", va="center")

		#ax = fig.add_subplot(9, 9, 63-9*j_theta+j_phi+2,
		#			projection="3d")
		ax = fig.add_subplot(5, 5, 15-5*j_theta+j_phi+2,
					projection="3d")
		draw_klein_bottle(ax)
		ax.scatter(x_in, y_in, z_in, c="b", marker="o")
		ax.set_xticks([])
		ax.set_yticks([])
		ax.set_zticks([])

#plt.show()
fig.savefig(fig_dir+"/klein_panes_small.jpg")
plt.close(fig)

### Polar panes
fig = plt.figure(figsize=(10, 10))
for j_theta, theta in enumerate(theta_flags):
	for j_phi, phi in enumerate(phi_flags):
		bool_vec = bool_dict[(j_theta, j_phi)]
		theta_in = thetas[bool_vec]
		theta_out = thetas[~bool_vec]
		phi_in = phis[bool_vec]
		phi_out = phis[~bool_vec]

		#ax = fig.add_subplot(9, 9, 63-9*j_theta+j_phi+2)
		ax = fig.add_subplot(5, 5, 15-5*j_theta+j_phi+2)
		ax.scatter(theta_in, phi_in, c="b", marker="o", zorder=10)
		ax.scatter(theta_out, phi_out, c="r", marker="o", zorder=0)
		ax.set_xticks([])
		ax.set_yticks([])

		if j_theta == 0:
			label_str = format_str_from_ratio(j_phi, 4)
			ax.set_xlabel(r"$\theta="+label_str+"$", rotation=90,
					fontsize=32)
		if j_phi == 0:
			label_str = format_str_from_ratio(j_theta, 2)
			ax.set_ylabel(r"$\phi="+label_str+"$", rotation=0,
					fontsize=32, labelpad=10,
					ha="right", va="center")

#plt.show()
fig.savefig(fig_dir+"/polar_panes_small.jpg")
plt.close(fig)

### Patch panes
fig = plt.figure(figsize=(10, 10))
for j_theta, theta in enumerate(theta_flags):
	for j_phi, phi in enumerate(phi_flags):
		patch = theta_phi_to_patch(theta, phi)
		#ax = fig.add_subplot(8, 8, 56-8*j_theta+j_phi+1)
		#ax = fig.add_subplot(9, 9, 63-9*j_theta+j_phi+2)
		ax = fig.add_subplot(5, 5, 15-5*j_theta+j_phi+2)
		draw_image_patch(patch, ax)

		if j_theta == 0:
			label_str = format_str_from_ratio(j_phi, 4)
			ax.set_xlabel(r"$\theta="+label_str+"$", rotation=90,
					fontsize=32)
		if j_phi == 0:
			label_str = format_str_from_ratio(j_theta, 2)
			ax.set_ylabel(r"$\phi="+label_str+"$", rotation=0,
					fontsize=32, labelpad=10,
					ha="right", va="center")

#plt.show()
fig.savefig(fig_dir+"/patch_panes_small.jpg")
plt.close(fig)
