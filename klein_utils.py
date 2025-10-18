import os
import itertools as it
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import colormaps
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable
import sympy as sp
import imageio as im
from tqdm import tqdm

from yao_utils import klein_atlas, find_closest_theta_phi_brute

plt.rcParams.update({"text.usetex": True,
                        "text.latex.preamble": r"\usepackage{amsfonts}"})

# Klein bottle constants
a = 3.0
b = 4.0
c = 2.0

# SymPy terms
### Values for evaluation
vals = [-1.0, 0.0, 1.0]
### Define atom variables
sp.var("x,y,t,p", real=True)
### Trigonometric terms
cost = sp.cos(t)
sint = sp.sin(t)
cosp = sp.cos(p)
sinp = sp.sin(p)
### Left and right summands of injection into function-space
left_summand = cosp * (x*cost + y*sint)**2
right_summand = sinp * (x*cost + y*sint)
### Injection into function-space
k = left_summand + right_summand
vals_sqr = list(it.product(vals, vals))
### R^9 vector as list
k_list = []
for x_0, y_0 in vals_sqr:
	k_list.append(k.subs({x: x_0, y: y_0}, simultaneous=True))
### R^9 vector as SymPy matrix
k9 = sp.ImmutableMatrix(k_list)
### Lambdify k9
k9_fun = sp.lambdify([t, p], k9)

# Cmaps
cmap_gray = plt.get_cmap("gray")

def draw_klein_bottle(ax, show_mesh=False, alpha=0.3):
	if show_mesh:
		edgecolor = "k"
	else:
		edgecolor = None
	n_us = 40
	n_vs = 40
	u_1 = np.linspace(0, np.pi, n_us)
	u_2 = np.linspace(np.pi, 2*np.pi, n_us)
	v = np.linspace(0, 2*np.pi, n_vs)
	U_1, V_1 = np.meshgrid(u_1, v)
	U_2, V_2 = np.meshgrid(u_2, v)
	sinU_1 = np.sin(U_1)
	cosU_1 = np.cos(U_1)
	sinV_1 = np.sin(V_1)
	cosV_1 = np.cos(V_1)
	sinU_2 = np.sin(U_2)
	cosU_2 = np.cos(U_2)
	sinV_2 = np.sin(V_2)
	cosV_2 = np.cos(V_2)
	r_1 = c*(1.0 - cosU_1/2)
	r_2 = c*(1.0 - cosU_2/2)
	X_1 = (a*(1 + sinU_1) + r_1*cosV_1)*cosU_1
	Y_1 = (b + r_1*cosV_1)*sinU_1
	Z_1 = r_1*sinV_1
	X_2 = a*(1 + sinU_2)*cosU_2 - r_2*cosV_2
	Y_2 = b*sinU_2
	Z_2 = r_2*sinV_2

	ax.plot_surface(X_1, Y_1, Z_1, alpha=alpha, color="grey", edgecolor=edgecolor)
	ax.plot_surface(X_2, Y_2, Z_2, alpha=alpha, color="grey", edgecolor=edgecolor)

def draw_image_patch(patch, ax):
	# Draw patch
	ax.matshow(patch, cmap=cmap_gray)
	# Format axes
	ax.set_xticks([])
	ax.set_yticks([])

def theta_phi_to_patch(theta, phi):
	vec = k9_fun(theta, phi).reshape(9)
	patch = vec.reshape(3, 3)
	return patch

"""
polar_xticks = np.linspace(0, np.pi, 5)
polar_yticks = np.linspace(0, 2*np.pi, 5)
polar_xlabels = [r"0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"]
polar_ylabels = [r"0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]
"""
polar_xticks = [0, np.pi]
polar_yticks = [0, 2*np.pi]
polar_xlabels = [r"0", r"$\pi$"]
polar_ylabels = [r"0", r"$2\pi$"]

def format_polar_axes(ax):
	ax.set_xlim(0, np.pi)
	ax.set_ylim(0, 2*np.pi)
	ax.set_xticks(polar_xticks)
	ax.set_yticks(polar_yticks)
	ax.set_xticklabels(polar_xlabels, fontsize=30)
	ax.set_yticklabels(polar_ylabels, fontsize=30)
	ax.set_xlabel(r"$\theta$", fontsize=36, labelpad=-7)
	ax.set_ylabel(r"$\phi$", fontsize=36, rotation=0)

def make_zig_zag_gif(png_dir="graphics/klein/klein_path", filename="klein_path.gif"):
	# Bleach PNG directory
	cwd = os.getcwd()
	true_dir = "/".join([cwd, png_dir])
	for file in os.listdir(true_dir):
		if ".jpg" in file:
			os.remove("/".join([true_dir, file]))
	# Counter of number of images made
	ind = 0
	# Make vertical movement
	theta = np.pi/4
	n_phis = 100
	phis = np.linspace(np.pi/2, 3*np.pi/2, n_phis)
	for j, phi in tqdm(enumerate(phis)):
		fig = plt.figure(figsize=(10, 5))
		ax1 = fig.add_subplot(121)
		ax2 = fig.add_subplot(122)
		ax1.plot([theta], [phi], "ro")
		format_polar_axes(ax1)
		patch = theta_phi_to_patch(theta, phi)
		draw_image_patch(patch, ax2)
		fig.savefig(true_dir+"/"+str(j)+".jpg")
		plt.close(fig)
		ind += 1
	# Make horizontal movement
	n_thetas = 200
	thetas = np.linspace(np.pi/4, 5*np.pi/4, n_thetas)
	phi_upper = 3*np.pi/2
	phi_lower = np.pi/2
	for j, theta in tqdm(enumerate(thetas)):
		fig = plt.figure(figsize=(10, 5))
		ax1 = fig.add_subplot(121)
		ax2 = fig.add_subplot(122)
		if theta <= np.pi:
			theta_eff = theta
			phi_eff = phi_upper
		else:
			theta_eff = theta % np.pi
			phi_eff = phi_lower
		ax1.plot([theta_eff], [phi_eff], "ro")
		format_polar_axes(ax1)
		patch = theta_phi_to_patch(theta_eff, phi_eff)
		draw_image_patch(patch, ax2)
		fig.savefig(true_dir+"/"+str(j+n_phis)+".jpg")
		plt.close(fig)
		ind += 1
	# Make GIF
	with im.get_writer(true_dir+"/"+filename, mode="I") as writer:
		for j in tqdm(range(ind)):
			image = im.imread(true_dir+"/"+str(j)+".jpg")
			writer.append_data(image)

def make_pos_gif(png_dir="graphics/klein/pos_path", filename="pos_path.gif"):
	# Bleach PNG directory
	cwd = os.getcwd()
	true_dir = "/".join([cwd, png_dir])
	for file in os.listdir(true_dir):
		if ".jpg" in file:
			os.remove("/".join([true_dir, file]))
	# Counter of number of images made
	ind = 0
	# Precompute arctangents
	atan2 = np.arctan(2)
	tpma2 = 2*np.pi - atan2
	# Make PNGs for GIF
	phi_upper = 2*np.pi
	phi_lower = 0.0
	n_thetas = 100
	thetas = np.linspace(0, np.pi, n_thetas)
	for j, theta in tqdm(enumerate(thetas)):
		fig = plt.figure(figsize=(10, 5))
		ax1 = fig.add_subplot(121)
		ax2 = fig.add_subplot(122)
		ax1.plot([theta], [phi_upper], "ro")
		ax1.plot([theta], [phi_lower], "ro")
		format_polar_axes(ax1)
		rect_upper = Rectangle((0, tpma2), np.pi, atan2,
				alpha=0.3, color="r")
		rect_lower = Rectangle((0, 0), np.pi, atan2,
				alpha=0.3, color="r")
		ax1.add_patch(rect_upper)
		ax1.add_patch(rect_lower)
		patch = theta_phi_to_patch(theta, phi_lower)
		draw_image_patch(patch, ax2)
		fig.savefig(true_dir+"/"+str(j)+".jpg")
		plt.close(fig)
		ind += 1
	# Make GIF
	with im.get_writer(true_dir+"/"+filename, mode="I") as writer:
		for j in tqdm(range(ind)):
			image = im.imread(true_dir+"/"+str(j)+".jpg")
			writer.append_data(image)

def make_neg_gif(png_dir="graphics/klein/neg_path", filename="neg_path.gif"):
	# Bleach PNG directory
	cwd = os.getcwd()
	true_dir = "/".join([cwd, png_dir])
	for file in os.listdir(true_dir):
		if ".jpg" in file:
			os.remove("/".join([true_dir, file]))
	# Counter of number of images made
	ind = 0
	# Precompute arctangents
	atan2 = np.arctan(2)
	pma2 = np.pi - atan2
	ppa2 = np.pi + atan2
	tatan2 = 2 * atan2
	# Make PNGs for GIF
	phi = np.pi
	n_thetas = 100
	thetas = np.linspace(0, np.pi, n_thetas)
	for j, theta in tqdm(enumerate(thetas)):
		fig = plt.figure(figsize=(10, 5))
		ax1 = fig.add_subplot(121)
		ax2 = fig.add_subplot(122)
		ax1.plot([theta], [phi], "go")
		format_polar_axes(ax1)
		rect = Rectangle((0, pma2), np.pi, tatan2,
				alpha=0.3, color="g")
		ax1.add_patch(rect)
		patch = theta_phi_to_patch(theta, phi)
		draw_image_patch(patch, ax2)
		fig.savefig(true_dir+"/"+str(j)+".jpg")
		plt.close(fig)
		ind += 1
	# Make GIF
	with im.get_writer(true_dir+"/"+filename, mode="I") as writer:
		for j in tqdm(range(ind)):
			image = im.imread(true_dir+"/"+str(j)+".jpg")
			writer.append_data(image)
def u_v_to_xyz(u, v):
	sinu = np.sin(u)
	cosu = np.cos(u)
	sinv = np.sin(v)
	cosv = np.cos(v)
	r = c*(1.0 - cosu/2)
	if u <= np.pi:
		x = (a*(1 + sinu) + r*cosv)*cosu
		y = (b + r*cosv)*sinu
		z = r*sinv
	else:
		x = a*(1 + sinu)*cosu - r*cosv
		y = b*sinu
		z = r*sinv
	return x, y, z

def theta_phi_to_uv(theta, phi):
	u = 2*theta
	v = (phi - np.pi/2) % (2*np.pi)
	return u, v

def draw_pos_and_neg_paths():
	n_thetas = 200
	thetas = np.linspace(0, np.pi, n_thetas)
	phi_pos = 0.0
	phi_neg = np.pi
	us_pos = []
	vs_pos = []
	us_neg = []
	vs_neg = []
	for theta in tqdm(thetas):
		u_pos, v_pos = theta_phi_to_uv(theta, phi_pos)
		u_neg, v_neg = theta_phi_to_uv(theta, phi_neg)
		us_pos.append(u_pos)
		vs_pos.append(v_pos)
		us_neg.append(u_neg)
		vs_neg.append(v_neg)
	xs_pos = []
	ys_pos = []
	zs_pos = []
	for u, v in tqdm(zip(us_pos, vs_pos)):
		x, y, z = u_v_to_xyz(u, v)
		xs_pos.append(x)
		ys_pos.append(y)
		zs_pos.append(z)
	xs_neg = []
	ys_neg = []
	zs_neg = []
	for u, v in tqdm(zip(us_neg, vs_neg)):
		x, y, z = u_v_to_xyz(u, v)
		xs_neg.append(x)
		ys_neg.append(y)
		zs_neg.append(z)
	print("Draw positive path")
	fig = plt.figure(figsize=(10, 5))
	ax1 = fig.add_subplot(121)
	ax2 = fig.add_subplot(122, projection="3d")
	ax1.scatter(thetas, [phi_pos]*n_thetas, color="g")
	ax1.scatter(thetas, [2*np.pi]*n_thetas, color="g")
	format_polar_axes(ax1)
	draw_klein_bottle(ax2)
	ax2.plot(xs_pos, ys_pos, zs_pos, color="g")
	fig.savefig("graphics/klein/pos_path.jpg")
	plt.close(fig)
	print("Draw negative path")
	fig = plt.figure(figsize=(10, 5))
	ax1 = fig.add_subplot(121)
	ax2 = fig.add_subplot(122, projection="3d")
	ax1.scatter(thetas, [phi_neg]*n_thetas, color="b")
	format_polar_axes(ax1)
	draw_klein_bottle(ax2)
	ax2.plot(xs_neg, ys_neg, zs_neg, color="b")
	fig.savefig("graphics/klein/neg_path.jpg")
	plt.close(fig)

def single_point_and_patch(theta, phi, filename):
	# Initialize figure and axes
	fig = plt.figure(figsize=(10, 5))
	ax1 = fig.add_subplot(121)
	ax2 = fig.add_subplot(122)
	# Draw point
	ax1.scatter([theta], [phi], color="r")
	if phi == 0.0:
		ax1.scatter([theta], [2*np.pi], color="r")
	format_polar_axes(ax1)
	# Draw patch
	patch = theta_phi_to_patch(theta, phi)
	draw_image_patch(patch, ax2)
	# Save figure
	fig.savefig(filename)
	# Close figure
	plt.close(fig)

def rotating_klein_bottle():
	# Save directory
	png_dir = "graphics/klein/rotating_bottle/"
	# Create PNG per angle of rotation
	azims = np.arange(0, 360, 2)
	# Count number of PNGs
	ind = 0
	# Strings for axis manipulation
	letters = ["x", "y", "z"]
	for j, azim in tqdm(enumerate(azims)):
		# Initialize figure and axes
		fig = plt.figure(figsize=(10, 10))
		ax = fig.add_subplot(projection="3d")
		draw_klein_bottle(ax, show_mesh=True)
		ax.azim = azim
		for let in letters:
			ticks = getattr(ax, "get_"+let+"ticks")()
			labels = [""]*len(ticks)
			getattr(ax, "set_"+let+"ticklabels")(labels)
		# Save graphic
		fig.savefig(png_dir+str(j)+".jpg")
		plt.close(fig)
		ind += 1
	# Save GIF
	with im.get_writer(png_dir+"rotating_bottle.gif", mode="I") as writer:
		for j in tqdm(range(ind)):
			image = im.imread(png_dir+str(j)+".jpg")
			writer.append_data(image)

def draw_pos_and_neg_path_scatters():
	# Initializing klein_atlas instance
	### Read in data
	data_dir = "data/klein_synthetic"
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
	# Read in stored paths
	#Xi_pos = np.load("data/stored_paths/xi_pos.npy")
	#Chart_pos = np.load("data/stored_paths/chart_pos.npy")
	#Xi_neg = np.load("data/stored_paths/xi_neg.npy")
	#Chart_neg = np.load("data/stored_paths/chart_neg.npy")
	# Load in patches
	thetas_pos = np.load(data_dir+"/thetas_pos_razor_big.npy")
	phis_pos = np.load(data_dir+"/phis_pos_razor_big.npy")
	thetas_neg = np.load(data_dir+"/thetas_neg_razor_big.npy")
	phis_neg = np.load(data_dir+"/phis_neg_razor_big.npy")
	# Preprocess stored paths
	"""
	xi_pos_list = []
	chart_pos_list = []
	xi_neg_list = []
	chart_neg_list = []
	for j in range(Xi_pos.shape[0]):
		xi_pos_list.append(Xi_pos[j, :])
		chart_pos_list.append(tuple(Chart_pos[j, :]))
		xi_neg_list.append(Xi_neg[j, :])
		chart_neg_list.append(tuple(Chart_neg[j, :]))
	"""
	x9_pos_list = []
	for theta, phi in tqdm(zip(thetas_pos, phis_pos)):
		x9_pos_list.append(k9_fun(theta, phi).reshape(9))
	"""
	for xi, chart in zip(xi_pos_list, chart_pos_list):
		x9_pos_list.append(ka.xi_chart_to_ambient(xi, chart))
	"""
	x9_neg_list = []
	for theta, phi in tqdm(zip(thetas_neg, phis_neg)):
		x9_neg_list.append(k9_fun(theta, phi).reshape(9))
	"""
	for xi, chart in zip(xi_neg_list, chart_neg_list):
		x9_neg_list.append(ka.xi_chart_to_ambient(xi, chart))
	theta_pos_list = []
	phi_pos_list = []
	for x in x9_pos_list:
		theta, phi = find_closest_theta_phi_brute(x)
		theta_pos_list.append(theta)
		phi_pos_list.append(phi)
	theta_neg_list = []
	phi_neg_list = []
	for x in x9_neg_list:
		theta, phi = find_closest_theta_phi_brute(x)
		theta_neg_list.append(theta)
		phi_neg_list.append(phi)
	"""
	x_pos_list = []
	y_pos_list = []
	z_pos_list = []
	for theta, phi in zip(thetas_pos, phis_pos):
		u, v = theta_phi_to_uv(theta, phi)
		x, y, z = u_v_to_xyz(u, v)
		x_pos_list.append(x)
		y_pos_list.append(y)
		z_pos_list.append(z)
	x_neg_list = []
	y_neg_list = []
	z_neg_list = []
	for theta, phi in zip(thetas_neg, phis_neg):
		u, v = theta_phi_to_uv(theta, phi)
		x, y, z = u_v_to_xyz(u, v)
		x_neg_list.append(x)
		y_neg_list.append(y)
		z_neg_list.append(z)
	# Actually do Matplotlib stuff
	print("Draw positive path")
	fig = plt.figure(figsize=(10, 5))
	gs_len = 10
	gs = GridSpec(gs_len, 2*gs_len)
	ax1 = fig.add_subplot(gs[1:-1, 1:(gs_len-1)])
	ax2 = fig.add_subplot(122, projection="3d")
	ax1.scatter(thetas_pos, phis_pos, color="r")
	format_polar_axes(ax1)
	draw_klein_bottle(ax2)
	rgb_map = colormaps["viridis"]
	n_iters = len(x_pos_list)
	"""
	for ind in tqdm(range(n_iters)):
		rgb = rgb_map(ind / n_iters)[:-1]
		ax2.scatter([x_pos_list[ind]],
				[y_pos_list[ind]],
				[z_pos_list[ind]],
				color=rgb)
	"""
	ax2.scatter(x_pos_list, y_pos_list, z_pos_list, color="r")
	letters = ["x", "y", "z"]
	for let in letters:
		ticks = getattr(ax2, "get_"+let+"ticks")()
		getattr(ax2, "set_"+let+"ticklabels")(["" for item in ticks])
	fig.savefig("graphics/klein/pos_path_scatter_ideal.jpg")
	plt.close(fig)
	print("Draw negative path")
	fig = plt.figure(figsize=(10, 5))
	gs_len = 10
	gs = GridSpec(gs_len, 2*gs_len)
	ax1 = fig.add_subplot(gs[1:-1, 1:(gs_len-1)])
	ax2 = fig.add_subplot(122, projection="3d")
	ax1.scatter(thetas_neg, phis_neg, color="k")
	format_polar_axes(ax1)
	draw_klein_bottle(ax2)
	"""
	for ind in tqdm(range(n_iters)):
		rgb = rgb_map(ind / n_iters)[:-1]
		ax2.scatter([x_neg_list[ind]],
				[y_neg_list[ind]],
				[z_neg_list[ind]],
				color=rgb)
	"""
	ax2.scatter(x_neg_list, y_neg_list, z_neg_list, color="k")
	letters = ["x", "y", "z"]
	for let in letters:
		ticks = getattr(ax2, "get_"+let+"ticks")()
		getattr(ax2, "set_"+let+"ticklabels")(["" for item in ticks])
	fig.savefig("graphics/klein/neg_path_scatter_ideal.jpg")
	plt.close(fig)

def draw_pos_and_neg_path_stored_scatters():
	# Initializing klein_atlas instance
	### Read in data
	path_dir = "data/stored_paths/ideal"
	data_dir = "data/klein_synthetic"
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
	# Read in stored paths
	Xi_pos = np.load(path_dir+"/xi_pos_list.npy")
	Chart_pos = np.load(path_dir+"/chart_pos_list.npy")
	Xi_neg = np.load(path_dir+"/xi_neg_list.npy")
	Chart_neg = np.load(path_dir+"/chart_neg_list.npy")
	Xi_bou = np.load(path_dir+"/xi_bou_list.npy")
	Chart_bou = np.load(path_dir+"/chart_bou_list.npy")
	# Load in patches
	thetas_pos = np.load(data_dir+"/thetas_pos_razor_big.npy")
	phis_pos = np.load(data_dir+"/phis_pos_razor_big.npy")
	thetas_neg = np.load(data_dir+"/thetas_neg_razor_big.npy")
	phis_neg = np.load(data_dir+"/phis_neg_razor_big.npy")
	# Preprocess stored paths
	xi_pos_list = []
	chart_pos_list = []
	xi_neg_list = []
	chart_neg_list = []
	xi_bou_list = []
	chart_bou_list = []
	for j in range(Xi_pos.shape[0]):
		xi_pos_list.append(Xi_pos[j, :])
		chart_pos_list.append(tuple(Chart_pos[j, :]))
		xi_neg_list.append(Xi_neg[j, :])
		chart_neg_list.append(tuple(Chart_neg[j, :]))
		xi_bou_list.append(Xi_bou[j, :])
		chart_bou_list.append(tuple(Chart_bou[j, :]))
	x9_pos_list = []
	for xi, chart in zip(xi_pos_list, chart_pos_list):
		x9_pos_list.append(ka.xi_chart_to_ambient(xi, chart))
	x9_neg_list = []
	for xi, chart in zip(xi_neg_list, chart_neg_list):
		x9_neg_list.append(ka.xi_chart_to_ambient(xi, chart))
	x9_bou_list = []
	for xi, chart in zip(xi_bou_list, chart_bou_list):
		x9_bou_list.append(ka.xi_chart_to_ambient(xi, chart))
	theta_pos_list = []
	phi_pos_list = []
	for x in x9_pos_list:
		theta, phi = find_closest_theta_phi_brute(x)
		theta_pos_list.append(theta)
		phi_pos_list.append(phi)
	theta_neg_list = []
	phi_neg_list = []
	for x in x9_neg_list:
		theta, phi = find_closest_theta_phi_brute(x)
		theta_neg_list.append(theta)
		phi_neg_list.append(phi)
	theta_bou_list = []
	phi_bou_list = []
	for x in x9_bou_list:
		theta, phi = find_closest_theta_phi_brute(x)
		theta_bou_list.append(theta)
		phi_bou_list.append(phi)
	x_pos_list = []
	y_pos_list = []
	z_pos_list = []
	for theta, phi in zip(theta_pos_list, phi_pos_list):
		u, v = theta_phi_to_uv(theta, phi)
		x, y, z = u_v_to_xyz(u, v)
		x_pos_list.append(x)
		y_pos_list.append(y)
		z_pos_list.append(z)
	x_neg_list = []
	y_neg_list = []
	z_neg_list = []
	for theta, phi in zip(theta_neg_list, phi_neg_list):
		u, v = theta_phi_to_uv(theta, phi)
		x, y, z = u_v_to_xyz(u, v)
		x_neg_list.append(x)
		y_neg_list.append(y)
		z_neg_list.append(z)
	x_bou_list = []
	y_bou_list = []
	z_bou_list = []
	for theta, phi in zip(theta_bou_list, phi_bou_list):
		u, v = theta_phi_to_uv(theta, phi)
		x, y, z = u_v_to_xyz(u, v)
		x_bou_list.append(x)
		y_bou_list.append(y)
		z_bou_list.append(z)
	# Actually do Matplotlib stuff
	print("Draw positive path")
	fig = plt.figure(figsize=(10, 10))
	#ax1 = fig.add_subplot(121)
	ax2 = fig.add_subplot(projection="3d")
	#ax1.scatter(thetas_pos, phis_pos, color="g")
	#format_polar_axes(ax1)
	draw_klein_bottle(ax2)
	rgb_map = colormaps["viridis"]
	n_iters = len(x_pos_list)
	for ind in tqdm(range(n_iters)):
		rgb = rgb_map(ind / n_iters)[:-1]
		ax2.scatter([x_pos_list[ind]],
				[y_pos_list[ind]],
				[z_pos_list[ind]],
				color=rgb)
	mappable = ScalarMappable(cmap=rgb_map)
	mappable.set_array([0, n_iters])
	mappable.set_clim(vmin=0, vmax=n_iters)
	cb = fig.colorbar(mappable, shrink=0.6)
	cb.set_label("Iteration", fontsize=32)
	ticks = [0, n_iters//2, n_iters-1]
	cb.set_ticks(ticks)
	cb.set_ticklabels([str(item) for item in ticks], fontsize=32)
	letters = ["x", "y", "z"]
	for let in letters:
		ticks = getattr(ax2, "get_"+let+"ticks")()
		getattr(ax2, "set_"+let+"ticklabels")(["" for item in ticks])
	fig.savefig("graphics/klein/pos_path_scatter.jpg")
	plt.close(fig)
	print("Draw negative path")
	fig = plt.figure(figsize=(10, 10))
	#ax1 = fig.add_subplot(121)
	ax2 = fig.add_subplot(projection="3d")
	#ax1.scatter(thetas_neg, phis_neg, color="b")
	#format_polar_axes(ax1)
	draw_klein_bottle(ax2)
	for ind in tqdm(range(n_iters)):
		rgb = rgb_map(ind / n_iters)[:-1]
		ax2.scatter([x_neg_list[ind]],
				[y_neg_list[ind]],
				[z_neg_list[ind]],
				color=rgb)
	mappable = ScalarMappable(cmap=rgb_map)
	mappable.set_array([0, n_iters])
	mappable.set_clim(vmin=0, vmax=n_iters)
	cb = fig.colorbar(mappable, shrink=0.6)
	cb.set_label("Iteration", fontsize=32)
	ticks = [0, n_iters//2, n_iters-1]
	cb.set_ticks(ticks)
	cb.set_ticklabels([str(item) for item in ticks], fontsize=32)
	letters = ["x", "y", "z"]
	for let in letters:
		ticks = getattr(ax2, "get_"+let+"ticks")()
		getattr(ax2, "set_"+let+"ticklabels")(["" for item in ticks])
	fig.savefig("graphics/klein/neg_path_scatter.jpg")
	plt.close(fig)
	print("Draw boundary")
	fir = plt.figure(figsize=(10, 10))
	#ax1 = fig.add_subplot(121)
	ax2 = fig.add_subplot(projection="3d")
	#ax1.scatter(thetas_bou, phis_bou, color="g")
	#format_polar_axes(ax1)
	draw_klein_bottle(ax2)
	for ind in tqdm(range(n_iters)):
		rgb = rgb_map(ind / n_iters)[:-1]
		ax2.scatter([x_bou_list[ind]],
				[y_bou_list[ind]],
				[z_bou_list[ind]],
				color=rgb)
	mappable = ScalarMappable(cmap=rgb_map)
	mappable.set_array([0, n_iters])
	mappable.set_clim(vmin=0, vmax=n_iters)
	cb = fig.colorbar(mappable, shrink=0.6)
	cb.set_label("Iteration", fontsize=32)
	ticks = [0, n_iters//2, n_iters-1]
	cb.set_ticks(ticks)
	cb.set_ticklabels([str(item) for item in ticks], fontsize=32)
	letters = ["x", "y", "z"]
	for let in letters:
		ticks = getattr(ax2, "get_"+let+"ticks")()
		getattr(ax2, "set_"+let+"ticklabels")(["" for item in ticks])
	fig.savefig("graphics/klein/bou_path_scatter.jpg")
	plt.close(fig)
