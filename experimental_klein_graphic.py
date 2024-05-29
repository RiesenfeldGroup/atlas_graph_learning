import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from tqdm import tqdm

from klein_utils import *

plt.rcParams.update({"text.usetex": True,
                        "text.latex.preamble": r"\usepackage{amsfonts}"})

# Get classification data
class_data_dir = "data/klein_synthetic"
thetas_neg = np.load(class_data_dir+"/thetas_neg_razor_big.npy")
thetas_pos = np.load(class_data_dir+"/thetas_pos_razor_big.npy")
phis_neg = np.load(class_data_dir+"/phis_neg_razor_big.npy")
phis_pos = np.load(class_data_dir+"/phis_pos_razor_big.npy")
patches_neg = np.load(class_data_dir+"/patches_pos_razor_big.npy")
patches_pos = np.load(class_data_dir+"/patches_neg_razor_big.npy")
vecs_neg = []
vecs_pos = []
for j in range(patches_pos.shape[0]):
	vecs_neg.append(patches_neg[j, :, :].reshape(9))
	vecs_pos.append(patches_pos[j, :, :].reshape(9))
Vecs_neg = np.vstack(vecs_neg)
Vecs_pos = np.vstack(vecs_pos)

# Get experimental data
exp_data_dir = "data/stored_paths/ideal"
chart_bou_list_pre = np.load(exp_data_dir+"/chart_bou_list_full.npy")
chart_neg_list_pre = np.load(exp_data_dir+"/chart_neg_list_full.npy")
chart_pos_list_pre = np.load(exp_data_dir+"/chart_pos_list_full.npy")
xi_bou_list = np.load(exp_data_dir+"/xi_bou_list_full.npy")
xi_neg_list = np.load(exp_data_dir+"/xi_neg_list_full.npy")
xi_pos_list = np.load(exp_data_dir+"/xi_pos_list_full.npy")

chart_bou_list = []
chart_neg_list = []
chart_pos_list = []
for j in range(chart_bou_list_pre.shape[0]):
	chart_bou_list.append(tuple(chart_bou_list_pre[j, :]))
	chart_neg_list.append(tuple(chart_neg_list_pre[j, :]))
	chart_pos_list.append(tuple(chart_pos_list_pre[j, :]))

# Initialize atlas-graph instance
ka = klein_atlas(Vecs_pos, Vecs_neg, dist=1.0,
			kernel_fun=lambda x: 1.0)

def make_x_list(xi_list, chart_list):
	x_list = []
	transition_inds = []
	for j, toople in enumerate(zip(xi_list, chart_list)):
		xi, chart = toople
		if j != 0:
			if chart != chart_prev:
				transition_inds.append(j)
		chart_prev = chart
		x_list.append(ka.xi_chart_to_ambient(xi, chart))
	return x_list, transition_inds

def make_theta_phi_lists(x_list):
	theta_list = []
	phi_list = []
	for x in x_list:
		theta, phi = find_closest_theta_phi_brute(x)
		theta_list.append(theta)
		phi_list.append(phi)
	return theta_list, phi_list

x_bou_list, _ = make_x_list(xi_bou_list, chart_bou_list)
x_neg_list, _ = make_x_list(xi_neg_list, chart_neg_list)
x_pos_list, _ = make_x_list(xi_pos_list, chart_pos_list)
theta_bou_list, phi_bou_list = make_theta_phi_lists(x_bou_list)
theta_neg_list, phi_neg_list = make_theta_phi_lists(x_neg_list)
theta_pos_list, phi_pos_list = make_theta_phi_lists(x_pos_list)

rgb_map = colormaps["viridis"]

def make_experimental_timelapse():
	steps = list(np.arange(0, 2000, 250, dtype=int))
	steps.append(2000)

	for step in tqdm(steps):
		fig = plt.figure(figsize=(10, 10))
		ax = fig.add_subplot()
		ax.scatter(thetas_neg, phis_neg, color="k")
		ax.scatter(thetas_pos, phis_pos, color="r")
		for j in range(step):
			rgb = rgb_map(j / step)[:-1]
			ax.scatter(theta_bou_list[j],
					phi_bou_list[j],
					color=rgb)
			ax.scatter(theta_neg_list[j],
					phi_neg_list[j],
					color=rgb)
			ax.scatter(theta_pos_list[j],
					phi_pos_list[j],
					color=rgb)

		if step != 0:
			mappable = ScalarMappable(cmap=rgb_map)
			mappable.set_array([0, step])
			mappable.set_clim(vmin=0, vmax=step)
			cb = fig.colorbar(mappable, shrink=0.6)
			if step in (1000, 2000):
				cb.set_label("Iteration", fontsize=50)
			#ticks = [0, step//2, step]
			ticks = [0, step]
			cb.set_ticks(ticks)
			cb.set_ticklabels([(r"$"+str(tick)+"$") for tick in ticks], fontsize=50)

		ax.set_xticks([0, np.pi])
		ax.set_xticklabels([r"$0$", r"$\pi$"], fontsize=50)
		ax.set_yticks([0, 2*np.pi])
		ax.set_yticklabels([r"$0$", r"$2\pi$"], fontsize=50)
		ax.set_xlabel(r"$\theta$", fontsize=50, labelpad=-30)
		ax.set_ylabel(r"$\phi$", fontsize=50, labelpad=-30)
		ax.set_box_aspect(1)

		fig.savefig("graphics/klein/experimental_graphic_"+str(step)+".jpg")
		plt.close(fig)

make_experimental_timelapse()
