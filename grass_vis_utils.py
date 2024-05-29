import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec
import networkx as nx
from tqdm import tqdm

twopi = 2*np.pi
rt2 = np.sqrt(2)
NoneType = type(None)

n_thetas = 40
n_radii = 40
n_ts = 100
n_phis = 8
n_lams = 5

rot_mat_90 = np.array([[0.0, -1.0],
			[1.0, 0.0]])

charts = [0, 1, 2]
colors = ["r", "g", "b"]
letters = ["x", "y", "z"]
lam_colors = ["red", "orange", "yellow", "green", "blue"]

rgb_map = colormaps["viridis"]
phi_colors = [rgb_map(val)[:-1] for val in np.linspace(0, 1, n_phis)]

def draw_sphere(ax, alpha=0.3, eps=1e-6, color="grey"):
	radii = np.linspace(eps, 1.0, n_radii)
	thetas = np.linspace(0, twopi, n_thetas)
	Radii, Thetas = np.meshgrid(radii, thetas)
	sinT = np.sin(Thetas)
	cosT = np.cos(Thetas)
	X = Radii * cosT
	Y = Radii * sinT
	Z_hi_sqr = 1 - X**2 - Y**2
	Zeros = np.zeros((n_radii, n_thetas))
	Z_hi_sqr = np.max([Z_hi_sqr, Zeros], axis=0)
	Z_hi = np.sqrt(Z_hi_sqr)
	Z_lo = -Z_hi

	ax.plot_surface(X, Y, Z_hi, alpha=alpha,
			color=color)
	ax.plot_surface(X, Y, Z_lo, alpha=alpha,
			color=color)

	for let in letters:
		getattr(ax, "set_"+let+"label")(let)

def format_ax_2d(ax):
	# Set coordinate chart limits to exceed
	# transition map boundaries
	c = 1.5
	ax.set_xlim(-c, c)
	ax.set_ylim(-c, c)
	# Draw square at transition map boundaries
	ax.plot([-1, 1], [1, 1], "k--")
	ax.plot([1, 1], [1, -1], "k--")
	ax.plot([1, -1], [-1, -1], "k--")
	ax.plot([-1, -1], [-1, 1], "k--")
	# Make subplot as box
	ax.set_box_aspect(1)

def draw_line(ax, pt, color="red"):
	x_0 = pt[0]
	y_0 = pt[1]
	z_0 = pt[2]
	xs = [x_0, -x_0]
	ys = [y_0, -y_0]
	zs = [z_0, -z_0]
	ax.plot(xs, ys, zs, color=color, marker="o")

def pt_chart_to_coords(pt, chart):
	not_charts = [item for item in charts if item != chart]
	coords_pre = pt[not_charts]
	rescale_val = pt[chart]
	return coords_pre / rescale_val

def coords_chart_to_pt(coords, chart):
	not_charts = [item for item in charts if item != chart]
	pt = np.zeros(3)
	for j, toople in enumerate(zip(not_charts, coords)):
		not_chart, coord = toople
		pt[not_chart] = coord
	pt[chart] = 1.0
	return pt / np.linalg.norm(pt)

def get_sides_of_box():
	ts = np.linspace(0, 1, n_ts)
	tl_cor = np.array([-1.0, 1.0])
	tr_cor = np.ones(2)
	side = np.outer(tl_cor, 1 - ts) + np.outer(tr_cor, ts)
	sides = []
	for j in range(4):
		rot_mat = np.linalg.matrix_power(rot_mat_90, j)
		sides.append(rot_mat @ side)
	return sides

def draw_box_image(ax_3d, chart=2, color="b"):
	sides = get_sides_of_box()
	# Draw images of sides in 3-space
	for side in sides:
		xs = []
		ys = []
		zs = []
		for j in range(n_ts):
			coords = side[:, j]
			x, y, z = coords_chart_to_pt(coords, chart)
			xs.append(x)
			ys.append(y)
			zs.append(z)
		xs = np.array(xs)
		ys = np.array(ys)
		zs = np.array(zs)
		ax_3d.scatter(xs, ys, zs, color=color)
		ax_3d.scatter(-xs, -ys, -zs, color=color)

def get_original_pts():
	theta_inc = np.pi / n_phis
	pts = []
	for j in range(n_phis):
		theta = j * theta_inc
		pt = np.array([0.0, np.sin(theta), np.cos(theta)])
		pts.append(pt)
	return np.vstack(pts)

def get_rot_mats_about_z():
	theta_inc = 2 * np.pi / n_lams
	rot_mats = []
	for j in range(n_lams):
		theta = j * theta_inc
		cost = np.cos(theta)
		sint = np.sin(theta)
		rot_mat = np.array([[cost, -sint, 0],
					[sint, cost, 0],
					[0, 0, 1]])
		rot_mats.append(rot_mat)
	return rot_mats

def get_rot_mats_about_y():
	theta_inc = 2 * np.pi / n_lams
	rot_mats = []
	for j in range(n_lams):
		theta = j * theta_inc
		cost = np.cos(theta)
		sint = np.sin(theta)
		rot_mat = np.array([[cost, 0, -sint],
					[0, 1, 0],
					[sint, 0, cost]])
		rot_mats.append(rot_mat)
	return rot_mats

"""
def draw_lines_z(ax):
	draw_sphere(ax)
	pts = get_original_pts()
	rot_mats = get_rot_mats_about_z()
	for color, rot_mat in zip(lam_colors, rot_mats):
		pts_eff = pts @ rot_mat
		for j in range(n_phis):
			pt = pts_eff[j, :]
			draw_line(ax, pt, color=color)
"""

def make_multi_panel_gridspec_naive(fig):
	axs = {}
	for j in range(n_lams):
		for k in range(4):
			if k != 0:
				#ax = fig.add_subplot(n_lams, 4, 4*j + k + 1)
				ax = fig.add_subplot(n_lams, 5, 5*j + k + 1)
			else:
				#ax = fig.add_subplot(n_lams, 4, 4*j + k + 1,
				ax = fig.add_subplot(n_lams, 5, 5*j + k + 1,
							projection="3d")
			axs[(j, k)] = ax
	return axs

def multi_panel_y():
	#fig = plt.figure(figsize=(10, 15))
	fig = plt.figure(figsize=(15, 15))
	axs = make_multi_panel_gridspec_naive(fig)

	pts = get_original_pts()
	rot_mats = get_rot_mats_about_y()
	for j, rot_mat in enumerate(rot_mats):
		ax_3d = axs[(j, 0)]
		draw_sphere(ax_3d)
		pts_eff = pts @ rot_mat
		for let in letters:
			getattr(ax_3d, "set_"+let+"ticks")([])
			getattr(ax_3d, "set_"+let+"label")(let, labelpad=-15)
		if j == 0:
			ax_3d.set_title(r"Subspace in $\mathbb{R}^3$")
		ax_faux = fig.add_subplot(n_lams, 5, 5*j + 1, zorder=-10)
		ax_faux.spines[:].set_visible(False)
		phi_str = format_str_from_ratio(2*j, n_lams)
		ax_faux.set_ylabel(r"$\phi="+phi_str+"$")
		ax_faux.set_xticks([])
		ax_faux.set_yticks([])
		for k, color in enumerate(phi_colors):
			pt = pts_eff[k, :]
			draw_line(ax_3d, pt, color=color)
			for chart in charts:
				try:
					ax = axs[(j, chart + 1)]
					lets_not = [letters[kk] for kk in charts if kk != chart]
					if j == 0:
						title_str = "".join(lets_not)
						ax.set_title(title_str+" chart")
					ax.set_ylabel(lets_not[-1], rotation=0, labelpad=15)
					if j == (n_lams - 1):
						ax.set_xlabel(lets_not[0], labelpad=15)
					ax.set_xticks([])
					ax.set_yticks([])
					coords = pt_chart_to_coords(pt, chart)
					ax.scatter(coords[0], coords[1], color=color)
				except ZeroDivisionError:
					pass
	for j in range(n_lams):
		for chart in charts:
			ax = axs[(j, chart + 1)]
			format_ax_2d(ax)

	# Add colorbar
	mappable = ScalarMappable(cmap=rgb_map)
	mappable.set_array([0, n_phis - 1])
	mappable.set_clim(vmin=0, vmax=n_phis - 1)
	whole_ax = fig.add_subplot(zorder=-10)
	whole_ax.set_visible(False)
	cb = fig.colorbar(mappable, ax=whole_ax)
	cb.set_label(r"$\theta$", rotation=0)
	cb_ticks = [np.int64(val) for val in cb.get_ticks()]
	cb_labels = []
	for tick in cb_ticks:
		theta_str = format_str_from_ratio(tick, 8)
		cb_labels.append(r"$"+theta_str+"$")
	cb.set_ticklabels(cb_labels)

	#plt.show()
	fig.savefig("graphics/gr_3-1_example.png")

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

def atlas_graph_diagram():
	fig = plt.figure(figsize=(15, 12))
	# Draw chart images
	ax_x = fig.add_subplot(3, 3, 1, projection="3d")
	ax_y = fig.add_subplot(3, 3, 4, projection="3d")
	ax_z = fig.add_subplot(3, 3, 7, projection="3d")
	axs = [ax_x, ax_y, ax_z]
	I = np.eye(3)
	thetas = np.linspace(0, twopi, n_thetas)
	for j, toople in enumerate(zip(axs, colors)):
		ax, color = toople
		draw_sphere(ax, color=color)
		not_js = [k for k in range(3) if k != j]
		k_0 = not_js[0]
		k_1 = not_js[1]
		vec_0 = I[k_0, :]
		vec_1 = I[k_1, :]
		sints = np.sin(thetas)
		costs = np.cos(thetas)
		pts = np.outer(sints, vec_0) + np.outer(costs, vec_1)
		xs = []
		ys = []
		zs = []
		for k in range(n_thetas):
			x, y, z = pts[k, :]
			xs.append(x)
			ys.append(y)
			zs.append(z)
		ax.plot(xs, ys, zs, color="k", linestyle="dashed")
		ax.set_box_aspect(np.ones(3))
		for let in letters:
			ticklabels = getattr(ax, "get_"+let+"ticks")()
			getattr(ax, "set_"+let+"ticklabels")([""]*len(ticklabels))
			getattr(ax, "set_"+let+"label")(let, labelpad=-15, fontsize=16)

	# Label charts
	ax_x_faux = fig.add_subplot(3, 3, 1, zorder=-10)
	ax_y_faux = fig.add_subplot(3, 3, 4, zorder=-10)
	ax_z_faux = fig.add_subplot(3, 3, 7, zorder=-10)
	axs_faux = [ax_x_faux, ax_y_faux, ax_z_faux]
	for j, toople in enumerate(zip(axs_faux, letters)):
		ax, let = toople
		not_lets = [lett for lett in letters if lett != let]
		nl_str = "".join(not_lets)
		ax.set_ylabel(r"$\mathcal{U}_{"+nl_str+"}$", fontsize=20,
				rotation=0)
		ax.set_xticks([])
		ax.set_yticks([])
		ax.spines[:].set_visible(False)

	# Draw graph
	gs = GridSpec(3, 3)
	ax = fig.add_subplot(gs[:, 1:])
	draw_networkx_for_atlas_graph(ax)

	#plt.show()
	fig.savefig("graphics/gr_3-1_atlas_graph.png")

def draw_networkx_for_atlas_graph(ax=None):
	if isinstance(ax, NoneType):
		fig = plt.figure(figsize=(10, 10))
		ax = fig.add_subplot()
		ax.spines[:].set_visible(False)

	angle = 2*np.pi/3
	sina = np.sin(angle)
	cosa = np.cos(angle)
	rot_mat = np.array([[cosa, -sina],
				[sina, cosa]])
	base_vec = np.array([0.0, 1.0])

	G = nx.DiGraph()
	label_dict = {}
	pos_dict = {}
	for j, let in enumerate(letters):
		otras = [lett for lett in letters if lett != let]
		G.add_node(j)
		label_dict[j] = r"$\mathcal{V}_{"+"".join(otras)+"}$"
		rot_mat_eff = np.linalg.matrix_power(rot_mat, j)
		pos_dict[j] = rot_mat_eff @ base_vec

	mid_dict = {}
	for j in range(3):
		val_j = pos_dict[j]
		for k in range(j, 3):
			val_k = pos_dict[k]
			if k != j:
				mid_dict[(j, k)] = (val_j + val_k) / 2
	forward_pairs = [(0, 1), (1, 2), (2, 0)]
	factor_long = 1.2
	factor_smol = 0.8

	for j in range(3):
		for k in range(3):
			if k != j:
				G.add_edge(j, k)

	# Draw DiGraph
	nx.draw_networkx(G, ax=ax, pos=pos_dict,
				labels=label_dict,
				node_color="w",
				font_color="k",
				font_weight="bold",
				font_size=20,
				alpha=1.0,
				node_size=1000,
				connectionstyle="arc3, rad = 0.2",
				arrowsize=40)

	# Manually label edges
	for j in range(3):
		not_js = [jj for jj in range(3) if jj != j]
		for k in range(3):
			not_ks = [kk for kk in range(3) if kk != k]
			if k != j:
				pair = (j, k)
				pair_list = list(pair)
				pair_list.sort()
				pair_sorted = tuple(pair_list)
				mid = mid_dict[pair_sorted]
				if pair in forward_pairs:
					factor = factor_long
				else:
					factor = factor_smol
				label_pos = factor * mid
				from_label = "".join([letters[jj] for jj in not_js])
				to_label = "".join([letters[kk] for kk in not_ks])
				edge_label = r"$\psi_{"+from_label+"\\to"+" "+to_label+"}$"
				x, y = label_pos
				ax.text(x, y, edge_label, fontsize=20,
					ha="center")

	ax.set_box_aspect(1)
	ax.spines[:].set_visible(False)
