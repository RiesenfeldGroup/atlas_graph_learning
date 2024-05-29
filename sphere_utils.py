import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec
import networkx as nx
from tqdm import tqdm

# Use LaTeX
plt.rcParams.update({"text.usetex": True,
			"text.latex.preamble": r"\usepackage{amsfonts}"})

twopi = 2*np.pi
rt2 = np.sqrt(2)
NoneType = type(None)

n_thetas = 40
n_radii = 40
n_ts = 100
len_grid = 3
line_eps = 100
eps = 1e-6

chart_rad = 0.9
lim_val = 1.1
rot_mat_90 = np.array([[0, -1],
			[1, 0]])

charts = [0, 1, 2]
colors = ["r", "g", "b"]
letters = ["x", "y", "z"]
lam_colors = ["red", "orange", "yellow", "green", "blue"]

rgb_map = colormaps["viridis"]

# Get quadratic coefficients for charts
def get_a_quad_term(x_hi=chart_rad):
	return x_hi**5/5

def linear_term_fun(x):
	return -(x*np.sqrt(1 - x**2)*(2*x**2 - 1)+np.arcsin(x))/4

def get_a_lin_term(x_hi=chart_rad, x_lo=0.0):
	return 2/3*x_hi**3 + linear_term_fun(x_hi) - linear_term_fun(x_lo)

def const_term_fun(x):
	return x - (np.sqrt(1 - x**2)*x + np.arcsin(x)) + x - x**3/3

a_quad = get_a_quad_term()
a_lin = get_a_lin_term()
a_const = const_term_fun(chart_rad) - const_term_fun(0.0)
a = -a_lin/(2 * a_quad)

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
			color=color, zorder=-10)
	ax.plot_surface(X, Y, Z_lo, alpha=alpha,
			color=color, zorder=-10)

def get_top_quadratic_image(offset=0.0):
	# Plane
	radii = np.linspace(eps, chart_rad, n_radii)
	thetas = np.linspace(0, twopi, n_thetas)
	Radii, Thetas, = np.meshgrid(radii, thetas)
	sinT = np.sin(Thetas)
	cosT = np.cos(Thetas)
	X = Radii * cosT
	Y = Radii * sinT
	Z_tilde = (1.0 + offset) * (a*Radii**2 + 1)

	# Dashed boundary
	sints = np.sin(thetas)
	costs = np.cos(thetas)
	xs = chart_rad * costs
	ys = chart_rad * sints
	zs = (1.0 + offset) * (a * chart_rad**2 + np.ones(n_thetas))

	# Gridlines
	#xs_1 = np.linspace(-chart_rad, chart_rad, 2*len_grid, endpoint=True)
	xs_1 = np.linspace(-chart_rad, chart_rad, 2*len_grid, endpoint=False)
	xs_1 = xs_1[1:]
	ys_1 = [np.sqrt(chart_rad**2 - x**2) for x in xs_1]
	ys_2 = xs_1.copy()
	xs_2 = ys_1.copy()

	return X, Y, Z_tilde, xs, ys, zs, xs_1, ys_1, xs_2, ys_2

def get_top_plane(offset=0.0):
	# Plane
	x = np.linspace(-1, 1, len_grid)
	X, Y = np.meshgrid(x, x)
	Z = (1.0 + offset) * np.ones((len_grid, len_grid))

	# Dashed boundary
	thetas = np.linspace(0, twopi, n_thetas)
	sints = np.sin(thetas)
	costs = np.cos(thetas)
	xs = chart_rad * costs
	ys = chart_rad * sints
	zs = (1.0 + offset) * np.ones(n_thetas)

	# Gridlines
	#xs_1 = np.linspace(-chart_rad, chart_rad, 2*len_grid, endpoint=True)
	xs_1 = np.linspace(-chart_rad, chart_rad, 2*len_grid, endpoint=False)
	xs_1 = xs_1[1:]
	ys_1 = [np.sqrt(chart_rad**2 - x**2) for x in xs_1]
	ys_2 = xs_1.copy()
	xs_2 = ys_1.copy()

	return X, Y, Z, xs, ys, zs, xs_1, ys_1, xs_2, ys_2

def draw_top_quadratic_image(ax, alpha=0.3, color="red"):
	X, Y, Z_tilde, xs, ys, zs, xs_1, ys_1, xs_2, ys_2 = get_top_quadratic_image()
	ax.plot_surface(X, Y, Z_tilde, alpha=alpha,
			color=color)
	ax.plot(xs, ys, zs, color="k", linestyle="dashed")

def get_quadratic_image(let, sign=1, offset=0.0):
	X, Y, Z_tilde, xs, ys, zs, xs_1, ys_1, xs_2, ys_2 = get_top_quadratic_image(offset=offset)
	if let == "x":
		if sign == 1:
			X_temp = -Z_tilde.copy()
			xs_temp = -zs
			pos_pts_1 = np.array([[-(1 + offset), x, y] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[-(1 + offset), x, -y] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[-(1 + offset), x, y] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[-(1 + offset), -x, y] for x, y in zip(xs_2, ys_2)])
		else:
			X_temp = Z_tilde.copy()
			xs_temp = zs.copy()
			pos_pts_1 = np.array([[1 + offset, x, y] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[1 + offset, x, -y] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[1 + offset, x, y] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[1 + offset, -x, y] for x, y in zip(xs_2, ys_2)])
		Y_temp = X.copy()
		ys_temp = xs.copy()
		Z_temp = Y.copy()
		zs_temp = ys.copy()
	if let == "y":
		if sign == 1:
			Y_temp = -Z_tilde.copy()
			ys_temp = -zs
			pos_pts_1 = np.array([[x, -(1 + offset), y] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[x, -(1 + offset), -y] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[x, -(1 + offset), y] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[-x, -(1 + offset), y] for x, y in zip(xs_2, ys_2)])
		else:
			Y_temp = Z_tilde.copy()
			ys_temp = zs.copy()
			pos_pts_1 = np.array([[x, 1 + offset, y] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[x, 1 + offset, -y] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[x, 1 + offset, y] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[-x, 1 + offset, y] for x, y in zip(xs_2, ys_2)])
		X_temp = X.copy()
		xs_temp = xs.copy()
		Z_temp = Y.copy()
		zs_temp = ys.copy()
	if let == "z":
		if sign == 1:
			Z_temp = Z_tilde.copy()
			zs_temp = zs.copy()
			pos_pts_1 = np.array([[x, y, 1 + offset] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[x, -y, 1 + offset] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[x, y, 1 + offset] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[-x, y, 1 + offset] for x, y in zip(xs_2, ys_2)])
		else:
			Z_temp = -Z_tilde
			zs_temp = -zs
			pos_pts_1 = np.array([[x, y, -(1 + offset)] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[x, -y, -(1 + offset)] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[x, y, -(1 + offset)] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[-x, y, -(1 + offset)] for x, y in zip(xs_2, ys_2)])
		X_temp = X.copy()
		xs_temp = xs.copy()
		Y_temp = Y.copy()
		ys_temp = ys.copy()
	return X_temp, Y_temp, Z_temp, xs_temp, ys_temp, zs_temp, pos_pts_1, neg_pts_1, pos_pts_2, neg_pts_2

def get_plane(let, sign=1, offset=0.0):
	X, Y, Z, xs, ys, zs, xs_1, ys_1, xs_2, ys_2 = get_top_plane(offset=offset)
	if let == "x":
		if sign == 1:
			X_temp = -Z
			xs_temp = -zs
			pos_pts_1 = np.array([[-(1 + offset), x, y] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[-(1 + offset), x, -y] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[-(1 + offset), x, y] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[-(1 + offset), -x, y] for x, y in zip(xs_2, ys_2)])
		else:
			X_temp = Z.copy()
			xs_temp = zs.copy()
			pos_pts_1 = np.array([[1 + offset, x, y] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[1 + offset, x, -y] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[1 + offset, x, y] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[1 + offset, -x, y] for x, y in zip(xs_2, ys_2)])
		Y_temp = X.copy()
		ys_temp = xs.copy()
		Z_temp = Y.copy()
		zs_temp = ys.copy()
	if let == "y":
		if sign == 1:
			Y_temp = -Z
			ys_temp = -zs
			pos_pts_1 = np.array([[x, -(1 + offset), y] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[x, -(1 + offset), -y] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[x, -(1 + offset), y] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[-x, -(1 + offset), y] for x, y in zip(xs_2, ys_2)])
		else:
			Y_temp = Z.copy()
			ys_temp = zs.copy()
			pos_pts_1 = np.array([[x, 1 + offset, y] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[x, 1 + offset, -y] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[x, 1 + offset, y] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[-x, 1 + offset, y] for x, y in zip(xs_2, ys_2)])
		X_temp = X.copy()
		xs_temp = xs.copy()
		Z_temp = Y.copy()
		zs_temp = ys.copy()
	if let == "z":
		if sign == 1:
			Z_temp = Z.copy()
			zs_temp = zs.copy()
			pos_pts_1 = np.array([[x, y, 1 + offset] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[x, -y, 1 + offset] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[x, y, 1 + offset] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[-x, y, 1 + offset] for x, y in zip(xs_2, ys_2)])
		else:
			Z_temp = -Z
			zs_temp = -zs
			pos_pts_1 = np.array([[x, y, -(1 + offset)] for x, y in zip(xs_1, ys_1)])
			neg_pts_1 = np.array([[x, -y, -(1 + offset)] for x, y in zip(xs_1, ys_1)])
			pos_pts_2 = np.array([[x, y, -(1 + offset)] for x, y in zip(xs_2, ys_2)])
			neg_pts_2 = np.array([[-x, y, -(1 + offset)] for x, y in zip(xs_2, ys_2)])
		X_temp = X.copy()
		xs_temp = xs.copy()
		Y_temp = Y.copy()
		ys_temp = ys.copy()
	return X_temp, Y_temp, Z_temp, xs_temp, ys_temp, zs_temp, pos_pts_1, neg_pts_1, pos_pts_2, neg_pts_2

def draw_quadratic_image(ax, let, sign=1, alpha=0.3,
		color="red", offset=0.0):
	X_temp, Y_temp, Z_temp, xs_temp, ys_temp, zs_temp, pos_pts_1, neg_pts_1, pos_pts_2, neg_pts_2 = get_quadratic_image(let, sign=sign,
		offset=offset)
	ax.plot_surface(X_temp, Y_temp, Z_temp, alpha=alpha,
		color=color)
	ax.plot(xs_temp, ys_temp, zs_temp, color="k",
		linestyle="dashed")
	pos_ptss = [pos_pts_1, pos_pts_2]
	neg_ptss = [neg_pts_1, neg_pts_2]
	ind_eff = letters.index(let)
	ts = np.linspace(0, 1, line_eps, endpoint=True)
	for pos_pts, neg_pts in zip(pos_ptss, neg_ptss):
		for pos_pt, neg_pt in zip(pos_pts, neg_pts):
			tau_pos_1, tau_pos_2 = [item for j, item in enumerate(pos_pt) if j != ind_eff]
			tau_neg_1, tau_neg_2 = [item for j, item in enumerate(neg_pt) if j != ind_eff]
			nu_pre = pos_pt[ind_eff]
			taus_1 = []
			taus_2 = []
			nus = []
			for t in ts:
				tau_1 = (1 - t)*tau_pos_1 + t*tau_neg_1
				tau_2 = (1 - t)*tau_pos_2 + t*tau_neg_2
				rad_sqr = tau_1**2 + tau_2**2
				nu = nu_pre*(a*rad_sqr + 1)
				taus_1.append(tau_1)
				taus_2.append(tau_2)
				nus.append(nu)
			if let == "x":
				xs = nus.copy()
				ys = taus_1.copy()
				zs = taus_2.copy()
			if let == "y":
				xs = taus_1.copy()
				ys = nus.copy()
				zs = taus_2.copy()
			if let == "z":
				xs = taus_1.copy()
				ys = taus_2.copy()
				zs = nus.copy()
			ax.plot(xs, ys, zs, color="k")

def draw_plane(ax, let, sign=1, alpha=0.3, color="grey",
		offset=0.0):
	X_temp, Y_temp, Z_temp, xs_temp, ys_temp, zs_temp, pos_pts_1, neg_pts_1, pos_pts_2, neg_pts_2 = get_plane(let, sign=sign,
			offset=offset)
	ax.plot_surface(X_temp, Y_temp, Z_temp, alpha=alpha,
		color=color)
	ax.plot(xs_temp, ys_temp, zs_temp, color="k",
		linestyle="dashed")
	pos_ptss = [pos_pts_1, pos_pts_2]
	neg_ptss = [neg_pts_1, neg_pts_2]
	for pos_pts, neg_pts in zip(pos_ptss, neg_ptss):
		for pos_pt, neg_pt in zip(pos_pts, neg_pts):
			x, y, z = pos_pt
			x_neg, y_neg, z_neg = neg_pt
			ax.plot([x, x_neg], [y, y_neg], [z, z_neg], color="k")

def format_ax_3d(ax, setlim=True, fontsize=40):
	for let in letters:
		if setlim:
			getattr(ax, "set_"+let+"lim")(-lim_val, lim_val)
		getattr(ax, "set_"+let+"label")(r"$"+let+"$", labelpad=-10,
			fontsize=fontsize)
		ticks = getattr(ax, "get_"+let+"ticks")()
		getattr(ax, "set_"+let+"ticklabels")([""]*len(ticks))

def draw_networkx_for_atlas_graph(ax):
	angle = np.pi / 3
	sina = np.sin(angle)
	cosa = np.cos(angle)
	rot_mat = np.array([[cosa, -sina],
				[sina, cosa]])
	base_vec = np.array([0.0, 1.0])

	G = nx.DiGraph()
	label_dict = {}
	pos_dict = {}
	for j, let in enumerate(letters[::-1]):
		for jj, sign in enumerate([-1, 1]):
			if sign == -1:
				if let == "z":
					par_str = "-"
				else:
					par_str = "+"
				par_int = 3
			else:
				if let == "z":
					par_str = "+"
				else:
					par_str = "-"
				par_int = 0
			G.add_node((j, jj))
			label_dict[(j, jj)] = r"$\mathcal{V}_{"+let+"^"+par_str+"}$"
			rot_mat_eff = np.linalg.matrix_power(rot_mat, j + par_int)
			pos_dict[(j, jj)] = rot_mat_eff @ base_vec

	# Add edges
	for j in range(3):
		for k in range(2):
			for jj in range(3):
				for kk in range(2):
					if j != jj:
						G.add_edge((j, k), (jj, kk))

	mid_dict = {}
	for j in range(3):
		for jj in range(2):
			node_j = (j, jj)
			pos_j = pos_dict[(j, jj)]
			for k in range(3):
				for kk in range(2):
					node_k = (k, kk)
					pos_k = pos_dict[(k, kk)]
					if j != k:
						mid_dict[(node_j, node_k)] = (pos_j + pos_k) / 2

	factor = 0.1

	# Draw DiGraph
	nx.draw_networkx(G, ax=ax, pos=pos_dict,
				labels=label_dict,
				node_size=1200,
				node_color="w",
				font_color="k",
				font_size=20,
				connectionstyle="arc3, rad = 0.1",
				arrowsize=40)

	# Manually label edges
	for j, let_j in enumerate(letters):
		for jj, sign_j in enumerate([-1, 1]):
			node_j = (j, jj)
			if sign_j == -1:
				if let_j == "z":
					par_str_j = "-"
				else:
					par_str_j = "+"
			else:
				if let_j == "z":
					par_str_j = "+"
				else:
					par_str_j = "-"
			for k, let_k in enumerate(letters):
				for kk, sign_k in enumerate([-1, 1]):
					node_k = (k, kk)
					if sign_k == -1:
						if let_k == "z":
							par_str_k = "-"
						else:
							par_str_k = "+"
					else:
						if let_k == "z":
							par_str_k = "+"
						else:
							par_str_k = "-"
					if j != k:
						pos_j = pos_dict[node_j]
						pos_k = pos_dict[node_k]
						diff = pos_k - pos_j
						diff_rot = rot_mat_90 @ diff
						mid = mid_dict[(node_j, node_k)]
						label_pos = mid - (factor * diff_rot)
						from_label = let_j+"^"+par_str_j
						to_label = let_k+"^"+par_str_k
						edge_label = r"$\psi_{"+from_label+to_label+"}$"
						x, y = label_pos
						ax.text(x, y, edge_label, fontsize=16,
							ha="center")

	ax.set_box_aspect(1)
	ax.spines[:].set_visible(False)

def make_multi_panel_gridspec(fig):
	axs = {}
	gs = GridSpec(6, 12, figure=fig)
	axs[0] = fig.add_subplot(gs[0:2, 2:4], projection="3d")
	axs[1] = fig.add_subplot(gs[1:3, 4:6], projection="3d")
	axs[2] = fig.add_subplot(gs[3:5, 4:6], projection="3d")
	axs[3] = fig.add_subplot(gs[4:6, 2:4], projection="3d")
	axs[4] = fig.add_subplot(gs[3:5, 0:2], projection="3d")
	axs[5] = fig.add_subplot(gs[1:3, 0:2], projection="3d")
	return axs
def make_multi_panel_gridspec_smol(fig):
	axs = {}
	gs = GridSpec(6, 6, figure=fig)
	axs[0] = fig.add_subplot(gs[0:2, 2:4], projection="3d")
	axs[1] = fig.add_subplot(gs[1:3, 4:6], projection="3d")
	axs[2] = fig.add_subplot(gs[3:5, 4:6], projection="3d")
	axs[3] = fig.add_subplot(gs[4:6, 2:4], projection="3d")
	axs[4] = fig.add_subplot(gs[3:5, 0:2], projection="3d")
	axs[5] = fig.add_subplot(gs[1:3, 0:2], projection="3d")
	return axs

def atlas_graph_diagram():
	"""
	fig = plt.figure(figsize=(20, 10))
	ax_nx = fig.add_subplot(122)
	draw_networkx_for_atlas_graph(ax_nx)
	axs = make_multi_panel_gridspec(fig)
	"""
	fig_nx = plt.figure(figsize=(10, 10))
	ax_nx = fig_nx.add_subplot()
	draw_networkx_for_atlas_graph(ax_nx)

	fig_charts = plt.figure(figsize=(10, 10))
	axs = make_multi_panel_gridspec_smol(fig_charts)

	for j, let in enumerate(letters[::-1]):
		for jj, sign in enumerate([-1, 1]):
			node = (j, jj)
			if sign == -1:
				if let == "z":
					par_str = "-"
				else:
					par_str = "+"
				par_int = 3
			else:
				if let == "z":
					par_str = "+"
				else:
					par_str = "-"
				par_int = 0
			ax = axs[(-(j + par_int) % 6)]
			ax.set_title(r"$\tilde{\mathcal{U}}_{"+let+"^"+par_str+"}$",
					fontsize=16)
			draw_quadratic_image(ax, let, sign=sign,
				color=colors[j])
			draw_sphere(ax)
			format_ax_3d(ax)

	#fig.savefig("graphics/sphere_ag.jpg")
	fig_nx.savefig("graphics/sphere_ag_nx.jpg", transparent=True,
			dpi=600)
	fig_charts.savefig("graphics/sphere_ag_charts.jpg", transparent=True)
	plt.close(fig_nx)
	plt.close(fig_charts)
	#plt.show()

tau_a = [0.1, 0.35]
tau_b = [0.5, -0.5]
tau_c = [0.3, -0.4]

def transition_map_example_pre():
	"""
	fig = plt.figure(figsize=(20, 10))
	ax_j = fig.add_subplot(121, projection="3d")
	ax_k = fig.add_subplot(122, projection="3d")
	"""
	fig = plt.figure(figsize=(10, 10))
	ax_j = fig.add_subplot(projection="3d")
	#ax_k = fig.add_subplot(122, projection="3d")

	j = 2
	k = 1

	let_j = letters[j]
	let_k = letters[k]
	col_j = colors[j]
	col_k = colors[k]

	offset_j = 0.8
	offset_k = 0.8

	offset_j_quad = 0.0
	draw_quadratic_image(ax_j, let_j, color=col_j, offset=offset_j_quad)
	#draw_plane(ax_j, let_j, color="grey")
	draw_plane(ax_j, let_j, color=col_j, offset=offset_j)
	format_ax_3d(ax_j, setlim=False)

	"""
	draw_quadratic_image(ax_k, let_k, color=col_k)
	draw_plane(ax_k, let_k, color="grey")
	format_ax_3d(ax_k)
	"""
	offset_k_quad = 0.0
	draw_quadratic_image(ax_j, let_k, color=col_k, offset=offset_k_quad)
	#draw_plane(ax_j, let_k, color="grey")
	draw_plane(ax_j, let_k, color=col_k, offset=offset_k)
	draw_sphere(ax_j, alpha=0.1)
	ax_j.azim = -20
	ax_j.elev = 20
	#format_ax_3d(ax_k)

	ax_j.set_box_aspect((1, 1.3, 1.2))

	### Label points
	pt_a = tau_a + [1 + offset_j]
	pt_b1 = tau_b + [1 + offset_j]
	pt_c = [tau_c[0]] + [-(1 + offset_k)] + [tau_c[1]]

	pt_a_im = tau_a + [1 + a*(tau_a[0]**2 + tau_a[1]**2)]
	pt_b1_im = tau_b + [1 + a*(tau_b[0]**2 + tau_b[1]**2)]
	pt_c_im = [tau_c[0]] + [-(1 + a*(tau_c[0]**2 + tau_c[1]**2))] + [tau_c[1]]

	pt_b2 = pt_b1_im.copy()
	pt_b2[1] = -(1 + offset_k)

	ax_j.plot(pt_a[0], pt_a[1], pt_a[2], "ro")
	ax_j.plot(pt_b1[0], pt_b1[1], pt_b1[2], "ro")
	ax_j.plot(pt_b2[0], pt_b2[1], pt_b2[2], "ro")
	ax_j.plot(pt_c[0], pt_c[1], pt_c[2], "ro")
	ax_j.plot(pt_a_im[0], pt_a_im[1], pt_a_im[2], "ro")
	ax_j.plot(pt_b1_im[0], pt_b1_im[1], pt_b1_im[2], "ro")
	ax_j.plot(pt_c_im[0], pt_c_im[1], pt_c_im[2], "ro")

	fs = 24
	col = "r"

	ax_j.text(pt_a[0], pt_a[1], pt_a[2], r"$A$",
		fontsize=fs, color=col)
	ax_j.text(pt_b1[0], pt_b1[1], pt_b1[2], r"$B$",
		fontsize=fs, color=col)
	ax_j.text(pt_b2[0], pt_b2[1], pt_b2[2], r"$B^\prime$",
		fontsize=fs, color=col)
	ax_j.text(pt_c[0], pt_c[1], pt_c[2], r"$C$",
		fontsize=fs, color=col)
	ax_j.text(pt_a_im[0], pt_a_im[1], pt_a_im[2], r"$a$",
		fontsize=fs, color=col)
	ax_j.text(pt_b1_im[0], pt_b1_im[1], pt_b1_im[2], r"$b$",
		fontsize=fs, color=col)
	ax_j.text(pt_c_im[0], pt_c_im[1], pt_c_im[2], r"$c$",
		fontsize=fs, color=col)

	pt_pairs = []
	pt_pairs.append([pt_a, pt_a_im])
	pt_pairs.append([pt_b1, pt_b1_im])
	pt_pairs.append([pt_b1_im, pt_b2])
	pt_pairs.append([pt_c, pt_c_im])
	for pt_aa, pt_bb in pt_pairs:
		xxx = [pt_aa[0], pt_bb[0]]
		yyy = [pt_aa[1], pt_bb[1]]
		zzz = [pt_aa[2], pt_bb[2]]
		ax_j.plot(xxx, yyy, zzz, linestyle="dashed",
			color="r")

	fig.savefig("graphics/sphere_transition_ex.jpg")
	plt.close(fig)
	#plt.show()

def uniform_sample_from_sphere(n_pts=500, seed=316):
	pts_pre = np.random.randn(n_pts, 3)
	xs = []
	ys = []
	zs = []
	for j in range(n_pts):
		vec = pts_pre[j, :]
		x, y, z = vec / np.linalg.norm(vec)
		xs.append(x)
		ys.append(y)
		zs.append(z)
	return xs, ys, zs

def get_rotated_coordinates(X, Y, Z, rot_mat):
	X_rep = np.zeros(X.shape)
	Y_rep = np.zeros(Y.shape)
	Z_rep = np.zeros(Z.shape)
	j, k = X_rep.shape
	for jj in range(j):
		for kk in range(k):
			x = X[jj, kk]
			y = Y[jj, kk]
			z = Z[jj, kk]
			vec = np.array([x, y, z])
			x_rep, y_rep, z_rep = rot_mat @ vec
			X_rep[jj, kk] = x_rep
			Y_rep[jj, kk] = y_rep
			Z_rep[jj, kk] = z_rep
	return X_rep, Y_rep, Z_rep

def make_three_subplots():
	fig_0 = plt.figure(figsize=(10, 10))
	fig_1 = plt.figure(figsize=(10, 10))
	fig_2 = plt.figure(figsize=(10, 10))

	gs_len = 18
	gs_0 = GridSpec(gs_len, gs_len)
	gs_1 = GridSpec(gs_len, gs_len)
	gs_2 = GridSpec(gs_len, gs_len)

	ax_0 = fig_0.add_subplot(gs_0[1:-1, 1:-1], projection="3d")
	ax_1 = fig_1.add_subplot(gs_1[1:-1, 1:-1], projection="3d")
	ax_2 = fig_2.add_subplot(gs_2[1:-1, 1:-1], projection="3d")
	axs = [ax_0, ax_1, ax_2]

	for ax in axs:
		draw_sphere(ax)

	xs, ys, zs = uniform_sample_from_sphere()
	for ax in [ax_1, ax_2]:
		ax.scatter(xs, ys, zs, "bo")

	theta_xy = np.pi/3
	theta_xz = 4*np.pi/3 - 0.1

	sin_xy = np.sin(theta_xy)
	cos_xy = np.cos(theta_xy)
	sin_xz = np.sin(theta_xz)
	cos_xz = np.cos(theta_xz)

	rot_mat_xy = np.array([[cos_xy, -sin_xy, 0],
				[sin_xy, cos_xy, 0],
				[0, 0, 1]])
	rot_mat_xz = np.array([[cos_xz, 0, -sin_xz],
				[0, 1, 0],
				[sin_xz, 0, cos_xz]])

	X, Y, Z_tilde, xs, ys, zs, xs_1, ys_1, xs_2, ys_2 = get_top_quadratic_image()

	X_xy, Y_xy, Z_xy = get_rotated_coordinates(X, Y, Z_tilde,
						rot_mat_xy)
	X_xz, Y_xz, Z_xz = get_rotated_coordinates(X, Y, Z_tilde,
						rot_mat_xz)

	ax_2.plot_surface(X_xy, Y_xy, Z_xy, color="b", alpha=0.3)
	ax_2.plot_surface(X_xz, Y_xz, Z_xz, color="r", alpha=0.3)

	fs_axes = 60
	fs_title = 60
	for ax in axs:
		format_ax_3d(ax, fontsize=fs_axes)
	ax_0.set_title(r"Manifold embedded"+"\n"+"into $\mathbb{R}^n$", fontsize=fs_title)
	ax_1.set_title(r"Point cloud sampled"+"\n"+"from manifold", fontsize=fs_title)
	ax_2.set_title(r"Atlas-graph from local"+"\n"+"quadratic approximations", fontsize=fs_title)

	#plt.show()
	figs = [fig_0, fig_1, fig_2]
	for j, fig in enumerate(figs):
		fig.savefig("graphics/three_subplots_"+str(j)+".jpg")
		plt.close(fig)
