import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec
from tqdm import tqdm

twopi = 2*np.pi
rt2 = np.sqrt(2)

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

def draw_sphere(ax, alpha=0.3, eps=1e-6):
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
			color="grey")
	ax.plot_surface(X, Y, Z_lo, alpha=alpha,
			color="grey")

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
