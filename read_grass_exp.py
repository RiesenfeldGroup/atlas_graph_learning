import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pstats import Stats

#plt.rcParams.update({"text.usetex": True})

data_dir = "data/grass_data"
fig_dir = "graphics/grass_tables"

#ps = [2, 3, 5, 7]
ps = [2, 3]
n_ps = len(ps)

def draw_table_low(p):
	str_p = str(p)
	nk_pairs = [(10, 2), (30, 5), (100, 5), (100, 10), (300, 5), (300, 10), (1000, 5), (1000, 10)]
	n_pairs = len(nk_pairs)
	pairs_str = [str(pair) for pair in nk_pairs]
	impps = ["quasi", "manopt_tru_ret", "manopt_tru", "gifee", "opca"]
	n_impps = len(impps)
	impps_cap = ["ATLAS", "MANOPT-RET", "MANOPT", "GiFEE", "oPCA"]

	plt.figure(figsize=(10, 2))
	cell_text = []
	for j, impp in enumerate(impps):
		cell_row = []
		for k, pair in enumerate(nk_pairs):
			n, k = pair
			str_n = str(n)
			str_k = str(k)
			key = (n, k, impp)
			file_str_pre = "-".join([str_n, str_k, str_p, impp])
			file_str = file_str_pre + ".prof"
			my_stats = Stats(data_dir+"/"+file_str)
			time_val = my_stats.stats[('', 0, 'exec')][3]
			cell_row.append('%0.2f' % time_val)
		cell_text.append(cell_row)
	handle = plt.table(cellText=cell_text,
			rowLabels=impps_cap,
			colLabels=pairs_str,
			loc="center",
			rowLoc="center",
			colLoc="center",
			cellLoc="center")
	handle.axes.spines[:].set_visible(False)
	handle.axes.set_xticks([])
	handle.axes.set_yticks([])
	label_str = "Time to perform 1000 iterations (sec.), p = "+str(p)
	handle.axes.text(0.5, 1.0, label_str, ha="center",
				fontsize=14)
	handle.axes.text(0.5, 0.85, "(n, k)", ha="center",
				fontsize=10)

	handle.figure.savefig(fig_dir+"/"+file_str_pre+".jpg")
	#plt.show()
	plt.close(handle.figure)

def draw_bars_low(p):
	str_p = str(p)
	nk_pairs = [(10, 2), (30, 5), (100, 5), (100, 10), (300, 5), (300, 10), (1000, 5), (1000, 10)]
	n_pairs = len(nk_pairs)
	pairs_str = [str(pair) for pair in nk_pairs]
	impps = ["quasi", "manopt_tru_ret", "manopt_tru", "gifee", "opca"]
	n_impps = len(impps)
	impps_cap = ["ATLAS", "MANOPT-RET", "MANOPT", "GiFEE", "oPCA"]
	colors = ["r", "grey", "g", "b", "purple"]

	fig = plt.figure(figsize=(2*n_pairs, 3))
	gs = GridSpec(1, 4*n_pairs)
	axs = []

	for j, pair in enumerate(nk_pairs):
		#ax = fig.add_subplot(1, n_pairs, j+1)
		ax = fig.add_subplot(gs[(4*j+1):(4*j+4)])
		axs.append(ax)
		n, k = pair
		str_n = str(n)
		str_k = str(k)
		heights = []
		for k, impp in enumerate(impps):
			key = (n, k, impp)
			file_str_pre = "-".join([str_n, str_k, str_p, impp])
			file_str = file_str_pre + ".prof"
			my_stats = Stats(data_dir+"/"+file_str)
			time_val = my_stats.stats[('', 0, 'exec')][3]
			heights.append(time_val)
		ax.bar(list(range(n_impps)), heights, color=colors)
	for ax, pair in zip(axs, nk_pairs):
		ax.set_xticks([])
		n, k = pair
		str_n = str(n)
		str_k = str(k)
		ax.set_title("n="+str_n+", k="+str_k, fontsize=12)
	axs[0].set_ylabel("Time to perform 1000 iterations\n(sec.)",
			fontsize=14)
	fig.savefig(fig_dir+"/"+file_str_pre+"_bars.jpg")
	#plt.show()
	plt.close(fig)

def draw_table_high(p):
	str_p = str(p)
	nk_pairs = [(1000, 100), (1000, 200), (1000, 300), (1000, 400), (1000, 500),
			(2000, 200), (2000, 400), (2000, 600), (2000, 800), (2000, 1000)]
	n_pairs = len(nk_pairs)
	pairs_str = [str(pair) for pair in nk_pairs]
	impps = ["quasi", "manopt_tru_ret", "opca"]
	n_impps = len(impps)
	impps_cap = ["ATLAS", "MANOPT-RET", "oPCA"]

	plt.figure(figsize=(10, 1.6))
	cell_text = []
	for j, impp in enumerate(impps):
		cell_row = []
		for k, pair in enumerate(nk_pairs):
			n, k = pair
			str_n = str(n)
			str_k = str(k)
			key = (n, k, impp)
			file_str_pre = "-".join([str_n, str_k, str_p, impp])
			file_str = file_str_pre + ".prof"
			my_stats = Stats(data_dir+"/"+file_str)
			time_val = my_stats.stats[('', 0, 'exec')][3]
			cell_row.append('%0.2f' % time_val)
		cell_text.append(cell_row)
	handle = plt.table(cellText=cell_text,
			rowLabels=impps_cap,
			colLabels=pairs_str,
			loc="center",
			rowLoc="center",
			colLoc="center",
			cellLoc="center")
	handle.axes.spines[:].set_visible(False)
	handle.axes.set_xticks([])
	handle.axes.set_yticks([])
	label_str = "Time to perform 1000 iterations (sec.), p = "+str(p)
	handle.axes.text(0.5, 1.0, label_str, ha="center",
				fontsize=14)
	handle.axes.text(0.5, 0.85, "(n, k)", ha="center",
				fontsize=10)

	handle.figure.savefig(fig_dir+"/"+file_str_pre+".jpg")
	#plt.show()
	plt.close(handle.figure)

def draw_time_curves(p):
	str_p = str(p)

	nk_pairs_1000 = [(1000, 100), (1000, 200), (1000, 300), (1000, 400), (1000, 500)]
#	nk_pairs_2000 = [(2000, 200), (2000, 400), (2000, 600), (2000, 800), (2000, 1000)]
#	nk_pairz = [nk_pairs_1000, nk_pairs_2000]
	nk_pairz = [nk_pairs_1000]
	n_pairs = len(nk_pairs_1000)

	k_vals_1000 = [100, 200, 300, 400, 500]
#	k_vals_2000 = [200, 400, 600, 800, 1000]
#	k_valz = [k_vals_1000, k_vals_2000]
	k_valz = [k_vals_1000]

	#pairs_str = [str(pair) for pair in nk_pairs]
	impps = ["quasi", "manopt_tru_ret", "opca"]
	n_impps = len(impps)
	impps_cap = ["ATLAS", "MANOPT-RET", "oPCA"]

	cols = ["r", "grey", "purple"]
	fig_1000 = plt.figure(figsize=(14, 10))
#	fig_2000 = plt.figure(figsize=(14, 10))
#	figs = [fig_1000, fig_2000]
	figs = [fig_1000]

	for fig, nk_pairs, k_vals in zip(figs, nk_pairz, k_valz):
		time_val_dict = {}
		for j, impp in enumerate(impps):
			time_vals = []
			for k, pair in enumerate(nk_pairs):
				n, k = pair
				str_n = str(n)
				str_k = str(k)
				key = (n, k, impp)
				file_str_pre = "-".join([str_n, str_k, str_p, impp])
				file_str = file_str_pre + ".prof"
				my_stats = Stats(data_dir+"/"+file_str)
				time_vals.append(my_stats.stats[('', 0, 'exec')][3])
			time_val_dict[impp] = time_vals

		ax = fig.add_subplot()
		for impp, col in zip(impps, cols):
			time_vals = time_val_dict[impp]
			ax.plot(k_vals, time_vals, color=col)
		ax.set_xticks(k_vals)
		ax.set_xticklabels([str(k_val) for k_val in k_vals], fontsize=24)
		yticks = ax.get_yticks()
		#ax.set_yticklabels([str(int(tick)) for tick in yticks], fontsize=24)
		#ax.set_ylabel("Time to perform 1000 iterations (sec.)", fontsize=24)
		ax.set_yticklabels([str(int(tick)) for tick in yticks], fontsize=32)
		ax.set_ylabel("Time to perform 1000 iterations (sec.)", fontsize=32)
		ax.set_xlabel(r"$k$", fontsize=32)
		#ax.legend(impps_cap, fontsize=24)

	ax_1000 = fig_1000.axes[0]
#	ax_2000 = fig_2000.axes[0]
	ax_1000.set_title(r"$n=1000$, $p="+str_p+"$", fontsize=32)
	#ax_2000.set_title(r"$n=2000$, $p="+str_p+"$", fontsize=32)
#	ax_2000.set_title(r"$n=2000$", fontsize=32)
	fig_1000.savefig(fig_dir+"/curves_1000_"+str_p+".jpg")
#	fig_2000.savefig(fig_dir+"/curves_2000_"+str_p+".jpg")
	plt.close(fig_1000)
#	plt.close(fig_2000)

for p in ps:
#	draw_table_low(p)
#	draw_table_high(p)
	draw_time_curves(p)
#	draw_bars_low(p)
