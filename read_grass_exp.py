import numpy as np
import matplotlib.pyplot as plt
from pstats import Stats

data_dir = "data/grass_data"
fig_dir = "graphics/grass_tables"

ps = [2, 3, 5, 7]
n_ps = len(ps)

"""
nk_pairs = [(10, 2), (30, 5), (100, 5), (100, 10), (300, 5), (300, 10), (1000, 5), (1000, 10),
		(5000, 5), (5000, 10), (5000, 100)]
n_pairs = len(nk_pairs)
pairs_strs = [str(pair) for pair in nk_pairs]

impps = ["quasi", "manopt_tru_ret", "manopt_tru", "gifee", "opca"]
n_impps = len(impps)
impps_cap = ["ATLAS", "MANOPT_RET", "MANOPT", "GiFEE", "oPCA"]

time_dict = {}
"""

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
	label_str = "Time to perform 1000 iterations (in seconds), p = "+str(p)
	handle.axes.text(0.5, 1.0, label_str, ha="center",
				fontsize=12)
	handle.axes.text(0.5, 0.85, "(n, k)", ha="center",
				fontsize=10)

	handle.figure.savefig(fig_dir+"/"+file_str_pre+".png")
	#plt.show()
	plt.close(handle.figure)

def draw_table_high(p):
	str_p = str(p)
	nk_pairs = [(5000, 5), (5000, 10), (5000, 100), (5000, 200), (5000, 300)]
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
	label_str = "Time to perform 1000 iterations (in seconds), p = "+str(p)
	handle.axes.text(0.5, 1.0, label_str, ha="center",
				fontsize=12)
	handle.axes.text(0.5, 0.85, "(n, k)", ha="center",
				fontsize=10)

	handle.figure.savefig(fig_dir+"/"+file_str_pre+".png")
	#plt.show()
	plt.close(handle.figure)

for p in ps:
	fig = draw_table_low(p)

for p in [2]:
	fig = draw_table_high(p)
