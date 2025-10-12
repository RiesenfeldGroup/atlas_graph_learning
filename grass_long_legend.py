from matplotlib.lines import Line2D
import matplotlib.pyplot as plt


custom_lines = [Line2D([0], [0], color="purple", lw=4),
                    Line2D([0], [0], color="grey", lw=4),
                    Line2D([0], [0], color="r", lw=4)]

labels = ["oPCA", "MANOPT-RET", "ATLAS"]

fig = plt.figure(figsize=(2.5, 2.5))
ax = fig.add_subplot()

ax.legend(custom_lines, labels)
ax.set_axis_off()

#plt.show()

fig.savefig("grass_long_legend.png", dpi=300)
